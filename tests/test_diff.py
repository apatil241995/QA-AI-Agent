from app.github.diff import FileStatus
from tests.conftest import OpenWorkspace
from tests.fakes import GitRepo


async def test_statuses_names_and_line_numbers(repo: GitRepo, open_workspace: OpenWorkspace):
    numbered = "".join(f"line {n}\n" for n in range(1, 41))
    base = repo.commit(
        {
            "two hunks.txt": numbered,
            "gone.txt": "bye\n",
            "old name.txt": numbered,
            'odd\t"näme".txt': "a\n",
            "logo.png": b"\x89PNG\0\1",
        }
    )
    changed = numbered.replace("line 3\n", "line three\n").replace("line 30\n", "")
    head = repo.commit(
        {
            "two hunks.txt": changed,
            "gone.txt": None,
            "old name.txt": None,
            "new name.txt": numbered.replace("line 20\n", "line twenty\n"),
            'odd\t"näme".txt': "b",
            "logo.png": b"\x89PNG\0\2",
            "added.txt": "diff --git a/x b/x\n@@ -1 +1 @@\n",
        }
    )
    files = {file.path: file for file in await (await open_workspace(base, head)).diff()}

    assert {path: file.status for path, file in files.items()} == {
        "two hunks.txt": FileStatus.MODIFIED,
        "gone.txt": FileStatus.DELETED,
        "new name.txt": FileStatus.RENAMED,
        'odd\t"näme".txt': FileStatus.MODIFIED,
        "logo.png": FileStatus.MODIFIED,
        "added.txt": FileStatus.ADDED,
    }
    assert files["new name.txt"].old_path == "old name.txt"
    assert files["logo.png"].binary
    # Content that looks like diff syntax is still content.
    assert files["added.txt"].added_lines == {1, 2}

    edited = files["two hunks.txt"]
    assert len(edited.hunks) == 2
    assert edited.added_lines == {3}
    # A replaced line counts as itself, a deleted line as its neighbours.
    assert edited.touched_lines == {3, 29, 30}
    removed = [line for line in edited.hunks[1].lines if line.sign == "-"]
    assert [(line.old_line, line.new_line, line.text) for line in removed] == [
        (30, None, "line 30")
    ]


async def test_only_lines_inside_one_hunk_accept_comments(
    repo: GitRepo, open_workspace: OpenWorkspace
):
    text = "".join(f"line {n}\n" for n in range(1, 41))
    base = repo.commit({"a.txt": text})
    head = repo.commit({"a.txt": text.replace("line 10\n", "ten\n").replace("line 30\n", "x\n")})
    [file] = await (await open_workspace(base, head)).diff()

    assert file.accepts_comment(10, 10)
    assert file.accepts_comment(7, 13)  # context lines count
    assert not file.accepts_comment(6, 10)
    assert not file.accepts_comment(20, 20)
    assert not file.accepts_comment(13, 27)  # from one hunk into the next


async def test_file_replaced_by_symlink(repo: GitRepo, open_workspace: OpenWorkspace):
    base = repo.commit({"a.txt": "one\n", "b.txt": "two\n"})
    (repo.path / "a.txt").unlink()
    (repo.path / "a.txt").symlink_to("/etc/passwd")
    head = repo.commit({"b.txt": "three\n"})
    files = await (await open_workspace(base, head)).diff()
    assert [file.path for file in files] == ["a.txt", "b.txt"]
    assert files[1].added_lines == {1}
