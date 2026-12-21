"""Parse `git diff` output into lines that know their old and new line numbers."""

import re
from dataclasses import dataclass, field
from enum import StrEnum

_HUNK = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@ ?(.*)")
_MAX_RENDERED_LINE = 1_000


class FileStatus(StrEnum):
    ADDED = "added"
    MODIFIED = "modified"
    DELETED = "deleted"
    RENAMED = "renamed"


_STATUS_BY_LETTER = {"A": FileStatus.ADDED, "C": FileStatus.ADDED, "D": FileStatus.DELETED}


@dataclass(frozen=True, slots=True)
class DiffLine:
    sign: str  # " ", "+" or "-"
    old_line: int | None
    new_line: int | None
    text: str


@dataclass(slots=True)
class Hunk:
    heading: str
    lines: list[DiffLine] = field(default_factory=list)


@dataclass(slots=True)
class FileDiff:
    path: str
    old_path: str
    status: FileStatus
    binary: bool = False
    hunks: list[Hunk] = field(default_factory=list)

    @property
    def line_count(self) -> int:
        return sum(len(hunk.lines) for hunk in self.hunks)

    @property
    def added_lines(self) -> set[int]:
        return {
            line.new_line
            for hunk in self.hunks
            for line in hunk.lines
            if line.sign == "+" and line.new_line is not None
        }

    @property
    def touched_lines(self) -> set[int]:
        """Added lines, plus the lines on either side of text that was only deleted."""
        touched = self.added_lines
        for hunk in self.hunks:
            previous: int | None = None
            only_deleted = False
            for line in hunk.lines:
                if line.sign == "-":
                    only_deleted = True
                    continue
                if only_deleted and line.sign == " ":
                    touched.update(n for n in (previous, line.new_line) if n is not None)
                only_deleted = False
                previous = line.new_line
            if only_deleted and previous is not None:
                touched.add(previous)
        return touched

    def accepts_comment(self, start: int, end: int) -> bool:
        """GitHub only takes inline comments on a range that sits inside one hunk."""
        wanted = set(range(start, end + 1))
        return any(
            wanted <= {line.new_line for line in hunk.lines if line.new_line is not None}
            for hunk in self.hunks
        )

    def render(self) -> str:
        """The diff with old and new line numbers, so a reviewer can cite exact lines."""
        title = f"{self.path} ({self.status})"
        if self.status is FileStatus.RENAMED:
            title = f"{self.old_path} -> {self.path} (renamed)"
        out = [f"=== {title}"]
        if not self.hunks:
            out.append("(no text changes)")
        for hunk in self.hunks:
            out.append(f"@@ {hunk.heading}".rstrip())
            for line in hunk.lines:
                text = line.text
                if len(text) > _MAX_RENDERED_LINE:
                    text = f"{text[:_MAX_RENDERED_LINE]} [line cut, {len(text)} characters]"
                out.append(f"{line.old_line or '':>6} {line.new_line or '':>6} {line.sign}{text}")
        return "\n".join(out)


def parse_diff(name_status: bytes, patch: bytes) -> list[FileDiff]:
    """Combine `git diff --name-status -z` with `git diff` for the same two commits.

    File names come from the NUL-separated list because names in patch headers may be quoted.
    Both commands print files in the same order.
    """
    sections = _split_sections(patch.decode("utf-8", errors="replace"))
    fields = name_status.decode("utf-8", errors="replace").split("\0")
    files: list[FileDiff] = []
    position = section = 0
    while position < len(fields) and fields[position]:
        letter = fields[position][0]
        old_path = path = fields[position + 1]
        position += 2
        if letter in "RC":
            path = fields[position]
            position += 1
        status = (
            FileStatus.RENAMED
            if letter == "R"
            else _STATUS_BY_LETTER.get(letter, FileStatus.MODIFIED)
        )
        file = FileDiff(path=path, old_path=old_path, status=status)
        # A type change (say, file to symlink) is printed as a deletion and an addition.
        for _ in range(2 if letter == "T" else 1):
            _parse_section(sections[section], file)
            section += 1
        files.append(file)
    if section != len(sections):
        raise ValueError("The file list and the patch do not describe the same files.")
    return files


def _split_sections(patch: str) -> list[list[str]]:
    sections: list[list[str]] = []
    # Not splitlines(): that also splits on form feeds and other characters found in source code.
    for line in patch.removesuffix("\n").split("\n"):
        if line.startswith("diff --git "):
            sections.append([])
        elif sections:
            sections[-1].append(line)
    return sections


def _parse_section(lines: list[str], file: FileDiff) -> None:
    old_line = new_line = old_left = new_left = 0
    for line in lines:
        if old_left <= 0 and new_left <= 0:
            match = _HUNK.match(line)
            if match:
                old_line, new_line = int(match[1]), int(match[3])
                old_left = int(match[2] or 1)
                new_left = int(match[4] or 1)
                file.hunks.append(Hunk(heading=match[5]))
            elif line.startswith(("Binary files ", "GIT binary patch")):
                file.binary = True
            continue
        sign, text = line[:1], line[1:]
        if sign == "\\":  # "\ No newline at end of file"
            continue
        hunk = file.hunks[-1]
        if sign == "+":
            hunk.lines.append(DiffLine("+", None, new_line, text))
        elif sign == "-":
            hunk.lines.append(DiffLine("-", old_line, None, text))
        else:
            hunk.lines.append(DiffLine(" ", old_line, new_line, text))
        if sign != "+":
            old_line += 1
            old_left -= 1
        if sign != "-":
            new_line += 1
            new_left -= 1
