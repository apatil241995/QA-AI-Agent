from app.agents.tools import Toolbox
from tests.conftest import PY_BASE, PY_HEAD, BuildContext


async def test_tools(make_context: BuildContext):
    tools = Toolbox(await make_context({**PY_BASE, "long.txt": "x\n" * 1000}, PY_HEAD))

    assert await tools.run(
        "read_file", {"path": "app/views.py", "start_line": 5, "end_line": 5}
    ) == (
        "     5     old_helper()",
        False,
    )
    text, _ = await tools.run("read_file", {"path": "long.txt"})
    assert text.endswith("(file continues to line 1000; read on from line 601)")
    text, _ = await tools.run("read_base_file", {"path": "app/users.py"})
    assert "old_helper" in text
    text, _ = await tools.run("search_code", {"pattern": "find_user\\(", "glob": "app/*.py"})
    assert text.splitlines() == [
        "app/users.py:1:def find_user(db, user_id, tenant):",
        "app/views.py:6:    return find_user(db, user_id)",
    ]
    text, _ = await tools.run("find_definition", {"symbol": "show"})
    assert text.startswith("app/views.py:4-6 function show")
    text, _ = await tools.run("find_references", {"symbol": "find_user"})
    assert "app/views.py:6" in text


async def test_bad_calls_return_errors_the_agent_can_act_on(make_context: BuildContext):
    tools = Toolbox(await make_context(PY_BASE, PY_HEAD))
    for name, arguments, expected in [
        ("read_file", {"path": "../../etc/passwd"}, "not a path inside"),
        ("read_file", {"path": "nope.py"}, "does not exist"),
        ("read_file", {}, "path: Field required"),
        ("read_file", {"path": "app/users.py", "shell": "x"}, "Extra inputs"),
        ("read_file", "app/users.py", "Invalid arguments"),
        ("search_code", {"pattern": "("}, "Search failed"),
        ("delete_everything", {}, "no tool named"),
    ]:
        text, is_error = await tools.run(name, arguments)
        assert is_error, name
        assert expected in text


async def test_definitions_are_strict_and_stable(make_context: BuildContext):
    tools = Toolbox(await make_context(PY_BASE, PY_HEAD))
    assert tools.definitions == tools.definitions
    for definition in tools.definitions:
        assert definition["strict"] is True
        assert definition["input_schema"]["additionalProperties"] is False
