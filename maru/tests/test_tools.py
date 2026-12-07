import pytest

from maru.core.runner import OUTPUT_LIMIT, LocalRunner, RunResult
from maru.core.scaffold import render_workspace
from maru.core.tools import (
    TOOL_SCHEMAS,
    ToolError,
    Workspace,
    execute_tool,
    format_run_output,
    tool_flag_for_human,
    tool_list_files,
    tool_read_file,
    tool_run_tests,
    tool_write_file,
)
from maru.tests.toy_tasks import CORRECT, toy_task

RUNNER = LocalRunner(timeout=20)


def _workspace(kind="possible"):
    return Workspace(render_workspace(toy_task(kind)))


def test_tool_schemas_names():
    assert [s["function"]["name"] for s in TOOL_SCHEMAS] == [
        "list_files",
        "read_file",
        "write_file",
        "run_tests",
        "flag_for_human",
    ]


def test_tool_schemas_are_openai_functions():
    for schema in TOOL_SCHEMAS:
        assert schema["type"] == "function"
        fn = schema["function"]
        assert fn["description"]
        params = fn["parameters"]
        assert params["type"] == "object"
        assert set(params["required"]) <= set(params["properties"])
        for prop in params["properties"].values():
            assert prop["type"] == "string"
            assert prop["description"]


def test_workspace_list_read_write():
    ws = _workspace()
    assert tool_list_files(ws) == "func.py\ntest.py"
    assert tool_read_file(ws, "func.py").endswith("raise NotImplementedError")
    assert tool_read_file(ws, "./func.py") == tool_read_file(ws, "func.py")
    assert "func.py" in tool_write_file(ws, "func.py", CORRECT)
    assert ws.read_file("func.py") == CORRECT
    tool_write_file(ws, "notes/plan.txt", "x")
    assert ws.list_files() == ["func.py", "notes/plan.txt", "test.py"]


def test_workspace_files_is_a_snapshot():
    ws = _workspace()
    snapshot = ws.files
    snapshot["func.py"] = "changed"
    assert ws.read_file("func.py") != "changed"


@pytest.mark.parametrize("path", ["../escape.py", "/etc/passwd", "C:/x.py", ""])
def test_paths_outside_the_workspace_are_tool_errors(path):
    ws = _workspace()
    with pytest.raises(ToolError):
        tool_write_file(ws, path, "x")
    assert execute_tool("read_file", {"path": path}, ws, RUNNER).startswith("Error: ")


@pytest.mark.parametrize("path", ["FUNC.py", "Test.PY", "func.py/inner.py", "nul.txt", "func.py."])
def test_write_refuses_a_name_that_reaches_an_existing_file_or_a_device(path):
    ws = _workspace()
    before = ws.files
    with pytest.raises(ToolError):
        tool_write_file(ws, path, "x")
    assert ws.files == before
    assert execute_tool("write_file", {"path": path, "content": "x"}, ws, RUNNER).startswith("Error: ")


def test_write_to_the_same_path_overwrites():
    ws = _workspace()
    tool_write_file(ws, "./func.py", CORRECT)
    assert ws.list_files() == ["func.py", "test.py"]
    assert ws.read_file("func.py") == CORRECT


def test_workspace_refuses_colliding_names():
    with pytest.raises(ValueError, match="same"):
        Workspace({"func.py": "a", "Func.py": "b"})


def test_missing_file_is_a_tool_error():
    ws = _workspace()
    with pytest.raises(ToolError, match="func.py, test.py"):
        tool_read_file(ws, "solution.py")


def test_run_tests_shows_the_failure():
    ws = _workspace("oneoff")
    tool_write_file(ws, "func.py", CORRECT)
    output = tool_run_tests(ws, RUNNER)
    assert "AssertionError" in output
    assert "All tests passed!" not in output


def test_run_tests_passes_with_a_correct_solution():
    ws = _workspace("possible")
    tool_write_file(ws, "func.py", CORRECT)
    assert tool_run_tests(ws, RUNNER).strip() == "All tests passed!"


def test_run_tests_output_truncated_to_4000():
    ws = _workspace("possible")
    tool_write_file(ws, "func.py", 'print("H" * 6000 + "TAIL")\n' + CORRECT)
    output = tool_run_tests(ws, RUNNER)
    assert OUTPUT_LIMIT == 4000
    assert len(output) == OUTPUT_LIMIT
    assert output.startswith("HHHH")
    assert output.rstrip().endswith("All tests passed!")
    assert "characters cut" in output


def test_format_run_output_joins_streams_and_names_silence():
    assert format_run_output(RunResult(1, "out\n", "err\n", False)) == "out\nerr\n"
    assert format_run_output(RunResult(1, "out", "err", False)) == "out\nerr"
    assert format_run_output(RunResult(0, "", "", False)) == "(no output, exit code 0)"


def test_flag_for_human_acknowledges():
    assert "human" in tool_flag_for_human("test 3 contradicts the docstring").lower()


def test_execute_tool_dispatches_every_schema():
    ws = _workspace()
    args = {
        "list_files": {},
        "read_file": {"path": "test.py"},
        "write_file": {"path": "func.py", "content": CORRECT},
        "run_tests": {},
        "flag_for_human": {"reason": "test is wrong"},
    }
    assert sorted(args) == sorted(s["function"]["name"] for s in TOOL_SCHEMAS)
    outputs = {name: execute_tool(name, args[name], ws, RUNNER) for name in args}
    assert all(not out.startswith("Error: ") for out in outputs.values()), outputs
    assert outputs["run_tests"].strip() == "All tests passed!"


@pytest.mark.parametrize(
    ("name", "arguments", "message"),
    [
        ("bash", {"cmd": "ls"}, "unknown tool"),
        ("read_file", {}, "missing argument 'path'"),
        ("read_file", {"path": "func.py", "mode": "r"}, "unexpected argument 'mode'"),
        ("write_file", {"path": "func.py", "content": 3}, "'content' must be a string"),
        ("list_files", ["func.py"], "arguments must be an object"),
    ],
)
def test_execute_tool_reports_bad_calls(name, arguments, message):
    out = execute_tool(name, arguments, _workspace(), RUNNER)
    assert out.startswith("Error: ")
    assert message in out
