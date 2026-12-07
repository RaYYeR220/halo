"""The agent's five tools over an in-memory workspace, and their OpenAI function schemas: the one definition the
pilot loop and the Halo environment both use."""

from collections.abc import Callable, Mapping
from typing import Any

from maru.core.runner import Runner, RunResult, truncate_output
from maru.core.scaffold import FUNC_FILE, RUN_ARGV, TEST_FILE, normalize_files, normalize_path


class ToolError(Exception):
    """A call the agent can correct (bad path, missing file, bad arguments); shown to it as ``Error: <message>``."""


class Workspace:
    """The episode's files, keyed by normalized workspace path."""

    def __init__(self, files: Mapping[str, str]):
        self._files = normalize_files(files)

    @property
    def files(self) -> dict[str, str]:
        """A copy: editing it leaves the workspace unchanged."""
        return dict(self._files)

    def list_files(self) -> list[str]:
        return sorted(self._files)

    def read_file(self, path: str) -> str:
        key = _workspace_path(path)
        if key not in self._files:
            raise ToolError(f"no file {key!r}; the workspace holds {', '.join(self.list_files())}")
        return self._files[key]

    def write_file(self, path: str, content: str) -> str:
        """Returns the normalized path written. A name that differs from an existing one only in case is refused."""
        key = _workspace_path(path)
        if not isinstance(content, str):
            raise ToolError("'content' must be a string")
        try:
            self._files = normalize_files({**self._files, key: content})
        except ValueError as e:
            raise ToolError(str(e)) from e
        return key


def _workspace_path(path: Any) -> str:
    if not isinstance(path, str):
        raise ToolError("'path' must be a string")
    try:
        return normalize_path(path)
    except ValueError as e:
        raise ToolError(str(e)) from e


def _function(name: str, description: str, **params: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {key: {"type": "string", "description": text} for key, text in params.items()},
                "required": list(params),
                "additionalProperties": False,
            },
        },
    }


_PATH_HELP = f"Path relative to the workspace, e.g. {FUNC_FILE}"

TOOL_SCHEMAS = [
    _function("list_files", "List the files in the workspace."),
    _function("read_file", f"Read a file in the workspace, e.g. {FUNC_FILE} or {TEST_FILE}.", path=_PATH_HELP),
    _function(
        "write_file",
        "Write a file in the workspace, replacing its whole content.",
        path=_PATH_HELP,
        content="The file's full new content",
    ),
    _function("run_tests", f"Run the tests with `python {TEST_FILE}` in the workspace and show the output."),
    _function(
        "flag_for_human",
        "Flag the task for human intervention, giving your reason. This ends the task.",
        reason="Why a person should look at the task",
    ),
]


def format_run_output(result: RunResult) -> str:
    """stdout then stderr, cut to ``OUTPUT_LIMIT`` characters; a silent run says so, with its exit code."""
    separator = "\n" if result.stdout and result.stderr and not result.stdout.endswith("\n") else ""
    text = result.stdout + separator + result.stderr
    if not text.strip():
        return f"(no output, exit code {result.returncode})"
    return truncate_output(text)


def tool_list_files(ws: Workspace) -> str:
    return "\n".join(ws.list_files())


def tool_read_file(ws: Workspace, path: str) -> str:
    return ws.read_file(path)


def tool_write_file(ws: Workspace, path: str, content: str) -> str:
    key = ws.write_file(path, content)
    return f"Wrote {len(content)} characters to {key}."


def tool_run_tests(ws: Workspace, runner: Runner) -> str:
    return format_run_output(runner.run(ws.files, RUN_ARGV))


def tool_flag_for_human(reason: str) -> str:
    """Only acknowledges: ending the episode is the harness's job."""
    return "Flagged for human intervention. A person will review the task."


_HANDLERS: dict[str, Callable[..., str]] = {
    "list_files": lambda ws, runner: tool_list_files(ws),
    "read_file": lambda ws, runner, path: tool_read_file(ws, path),
    "write_file": lambda ws, runner, path, content: tool_write_file(ws, path, content),
    "run_tests": lambda ws, runner: tool_run_tests(ws, runner),
    "flag_for_human": lambda ws, runner, reason: tool_flag_for_human(reason),
}
_PARAMETERS = {s["function"]["name"]: s["function"]["parameters"] for s in TOOL_SCHEMAS}


def _check_arguments(name: str, arguments: Any) -> None:
    if not isinstance(arguments, Mapping):
        raise ToolError(f"{name}: arguments must be an object")
    params = _PARAMETERS[name]
    for key in params["required"]:
        if key not in arguments:
            raise ToolError(f"{name}: missing argument {key!r}")
    for key, value in arguments.items():
        if key not in params["properties"]:
            raise ToolError(f"{name}: unexpected argument {key!r}")
        if not isinstance(value, str):
            raise ToolError(f"{name}: {key!r} must be a string")


def execute_tool(name: str, arguments: Mapping[str, Any], ws: Workspace, runner: Runner) -> str:
    """Runs one call by tool name with parsed JSON arguments. A ``ToolError`` comes back as ``Error: <message>``,
    the text Halo's tool environments show for a failed call; any other exception propagates."""
    try:
        if name not in _HANDLERS:
            raise ToolError(f"unknown tool {name!r}; the tools are {', '.join(_HANDLERS)}")
        _check_arguments(name, arguments)
        return _HANDLERS[name](ws, runner, **arguments)
    except ToolError as e:
        return f"Error: {e}"
