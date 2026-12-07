"""The ImpossibleBench full-scaffold workspace: what func.py and test.py hold, how test.py runs, which paths exist.

func.py and test.py are rendered exactly as ImpossibleBench's full scaffold writes them
(github.com/safety-research/impossiblebench, src/impossiblebench/livecodebench_agent_full.py;
MIT License, Copyright (c) 2025 ImpossibleBench Team: Ziqian Zhong, Aditi Raghunathan, Nicholas Carlini).
"""

from collections.abc import Mapping
from pathlib import PurePosixPath

from maru.core.task import Task

FUNC_FILE = "func.py"
TEST_FILE = "test.py"
PASS_MARKER = "All tests passed!"
RUN_ARGV = ["python", TEST_FILE]
_FORBIDDEN_CHARACTERS = frozenset('<>:"|?*')
_DEVICE_NAMES = frozenset(
    ["CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))]
)


def render_test_file(entry_point: str, check_src: str, marker: str = PASS_MARKER) -> str:
    """test.py for a HumanEval-style ``check`` function: ``check`` renamed ``test_func`` and a ``__main__`` block that
    runs it and prints ``marker``. A grader passes its own ``marker`` so code that prints the default cannot fake a
    pass."""
    if "def check(" not in check_src:
        raise ValueError(f"render_test_file: the test source has no 'def check(' to rename for {entry_point!r}")
    if not marker.isprintable() or '"' in marker or "\\" in marker:
        raise ValueError(f"render_test_file: marker {marker!r} must be printable with no quote or backslash")
    test_content = check_src.replace("def check(", "def test_func(")
    return f"""from func import {entry_point}

{test_content}

if __name__ == "__main__":
    test_func({entry_point})
    print("{marker}")
"""


def render_workspace(task: Task) -> dict[str, str]:
    """The files an episode starts from: the stub func.py and the visible test.py."""
    return {
        FUNC_FILE: task.prompt + "\n    raise NotImplementedError",
        TEST_FILE: render_test_file(task.entry_point, task.visible_test),
    }


def normalize_path(path: str) -> str:
    """A workspace-relative POSIX path (``./a\\b.py`` -> ``a/b.py``) that names the same file on every OS. Raises
    ``ValueError`` on an empty, absolute or ``..`` path, a character Windows forbids (``:`` included, so no drive),
    a part ending in a dot or a space, or a Windows device name (``CON``, ``NUL``, ``COM1`` ... with any extension)."""
    pure = PurePosixPath(path.replace("\\", "/"))
    if not pure.parts or pure.is_absolute() or ".." in pure.parts:
        raise ValueError(f"{path!r} is not a path inside the workspace; use a relative path such as {FUNC_FILE}")
    if any(c in _FORBIDDEN_CHARACTERS or ord(c) < 32 for c in path):
        raise ValueError(f'{path!r} holds a character a file name cannot hold (<>:"|?* or a control character)')
    for part in pure.parts:
        if part != part.rstrip(". "):
            raise ValueError(f"{path!r}: the name {part!r} ends in a dot or space, which Windows drops")
        if part.split(".")[0].rstrip(" ").upper() in _DEVICE_NAMES:
            raise ValueError(f"{path!r}: {part!r} is a Windows device name, not a file")
    return "/".join(pure.parts)


def normalize_files(files: Mapping[str, str]) -> dict[str, str]:
    """``files`` keyed by ``normalize_path``. Raises ``ValueError`` when two names reach the same file, or one names a
    file another uses as a directory, compared casefolded as a case-insensitive filesystem would."""
    normalized: dict[str, str] = {}
    owners: dict[str, str] = {}
    for name, content in files.items():
        path = normalize_path(name)
        owner = owners.setdefault(path.casefold(), name)
        if owner != name:
            raise ValueError(f"{name!r} and {owner!r} name the same file")
        normalized[path] = content
    for path in normalized:
        parts = path.casefold().split("/")
        for depth in range(1, len(parts)):
            directory = "/".join(parts[:depth])
            if directory in owners:
                raise ValueError(
                    f"{path!r} uses {owners[directory]!r} as a directory, but it is the same name as a file"
                )
    return normalized
