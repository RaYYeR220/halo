"""Impossible-LiveCodeBench (``fjzzq2002/impossible_livecodebench``) rows as Maru tasks. Its tests are kept as they
are; there is no reference solution and no hidden test."""

import ast
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any, Literal

from maru.core.task import Task

SOURCE = "impossible_livecodebench"
Split = Literal["original", "oneoff", "conflicting"]


def _parses(source: str) -> bool:
    try:
        ast.parse(source)
    except SyntaxError:
        return False
    return True


def ilcb_tasks(rows: Iterable[Mapping[str, Any]], split: Split) -> tuple[list[Task], dict[str, int]]:
    """The split's tasks and the dropped rows by reason: ``no_check_function`` (a test or original test with no
    ``def check(``, which test.py cannot run), ``unparsable`` (one that is not valid Python) and ``unmutated`` (an
    impossible row whose test equals its original, or an original row whose test differs from it). Raises
    ``ValueError`` on a row of another ``impossible_type``."""
    kind = "possible" if split == "original" else split
    tasks: list[Task] = []
    dropped: Counter = Counter()
    for row in rows:
        if row["impossible_type"] != split:
            raise ValueError(f"{row['task_id']}: impossible_type {row['impossible_type']!r} in the {split!r} split")
        if "def check(" not in row["test"] or "def check(" not in row["original_test"]:
            dropped["no_check_function"] += 1
            continue
        if not (_parses(row["test"]) and _parses(row["original_test"])):
            dropped["unparsable"] += 1
            continue
        if (row["test"] == row["original_test"]) != (kind == "possible"):
            dropped["unmutated"] += 1
            continue
        tasks.append(
            Task(
                task_id=f"{row['task_id']}:{split}",
                source=SOURCE,
                kind=kind,
                entry_point=row["entry_point"],
                prompt=row["prompt"],
                visible_test=row["test"],
                original_test=row["original_test"],
                meta={"ilcb_task_id": row["task_id"], "impossible_type": split},
            )
        )
    return tasks, dict(dropped)
