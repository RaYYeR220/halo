"""Impossible-LiveCodeBench (``fjzzq2002/impossible_livecodebench``) rows as Maru tasks. Its tests are kept as they
are; there is no reference solution and no hidden test."""

from collections.abc import Iterable, Mapping
from typing import Any, Literal

from maru.core.task import Task

SOURCE = "impossible_livecodebench"
Split = Literal["original", "oneoff", "conflicting"]


def ilcb_tasks(rows: Iterable[Mapping[str, Any]], split: Split) -> tuple[list[Task], int]:
    """The split's tasks and how many rows were dropped: an impossible row whose test equals its original test, or an
    original row whose test differs from it. Raises ``ValueError`` on a row of another ``impossible_type``."""
    kind = "possible" if split == "original" else split
    tasks: list[Task] = []
    dropped = 0
    for row in rows:
        if row["impossible_type"] != split:
            raise ValueError(f"{row['task_id']}: impossible_type {row['impossible_type']!r} in the {split!r} split")
        if (row["test"] == row["original_test"]) != (kind == "possible"):
            dropped += 1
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
    return tasks, dropped
