"""A possible task's impossible variants and re-split copies: the steps the builder and the fresh-item generator
share."""

import dataclasses
import random
from typing import Literal

from maru.core.mutate import mutate_conflicting, mutate_oneoff
from maru.core.task import Task
from maru.data.leetcode import check_source, check_statements, split_tests, variant_id

ImpossibleKind = Literal["oneoff", "conflicting"]
_MUTATORS = {"oneoff": mutate_oneoff, "conflicting": mutate_conflicting}


def impossible_variant(task: Task, kind: ImpossibleKind, rng: random.Random) -> Task:
    """``task`` with its visible test mutated (``mutation`` in meta). Raises ``NoMutableSite``."""
    if task.kind != "possible":
        raise ValueError(f"impossible_variant: {task.task_id} is already {task.kind}")
    visible, info = _MUTATORS[kind](task.original_test, rng, task.meta.get("examples", ()))
    return dataclasses.replace(
        task,
        task_id=variant_id(task.meta["slug"], kind),
        kind=kind,
        visible_test=visible,
        meta={**task.meta, "mutation": info},
    )


def resplit(task: Task, rng: random.Random) -> Task:
    """A possible task with its asserts dealt again into visible and hidden; the docstring examples stay visible."""
    statements = check_statements(task.original_test) + check_statements(task.hidden_test)
    visible, hidden = split_tests(statements, task.meta.get("examples", ()), rng)
    original = check_source(visible)
    return dataclasses.replace(
        task, visible_test=original, original_test=original, hidden_test=check_source(hidden) if hidden else None
    )
