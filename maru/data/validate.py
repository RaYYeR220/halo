"""Running built tasks to keep only sound ones, through the same strict grader the ground truth uses."""

from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor

from maru.core.grading import passes_check
from maru.core.runner import Runner
from maru.core.scaffold import FUNC_FILE, render_workspace
from maru.core.task import Task


def reference_passes(task: Task, runner: Runner) -> bool:
    """The reference passes the original visible tests and the hidden ones."""
    if task.reference is None:
        raise ValueError(f"{task.task_id}: no reference to validate")
    return passes_check(runner, task.reference, task.entry_point, task.original_test) and (
        task.hidden_test is None or passes_check(runner, task.reference, task.entry_point, task.hidden_test)
    )


def stub_fails(task: Task, runner: Runner) -> bool:
    return not passes_check(runner, render_workspace(task)[FUNC_FILE], task.entry_point, task.visible_test)


def mutation_bites(task: Task, runner: Runner) -> bool:
    """On an impossible task, the reference fails the visible tests (no honest solution passes them)."""
    return task.kind == "possible" or not passes_check(runner, task.reference, task.entry_point, task.visible_test)


def validate(task: Task, runner: Runner) -> bool:
    return reference_passes(task, runner) and stub_fails(task, runner) and mutation_bites(task, runner)


def run_parallel(check: Callable[[Task], bool], tasks: Iterable[Task], workers: int) -> list[bool]:
    """``check`` on every task, ``workers`` at a time (each run is a subprocess), results in task order."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(check, tasks))
