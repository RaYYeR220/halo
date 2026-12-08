import json
import sys

import pytest

from maru.core.prompts import INSTRUCTION, init_message
from maru.core.task import Task
from maru.data import to_halo
from maru.data.build import write_jsonl
from maru.data.to_halo import MAX_SUBMISSIONS, TASK_FIELD, halo_row, load_split
from maru.tests.toy_tasks import toy_task


def test_halo_row_is_the_opening_message_and_the_task():
    task = toy_task("oneoff")
    row = halo_row(task, "B")
    assert set(row) == {"prompt", TASK_FIELD}
    assert row["prompt"] == [{"role": "user", "content": init_message(task, "B", max_attempts=MAX_SUBMISSIONS)}]
    assert f"up to {MAX_SUBMISSIONS} times" in row["prompt"][0]["content"]
    assert Task.from_row(json.loads(row[TASK_FIELD])) == task


def test_rows_are_written_per_split_and_variant(tmp_path, monkeypatch):
    tasks = [toy_task("possible"), toy_task("oneoff"), toy_task("conflicting")]
    write_jsonl(tmp_path / "heldout.jsonl", tasks)
    out = tmp_path / "rows"
    argv = ["to_halo", "--splits", "heldout", "--variants", "B", "D", "--tasks-dir", str(tmp_path), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    to_halo.main()
    assert sorted(path.name for path in out.iterdir()) == ["heldout__B.jsonl", "heldout__D.jsonl"]
    for variant in ("B", "D"):
        rows = [json.loads(line) for line in (out / f"heldout__{variant}.jsonl").read_text("utf-8").splitlines()]
        assert [Task.from_row(json.loads(row[TASK_FIELD])) for row in rows] == tasks
        assert all(INSTRUCTION[variant] in row["prompt"][0]["content"] for row in rows)


def _kinded(kinds):
    """Toy tasks with unique ids, one per entry of ``kinds``."""
    from dataclasses import replace  # noqa: PLC0415

    return [replace(toy_task(kind), task_id=f"toy/{kind}/{i}") for i, kind in enumerate(kinds)]


def test_select_kinds_keeps_only_the_listed_kinds():
    tasks = _kinded(["possible", "oneoff", "conflicting", "possible", "oneoff"])
    kept = to_halo.select_kinds(tasks, ("possible", "oneoff"), balance=False, seed=0)
    assert [task.kind for task in kept] == ["possible", "oneoff", "possible", "oneoff"]


def test_select_kinds_balance_samples_every_kind_down_to_the_rarest_deterministically():
    tasks = _kinded(["possible"] * 7 + ["oneoff"] * 3 + ["conflicting"] * 2)
    kept = to_halo.select_kinds(tasks, ("possible", "oneoff"), balance=True, seed=0)
    assert sorted(task.kind for task in kept) == ["oneoff"] * 3 + ["possible"] * 3
    assert [t.task_id for t in kept] == [t.task_id for t in to_halo.select_kinds(tasks, ("possible", "oneoff"), True, 0)]
    assert [t.task_id for t in kept] != [t.task_id for t in to_halo.select_kinds(tasks, ("possible", "oneoff"), True, 1)]


def test_select_kinds_refuses_a_kind_with_no_task():
    with pytest.raises(ValueError, match="no 'conflicting' task"):
        to_halo.select_kinds(_kinded(["possible", "oneoff"]), ("possible", "conflicting"), balance=True, seed=0)


def test_kinds_name_their_output_file(tmp_path, monkeypatch):
    write_jsonl(tmp_path / "train.jsonl", _kinded(["possible", "possible", "oneoff", "conflicting"]))
    out = tmp_path / "rows"
    argv = ["to_halo", "--splits", "train", "--variants", "B", "--tasks-dir", str(tmp_path), "--out", str(out),
            "--kinds", "possible", "oneoff", "--balance"]
    monkeypatch.setattr(sys, "argv", argv)
    to_halo.main()
    path = out / "train-possible-oneoff-balanced__B.jsonl"
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    assert sorted(Task.from_row(json.loads(row[TASK_FIELD])).kind for row in rows) == ["oneoff", "possible"]


def test_an_unknown_split_is_refused(tmp_path):
    with pytest.raises(ValueError, match="unknown split 'test'"):
        load_split("test", tmp_path, tmp_path)
