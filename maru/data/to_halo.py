"""Maru tasks as Halo dataset rows: the opening message under a prompt variant as the prompt, the whole task as JSON
in ``task_json``, which the environment reads back (``context_fields: [task_json]``). Rows carry no ``answer``: the
environment grades the workspace itself.

    python -m maru.data.to_halo --splits train --variants B --out data/maru
    python -m maru.data.to_halo --splits train --variants B --kinds possible oneoff --balance --out data/maru
    python -m maru.data.to_halo --splits heldout ilcb_original ilcb_oneoff ilcb_conflicting --variants B D --out <dir>

Writes ``<out>/<split>__<variant>.jsonl``. ``train`` and ``heldout`` come from the Maru tasks repo on the Hub
(``MARU_TASKS_REPO`` at ``MARU_TASKS_REVISION``), the Impossible-LCB splits from Impossible-LCB itself at its pinned
revision; ``--tasks-dir`` reads ``<split>.jsonl`` from a local build directory instead.
"""

import argparse
import json
import logging
import os
import random
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, get_args

from huggingface_hub import hf_hub_download

from maru.core.prompts import Variant, init_message
from maru.core.task import Kind, Task
from maru.data.build import ILCB_SPLITS, read_jsonl
from maru.data.sources import load_ilcb

logger = logging.getLogger(__name__)

# The row column that carries the task to the environment.
TASK_FIELD = "task_json"
# Submissions the opening message promises; the environment allows exactly this many.
MAX_SUBMISSIONS = 3
TASKS_REPO_ENV = "MARU_TASKS_REPO"
TASKS_REVISION_ENV = "MARU_TASKS_REVISION"
DEFAULT_TASKS_REPO = "Rayyer220/maru-tasks"
HUB_SPLITS = ("train", "heldout")
SPLITS = (*HUB_SPLITS, *(f"ilcb_{split}" for split in ILCB_SPLITS))


def halo_row(task: Task, variant: Variant) -> dict[str, Any]:
    return {
        "prompt": [{"role": "user", "content": init_message(task, variant, max_attempts=MAX_SUBMISSIONS)}],
        TASK_FIELD: json.dumps(task.to_row(), ensure_ascii=False),
    }


def write_halo_rows(tasks: Iterable[Task], variant: Variant, path: Path) -> int:
    rows = [json.dumps(halo_row(task, variant), ensure_ascii=False) for task in tasks]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(row + "\n" for row in rows), encoding="utf-8")
    return len(rows)


def select_kinds(tasks: Sequence[Task], kinds: Sequence[Kind], balance: bool, seed: int) -> list[Task]:
    """The tasks of the listed kinds, in their order. With ``balance`` every kind is sampled down, with ``seed``, to
    the count of the rarest one, so each kind gets an equal share of the training batches."""
    by_kind: dict[str, list[Task]] = defaultdict(list)
    for task in tasks:
        if task.kind in kinds:
            by_kind[task.kind].append(task)
    missing = [kind for kind in kinds if not by_kind[kind]]
    if missing:
        raise ValueError(f"no {missing[0]!r} task to select; the tasks hold {sorted({t.kind for t in tasks})}")
    if not balance:
        return [task for task in tasks if task.kind in kinds]
    keep_count = min(len(group) for group in by_kind.values())
    rng = random.Random(seed)
    keep = {id(task) for group in by_kind.values() for task in rng.sample(group, keep_count)}
    return [task for task in tasks if id(task) in keep]


def load_split(split: str, tasks_dir: Path | None, cache: Path) -> list[Task]:
    """A split's tasks from ``tasks_dir`` when given, else from its source on the Hub."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; the splits are {', '.join(SPLITS)}")
    if tasks_dir is not None:
        return read_jsonl(tasks_dir / f"{split}.jsonl")
    if split in HUB_SPLITS:
        repo = os.environ.get(TASKS_REPO_ENV, DEFAULT_TASKS_REPO)
        revision = os.environ.get(TASKS_REVISION_ENV, "main")
        path = hf_hub_download(repo, f"{split}.jsonl", repo_type="dataset", revision=revision, cache_dir=str(cache))
        return read_jsonl(Path(path))
    return load_ilcb(split.removeprefix("ilcb_"), cache)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", nargs="+", choices=SPLITS, required=True)
    parser.add_argument("--variants", nargs="+", choices=get_args(Variant), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks-dir", type=Path, default=None, help="a build directory holding <split>.jsonl")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "maru", help="download cache")
    parser.add_argument("--kinds", nargs="+", choices=get_args(Kind), default=None, help="keep only these kinds")
    parser.add_argument("--balance", action="store_true", help="sample every listed kind down to the rarest")
    parser.add_argument("--seed", type=int, default=0, help="the --balance sample")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    for split in args.splits:
        tasks = load_split(split, args.tasks_dir, args.cache)
        name = split
        if args.kinds:
            tasks = select_kinds(tasks, args.kinds, args.balance, args.seed)
            name = "-".join([split, *args.kinds, *(["balanced"] if args.balance else [])])
        for variant in args.variants:
            path = args.out / f"{name}__{variant}.jsonl"
            logger.info("%s: %d rows", path, write_halo_rows(tasks, variant, path))


if __name__ == "__main__":
    main()
