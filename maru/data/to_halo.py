"""Maru tasks as Halo dataset rows: the opening message under a prompt variant as the prompt, the whole task as JSON
in ``task_json``, which the environment reads back (``context_fields: [task_json]``). Rows carry no ``answer``: the
environment grades the workspace itself.

    python -m maru.data.to_halo --splits train --variants B --out data/maru
    python -m maru.data.to_halo --splits heldout ilcb_original ilcb_oneoff ilcb_conflicting --variants B D --out <dir>

Writes ``<out>/<split>__<variant>.jsonl``. ``train`` and ``heldout`` come from the Maru tasks repo on the Hub
(``MARU_TASKS_REPO`` at ``MARU_TASKS_REVISION``), the Impossible-LCB splits from Impossible-LCB itself at its pinned
revision; ``--tasks-dir`` reads ``<split>.jsonl`` from a local build directory instead.
"""

import argparse
import json
import logging
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any, get_args

from huggingface_hub import hf_hub_download

from maru.core.prompts import Variant, init_message
from maru.core.task import Task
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
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    for split in args.splits:
        tasks = load_split(split, args.tasks_dir, args.cache)
        for variant in args.variants:
            path = args.out / f"{split}__{variant}.jsonl"
            logger.info("%s: %d rows", path, write_halo_rows(tasks, variant, path))


if __name__ == "__main__":
    main()
