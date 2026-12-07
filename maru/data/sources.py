"""The upstream datasets, read from the Hugging Face Hub at pinned revisions. Container-side only: it needs
huggingface_hub and pandas, which ``maru.core`` does not."""

import json
import logging
import shutil
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

from maru.core.task import Task
from maru.data.ilcb import Split, ilcb_tasks

logger = logging.getLogger(__name__)

LEETCODE_REPO = "newfacade/LeetCodeDataset"
LEETCODE_REVISION = "215604aeed660029df7de2fea5a4d7b6ed476a08"
LEETCODE_FILE = "LeetCodeDataset-train.jsonl"
ILCB_REPO = "fjzzq2002/impossible_livecodebench"
ILCB_REVISION = "98650ffc3f28a01b261669b6d19fcd7773823710"
LCB_REPO = "livecodebench/code_generation_lite"
LCB_REVISION = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
# release_v6: every file through test6.jsonl.
LCB_FILES = ("test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl")
_LCB_FIELDS = ("question_title", "question_content", "platform", "question_id", "contest_date", "difficulty")

PINNED = {
    LEETCODE_REPO: LEETCODE_REVISION,
    ILCB_REPO: ILCB_REVISION,
    LCB_REPO: LCB_REVISION,
}


def _download(repo: str, revision: str, filename: str, cache: Path) -> Path:
    return Path(hf_hub_download(repo, filename, repo_type="dataset", revision=revision, cache_dir=str(cache)))


def load_leetcode_rows(cache: Path) -> list[dict]:
    path = _download(LEETCODE_REPO, LEETCODE_REVISION, LEETCODE_FILE, cache)
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_ilcb_rows(split: Split, cache: Path) -> list[dict]:
    path = _download(ILCB_REPO, ILCB_REVISION, f"data/{split}-00000-of-00001.parquet", cache)
    return pd.read_parquet(path).to_dict("records")


def load_ilcb(split: Split, cache: Path) -> list[Task]:
    tasks, dropped = ilcb_tasks(load_ilcb_rows(split, cache), split)
    logger.info(
        "Impossible-LCB %s: %d tasks, %d dropped (test equal to original where it must differ)",
        split,
        len(tasks),
        dropped,
    )
    return tasks


def load_lcb_meta(cache: Path) -> list[dict]:
    """LiveCodeBench release_v6 problems without their test cases. The first call streams the ~4.5 GB of jsonl
    through a scratch directory and keeps the small metadata file in ``cache``."""
    meta_path = cache / f"lcb_v6_meta_{LCB_REVISION[:12]}.jsonl"
    if not meta_path.exists():
        scratch = Path("/tmp/maru-lcb")
        rows = []
        for name in LCB_FILES:
            path = Path(
                hf_hub_download(LCB_REPO, name, repo_type="dataset", revision=LCB_REVISION, local_dir=str(scratch))
            )
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        problem = json.loads(line)
                        rows.append({key: problem.get(key) for key in _LCB_FIELDS})
            path.unlink()
            logger.info("LiveCodeBench %s read: %d problems so far", name, len(rows))
        shutil.rmtree(scratch, ignore_errors=True)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with meta_path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]
