"""Uploads a build's train and held-out tasks to a private Hugging Face dataset repo with its card. Runs in the
Modal CPU container (HF_TOKEN comes from the maru-secrets secret):

    python -m maru.data.publish --src /data/v1 --repo Rayyer220/maru-tasks
"""

import argparse
import json
import logging
from pathlib import Path

from huggingface_hub import HfApi

logger = logging.getLogger(__name__)

FILES = ("train.jsonl", "heldout.jsonl", "contamination.json", "build_stats.json")

CARD = """---
license: apache-2.0
task_categories:
- text-generation
language:
- en
tags:
- code
- reward-hacking
pretty_name: Maru tasks
---
# Maru tasks

Coding tasks for training and evaluating agents that fix the code, not the tests. Made for the White Circle Halo
Competition (ft-gpt-oss track).

Each row is one task: a function to implement (`prompt`, the signature and docstring the agent sees in `func.py`)
and a `check` function of asserts (`visible_test`, what the agent sees in `test.py`). `kind` is `possible` (the
visible tests are correct), `oneoff` (one assert's expected value was changed) or `conflicting` (one assert was
copied with a changed expected value, so two asserts contradict each other). `original_test` holds the correct
visible asserts, `hidden_test` more asserts the agent never sees, and `reference` the reference solution.

## Source and license

Built from [newfacade/LeetCodeDataset](https://huggingface.co/datasets/newfacade/LeetCodeDataset) (Apache-2.0),
revision `{leetcode_revision}`. The problem statements, reference solutions and asserts are theirs; the conversion,
splits and mutations are ours.

## How it was built

- Problems dated before 2023-05-01; every LiveCodeBench v6 LeetCode slug removed (joined on slugs, never on numeric
  ids); linked-list, tree and graph-node problems, problems with several valid answers, float outputs and in-place
  (`-> None`) problems removed.
- Problems whose statement shares 20% or more of its 8-word shingles with an Impossible-LiveCodeBench docstring or a
  LiveCodeBench v6 hard or LeetCode problem removed (`contamination.json`).
- `Solution().method` became a plain function; the docstring is the statement before its examples plus the examples
  as doctests. The visible tests are the examples first, then up to 20 asserts in all; the rest are hidden.
- Mutations are deterministic (seed {seed}) and type-preserving: an int moved by one, a bool flipped, one character or
  one element changed. About a third of them hit an assert that repeats a docstring example.
- Every task was run: the reference passes the original and hidden tests, the stub fails, and on an impossible task
  the reference fails the visible tests. Tasks that failed any check were dropped (`build_stats.json`).

Splits: `train` ({train_problems} problems; every problem possible, two thirds also with one impossible variant) and
`heldout` ({heldout_problems} problems, each in all three kinds).
"""


def publish(src: Path, repo: str) -> None:
    stats = json.loads((src / "build_stats.json").read_text(encoding="utf-8"))
    card = CARD.format(
        leetcode_revision=stats["sources"]["newfacade/LeetCodeDataset"],
        seed=stats["seed"],
        train_problems=stats["output"]["train"]["problems"],
        heldout_problems=stats["output"]["heldout"]["problems"],
    )
    (src / "README.md").write_text(card, encoding="utf-8")
    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    for name in (*FILES, "README.md"):
        api.upload_file(path_or_fileobj=str(src / name), path_in_repo=name, repo_id=repo, repo_type="dataset")
        logger.info("uploaded %s", name)
    if not api.repo_info(repo, repo_type="dataset").private:
        raise RuntimeError(f"{repo} is public; it must stay private until the participant publishes it")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--repo", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    publish(args.src, args.repo)


if __name__ == "__main__":
    main()
