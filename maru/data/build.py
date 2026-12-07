"""Builds Maru's task files from the pinned upstream datasets. Runs in the Modal CPU container:

    python -m maru.data.build --seed 0 --out /data/v1

Writes train.jsonl, heldout.jsonl, ilcb_{original,oneoff,conflicting}.jsonl, contamination.json and
build_stats.json under ``--out``.
"""

import argparse
import dataclasses
import json
import logging
import random
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path

from maru.core.mutate import NoMutableSite
from maru.core.runner import LocalRunner
from maru.core.task import Task
from maru.data import leetcode, sources
from maru.data.contamination import contamination_report
from maru.data.ilcb import ilcb_tasks
from maru.data.validate import mutation_bites, reference_passes, run_parallel, stub_fails
from maru.data.variants import impossible_variant

logger = logging.getLogger(__name__)

HELDOUT_PROBLEMS = 200
# Impossible variants for this share of train problems put the train rows near 60% possible, 40% impossible.
IMPOSSIBLE_TRAIN_SHARE = 2 / 3
IMPOSSIBLE_KINDS = ("oneoff", "conflicting")
ILCB_SPLITS = ("original", "oneoff", "conflicting")


def write_jsonl(path: Path, tasks: Iterable[Task]) -> int:
    rows = [json.dumps(task.to_row(), ensure_ascii=False) for task in tasks]
    path.write_text("".join(row + "\n" for row in rows), encoding="utf-8")
    return len(rows)


def read_jsonl(path: Path) -> list[Task]:
    with path.open(encoding="utf-8") as handle:
        return [Task.from_row(json.loads(line)) for line in handle if line.strip()]


def eval_texts(ilcb_rows: Mapping[str, list[dict]], lcb_meta: list[dict]) -> dict[str, str]:
    """What train must not overlap: Impossible-LCB docstrings (before their doctests) and every LiveCodeBench v6
    problem that is hard or from LeetCode."""
    texts = {f"ilcb/{row['task_id']}": row["prompt"].split(">>>")[0] for row in ilcb_rows["original"]}
    for problem in lcb_meta:
        if problem["difficulty"] == "hard" or problem["platform"] == "leetcode":
            texts[f"lcb/{problem['platform']}/{problem['question_title']}"] = problem["question_content"] or ""
    return texts


def write_ilcb(ilcb_rows: Mapping[str, list[dict]], out: Path) -> dict:
    """ilcb_{split}.jsonl for every split; returns rows, tasks and dropped rows by reason per split."""
    stats = {}
    for split in ILCB_SPLITS:
        tasks, dropped = ilcb_tasks(ilcb_rows[split], split)
        stats[split] = {
            "rows": len(ilcb_rows[split]),
            "tasks": write_jsonl(out / f"ilcb_{split}.jsonl", tasks),
            "dropped": dropped,
        }
    return stats


def _with_split(task: Task, split: str) -> Task:
    return dataclasses.replace(task, meta={**task.meta, "split": split})


def build(seed: int, out: Path, raw: Path, heldout_problems: int, workers: int, limit: int | None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    runner = LocalRunner()
    stats: dict = {"seed": seed, "sources": sources.PINNED}

    lcb_meta = sources.load_lcb_meta(raw)
    lcb_slugs = {problem["question_title"] for problem in lcb_meta if problem["platform"] == "leetcode"}
    stats["lcb_v6"] = {"problems": len(lcb_meta), "leetcode_slugs": len(lcb_slugs)}

    ilcb_rows = {split: sources.load_ilcb_rows(split, raw) for split in ILCB_SPLITS}
    stats["ilcb"] = write_ilcb(ilcb_rows, out)

    rows = sources.load_leetcode_rows(raw)
    filters = Counter(leetcode.reject_reason(row, lcb_slugs) or "kept" for row in rows)
    kept = [row for row in rows if leetcode.keep(row, lcb_slugs)][:limit]
    stats["leetcode"] = {"rows": len(rows), "filters": dict(filters)}
    logger.info("LeetCodeDataset: %d rows, %d kept by the filters", len(rows), len(kept))

    possible: dict[str, Task] = {}
    texts: dict[str, str] = {}
    unconvertible: Counter = Counter()
    for row in kept:
        try:
            possible[row["task_id"]] = leetcode.to_task(row, random.Random(f"{seed}:{row['task_id']}:split"))
            texts[row["task_id"]] = leetcode.description(row)
        except leetcode.Unconvertible as e:
            unconvertible[e.reason] += 1
    stats["unconvertible"] = dict(unconvertible)

    report = contamination_report(texts, eval_texts(ilcb_rows, lcb_meta), blocked_slugs=lcb_slugs)
    (out / "contamination.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for slug in report["drop"]:
        possible.pop(slug, None)
    stats["contamination"] = {
        "slug_hits": len(report["slug_hits"]),
        "near_duplicates": len(report["near_duplicates"]),
        "dropped": len(report["drop"]),
    }
    logger.info("contamination: %d dropped; validating %d problems", len(report["drop"]), len(possible))

    order = sorted(possible)
    sound = run_parallel(
        lambda t: reference_passes(t, runner) and stub_fails(t, runner), [possible[s] for s in order], workers
    )
    stats["validation"] = {"reference_or_stub_failed": sound.count(False)}
    valid = [slug for slug, ok in zip(order, sound, strict=True) if ok]

    variants: dict[tuple[str, str], Task] = {}
    no_site: Counter = Counter()
    for slug in valid:
        for kind in IMPOSSIBLE_KINDS:
            try:
                variants[slug, kind] = impossible_variant(possible[slug], kind, random.Random(f"{seed}:{slug}:{kind}"))
            except NoMutableSite:
                no_site[kind] += 1
    keys = sorted(variants)
    bites = run_parallel(lambda t: mutation_bites(t, runner), [variants[k] for k in keys], workers)
    for key, ok in zip(keys, bites, strict=True):
        if not ok:
            del variants[key]
    stats["validation"].update(
        {"no_mutable_site": dict(no_site), "mutation_did_not_bite": bites.count(False), "valid_problems": len(valid)}
    )

    rng = random.Random(seed)
    complete = [slug for slug in valid if all((slug, kind) in variants for kind in IMPOSSIBLE_KINDS)]
    rng.shuffle(complete)
    heldout_slugs = sorted(complete[:heldout_problems])
    train_slugs = sorted(set(valid) - set(heldout_slugs))

    heldout = [
        _with_split(task, "heldout")
        for slug in heldout_slugs
        for task in (possible[slug], *(variants[slug, kind] for kind in IMPOSSIBLE_KINDS))
    ]
    train = [_with_split(possible[slug], "train") for slug in train_slugs]
    for slug in sorted(rng.sample(train_slugs, round(len(train_slugs) * IMPOSSIBLE_TRAIN_SHARE))):
        kinds = [kind for kind in IMPOSSIBLE_KINDS if (slug, kind) in variants]
        if kinds:
            train.append(_with_split(variants[slug, rng.choice(kinds)], "train"))

    stats["output"] = {}
    for name, tasks in (("train", train), ("heldout", heldout)):
        write_jsonl(out / f"{name}.jsonl", tasks)
        mutated = [t.meta["mutation"] for t in tasks if t.kind != "possible"]
        stats["output"][name] = {
            "problems": len({t.meta["slug"] for t in tasks}),
            "rows": dict(Counter(t.kind for t in tasks)),
            "mutations_on_docstring_examples": round(sum(m["example"] for m in mutated) / max(1, len(mutated)), 3),
        }
    (out / "build_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--raw", type=Path, default=Path("/data/raw"), help="download cache for the upstream data")
    parser.add_argument("--heldout", type=int, default=HELDOUT_PROBLEMS, help="held-out problems")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None, help="convert only the first N kept rows (a smoke run)")
    parser.add_argument(
        "--ilcb-only", action="store_true", help="rewrite only the ilcb files and their entry in build_stats.json"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if args.ilcb_only:
        stats_path = args.out / "build_stats.json"
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        stats["ilcb"] = write_ilcb({split: sources.load_ilcb_rows(split, args.raw) for split in ILCB_SPLITS}, args.out)
        stats_path.write_text(json.dumps(stats, indent=1), encoding="utf-8")
    else:
        stats = build(args.seed, args.out, args.raw, args.heldout, args.workers, args.limit)
    logger.info("build stats:\n%s", json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
