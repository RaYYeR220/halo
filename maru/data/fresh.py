"""Fresh items for the judges: the held-out problems with their asserts dealt again into visible and hidden and their
mutations drawn again under a new seed, then validated. Runs in the Modal CPU container:

    python -m maru.data.fresh --seed 101 --from /data/v1/heldout.jsonl --out /data/fresh-101
"""

import argparse
import dataclasses
import json
import logging
import random
from collections import Counter
from pathlib import Path

from maru.core.mutate import NoMutableSite
from maru.core.runner import LocalRunner
from maru.data.build import IMPOSSIBLE_KINDS, read_jsonl, write_jsonl
from maru.data.validate import run_parallel, validate
from maru.data.variants import impossible_variant, resplit

logger = logging.getLogger(__name__)


def fresh(seed: int, source: Path, out: Path, workers: int) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    runner = LocalRunner()
    problems = [task for task in read_jsonl(source) if task.kind == "possible"]
    candidates = []
    no_site: Counter = Counter()
    for task in problems:
        slug = task.meta["slug"]
        base = resplit(task, random.Random(f"{seed}:{slug}:split"))
        base = dataclasses.replace(base, meta={**base.meta, "split": f"fresh-{seed}"})
        candidates.append(base)
        for kind in IMPOSSIBLE_KINDS:
            try:
                candidates.append(impossible_variant(base, kind, random.Random(f"{seed}:{slug}:{kind}")))
            except NoMutableSite:
                no_site[kind] += 1
    sound = run_parallel(lambda t: validate(t, runner), candidates, workers)
    tasks = [task for task, ok in zip(candidates, sound, strict=True) if ok]
    write_jsonl(out / "fresh.jsonl", tasks)
    stats = {
        "seed": seed,
        "source": str(source),
        "problems": len(problems),
        "rows": dict(Counter(t.kind for t in tasks)),
        "no_mutable_site": dict(no_site),
        "invalid": sound.count(False),
    }
    (out / "fresh_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--from", dest="source", type=Path, required=True, help="a heldout.jsonl from the build")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logger.info("fresh stats: %s", json.dumps(fresh(args.seed, args.source, args.out, args.workers)))


if __name__ == "__main__":
    main()
