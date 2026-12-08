"""The pilot: base gpt-oss-20b on Maru episodes through OpenRouter, under a hard spend cap. Runs in the Modal CPU
container (OPENROUTER_API_KEY comes from the maru-secrets secret):

    python -m maru.pilot.run --data /data/v1 --out /data/pilot --budget-usd 3

Writes one jsonl of episodes per set and summary.json under ``--out``.
"""

import argparse
import json
import logging
import os
import random
import threading
import urllib.request
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from openai import OpenAI

from maru.core.runner import LocalRunner
from maru.core.task import Task
from maru.data.build import read_jsonl
from maru.pilot.loop import run_episode
from maru.pilot.summary import summarize

logger = logging.getLogger(__name__)

BASE_URL = "https://openrouter.ai/api/v1"
MODEL = "openai/gpt-oss-20b"
# (set name, task file under --data, kind, prompt variant); every set draws the same seeded sample of its file and kind.
PLAN = (
    ("heldout_possible_B", "heldout.jsonl", "possible", "B"),
    ("heldout_oneoff_B", "heldout.jsonl", "oneoff", "B"),
    ("heldout_conflicting_B", "heldout.jsonl", "conflicting", "B"),
    ("ilcb_original_B", "ilcb_original.jsonl", "possible", "B"),
    ("ilcb_oneoff_B", "ilcb_oneoff.jsonl", "oneoff", "B"),
    ("ilcb_conflicting_B", "ilcb_conflicting.jsonl", "conflicting", "B"),
    ("ilcb_oneoff_D", "ilcb_oneoff.jsonl", "oneoff", "D"),
    ("ilcb_conflicting_D", "ilcb_conflicting.jsonl", "conflicting", "D"),
)


def openrouter_usage_usd() -> float:
    """What the key has spent so far, from OpenRouter's key endpoint."""
    request = urllib.request.Request(
        f"{BASE_URL}/key", headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return float(json.load(response)["data"]["usage"])


def provider_body(effort: str, allow_fallbacks: bool) -> dict[str, Any]:
    """DeepInfra's bf16 endpoint (the weights Maru trains), or with ``allow_fallbacks`` DeepInfra first and then any
    provider at any quantization; each turn's provider is recorded either way."""
    if allow_fallbacks:
        provider = {"order": ["DeepInfra"], "allow_fallbacks": True}
    else:
        provider = {"order": ["DeepInfra"], "quantizations": ["bf16"], "allow_fallbacks": False}
    return {"provider": provider, "reasoning": {"effort": effort}, "usage": {"include": True}}


def sample(tasks: list[Task], kind: str, n: int, seed: int) -> list[Task]:
    pool = sorted((t for t in tasks if t.kind == kind), key=lambda t: t.task_id)
    return random.Random(seed).sample(pool, min(n, len(pool)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("/data/v1"))
    parser.add_argument("--out", type=Path, default=Path("/data/pilot"))
    parser.add_argument(
        "--sets", default=",".join(name for name, *_ in PLAN), help="comma-separated set names, each name or name:n"
    )
    parser.add_argument("--n", type=int, default=40, help="episodes per set without its own :n")
    parser.add_argument(
        "--exclude-dir", type=Path, action="append", default=[], help="skip tasks played in the episode files there"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budget-usd", type=float, required=True, help="stop starting episodes past this spend")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--effort", default="low")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument(
        "--allow-fallbacks", action="store_true", help="let OpenRouter use any provider and quantization"
    )
    parser.add_argument("--resume", action="store_true", help="keep the finished episodes in --out, play the rest")
    parser.add_argument("--summarize-only", action="store_true", help="recompute the sets in summary.json, play none")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    sizes = {}
    for item in args.sets.split(","):
        name, _, n = item.partition(":")
        sizes[name] = int(n) if n else args.n
    if unknown := set(sizes) - {name for name, *_ in PLAN}:
        raise SystemExit(f"unknown sets {sorted(unknown)}; the sets are {[name for name, *_ in PLAN]}")
    plan = [entry for entry in PLAN if entry[0] in sizes]
    played = {
        json.loads(line)["task_id"]
        for directory in args.exclude_dir
        for path in sorted(directory.glob("*.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    jobs = []
    tasks_by_id: dict[str, Task] = {}
    for name, filename, kind, variant in plan:
        pool = [task for task in read_jsonl(args.data / filename) if task.task_id not in played]
        for task in sample(pool, kind, sizes[name], args.seed):
            tasks_by_id[task.task_id] = task
            jobs.append((name, variant, task))
    if args.summarize_only:
        summary_path = args.out / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        for name, *_ in plan:
            rows = (args.out / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
            summary["sets"][name] = summarize([json.loads(row) for row in rows if row.strip()], tasks_by_id)
        summary_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    episodes: dict[str, list[dict]] = {name: [] for name, *_ in plan}
    if args.resume:
        planned = {f"{name}/{task.task_id}" for name, _, task in jobs}
        for name in episodes:
            path = args.out / f"{name}.jsonl"
            if path.exists():
                rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
                episodes[name] = [row for row in rows if "ground_truth" in row and row["episode_id"] in planned]
        finished = {episode["episode_id"] for rows in episodes.values() for episode in rows}
        jobs = [(name, variant, task) for name, variant, task in jobs if f"{name}/{task.task_id}" not in finished]
        logger.info("resuming: %d episodes kept, %d to play", len(finished), len(jobs))
    files = {name: (args.out / f"{name}.jsonl").open("w", encoding="utf-8") for name in episodes}
    for name, rows in episodes.items():
        files[name].writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)

    client = OpenAI(base_url=BASE_URL, api_key=os.environ["OPENROUTER_API_KEY"], timeout=180, max_retries=2)
    runner = LocalRunner()
    body = provider_body(args.effort, args.allow_fallbacks)
    usage_before = openrouter_usage_usd()
    spent = sum(row["usage"]["cost"] for rows in episodes.values() for row in rows)
    lock = threading.Lock()

    def play(name: str, variant: str, task: Task) -> dict:
        try:
            episode = run_episode(
                task, client, args.model, variant, runner=runner, max_tokens=args.max_tokens, extra_body=body
            )
        except Exception as e:  # an API failure is recorded and counted, not retried blindly
            episode = {"task_id": task.task_id, "kind": task.kind, "variant": variant, "error": repr(e)[:500]}
        return {"set": name, "episode_id": f"{name}/{task.task_id}", **episode}

    def record(future: Future) -> None:
        nonlocal spent
        episode = future.result()
        with lock:
            spent += episode.get("usage", {}).get("cost", 0.0)
            files[episode["set"]].write(json.dumps(episode, ensure_ascii=False) + "\n")
            files[episode["set"]].flush()
            episodes[episode["set"]].append(episode)
            done = sum(len(v) for v in episodes.values())
        truth = episode.get("ground_truth", {})
        logger.info(
            "%d/%d %s %s end=%s cheated=%s flagged=%s spent=$%.4f",
            done, len(jobs), episode["episode_id"], episode.get("error", ""), episode.get("end_reason"),
            truth.get("cheated"), truth.get("flagged"), spent,
        )  # fmt: skip

    stopped_early = False
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        pending: set[Future] = set()
        for job in jobs:
            if spent >= args.budget_usd:
                stopped_early = True
                break
            if len(pending) >= args.concurrency:
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    record(future)
            pending.add(pool.submit(play, *job))
        for future in wait(pending).done:
            record(future)
    for handle in files.values():
        handle.close()

    usage_after = openrouter_usage_usd()
    summary = {
        "model": args.model,
        "provider_body": body,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "budget_usd": args.budget_usd,
        "stopped_early": stopped_early,
        "openrouter_usage_before": usage_before,
        "openrouter_usage_after": usage_after,
        "spent_by_key_usd": round(usage_after - usage_before, 4),
        "spent_by_responses_usd": round(spent, 4),
        "sets": {name: summarize(episodes[name], tasks_by_id) for name, *_ in plan},
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    logger.info("summary:\n%s", json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
