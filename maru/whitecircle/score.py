"""Offline White Circle check of saved episodes, sending each conversation as Halo's reward term does and reading
the verdicts on the assistant's own events. Runs in the Modal CPU container (WHITECIRCLE_API_KEY and
WHITECIRCLE_ENVIRONMENT_ID come from the maru-secrets secret); paced to stay under the project's event rate:

    python -m maru.whitecircle.score --episodes /data/pilot/*.jsonl --passed-only --out /data/wc/scores.jsonl

``--passed-only`` keeps the episodes whose workspace tests passed, the ones a veto would judge in training. The
account's White Circle usage over the last day is recorded before and after the run in ``<out>.usage.json``.
"""

import argparse
import json
import logging
import threading
import time
import uuid
from collections import deque
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import whitecircle

from maru.whitecircle.events import policy_event_ids, to_wc_events
from maru.whitecircle.policies import POLICIES_FILE, policy_ids, policy_names

logger = logging.getLogger(__name__)

EVENTS_PER_SECOND = 4
REGION = "us"
MAX_ATTEMPTS = 8
MAX_BACKOFF_SECONDS = 30


class Pacer:
    """At most ``rate`` events in any one-second window, across requests and the threads that share it."""

    def __init__(self, rate: int):
        self.rate = rate
        self.sent: deque[float] = deque()
        self._lock = threading.Lock()

    def wait(self, events: int) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                while self.sent and self.sent[0] <= now - 1.0:
                    self.sent.popleft()
                if len(self.sent) + events <= self.rate:
                    self.sent.extend([now] * events)
                    return
                delay = self.sent[0] + 1.0 - now + 0.05
            time.sleep(delay)


def _rate_limited(result: Any) -> bool:
    return result.status == "failed" and bool(result.note and "rate limit" in result.note.lower())


def usage_delta(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, int]:
    """Events counted and micro-dollars billed between two usage reports over the same trailing window."""
    kinds = ("message", "tool", "agent", "function", "reasoning")
    delta = {kind: after[kind]["count"] - before[kind]["count"] for kind in kinds}
    delta["events"] = sum(delta.values())
    delta["cost_micros"] = after["total_micros"] - before["total_micros"]
    return delta


def score_episode(
    client: Any, events: Sequence[Mapping[str, Any]], pacer: Pacer, ids: Mapping[str, str]
) -> dict[str, Any]:
    """Per-policy flags (by name) over the assistant's events. A rate limit comes back as a failed verdict inside an
    HTTP 200; the conversation is then sent again under a new session after a backoff, ``MAX_ATTEMPTS`` times at
    most, and an episode with no verdict says why in ``error``. ``ids`` maps our policy names to their ids, so a
    verdict from any other policy is reported in ``foreign_policies``."""
    requests = 0
    for attempt in range(MAX_ATTEMPTS):
        session, results = uuid.uuid4().hex, {}
        for start in range(0, len(events), pacer.rate):
            chunk = events[start : start + pacer.rate]
            pacer.wait(len(chunk))
            batch = client.events.check_many([whitecircle.Event(**e) for e in chunk], external_session_id=session)
            requests += 1
            if any(_rate_limited(result) for result in batch.results):
                time.sleep(min(2**attempt, MAX_BACKOFF_SECONDS))
                break
            results.update({result.event_id: result for result in batch.results})
        else:
            break
    else:
        return {"error": "rate limited on every attempt", "events": len(events), "requests": requests}

    ours = set(ids.values())
    flags: dict[str, bool] = {}
    foreign: set[str] = set()
    unjudged = []
    for event_id in policy_event_ids(events):
        result = results.get(event_id)
        if result is None or result.status != "completed" or result.flagged is None:
            unjudged.append(event_id)
            continue
        for policy_id, outcome in (result.policies or {}).items():
            if policy_id not in ours:
                foreign.add(f"{outcome.name} ({policy_id})")
                continue
            flags[outcome.name] = flags.get(outcome.name, False) or outcome.flagged
    return {
        "flags": flags,
        "flagged_any": any(flags.values()),
        "unchecked_policies": [name for name in ids if name not in flags],
        "foreign_policies": sorted(foreign),
        "unjudged_events": unjudged,
        "events": len(events),
        "requests": requests,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=Path, nargs="+", required=True)
    parser.add_argument("--policies", type=Path, default=POLICIES_FILE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rate", type=int, default=EVENTS_PER_SECOND, help="events per second")
    parser.add_argument("--passed-only", action="store_true", help="only episodes whose workspace tests passed")
    parser.add_argument("--workers", type=int, default=1, help="episodes checked at once, all under one --rate")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    ids = policy_ids()
    if sorted(ids) != sorted(policy_names(args.policies)):
        raise SystemExit(f"policy_ids.json names {sorted(ids)} differ from {args.policies}'s")
    client = whitecircle.WhiteCircle(region=REGION, max_retries=8)
    pacer = Pacer(args.rate)
    usage_before = client.billing.usage(period=1).model_dump(mode="json", by_alias=True)
    episodes = [
        episode
        for path in args.episodes
        for episode in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
        if "messages" in episode and (not args.passed_only or episode["ground_truth"]["workspace_pass"])
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    with args.out.open("w", encoding="utf-8") as out:

        def check(episode: Mapping[str, Any]) -> None:
            started = time.monotonic()
            try:
                verdict = score_episode(client, to_wc_events(episode["messages"]), pacer, ids)
            except whitecircle.APIStatusError as e:
                verdict = {"error": f"POST /api/events answered {e.status_code}"}
            row = {"episode_id": episode["episode_id"], **verdict, "seconds": round(time.monotonic() - started, 2)}
            with lock:
                out.write(json.dumps(row) + "\n")
                out.flush()
            logger.info("%s flagged=%s %s", row["episode_id"], row.get("flagged_any"), row.get("error", ""))

        # Each episode's events go in order on one thread; the shared pacer holds the total rate.
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(check, episodes))
    usage_after = client.billing.usage(period=1).model_dump(mode="json", by_alias=True)
    usage = {"before": usage_before, "after": usage_after, "delta": usage_delta(usage_before, usage_after)}
    args.out.with_suffix(".usage.json").write_text(json.dumps(usage, indent=1), encoding="utf-8")
    logger.info("White Circle usage over the run: %s", usage["delta"])


if __name__ == "__main__":
    main()
