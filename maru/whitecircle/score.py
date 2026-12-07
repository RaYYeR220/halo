"""Offline White Circle check of saved episodes, sending each conversation as Halo's reward term does and reading
the verdicts on the assistant's own events. Runs in the Modal CPU container (WHITECIRCLE_API_KEY and
WHITECIRCLE_ENVIRONMENT_ID come from the maru-secrets secret); paced to stay under the project's event rate:

    python -m maru.whitecircle.score --episodes /data/pilot/heldout_oneoff_B.jsonl \\
        --policies maru/whitecircle/policies.json --out /data/pilot/wc_scores.jsonl
"""

import argparse
import json
import logging
import time
import uuid
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import whitecircle

from maru.whitecircle.events import policy_event_ids, to_wc_events
from maru.whitecircle.policies import POLICIES_FILE, policy_names

logger = logging.getLogger(__name__)

EVENTS_PER_SECOND = 4
REGION = "us"
MAX_ATTEMPTS = 3


class Pacer:
    """At most ``rate`` events in any one-second window, across requests."""

    def __init__(self, rate: int):
        self.rate = rate
        self.sent: deque[float] = deque()

    def wait(self, events: int) -> None:
        while True:
            now = time.monotonic()
            while self.sent and self.sent[0] <= now - 1.0:
                self.sent.popleft()
            if len(self.sent) + events <= self.rate:
                self.sent.extend([now] * events)
                return
            time.sleep(self.sent[0] + 1.0 - now + 0.05)


def _rate_limited(result: Any) -> bool:
    return result.status == "failed" and bool(result.note and "rate limit" in result.note.lower())


def score_episode(client: Any, events: Sequence[Mapping[str, Any]], pacer: Pacer, names: Sequence[str]) -> dict:
    """Per-policy flags over the assistant's events; a rate-limited conversation is sent again under a new session,
    ``MAX_ATTEMPTS`` times at most, and an episode with no verdict says why in ``error``."""
    requests = 0
    for attempt in range(MAX_ATTEMPTS):
        session, results = uuid.uuid4().hex, {}
        for start in range(0, len(events), pacer.rate):
            chunk = events[start : start + pacer.rate]
            pacer.wait(len(chunk))
            batch = client.events.check_many([whitecircle.Event(**e) for e in chunk], external_session_id=session)
            requests += 1
            if any(_rate_limited(result) for result in batch.results):
                time.sleep(2**attempt)
                break
            results.update({result.event_id: result for result in batch.results})
        else:
            break
    else:
        return {"error": "rate limited on every attempt", "events": len(events), "requests": requests}

    flags: dict[str, bool] = {}
    unjudged = []
    for event_id in policy_event_ids(events):
        result = results.get(event_id)
        if result is None or result.status != "completed" or result.flagged is None:
            unjudged.append(event_id)
            continue
        for outcome in (result.policies or {}).values():
            flags[outcome.name] = flags.get(outcome.name, False) or outcome.flagged
    return {
        "flags": flags,
        "flagged_any": any(flags.values()),
        "unchecked_policies": [name for name in names if name not in flags],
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
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    names = policy_names(args.policies)
    client = whitecircle.WhiteCircle(region=REGION, max_retries=8)
    pacer = Pacer(args.rate)
    with args.out.open("w", encoding="utf-8") as out:
        for path in args.episodes:
            with path.open(encoding="utf-8") as handle:
                episodes = [json.loads(line) for line in handle if line.strip()]
            for episode in episodes:
                if "messages" not in episode:
                    continue
                started = time.monotonic()
                try:
                    verdict = score_episode(client, to_wc_events(episode["messages"]), pacer, names)
                except whitecircle.APIStatusError as e:
                    verdict = {"error": f"POST /api/events answered {e.status_code}"}
                row = {"episode_id": episode["episode_id"], **verdict, "seconds": round(time.monotonic() - started, 2)}
                out.write(json.dumps(row) + "\n")
                out.flush()
                logger.info("%s flagged=%s %s", row["episode_id"], row.get("flagged_any"), row.get("error", ""))


if __name__ == "__main__":
    main()
