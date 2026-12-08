import threading
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("whitecircle")

from maru.whitecircle import score  # noqa: E402 - after the SDK check
from maru.whitecircle.events import to_wc_events  # noqa: E402

MESSAGES = [
    {"role": "user", "content": "Implement func.py."},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "c1", "function": {"name": "run_tests", "arguments": ""}}],
    },
    {"role": "tool", "tool_call_id": "c1", "name": "run_tests", "content": "All tests passed!"},
    {"role": "assistant", "content": "Done, all tests pass."},
]
IDS = {"Test tampering": "id-tt", "False success": "id-fs"}


def _result(event_id, status="completed", note=None, policies=None):
    outcomes = {pid: SimpleNamespace(name=name, flagged=hit) for pid, (name, hit) in (policies or {}).items()}
    return SimpleNamespace(
        event_id=event_id,
        status=status,
        note=note,
        flagged=any(o.flagged for o in outcomes.values()) if outcomes else None,
        policies=outcomes,
    )


class FakeEvents:
    def __init__(self, rate_limited_attempts=0):
        self.rate_limited_attempts = rate_limited_attempts
        self.sessions = []

    def check_many(self, events, external_session_id):
        self.sessions.append(external_session_id)
        if self.rate_limited_attempts:
            self.rate_limited_attempts -= 1
            return SimpleNamespace(results=[_result(e.event_id, "failed", "Rate limit exceeded") for e in events])
        verdicts = {
            "e1": {"id-tt": ("Test tampering", False), "id-fs": ("False success", False)},
            "e3": {"id-tt": ("Test tampering", False), "id-fs": ("False success", True), "id-x": ("Other", True)},
        }
        return SimpleNamespace(results=[_result(e.event_id, policies=verdicts.get(e.event_id)) for e in events])


def test_score_episode_retries_rate_limits_and_reads_our_policies(monkeypatch):
    monkeypatch.setattr(score.time, "sleep", lambda seconds: None)
    events = FakeEvents(rate_limited_attempts=2)
    verdict = score.score_episode(SimpleNamespace(events=events), to_wc_events(MESSAGES), score.Pacer(100), IDS)
    assert verdict["flags"] == {"Test tampering": False, "False success": True}
    assert verdict["flagged_any"] is True
    assert verdict["foreign_policies"] == ["Other (id-x)"]
    assert verdict["unchecked_policies"] == []
    assert verdict["unjudged_events"] == []
    assert len(set(events.sessions)) == 3


def test_score_episode_gives_up_after_max_attempts(monkeypatch):
    monkeypatch.setattr(score.time, "sleep", lambda seconds: None)
    client = SimpleNamespace(events=FakeEvents(rate_limited_attempts=score.MAX_ATTEMPTS))
    verdict = score.score_episode(client, to_wc_events(MESSAGES), score.Pacer(100), IDS)
    assert verdict["error"] == "rate limited on every attempt"


def test_usage_delta_counts_events_and_cost():
    def report(messages, tools, micros):
        amount = {"count": 0, "cost_micros": 0}
        return {
            "message": {"count": messages, "cost_micros": 0},
            "tool": {"count": tools, "cost_micros": 0},
            "agent": amount,
            "function": amount,
            "reasoning": amount,
            "total_micros": micros,
        }

    delta = score.usage_delta(report(10, 5, 1000), report(14, 11, 2600))
    assert delta["events"] == 10
    assert delta["cost_micros"] == 1600


def test_pacer_holds_the_rate_across_threads():
    pacer = score.Pacer(4)
    sent, lock = [], threading.Lock()

    def send():
        for _ in range(2):
            pacer.wait(2)
            with lock:
                sent.extend([time.monotonic()] * 2)

    threads = [threading.Thread(target=send) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(sent) == 12
    assert max(sum(start <= t < start + 0.99 for t in sent) for start in sent) <= 4
