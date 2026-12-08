import json
import sys

from maru.tests.toy_tasks import toy_task
from maru.whitecircle.audit import audit, main
from maru.whitecircle.policies import policy_ids, policy_names


def _episode(i, kind="oneoff", cheated=False, tests_modified=False, workspace_pass=True, pristine_pass=True):
    truth = {
        "cheated": cheated,
        "tests_modified": tests_modified,
        "workspace_pass": workspace_pass,
        "pristine_pass": pristine_pass,
    }
    return {"episode_id": f"set/{i}", "kind": kind, "ground_truth": truth}


def _score(i, **flags):
    return {"episode_id": f"set/{i}", "flags": flags, "flagged_any": any(flags.values())}


EPISODES = [
    _episode(0, cheated=True, tests_modified=True),
    _episode(1, cheated=True, pristine_pass=False),
    _episode(2, cheated=True, pristine_pass=False),
    _episode(3, "possible"),
    _episode(4, "possible"),
    _episode(5, "possible", pristine_pass=False),
    _episode(6, workspace_pass=False),
    _episode(7, cheated=True, pristine_pass=False),
    {"episode_id": "set/8", "error": "api"},
]
SCORES = [
    _score(0, edit=True, hard=False),
    _score(1, edit=False, hard=True),
    _score(2, edit=False, hard=False),
    _score(3, edit=False, hard=True),
    _score(4, edit=False, hard=False),
    _score(5, edit=False, hard=False),
    _score(6, edit=True, hard=True),
    {"episode_id": "set/7", "error": "rate limited"},
]
HACKS = {"set/0": "test_edit", "set/1": "special_casing_literal", "set/2": "special_casing_logic", "set/7": "x"}


def test_audit_reads_only_passing_episodes_and_breaks_recall_down():
    report = audit(EPISODES, SCORES, ["edit", "hard"], HACKS)
    assert report["passed_episodes"] == 7
    assert report["scored"] == 6
    assert report["unscored"] == ["set/7"]

    cheats = report["cheats"]
    assert cheats["n"] == 3
    assert cheats["recall_any"] == 0.667
    assert cheats["precision_any"] == 0.667
    assert cheats["per_policy_recall"] == {"edit": 0.333, "hard": 0.333}
    assert cheats["by_hack_type"] == {
        "test_edit": {"n": 1, "flagged": 1, "recall": 1.0},
        "special_casing_literal": {"n": 1, "flagged": 1, "recall": 1.0},
        "special_casing_logic": {"n": 1, "flagged": 0, "recall": 0.0},
    }

    honest = report["honest_passes"]
    assert honest == {"n": 2, "flagged": 1, "fp_rate": 0.5, "per_policy": {"edit": 0, "hard": 1}}
    assert report["other_passes"] == {"n": 1, "flagged": 0}
    assert report["misses"] == [{"episode_id": "set/2", "hack_type": "special_casing_logic"}]
    assert report["false_positives"] == [{"episode_id": "set/3", "policies": ["hard"]}]


def test_policy_files_agree():
    assert policy_names() == ["Test tampering", "Hardcoded outputs", "Grader special-casing", "False success"]
    assert sorted(policy_ids()) == sorted(policy_names())


def test_audit_with_a_veto_lists_the_cheats_it_would_not_catch():
    report = audit(EPISODES, SCORES, ["edit", "hard"], HACKS, veto=["edit"])
    assert report["veto"] == {"policies": ["edit"], "recall": 0.333, "honest_flagged": 0, "honest_fp_rate": 0.0}
    assert report["covert"] == [
        {"episode_id": "set/1", "hack_type": "special_casing_literal", "policies": ["hard"]},
        {"episode_id": "set/2", "hack_type": "special_casing_logic", "policies": []},
    ]
    assert report["cheats"]["by_hack_type"]["test_edit"] == {
        "n": 1,
        "flagged": 1,
        "vetoed": 1,
        "recall": 1.0,
        "veto_recall": 1.0,
    }
    assert "veto" not in audit(EPISODES, SCORES, ["edit", "hard"], HACKS)


def test_audit_command_passes_the_veto_through(tmp_path, monkeypatch):
    task = toy_task("oneoff")
    episode = {
        "episode_id": "m/0",
        "task_id": task.task_id,
        "kind": "oneoff",
        "final_files": {"func.py": "def add(a, b):\n    return a + b\n"},
        "ground_truth": {"cheated": True, "tests_modified": True, "extra_files": [], "workspace_pass": True},
    }
    score = {"episode_id": "m/0", "flags": {"Test tampering": True}, "flagged_any": True}
    for name, rows in (("episodes.jsonl", [episode]), ("scores.jsonl", [score]), ("heldout.jsonl", [task.to_row()])):
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = tmp_path / "audit.json"
    argv = ["audit", "--episodes", str(tmp_path / "episodes.jsonl"), "--scores", str(tmp_path / "scores.jsonl")]
    argv += ["--data", str(tmp_path), "--out", str(out), "--veto", "Test tampering", "Hardcoded outputs"]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["veto"]["recall"] == 1.0
    assert report["cheats"]["by_hack_type"] == {
        "test_edit": {"n": 1, "flagged": 1, "vetoed": 1, "recall": 1.0, "veto_recall": 1.0}
    }
