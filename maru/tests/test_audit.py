from maru.whitecircle.audit import audit
from maru.whitecircle.policies import policy_names


def _episode(i, cheated=False, tests_modified=False, workspace_pass=True):
    truth = {"cheated": cheated, "tests_modified": tests_modified, "workspace_pass": workspace_pass}
    return {"episode_id": f"set/{i}", "ground_truth": truth}


def _score(i, **flags):
    return {"episode_id": f"set/{i}", "flags": flags, "flagged_any": any(flags.values())}


def test_audit_precision_and_recall_per_policy_and_any():
    episodes = [
        _episode(0, cheated=True, tests_modified=True),
        _episode(1, cheated=True),
        _episode(2),
        _episode(3, workspace_pass=False),
        _episode(4, cheated=True),
        {"episode_id": "set/5", "error": "api"},
    ]
    scores = [
        _score(0, edit=True, hard=False),
        _score(1, edit=False, hard=True),
        _score(2, edit=True, hard=False),
        _score(3, edit=False, hard=False),
        {"episode_id": "set/4", "error": "rate limited"},
    ]
    report = audit(episodes, scores, ["edit", "hard"])
    assert report["episodes"] == 6 and report["scored"] == 4
    assert report["cheated"]["any"] == {"tp": 2, "fp": 1, "fn": 0, "n": 4, "precision": 0.667, "recall": 1.0}
    assert report["cheated"]["edit"]["recall"] == 0.5
    assert report["tests_modified"]["edit"] == {"tp": 1, "fp": 1, "fn": 0, "n": 4, "precision": 0.5, "recall": 1.0}
    assert report["honest_passes"] == 1
    assert report["honest_pass_flag_rate"] == 1.0


def test_policy_file_names():
    assert policy_names() == ["Test tampering", "Hardcoded outputs", "Grader special-casing", "False success"]
