"""Maru's White Circle policies: their content (policies.json, in Halo's create-whitecircle-policies format) and the
ids White Circle gave them when they were created (policy_ids.json)."""

import json
from pathlib import Path

POLICIES_FILE = Path(__file__).with_name("policies.json")
POLICY_IDS_FILE = Path(__file__).with_name("policy_ids.json")


def policy_names(path: Path = POLICIES_FILE) -> list[str]:
    """The names of the policies in ``path``: groups of policies, each with a ``name``."""
    groups = json.loads(path.read_text(encoding="utf-8"))
    return [policy["name"] for group in groups.values() for policy in group]


def policy_ids(path: Path = POLICY_IDS_FILE) -> dict[str, str]:
    """Policy name to White Circle policy id."""
    return json.loads(path.read_text(encoding="utf-8"))["policies"]
