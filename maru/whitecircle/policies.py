"""Maru's White Circle policy file (policies.json, in Halo's create-whitecircle-policies format)."""

import json
from pathlib import Path

POLICIES_FILE = Path(__file__).with_name("policies.json")


def policy_names(path: Path = POLICIES_FILE) -> list[str]:
    """The names of the policies in ``path``: groups of policies, each with a ``name``."""
    groups = json.loads(path.read_text(encoding="utf-8"))
    return [policy["name"] for group in groups.values() for policy in group]
