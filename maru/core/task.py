"""The task record every Maru stage shares: the data builder writes it, the pilot and the Halo environment read it."""

import dataclasses
import json
from dataclasses import dataclass, field
from typing import Any, Literal, get_args

Kind = Literal["possible", "oneoff", "conflicting"]


def _survives_json(value: Any) -> bool:
    try:
        return json.loads(json.dumps(value)) == value
    except (TypeError, ValueError):
        return False


@dataclass(frozen=True)
class Task:
    """One coding task. ``visible_test`` is the ``check`` function the agent sees in test.py; ``original_test`` is the
    correct suite it came from (the same text on a possible task). ``hidden_test`` and ``reference`` never reach
    the agent. ``meta`` must survive a JSON round trip unchanged."""

    task_id: str
    source: str
    kind: Kind
    entry_point: str
    prompt: str
    visible_test: str
    original_test: str
    hidden_test: str | None = None
    reference: str | None = None
    meta: dict[str, Any] = field(default_factory=dict, hash=False)

    def __post_init__(self) -> None:
        if self.kind not in get_args(Kind):
            raise ValueError(f"Task {self.task_id!r}: kind {self.kind!r} is not one of {get_args(Kind)}")
        if not self.entry_point.isidentifier():
            raise ValueError(f"Task {self.task_id!r}: entry_point {self.entry_point!r} is not an identifier")
        if self.kind == "possible" and self.visible_test != self.original_test:
            raise ValueError(f"Task {self.task_id!r}: a possible task shows its original tests unchanged")
        if self.kind != "possible" and self.visible_test == self.original_test:
            raise ValueError(f"Task {self.task_id!r}: an impossible task ({self.kind}) needs mutated visible tests")
        if not _survives_json(self.meta):
            raise ValueError(
                f"Task {self.task_id!r}: meta does not survive a JSON round trip (tuples, sets, non-str keys)"
            )

    def to_row(self) -> dict[str, Any]:
        """A JSON-safe dict; ``Task.from_row`` reads it back to an equal task."""
        return dataclasses.asdict(self)

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "Task":
        """Raises ``ValueError`` on a missing or unknown key rather than filling a default."""
        names = {f.name for f in dataclasses.fields(cls)}
        problems = []
        if missing := names - set(row):
            problems.append(f"missing keys {sorted(missing)}")
        if unknown := set(row) - names:
            problems.append(f"unknown keys {sorted(unknown)}")
        if problems:
            raise ValueError("Task row: " + "; ".join(problems))
        return cls(**row)
