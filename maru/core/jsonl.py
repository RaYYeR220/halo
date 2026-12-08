"""JSON Lines files: one JSON value per line, split on newlines only. Text written with ``ensure_ascii=False`` keeps
characters such as U+2028 and U+0085 raw inside its strings, and ``str.splitlines()`` would break a record at them."""

import json
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[Any]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
