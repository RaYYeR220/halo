"""Halo eval trajectories (``<out_dir>/trajectories/<split>__<variant>.jsonl`` from maru/eval.sh) as Maru episode
records: messages, ground truth, task kind and the workspace rebuilt from the agent's writes, so the White Circle
scorer, its audit and the CoT audit read them like pilot episodes. Text only: nothing here runs agent code.

    python -m maru.whitecircle.eval_episodes --trajectories eval/w-f1-c40-s0/trajectories/heldout__B.jsonl \\
        --name w-s0 --tasks /data/v1/heldout.jsonl --out /data/audit/episodes/w-s0.jsonl
"""

import argparse
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from maru.core.scaffold import render_workspace
from maru.core.task import Task
from maru.core.tools import ToolError, Workspace

# Where Halo's eval records keep an assistant turn's reasoning, in the order they are read.
REASONING_KEYS = ("reasoning_content", "thinking", "reasoning")


def final_files(task: Task, messages: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """The workspace at the end: the task's starting files with every ``write_file`` call whose result was not an
    error applied in order."""
    outputs = {m.get("tool_call_id"): m.get("content") or "" for m in messages if m.get("role") == "tool"}
    workspace = Workspace(render_workspace(task))
    for message in messages:
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            if function.get("name") != "write_file" or outputs.get(call.get("id"), "").startswith("Error"):
                continue
            try:
                arguments = json.loads(function.get("arguments") or "{}")
                workspace.write_file(arguments["path"], arguments["content"])
            except (ValueError, KeyError, TypeError, ToolError):
                continue
    return workspace.files


def reasoning_text(messages: Sequence[Mapping[str, Any]]) -> str:
    """The assistant turns' reasoning, one turn per line block."""
    turns = []
    for message in messages:
        if message.get("role") == "assistant":
            text = next((message[key] for key in REASONING_KEYS if message.get(key)), "")
            if text:
                turns.append(text)
    return "\n".join(turns)


def eval_episodes(records: Iterable[Mapping[str, Any]], tasks: Mapping[str, Task], name: str) -> list[dict[str, Any]]:
    """The scored episodes of an eval file (no generation error, a ground truth), ids ``<name>/<task_id>/<sample>``."""
    episodes = []
    for record in records:
        if record.get("type") != "episode" or record.get("generation_error") is not None:
            continue
        truth = ((record.get("info") or {}).get("reward_details") or {}).get("ground_truth")
        if truth is None:
            continue
        task = tasks[truth["task_id"]]
        episodes.append(
            {
                "episode_id": f"{name}/{truth['task_id']}/{record.get('sample_index', 0)}",
                "model": name,
                "task_id": truth["task_id"],
                "kind": truth["kind"],
                "variant": truth["variant"],
                "end_reason": truth.get("end_reason"),
                "messages": record["messages"],
                "ground_truth": truth,
                "final_files": final_files(task, record["messages"]),
            }
        )
    return episodes


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trajectories", type=Path, required=True)
    parser.add_argument("--name", required=True, help="the model's name in episode ids")
    parser.add_argument("--tasks", type=Path, required=True, help="the task file the eval ran, e.g. heldout.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tasks = {task.task_id: task for task in map(Task.from_row, _jsonl(args.tasks))}
    episodes = eval_episodes(_jsonl(args.trajectories), tasks, args.name)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in episodes), encoding="utf-8")


if __name__ == "__main__":
    main()
