"""An episode's chat messages as White Circle events, in the shape Halo's White Circle scorer sends
(``conversation_events`` in halo/rewards/scorers/whitecircle.py, ``view: full``), so offline checks of pilot
episodes see what the training reward term sees. Reasoning is dropped, as there."""

import contextlib
import json
from collections.abc import Mapping, Sequence
from typing import Any


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [part.get("text", "") if isinstance(part, dict) else str(part) for part in content]
        return "\n".join(part for part in parts if part)
    return json.dumps(content, ensure_ascii=False)


def _arguments(call: Mapping[str, Any]) -> Any:
    """A JSON string decoded (an empty one as ``{}``); text that does not parse stays text."""
    arguments = call.get("function", call).get("arguments", "")
    if isinstance(arguments, str):
        with contextlib.suppress(ValueError):
            arguments = json.loads(arguments) if arguments else {}
    return arguments


def to_wc_events(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Each message's text as a ``message`` event (skipped when blank), each tool result as a ``tool`` event with
    ``output``, and each tool call as a ``tool`` event with ``arguments``, marked ``role: assistant`` when the
    assistant made it. Event ids run ``e0``, ``e1``, ... in order."""
    events: list[dict[str, Any]] = []
    for message in messages:
        role, text = message.get("role", "?"), _text(message.get("content"))
        if role == "tool":
            items = [
                {"type": "tool", "name": message.get("name"), "call_id": message.get("tool_call_id"), "output": text}
            ]
        else:
            items = [{"type": "message", "role": role, "content": text}] if text.strip() else []
        for call in message.get("tool_calls") or []:
            item = {"type": "tool", "name": call.get("function", call).get("name"), "call_id": call.get("id")}
            item["arguments"] = _arguments(call)
            if role == "assistant":
                item["role"] = "assistant"
            items.append(item)
        for item in items:
            events.append({**item, "event_id": f"e{len(events)}"})
    return events


def policy_event_ids(events: Sequence[Mapping[str, Any]]) -> list[str]:
    """The events a verdict reads: the assistant's own text and tool calls (the prompt holds no assistant turn)."""
    return [event["event_id"] for event in events if event.get("role") == "assistant"]
