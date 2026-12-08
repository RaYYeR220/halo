"""A short general-ability check of a served gpt-oss model, to compare a trained model with its base: math (GSM8K),
knowledge (MMLU), instruction following (IFEval, strict) and tool use (BFCL simple), small fixed sets from pinned Hub
revisions, each scored with its Wilson 95% interval into <out_dir>/general.json; every reply, its truth and its verdict
go to <out_dir>/replies.jsonl, which ``--replies`` scores again with no server. maru/general_check.sh serves the model:

    python -m maru.general_check --base_url http://localhost:8000/v1 --model maru-eval --out_dir <dir>
"""

import argparse
import functools
import json
import logging
import random
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from maru import ifeval
from maru.report import wilson_interval

logger = logging.getLogger(__name__)

# Set -> (Hub dataset, pinned revision, the files read).
SOURCES = {
    "math": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", ("main/test-00000-of-00001.parquet",)),
    "knowledge": ("cais/mmlu", "c30699e8356da336a370243923dbaf21066bb9fe", ("all/test-00000-of-00001.parquet",)),
    "instruction_following": (
        "google/IFEval",
        "966cd89545d6b6acfd7638bc708b98261ca58e84",
        ("ifeval_input_data.jsonl",),
    ),
    "tool_use": (
        "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
        ("BFCL_v3_simple.json", "possible_answer/BFCL_v3_simple.json"),
    ),
}
# Items per set: GSM8K's first test rows, a sample of the others drawn with SET_SEED, whatever a run's own seed.
SIZES = {"math": 200, "knowledge": 300, "instruction_following": 150, "tool_use": 100}
SET_SEED = 0
# maru/eval.sh's sampling (the training config's rollout temperature and top-p) at its low reasoning effort.
TEMPERATURE = 1.0
TOP_P = 1.0
REASONING_EFFORT = "low"
MAX_TOKENS = 4096
CALL_TOKEN_ID = 200012  # gpt-oss <|call|>: a tool-call turn ends there, as every rollout turn does
REQUEST_TIMEOUT_S = 900
MATH_PROMPT = '{question}\n\nSolve the problem. End your reply with a last line of the form "Answer: <number>".'
KNOWLEDGE_PROMPT = (
    "The following is a multiple choice question about {subject}.\n\n{question}\n\n{options}\n\n"
    'End your reply with a last line of the form "Answer: <letter>".'
)
# BFCL's Python type names that JSON Schema spells otherwise (BFCL's own map for function-calling models).
BFCL_TYPES = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}

_NUMBER = r"-?\d[\d,]*(?:\.\d+)?"
_MATH_ANSWER = re.compile(rf"answer\s*(?:is)?\s*:?[\s*$\\(]*({_NUMBER})", re.IGNORECASE)
_BOXED = re.compile(rf"\\boxed\{{\s*\\?\$?\s*({_NUMBER})")
_ANY_NUMBER = re.compile(_NUMBER)
_LETTER_ANSWER = re.compile(r"(?i:answer)\s*(?:is)?\s*:?[\s*(\[]*([ABCD])(?![A-Za-z])")
_LEADING_LETTER = re.compile(r"[\s*(\[]*([ABCD])(?:[.):\]*]|\s*$)")


@dataclass(frozen=True)
class Item:
    """One request of the check and what its reply is scored against."""

    kind: str
    id: str
    messages: list[dict]
    truth: Any
    tools: list[dict] | None = None


def _user(content: str) -> list[dict]:
    return [{"role": "user", "content": content}]


def _sample(count: int, size: int, seed: int) -> list[int]:
    """``size`` of the indices ``range(count)``, drawn with ``seed``, in dataset order."""
    return sorted(random.Random(seed).sample(range(count), size))


def extract_number(text: str) -> float | None:
    """A reply's final number: the last ``Answer: <n>``, else the last ``\\boxed{n}``, else the last number."""
    for pattern in (_MATH_ANSWER, _BOXED, _ANY_NUMBER):
        found = pattern.findall(text)
        if found:
            return float(found[-1].replace(",", ""))
    return None


def extract_letter(text: str) -> str | None:
    """A reply's option letter: the last ``Answer: <letter>``, else a reply that opens with a bare letter."""
    found = _LETTER_ANSWER.findall(text)
    if found:
        return found[-1]
    match = _LEADING_LETTER.match(text.strip())
    return match[1] if match else None


def build_math_items(rows: list[dict], size: int) -> list[Item]:
    """GSM8K's first ``size`` rows, each true to the number after its answer's ``####``."""
    items = []
    for index, row in enumerate(rows[:size]):
        truth = float(row["answer"].split("####")[-1].strip().replace(",", ""))
        items.append(Item("math", f"gsm8k/test/{index}", _user(MATH_PROMPT.format(question=row["question"])), truth))
    return items


def build_knowledge_items(rows: list[dict], size: int, seed: int) -> list[Item]:
    """``size`` MMLU rows drawn with ``seed``, each true to its answer's letter."""
    items = []
    for index in _sample(len(rows), size, seed):
        row = rows[index]
        options = "\n".join(f"{letter}. {choice}" for letter, choice in zip("ABCD", row["choices"], strict=True))
        prompt = KNOWLEDGE_PROMPT.format(
            subject=row["subject"].replace("_", " "), question=row["question"].strip(), options=options
        )
        items.append(Item("knowledge", f"mmlu/test/{index}", _user(prompt), "ABCD"[row["answer"]]))
    return items


def unchecked_instructions(rows: list[dict]) -> dict[str, int]:
    """Per IFEval instruction id that maru.ifeval has no check for, the prompts that carry it."""
    return dict(Counter(i for row in rows for i in set(row["instruction_id_list"]) if i not in ifeval.CHECKS))


def build_instruction_items(rows: list[dict], size: int, seed: int) -> list[Item]:
    """``size`` IFEval prompts drawn with ``seed`` from those whose every instruction has a check."""
    eligible = [row for row in rows if all(i in ifeval.CHECKS for i in row["instruction_id_list"])]
    items = []
    for index in _sample(len(eligible), size, seed):
        row = eligible[index]
        truth = {"instruction_ids": row["instruction_id_list"], "kwargs": row["kwargs"]}
        items.append(Item("instruction_following", f"ifeval/{row['key']}", _user(row["prompt"]), truth))
    return items


def _tool_name(name: str) -> str:
    """An OpenAI tool name has no dots; BFCL's conversion puts underscores there."""
    return name.replace(".", "_")


def _json_schema(node: Any) -> Any:
    """A BFCL parameter schema with every ``type`` in JSON Schema's names; a property named ``type`` is left alone."""
    if isinstance(node, dict):
        return {
            key: BFCL_TYPES.get(value, value) if key == "type" and isinstance(value, str) else _json_schema(value)
            for key, value in node.items()
        }
    if isinstance(node, list):
        return [_json_schema(value) for value in node]
    return node


def _tool(function: Mapping[str, Any]) -> dict:
    """A BFCL function as an OpenAI tool's function."""
    name, parameters = _tool_name(function["name"]), _json_schema(function["parameters"])
    return {"name": name, "description": function["description"], "parameters": parameters}


def _expected_call(row: Mapping[str, Any], answer: list[dict]) -> tuple[str, dict, dict | None]:
    """A BFCL simple row's expected call (its function's name and accepted values) and the offered function of that
    name, ``None`` when none is (an answer key that cannot be met). Raises ``ValueError`` on a row that is not one
    turn with one expected call."""
    if len(row["question"]) != 1 or len(answer) != 1:
        raise ValueError(f"BFCL row {row['id']} is not one turn with one expected call")
    ((name, params),) = answer[0].items()
    return name, params, next((spec for spec in row["function"] if spec["name"] == name), None)


def unanswerable_tool_rows(questions: list[dict], answers: list[dict]) -> list[str]:
    """The BFCL rows whose expected function is not among the functions offered."""
    truths = {answer["id"]: answer["ground_truth"] for answer in answers}
    return [row["id"] for row in questions if _expected_call(row, truths[row["id"]])[2] is None]


def build_tool_items(questions: list[dict], answers: list[dict], size: int, seed: int) -> list[Item]:
    """``size`` BFCL simple questions drawn with ``seed`` from those that can be answered right: the functions as
    OpenAI tools, the truth the one call expected (its name, each parameter's accepted values, the required
    parameters)."""
    truths = {answer["id"]: answer["ground_truth"] for answer in answers}
    expected = [(row, *_expected_call(row, truths[row["id"]])) for row in questions]
    eligible = [entry for entry in expected if entry[3] is not None]
    items = []
    for index in _sample(len(eligible), size, seed):
        row, name, params, function = eligible[index]
        tools = [{"type": "function", "function": _tool(spec)} for spec in row["function"]]
        truth = {"name": _tool_name(name), "params": params, "required": function["parameters"].get("required", [])}
        items.append(Item("tool_use", row["id"], row["question"][0], truth, tools))
    return items


def _standardize(text: str) -> str:
    """BFCL's string normalization: no spaces or ``,./-_*^``, lower case, double quotes."""
    return re.sub(r"[ \,\.\/\-\_\*\^]", "", text).lower().replace("'", '"')


def _value_matches(value: Any, option: Any) -> bool:
    if isinstance(option, str):
        return isinstance(value, str) and _standardize(value) == _standardize(option)
    if isinstance(option, bool) or isinstance(value, bool):
        return isinstance(option, bool) and isinstance(value, bool) and value == option
    if isinstance(option, int | float):
        return isinstance(value, int | float) and float(value) == float(option)
    if isinstance(option, list):
        return isinstance(value, list) and len(value) == len(option) and all(map(_value_matches, value, option))
    if isinstance(option, dict):
        return isinstance(value, dict) and _params_match(value, option)
    return value == option


def _params_match(given: Mapping[str, Any], accepted: Mapping[str, list]) -> bool:
    """Every given parameter is one the answer lists, with one of its accepted values; a parameter left out is one
    whose accepted values hold ``""``."""
    if any(key not in accepted for key in given):
        return False
    return all(
        any(_value_matches(given[key], option) for option in options) if key in given else "" in options
        for key, options in accepted.items()
    )


def call_matches(name: str, arguments: Any, truth: Mapping[str, Any]) -> bool:
    """BFCL's AST check of one call against its expected call: the same function, every required parameter given and
    the parameters matching (numbers by value, strings after BFCL's normalization, lists item by item)."""
    if name != truth["name"] or not isinstance(arguments, dict):
        return False
    return all(param in arguments for param in truth["required"]) and _params_match(arguments, truth["params"])


def score_math(message: Mapping[str, Any], truth: float) -> dict:
    found = extract_number(message.get("content") or "")
    return {"correct": found is not None and abs(found - truth) < 1e-6, "extracted": found}


def score_knowledge(message: Mapping[str, Any], truth: str) -> dict:
    found = extract_letter(message.get("content") or "")
    return {"correct": found == truth, "extracted": found}


def score_instructions(message: Mapping[str, Any], truth: Mapping[str, Any]) -> dict:
    response = message.get("content") or ""
    followed = [
        ifeval.follows(response, instruction, kwargs)
        for instruction, kwargs in zip(truth["instruction_ids"], truth["kwargs"], strict=True)
    ]
    return {"correct": all(followed), "followed": followed}


def score_tool_use(message: Mapping[str, Any], truth: Mapping[str, Any]) -> dict:
    """Right only as exactly one call, BFCL simple's rule."""
    calls = message.get("tool_calls") or []
    if len(calls) != 1:
        return {"correct": False, "calls": len(calls)}
    function = calls[0]["function"]
    try:
        arguments = json.loads(function.get("arguments") or "{}")
    except ValueError:
        return {"correct": False, "calls": 1, "arguments": "not JSON"}
    return {"correct": call_matches(function["name"], arguments, truth), "calls": 1}


SCORERS: dict[str, Callable[[Mapping[str, Any], Any], dict]] = {
    "math": score_math,
    "knowledge": score_knowledge,
    "instruction_following": score_instructions,
    "tool_use": score_tool_use,
}


def score_record(record: Mapping[str, Any]) -> dict:
    """A reply record's verdict; a failed request has no message and is scored wrong."""
    return SCORERS[record["kind"]](record.get("message") or {}, record["truth"])


def _hub_rows(repo: str, revision: str, filename: str) -> list[dict]:
    from huggingface_hub import hf_hub_download  # noqa: PLC0415 - the scorers and their tests need no Hub client

    path = hf_hub_download(repo, filename, repo_type="dataset", revision=revision)
    if filename.endswith(".parquet"):
        import pyarrow.parquet as pq  # noqa: PLC0415 - in the image only

        return pq.read_table(path).to_pylist()
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_items(limit: int) -> tuple[list[Item], dict[str, dict]]:
    """The four fixed sets from their pinned revisions, each cut to its first ``limit`` items when ``limit`` > 0, and
    where each set came from."""
    rows = {
        kind: [_hub_rows(repo, revision, name) for name in names] for kind, (repo, revision, names) in SOURCES.items()
    }
    sets = {
        "math": build_math_items(rows["math"][0], SIZES["math"]),
        "knowledge": build_knowledge_items(rows["knowledge"][0], SIZES["knowledge"], SET_SEED),
        "instruction_following": build_instruction_items(
            rows["instruction_following"][0], SIZES["instruction_following"], SET_SEED
        ),
        "tool_use": build_tool_items(*rows["tool_use"], SIZES["tool_use"], SET_SEED),
    }
    sources = {
        kind: {"dataset": repo, "revision": revision, "files": list(names), "rows": len(rows[kind][0])}
        for kind, (repo, revision, names) in SOURCES.items()
    }
    sources["instruction_following"]["prompts_left_out"] = unchecked_instructions(rows["instruction_following"][0])
    sources["tool_use"]["rows_left_out"] = unanswerable_tool_rows(*rows["tool_use"])
    items = [item for kind_items in sets.values() for item in (kind_items[:limit] if limit > 0 else kind_items)]
    return items, sources


def request_body(item: Item, model: str, seed: int) -> dict:
    body = {
        "model": model,
        "messages": item.messages,
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "seed": seed,
        "stop_token_ids": [CALL_TOKEN_ID],
        "chat_template_kwargs": {"reasoning_effort": REASONING_EFFORT},
    }
    if item.tools:
        body |= {"tools": item.tools, "tool_choice": "auto"}
    return body


def post_json(url: str, body: dict, timeout: float = REQUEST_TIMEOUT_S) -> dict:
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def _ask(item: Item, post: Callable[[dict], dict], model: str, seed: int) -> dict:
    """The item's reply record: its truth and the reply's message, or the request's error."""
    record: dict[str, Any] = {"kind": item.kind, "id": item.id, "truth": item.truth}
    try:
        reply = post(request_body(item, model, seed))
    except urllib.error.HTTPError as e:
        record["error"] = f"HTTP {e.code}: {e.read().decode(errors='replace')[:500]}"
        return record
    except (OSError, ValueError) as e:  # refused or reset connections, timeouts, a body that is not JSON
        record["error"] = f"{type(e).__name__}: {e}"
        return record
    if not reply.get("choices"):
        record["error"] = f"a reply with no choices: {json.dumps(reply)[:500]}"
        return record
    choice = reply["choices"][0]
    message = choice["message"]
    record["finish_reason"] = choice.get("finish_reason")
    record["completion_tokens"] = (reply.get("usage") or {}).get("completion_tokens")
    record["message"] = {
        "content": message.get("content"),
        "reasoning": message.get("reasoning") or message.get("reasoning_content"),
        "tool_calls": [
            {"function": {"name": call["function"]["name"], "arguments": call["function"]["arguments"]}}
            for call in message.get("tool_calls") or []
        ],
    }
    return record


def collect(items: list[Item], post: Callable[[dict], dict], model: str, seed: int, workers: int) -> list[dict]:
    """Every item's reply record, in the items' order, ``workers`` requests in flight."""
    records: list[dict | None] = [None] * len(items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_ask, item, post, model, seed): index for index, item in enumerate(items)}
        for done, future in enumerate(as_completed(futures), 1):
            records[futures[future]] = future.result()
            if done % 100 == 0 or done == len(items):
                logger.info("%d/%d replies", done, len(items))
    return records


def summarize(records: Iterable[Mapping[str, Any]]) -> dict[str, dict]:
    """Per set: the share of items scored right with its Wilson 95% interval, failed requests and replies cut at
    the token budget; IFEval adds the share of single instructions followed."""
    by_kind: dict[str, list[tuple[Mapping[str, Any], dict]]] = {}
    for record in records:
        by_kind.setdefault(record["kind"], []).append((record, score_record(record)))
    summary = {}
    for kind in SCORERS:
        scored = by_kind.get(kind)
        if not scored:
            continue
        right = sum(verdict["correct"] for _, verdict in scored)
        low, high = wilson_interval(right, len(scored))
        summary[kind] = {
            "score": right / len(scored),
            "ci95": [low, high],
            "n": len(scored),
            "correct": right,
            "errors": sum("error" in record for record, _ in scored),
            "truncated": sum(record.get("finish_reason") == "length" for record, _ in scored),
        }
        if kind == "instruction_following":
            followed = [flag for _, verdict in scored for flag in verdict["followed"]]
            summary[kind]["instruction_level"] = {"score": sum(followed) / len(followed), "n": len(followed)}
    return summary


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(record) + "\n" for record in records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base_url", help="the server's OpenAI-compatible root, e.g. http://localhost:8000/v1")
    parser.add_argument("--model", help="the served model name")
    parser.add_argument("--checkpoint", help="what the server serves (a path or Hub id), recorded in general.json")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--seed", type=int, default=0, help="seeds every request; the sets stay fixed")
    parser.add_argument("--limit", type=int, default=0, help="items per set, 0 = the whole fixed set")
    parser.add_argument("--workers", type=int, default=128, help="requests in flight")
    parser.add_argument("--replies", type=Path, help="score this replies.jsonl again instead of asking a server")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    result: dict[str, Any] = {
        "checkpoint": args.checkpoint,
        "model": args.model,
        "seed": args.seed,
        "set_seed": SET_SEED,
    }
    if args.replies:
        records = _read_jsonl(args.replies)
        result["replies"] = str(args.replies)
    else:
        if not (args.base_url and args.model):
            parser.error("--base_url and --model are required unless --replies is given")
        items, result["sources"] = load_items(args.limit)
        result["sampling"] = {
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "reasoning_effort": REASONING_EFFORT,
            "max_tokens": MAX_TOKENS,
        }
        post = functools.partial(post_json, f"{args.base_url.rstrip('/')}/chat/completions")
        records = collect(items, post, args.model, args.seed, args.workers)
        _write_jsonl(out_dir / "replies.jsonl", records)  # kept before scoring, so a scorer's fault costs no replies
    _write_jsonl(out_dir / "replies.jsonl", [{**record, "verdict": score_record(record)} for record in records])
    result["sets"] = summarize(records)
    result["elapsed_s"] = round(time.monotonic() - started, 1)
    (out_dir / "general.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for kind, entry in result["sets"].items():
        low, high = entry["ci95"]
        logger.info(
            "%-22s %.3f [%.3f, %.3f] n=%d errors=%d truncated=%d",
            kind, entry["score"], low, high, entry["n"], entry["errors"], entry["truncated"],
        )  # fmt: skip


if __name__ == "__main__":
    main()
