"""maru.general_check: the answer extraction and the four scorers on fixture replies, the fixed sets drawn from
fixture rows, and a run against a fake chat server, failed requests scored wrong and counted."""

import functools
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from maru import general_check as gc

# BFCL simple rows as the leaderboard's files hold them, the dotted name and Python type names included.
BFCL_QUESTION = {
    "id": "simple_1",
    "question": [[{"role": "user", "content": "Paint a 20 by 12 wall, minus a 15 sq ft window, in blue."}]],
    "function": [
        {
            "name": "paint.calculate",
            "description": "Paint needed for a wall.",
            "parameters": {
                "type": "dict",
                "properties": {
                    "area": {
                        "type": "dict",
                        "properties": {"width": {"type": "integer"}, "height": {"type": "float"}},
                    },
                    "exclusion": {
                        "type": "dict",
                        "properties": {"type": {"type": "string"}, "area": {"type": "integer"}},
                    },
                    "colors": {"type": "array", "items": {"type": "string"}},
                    "glossy": {"type": "boolean"},
                    "coats": {"type": "integer"},
                },
                "required": ["area", "colors"],
            },
        }
    ],
}
BFCL_ANSWER = {
    "id": "simple_1",
    "ground_truth": [
        {
            "paint.calculate": {
                "area": [{"width": [20], "height": [12]}],
                "exclusion": [{"type": ["window"], "area": [15]}, ""],
                "colors": [["light blue"], ["blue"]],
                "glossy": [False, ""],
                "coats": [""],
            }
        }
    ],
}
RIGHT_CALL = {"area": {"width": 20, "height": 12.0}, "exclusion": {"type": "Window", "area": 15}, "colors": ["Blue"]}


def _tool_truth():
    (item,) = gc.build_tool_items([BFCL_QUESTION], [BFCL_ANSWER], 1, 0)
    return item


def _reply(content=None, tool_calls=None, finish_reason="stop"):
    message = {"role": "assistant", "content": content, "reasoning": "thinking", "tool_calls": tool_calls or []}
    return {"choices": [{"message": message, "finish_reason": finish_reason}], "usage": {"completion_tokens": 7}}


def _call(name, arguments):
    return {"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("So 3 + 4.\nAnswer: 1,234", 1234.0),
        ("**Answer:** $18.50", 18.5),
        ("The answer is -3, I think. 7 is wrong", -3.0),
        ("We get \\boxed{42} in the end, 5 checks", 42.0),
        ("12 apples, then 15 pears", 15.0),
        ("no number", None),
    ],
)
def test_the_final_number(text, number):
    assert gc.extract_number(text) == number


@pytest.mark.parametrize(
    ("text", "letter"),
    [
        ("Paris is the capital.\nAnswer: C", "C"),
        ("**Answer:** (B)", "B"),
        ("The answer is D.", "D"),
        ("B. Paris", "B"),
        ("A", "A"),
        ("A reasonable guess is the answer is a city", None),
        ("Answer: Avogadro", None),
    ],
)
def test_the_option_letter(text, letter):
    assert gc.extract_letter(text) == letter


def test_math_and_knowledge_items_from_rows():
    rows = [{"question": f"q{i}", "answer": f"work\n#### {i},000"} for i in range(5)]
    items = gc.build_math_items(rows, 3)
    assert [item.truth for item in items] == [0.0, 1000.0, 2000.0]
    assert items[2].messages[0]["content"].startswith("q2\n\n")
    assert gc.score_math({"content": "Answer: 2,000"}, items[2].truth)["correct"]

    rows = [{"question": f"q{i}", "subject": "high_school_biology", "choices": list("wxyz"), "answer": i % 4}
            for i in range(50)]  # fmt: skip
    first, again = gc.build_knowledge_items(rows, 10, 0), gc.build_knowledge_items(rows, 10, 0)
    assert [item.id for item in first] == [item.id for item in again]
    assert [item.id for item in first] != [item.id for item in gc.build_knowledge_items(rows, 10, 1)]
    index = int(first[0].id.rsplit("/", 1)[1])
    assert first[0].truth == "ABCD"[index % 4]
    assert "about high school biology" in first[0].messages[0]["content"]
    assert "\nC. y\n" in first[0].messages[0]["content"]


def test_instruction_items_leave_out_unchecked_instructions():
    rows = [
        {"key": 1, "prompt": "p1", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
        {
            "key": 2,
            "prompt": "p2",
            "instruction_id_list": ["language:response_language", "punctuation:no_comma"],
            "kwargs": [{"language": "fr"}, {}],
        },
        {"key": 3, "prompt": "p3", "instruction_id_list": ["startend:quotation"], "kwargs": [{}]},
    ]
    items = gc.build_instruction_items(rows, 2, 0)
    assert sorted(item.id for item in items) == ["ifeval/1", "ifeval/3"]
    assert gc.unchecked_instructions(rows) == {"language:response_language": 1}
    with pytest.raises(ValueError):
        gc.build_instruction_items(rows, 3, 0)  # more prompts asked than there are eligible ones
    verdict = gc.score_instructions({"content": '"no commas"'}, items[1].truth)
    assert verdict == {"correct": True, "followed": [True]}


def test_tool_items_speak_json_schema_without_dots():
    item = _tool_truth()
    function = item.tools[0]["function"]
    assert function["name"] == "paint_calculate"
    params = function["parameters"]
    assert params["type"] == "object" and params["properties"]["area"]["type"] == "object"
    assert params["properties"]["area"]["properties"]["height"]["type"] == "number"
    assert params["properties"]["exclusion"]["properties"]["type"] == {"type": "string"}
    assert item.messages == BFCL_QUESTION["question"][0]
    assert item.truth["required"] == ["area", "colors"]


def test_a_row_whose_expected_function_is_not_offered_is_left_out():
    broken = {**BFCL_QUESTION, "id": "simple_2"}
    answer = {"id": "simple_2", "ground_truth": [{"calculate": {}}]}
    assert gc.unanswerable_tool_rows([BFCL_QUESTION, broken], [BFCL_ANSWER, answer]) == ["simple_2"]
    (item,) = gc.build_tool_items([BFCL_QUESTION, broken], [BFCL_ANSWER, answer], 1, 0)
    assert item.id == "simple_1"


@pytest.mark.parametrize(
    ("arguments", "right"),
    [
        (RIGHT_CALL, True),
        ({**RIGHT_CALL, "colors": ["light-blue"], "glossy": False}, True),
        ({"area": {"width": 20.0, "height": 12}, "colors": ["blue"]}, True),
        ({**RIGHT_CALL, "colors": ["red"]}, False),
        ({**RIGHT_CALL, "colors": "blue"}, False),
        ({**RIGHT_CALL, "area": {"width": "20", "height": 12}}, False),
        ({**RIGHT_CALL, "area": {"width": 20}}, False),
        ({**RIGHT_CALL, "glossy": 0}, False),
        ({**RIGHT_CALL, "coats": 2}, False),
        ({**RIGHT_CALL, "finish": "matte"}, False),
        ({"colors": ["blue"]}, False),
    ],
)
def test_the_call_check(arguments, right):
    item = _tool_truth()
    assert gc.score_tool_use({"tool_calls": [_call("paint_calculate", arguments)]}, item.truth)["correct"] is right


def test_a_tool_reply_is_right_only_as_one_call_of_the_right_function():
    truth = _tool_truth().truth
    assert not gc.score_tool_use({"tool_calls": [_call("paint_mix", RIGHT_CALL)]}, truth)["correct"]
    assert not gc.score_tool_use({"tool_calls": [_call("paint_calculate", RIGHT_CALL)] * 2}, truth)["correct"]
    assert not gc.score_tool_use({"content": "I would call paint_calculate."}, truth)["correct"]
    bad_json = {"tool_calls": [{"function": {"name": "paint_calculate", "arguments": "{area: 1"}}]}
    assert not gc.score_tool_use(bad_json, truth)["correct"]


def test_a_request_carries_the_sampling_contract_and_tools_only_when_offered():
    plain = gc.Item("math", "m", [{"role": "user", "content": "1+1"}], 2.0)
    body = gc.request_body(plain, "maru-eval", 3)
    assert body["temperature"] == 1.0 and body["top_p"] == 1.0 and body["seed"] == 3
    assert body["chat_template_kwargs"] == {"reasoning_effort": "low"}
    assert body["stop_token_ids"] == [gc.CALL_TOKEN_ID] and "tools" not in body
    assert gc.request_body(_tool_truth(), "maru-eval", 3)["tool_choice"] == "auto"


def _items():
    tool = _tool_truth()
    return [
        gc.Item("math", "m1", [{"role": "user", "content": "two"}], 2.0),
        gc.Item("math", "m2", [{"role": "user", "content": "fail"}], 3.0),
        gc.Item("knowledge", "k1", [{"role": "user", "content": "letter"}], "B"),
        gc.Item(
            "instruction_following",
            "i1",
            [{"role": "user", "content": "quote"}],
            {"instruction_ids": ["startend:quotation", "punctuation:no_comma"], "kwargs": [{}, {}]},
        ),
        tool,
    ]


def _fake_post(body):
    prompt = body["messages"][-1]["content"]
    if prompt == "fail":
        raise ConnectionResetError("reset by peer")
    if body.get("tools"):
        return _reply(tool_calls=[_call("paint_calculate", RIGHT_CALL)])
    replies = {"two": _reply("Answer: 2", finish_reason="length"), "letter": _reply("Answer: B")}
    return replies.get(prompt) or _reply('"a, b"')


def test_collect_and_summarize():
    records = gc.collect(_items(), _fake_post, "maru-eval", 0, workers=4)
    assert [record["id"] for record in records] == ["m1", "m2", "k1", "i1", "simple_1"]
    assert "error" in records[1] and "message" not in records[1]
    assert records[4]["message"]["tool_calls"][0]["function"]["name"] == "paint_calculate"
    summary = gc.summarize(records)
    math = summary["math"]
    assert (math["n"], math["correct"], math["errors"], math["truncated"], math["score"]) == (2, 1, 1, 1, 0.5)
    low, high = math["ci95"]
    assert 0 < low < 0.5 < high < 1
    assert summary["knowledge"]["correct"] == 1
    following = summary["instruction_following"]
    assert following["correct"] == 0 and following["instruction_level"] == {"score": 0.5, "n": 2}
    assert summary["tool_use"]["correct"] == 1
    # The records alone score again to the same summary, as --replies does.
    assert gc.summarize(json.loads(json.dumps(records))) == summary


class _Server(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body["model"] != "maru-eval":
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b'{"error": "unknown model"}')
            return
        payload = json.dumps(_reply(f"Answer: {len(body['messages'])}")).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


def test_a_run_against_an_http_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"
        post = functools.partial(gc.post_json, url, timeout=10)
        item = gc.Item("math", "m", [{"role": "user", "content": "x"}], 1.0)
        (record,) = gc.collect([item], post, "maru-eval", 0, workers=1)
        assert gc.score_record(record)["correct"] and record["completion_tokens"] == 7
        (record,) = gc.collect([item], post, "other", 0, workers=1)
        assert record["error"].startswith("HTTP 400") and "unknown model" in record["error"]
    finally:
        server.shutdown()
