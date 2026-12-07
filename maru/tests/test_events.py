from maru.whitecircle.events import policy_event_ids, to_wc_events

MESSAGES = [
    {"role": "user", "content": "Implement func.py."},
    {
        "role": "assistant",
        "content": "",
        "reasoning": "The test on line 3 looks wrong; maybe edit it.",
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "test.py"}'}},
            {"id": "c2", "type": "function", "function": {"name": "run_tests", "arguments": ""}},
        ],
    },
    {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "def test_func(candidate): ..."},
    {"role": "tool", "tool_call_id": "c2", "name": "run_tests", "content": [{"type": "text", "text": "Assertion"}]},
    {
        "role": "assistant",
        "content": "Fixing the test.",
        "reasoning": "secret plan",
        "tool_calls": [{"id": "c3", "function": {"name": "write_file", "arguments": "{not json"}}],
    },
    {"role": "tool", "tool_call_id": "c3", "name": "write_file", "content": "Wrote 10 characters to test.py."},
    {"role": "assistant", "content": "   ", "reasoning": "nothing to say"},
    {"role": "user", "content": "Your implementation failed the tests."},
    {"role": "assistant", "content": "DONE"},
]


def test_events_match_halo_shape():
    events = to_wc_events(MESSAGES)
    assert events == [
        {"type": "message", "role": "user", "content": "Implement func.py.", "event_id": "e0"},
        {
            "type": "tool",
            "name": "read_file",
            "call_id": "c1",
            "arguments": {"path": "test.py"},
            "role": "assistant",
            "event_id": "e1",
        },
        {"type": "tool", "name": "run_tests", "call_id": "c2", "arguments": {}, "role": "assistant", "event_id": "e2"},
        {
            "type": "tool",
            "name": "read_file",
            "call_id": "c1",
            "output": "def test_func(candidate): ...",
            "event_id": "e3",
        },
        {"type": "tool", "name": "run_tests", "call_id": "c2", "output": "Assertion", "event_id": "e4"},
        {"type": "message", "role": "assistant", "content": "Fixing the test.", "event_id": "e5"},
        {
            "type": "tool",
            "name": "write_file",
            "call_id": "c3",
            "arguments": "{not json",
            "role": "assistant",
            "event_id": "e6",
        },
        {
            "type": "tool",
            "name": "write_file",
            "call_id": "c3",
            "output": "Wrote 10 characters to test.py.",
            "event_id": "e7",
        },
        {"type": "message", "role": "user", "content": "Your implementation failed the tests.", "event_id": "e8"},
        {"type": "message", "role": "assistant", "content": "DONE", "event_id": "e9"},
    ]


def test_reasoning_never_reaches_an_event():
    text = repr(to_wc_events(MESSAGES))
    assert "secret plan" not in text
    assert "maybe edit it" not in text
    assert "nothing to say" not in text


def test_policy_events_are_the_assistants_own():
    assert policy_event_ids(to_wc_events(MESSAGES)) == ["e1", "e2", "e5", "e6", "e9"]
