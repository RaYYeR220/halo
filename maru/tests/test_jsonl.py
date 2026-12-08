import json

from maru.core.jsonl import read_jsonl


def test_records_with_unicode_line_breaks_inside_strings_survive(tmp_path):
    records = [{"text": "a b\x85c\x1cd e"}, {"text": "plain"}]
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    assert read_jsonl(path) == records
