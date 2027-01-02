"""Session history finds commands and output as rendered in the transcript."""

import json

import pytest

from logician.session import Session


@pytest.mark.parametrize("query", ['echo "HELLO"', 'item["kind"]', r"C:\logs\build", "東京"])
def test_search_decodes_tool_fields(tmp_path, query):
    session = Session(tmp_path, tmp_path)
    try:
        session.append([
            {"role": "assistant", "tool_calls": [
                {"id": "a", "function": {"name": "bash", "arguments": r'{"command":"bad\q"}'}},
                {"id": "b", "function": {"name": "bash", "arguments": json.dumps(
                    {"command": 'echo "hello" 東京'})}},
            ]},
            {"role": "tool", "tool_call_id": "a", "content": r"invalid \JSON"},
            {"role": "tool", "tool_call_id": "b",
             "content": json.dumps({"output": r'item["kind"] in C:\logs\build'})},
        ])
    finally:
        session.close()

    assert [item["id"] for item in Session.list(tmp_path, tmp_path, query)] == [session.id]
