"""Servers that slice UTF-16 strings can split one emoji between two stream events."""

import json
from types import SimpleNamespace

import httpx2
import pytest

from logician.provider import Provider


async def complete(*deltas, finish="stop"):
    chunks = [{"choices": [{"index": 0, "delta": delta}]} for delta in deltas]
    chunks.append({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
    provider = Provider(SimpleNamespace(base_url="http://local/v1", api_key="", model="test"))
    await provider.client.aclose()
    provider.client = httpx2.AsyncClient(transport=httpx2.MockTransport(lambda _request: httpx2.Response(
        200, headers={"content-type": "text/event-stream"}, content=body.encode())))
    shown = {"text": "", "reasoning": ""}

    def emit(event, **data):
        if event in shown:
            data["text"].encode()  # Terminals, JSONL and the journal all need encodable text.
            shown[event] += data["text"]

    try:
        return await provider.complete([], [], emit), shown
    finally:
        await provider.close()


@pytest.mark.parametrize("field", ["content", "reasoning_content"])
async def test_split_emoji_is_rejoined(field):
    extra = {} if field == "content" else {"content": "Answer"}
    message, shown = await complete({field: "Done \ud83d"}, {field: "\ude00 \ud83c\udf89", **extra})
    assert message[field] == "Done \U0001f600 \U0001f389"
    assert shown["text" if field == "content" else "reasoning"] == message[field]


async def test_unpaired_halves_do_not_lose_the_answer():
    message, shown = await complete({"content": "a\ude00b"}, {"content": "c\ud83d"}, {"content": "d\ud83d"})
    assert message["content"] == shown["text"] == "a\ufffdbc\ufffdd\ufffd"


async def test_split_emoji_in_tool_arguments_is_rejoined():
    call = {"index": 0, "id": "c1", "function": {"name": "bash", "arguments": '{"command": "echo \ud83d'}}
    message, _ = await complete({"tool_calls": [call]}, {"tool_calls": [
        {"index": 0, "function": {"arguments": '\ude00"}'}}]}, finish="tool_calls")
    arguments = message["tool_calls"][0]["function"]["arguments"]
    assert json.loads(arguments) == {"command": "echo \U0001f600"}
    arguments.encode()
