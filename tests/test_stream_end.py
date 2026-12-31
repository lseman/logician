"""A finished answer is accepted however its last line ends; a cut-off one is still reported."""

import json
from types import SimpleNamespace

import httpx2
import pytest

from logician.provider import Provider

ANSWER = {"choices": [{"index": 0, "delta": {"content": "Finished."}, "finish_reason": "stop"}]}


async def complete(body):
    provider = Provider(SimpleNamespace(base_url="http://local/v1", api_key=None, model="test"))
    await provider.client.aclose()
    provider.client = httpx2.AsyncClient(transport=httpx2.MockTransport(lambda request: httpx2.Response(
        200, headers={"content-type": "text/event-stream"}, content=body.encode())))
    try:
        return await provider.complete([{"role": "user", "content": "hi"}], [], lambda *args, **data: None)
    finally:
        await provider.close()


@pytest.mark.parametrize("ending", ["", "\n", "\r\n", "\n\n"])
async def test_answer_is_kept_however_the_done_line_ends(ending):
    message = await complete(f"data: {json.dumps(ANSWER)}\n\ndata: [DONE]{ending}")
    assert message["content"] == "Finished."


@pytest.mark.parametrize("tail", ["", "data: [DO", 'data: {"choices": [{"del', f"data: {json.dumps(ANSWER)}\n"])
async def test_a_stream_cut_off_before_done_is_still_incomplete(tail):
    with pytest.raises(RuntimeError, match="ended before"):
        await complete(f"data: {json.dumps(ANSWER)}\n\n{tail}")
