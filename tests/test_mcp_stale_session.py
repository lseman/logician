"""Overlapping requests can outlive the HTTP session that issued them."""

import asyncio
import json

import httpx2
import pytest

from logician.mcp_protocol import Client, HTTPTransport, SessionExpired


async def test_late_expiry_does_not_invalidate_replacement_session():
    started, release = asyncio.Event(), asyncio.Event()
    calls = []
    initializations = 0

    async def handler(request):
        nonlocal initializations
        if request.method == "DELETE":
            return httpx2.Response(200)
        message = json.loads(request.content)
        if "id" not in message:
            return httpx2.Response(202)
        reply = {"jsonrpc": "2.0", "id": message["id"]}
        if message["method"] == "initialize":
            initializations += 1
            reply["result"] = {
                "protocolVersion": message["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "example", "version": "1"},
            }
            return httpx2.Response(200, json=reply, headers={"MCP-Session-Id": str(initializations)})
        name = message["params"]["name"]
        session = request.headers["MCP-Session-Id"]
        calls.append((name, session))
        if name == "delayed":
            started.set()
            await release.wait()
        if session == "1":
            return httpx2.Response(404)
        return httpx2.Response(200, json={**reply, "result": {"content": []}})

    async with (
        asyncio.timeout(5),
        httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http,
        Client(HTTPTransport("https://mcp.test/", client=http)) as client,
    ):
        delayed = asyncio.create_task(client.call_tool("delayed", {}))
        try:
            await started.wait()
            with pytest.raises(SessionExpired):
                await client.call_tool("immediate", {})
            await client.call_tool("recover", {})
        finally:
            release.set()
            with pytest.raises(SessionExpired):
                await delayed
        await client.call_tool("final", {})

    assert calls == [("delayed", "1"), ("immediate", "1"), ("recover", "2"), ("final", "2")]
    assert initializations == 2
