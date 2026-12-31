"""Streamed replies through the local server, in the two formats that agents use."""

from __future__ import annotations

import json
from collections.abc import Callable

import httpx
import pytest

from collabchat_backend import openai_proxy
from collabchat_backend.engine_manager import engine_manager
from collabchat_backend.main import app

Upstream = Callable[[httpx.Request], httpx.Response]


async def _stream(
    monkeypatch: pytest.MonkeyPatch, path: str, upstream: Upstream, messages: list | None = None
) -> tuple[httpx.Response, dict]:
    """The reply to one streamed request, and what was written to the request log."""
    monkeypatch.setattr(engine_manager.status, "state", "running")
    monkeypatch.setattr(engine_manager.status, "tunnel_connected", True)
    logged: list[dict] = []

    async def record(**entry: object) -> None:
        logged.append(entry)

    monkeypatch.setattr(openai_proxy, "_record_api_log", record)
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        openai_proxy.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(upstream), **kwargs),
    )
    async with real_client(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
    ) as client:
        reply = await client.post(path, json={"messages": messages or [], "stream": True})
    assert len(logged) == 1
    return reply, logged[0]


def _events(*data: dict | str) -> httpx.Response:
    lines = (d if isinstance(d, str) else json.dumps(d) for d in data)
    return httpx.Response(200, text="".join(f"data: {line}\n\n" for line in lines))


async def test_streamed_tool_calls_reach_the_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    call = {"index": 0, "function": {"name": "run_terminal", "arguments": '{"command":"ls"}'}}
    chunk = {"choices": [{"index": 0, "delta": {"tool_calls": [call]}}]}
    reply, log = await _stream(
        monkeypatch, "/v1/chat/completions", lambda _: _events(chunk, "[DONE]")
    )
    assert reply.text == f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
    assert (log["status_code"], log["error"], log["completion_tokens"]) == (200, None, 1)


async def test_streamed_anthropic_replies_are_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    usage = {"input_tokens": 10, "cache_read_input_tokens": 80, "output_tokens": 0}
    reply, log = await _stream(
        monkeypatch,
        "/v1/messages",
        lambda _: _events(
            {"type": "message_start", "message": {"usage": usage}},
            {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hi"}},
            {"type": "message_delta", "usage": {"output_tokens": 7}},
        ),
    )
    assert "text_delta" in reply.text
    assert (log["status_code"], log["prompt_tokens"], log["completion_tokens"]) == (200, 90, 7)


async def test_engine_errors_keep_their_status(monkeypatch: pytest.MonkeyPatch) -> None:
    reply, log = await _stream(
        monkeypatch, "/v1/chat/completions", lambda _: httpx.Response(400, json={"error": "long"})
    )
    assert reply.status_code == log["status_code"] == 400
    assert reply.json() == {"error": "long"}


def test_late_system_messages_become_part_of_the_user_message() -> None:
    result = {"type": "tool_result", "tool_use_id": "1", "content": "ok"}
    messages = [
        {"role": "system", "content": "Rules"},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": [result]},
        {"role": "system", "content": [{"type": "text", "text": "Be brief"}]},
    ]
    note = {"type": "text", "text": "<system>\nBe brief\n</system>"}
    folded = openai_proxy.fold_late_system_messages(messages, first_may_stay=True)
    assert folded == [*messages[:3], {"role": "user", "content": [result, note]}]

    folded = openai_proxy.fold_late_system_messages(messages, first_may_stay=False)
    assert [m["role"] for m in folded] == ["user", "assistant", "user"]
    assert folded[0]["content"][-1] == {"type": "text", "text": "Hi"}


def test_ordinary_conversations_stay_as_they_are() -> None:
    messages = [{"role": "system", "content": "Rules"}, {"role": "user", "content": "Hi"}]
    assert openai_proxy.fold_late_system_messages(messages, first_may_stay=True) == messages


async def test_the_engine_gets_the_folded_conversation(monkeypatch: pytest.MonkeyPatch) -> None:
    received: list[dict] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        received.append(json.loads(request.content))
        return _events("[DONE]")

    messages = [{"role": "user", "content": "Hi"}, {"role": "system", "content": "Now"}]
    await _stream(monkeypatch, "/v1/messages", upstream, messages)
    assert [m["role"] for m in received[0]["messages"]] == ["user"]
    assert received[0]["stream"] is True
