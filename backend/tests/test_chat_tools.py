"""Long replies, answers inside the thinking, and web tools in the chat, against a fake server."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import httpx
import pytest

from collabchat_backend import web_tools
from collabchat_backend.db import Database
from collabchat_backend.image_models import PROMPT_WRITER_NOTE, image_note
from collabchat_backend.schemas import WebSource
from tests.fake_api import API_KEY, FakeApi, new_chat, run_engine, send, sse, text_reply

_CHAT = "/v1/chat/completions"
_FOUND = [WebSource(title="Gold today", url="https://gold.example/today", excerpt="Up 2%")]


def _call(name: str, arguments: str, call_id: str = "c1") -> str:
    """A reply that calls a tool, with its arguments split over two events."""
    half = len(arguments) // 2
    first = {"index": 0, "id": call_id, "function": {"name": name, "arguments": arguments[:half]}}
    second = {"index": 0, "function": {"arguments": arguments[half:]}}
    return sse(
        {"choices": [{"delta": {"reasoning_content": "I should look."}}]},
        {"choices": [{"delta": {"tool_calls": [first]}}]},
        {"choices": [{"delta": {"tool_calls": [second]}, "finish_reason": "tool_calls"}]},
        {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 7}},
    )


@pytest.fixture
def web(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """A web with one search result; records what was asked of it."""
    seen: dict[str, Any] = {"queries": [], "urls": []}

    def search(query: str, recent: str | None) -> list[WebSource]:
        seen["queries"].append((query, recent))
        return _FOUND

    async def fetch(url: str) -> tuple[str, str, bytes]:
        seen["urls"].append(url)
        return url, "text/html", b"<title>Gold</title><main><p>Gold costs 100.</p></main>"

    monkeypatch.setattr(web_tools, "_search", search)
    monkeypatch.setattr(web_tools, "fetch", fetch)
    return seen


# ---------- Long replies ----------


async def test_reply_length_is_open_and_thinking_leaves_room(
    client: httpx.AsyncClient, api: FakeApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_engine(monkeypatch, api.port, context_length=8192)
    api.answers[_CHAT] = [(200, text_reply("Hi"))]
    chat_id = await new_chat(client)
    await send(client, chat_id, content="Hello")
    sent = api.json_bodies(_CHAT)[-1]
    assert "max_tokens" not in sent
    assert 3000 < sent["thinking_budget_tokens"] <= 8192 // 2

    await send(client, chat_id, content="Again", params={"max_tokens": 1000})
    sent = api.json_bodies(_CHAT)[-1]
    assert (sent["max_tokens"], sent["thinking_budget_tokens"]) == (1000, 500)

    # A long chat leaves less to think with.
    await send(client, chat_id, content="word " * 3000)
    assert api.json_bodies(_CHAT)[-1]["thinking_budget_tokens"] < 2000


async def test_cut_off_replies_say_why(
    client: httpx.AsyncClient, api: FakeApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_engine(monkeypatch, api.port)
    cut = sse(
        {"choices": [{"delta": {"content": "Once upon"}, "finish_reason": "length"}]},
        {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 300}},
    )
    full = '{"error": {"type": "exceed_context_size_error", "message": "too long"}}'
    api.answers[_CHAT] = [(200, cut), (200, cut), (400, full)]
    chat_id = await new_chat(client)
    events = await send(client, chat_id, content="Write", params={"max_tokens": 300})
    assert events["done"]["metrics"]["cut_off"] == "limit"
    events = await send(client, chat_id, content="Write on")
    assert events["done"]["metrics"]["cut_off"] == "context"
    assert events["done"]["content"] == "Once upon"
    events = await send(client, chat_id, content="And on")
    assert "no longer fits" in events["error"]["message"]
    assert "8,192" in events["error"]["message"]


async def test_old_reply_limit_is_lifted_once(tmp_path: Path) -> None:
    path = tmp_path / "old.sqlite3"
    old = Database(path)
    await old.init()
    with sqlite3.connect(path) as conn:
        conn.execute("ALTER TABLE messages DROP COLUMN steps_json")
        conn.execute("PRAGMA user_version = 0")
        for name, limit in (("default", 2048), ("chosen", 512)):
            conn.execute(
                "INSERT INTO conversations VALUES (?, ?, NULL, '', ?, '', '')",
                (name, name, json.dumps({"max_tokens": limit, "top_k": 7})),
            )
    await old.init()
    default, chosen = [await old.get_conversation(n) for n in ("default", "chosen")]
    assert default and chosen
    assert (default.params.max_tokens, default.params.top_k) == (None, 7)
    assert chosen.params.max_tokens == 512
    assert (await old.add_message("chosen", "assistant", "x")).steps == []

    # From now on 2048 is the user's own choice.
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE conversations SET params_json = '{\"max_tokens\": 2048}'")
    await old.init()
    kept = await old.get_conversation("default")
    assert kept and kept.params.max_tokens == 2048


# ---------- Answers inside the thinking ----------


async def test_answer_that_never_left_the_thinking_is_shown(
    client: httpx.AsyncClient, api: FakeApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_engine(monkeypatch, api.port)
    api.answers[_CHAT] = [
        (
            200,
            sse(
                {"choices": [{"delta": {"reasoning_content": "A tiger."}}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            ),
        )
    ]
    events = await send(client, await new_chat(client), content="Tiger")
    assert (events["done"]["content"], events["done"]["reasoning"]) == ("A tiger.", None)


async def test_prompt_writer_gets_no_tools_and_does_not_think(
    client: httpx.AsyncClient, api: FakeApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_engine(monkeypatch, api.port, image_note=PROMPT_WRITER_NOTE, context_length=32768)
    api.answers[_CHAT] = [(200, text_reply("A tiger."))]
    await send(client, await new_chat(client), content="Tiger")
    sent = api.json_bodies(_CHAT)[-1]
    assert "tools" not in sent
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}


def test_helpers_of_image_models_are_recognized() -> None:
    assert image_note("AtomicChat/FLUX-3-Image-Klein-pup-Uncensored-GGUF") == PROMPT_WRITER_NOTE
    assert image_note("someone/thing", ["gguf", "prompt-upsampling"]) == PROMPT_WRITER_NOTE
    for encoder in (
        "pottokao/Qwen-Image-2.1-Text-Encoder-Heretic-GGUF",
        "AtomicChat/FLUX-3-Image-Klein-TE-Uncensored-GGUF",
    ):
        assert "text encoder" in (image_note(encoder) or "")
    for other in ("unsloth/Qwen3.5-9B-GGUF", "x/llama-te-GGUF", "x/puppy-7b", None):
        assert image_note(other) is None


# ---------- Web tools ----------


async def test_model_searches_opens_a_page_and_answers(
    client: httpx.AsyncClient,
    api: FakeApi,
    web: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_engine(monkeypatch, api.port, context_length=32768)
    api.answers[_CHAT] = [
        (200, _call("web_search", '{"query": "gold price", "recent": "day"}')),
        (200, _call("open_page", '{"url": "https://gold.example/today"}', "c2")),
        (200, text_reply("It costs 100.")),
    ]
    chat_id = await new_chat(client)
    events = await send(client, chat_id, content="Gold price?")
    done = events["done"]
    assert done["content"] == "It costs 100."
    assert [(s["tool"], s["input"], s["error"]) for s in done["steps"]] == [
        ("web_search", "gold price", None),
        ("open_page", "https://gold.example/today", None),
    ]
    assert done["steps"][1]["sources"][0]["title"] == "Gold"
    assert done["metrics"]["completion_tokens"] == 7 + 7 + 2
    assert web == {"queries": [("gold price", "day")], "urls": ["https://gold.example/today"]}

    first, _, last = api.json_bodies(_CHAT)
    assert [t["function"]["name"] for t in first["tools"]] == ["web_search", "open_page"]
    assert "Today is" in first["messages"][0]["content"]
    roles = [m["role"] for m in last["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool"]
    assert last["messages"][2]["reasoning_content"] == "I should look."
    assert last["messages"][3]["tool_call_id"] == "c1"
    assert "Up 2%" in last["messages"][3]["content"]
    assert "Gold costs 100." in last["messages"][5]["content"]
    # Kept with the message, and not sent again with the next one.
    stored = (await client.get(f"/api/chats/{chat_id}")).json()["messages"][-1]
    assert stored["steps"] == done["steps"]


async def test_web_access_can_be_turned_off(
    client: httpx.AsyncClient, api: FakeApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_engine(monkeypatch, api.port, context_length=32768)
    api.answers[_CHAT] = [(200, text_reply("Hi"))]
    await send(client, await new_chat(client), content="Hi", params={"web_access": False})
    sent = api.json_bodies(_CHAT)[-1]
    assert "tools" not in sent
    assert "Today is" not in sent["messages"][0]["content"]


async def test_model_without_tools_still_answers(
    client: httpx.AsyncClient, api: FakeApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_engine(monkeypatch, api.port, context_length=32768, engine="vllm")
    api.answers[_CHAT] = [
        (400, '{"message": "\\"auto\\" tool choice requires --enable-auto-tool-choice"}'),
        (200, text_reply("Hi")),
    ]
    events = await send(client, await new_chat(client), content="Hi")
    assert events["done"]["content"] == "Hi"
    assert events["done"]["steps"][0]["error"] == "local cannot use web tools."
    sent = api.json_bodies(_CHAT)[-1]
    assert "tools" not in sent and "Today is" not in sent["messages"][0]["content"]


async def test_endless_and_broken_calls_come_to_an_end(
    client: httpx.AsyncClient,
    api: FakeApi,
    web: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_engine(monkeypatch, api.port, context_length=32768)
    api.answers[_CHAT] = [
        (200, _call("web_search", '{"query": ')),
        (200, _call("run_shell", '{"command": "ls"}')),
        (200, _call("web_search", '{"query": "again"}')),
    ]
    events = await send(client, await new_chat(client), content="Hi")
    bodies = api.json_bodies(_CHAT)
    assert len(bodies) == 10
    assert bodies[-1]["tool_choice"] == "none" and "tool_choice" not in bodies[0]
    # A history with broken arguments would make the engine fail.
    assert bodies[1]["messages"][2]["tool_calls"][0]["function"]["arguments"] == "{}"
    assert "query is missing" in bodies[1]["messages"][3]["content"]
    assert "no tool called run_shell" in bodies[2]["messages"][5]["content"]
    # The model never wrote an answer, so its last thought is all there is.
    assert events["done"]["content"] == "I should look."


async def test_claude_gets_its_thinking_back_with_the_results(
    client: httpx.AsyncClient, api: FakeApi, web: dict[str, Any]
) -> None:
    def block(index: int, start: dict[str, Any], *deltas: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {"type": "content_block_start", "index": index, "content_block": start},
            *({"type": "content_block_delta", "index": index, "delta": d} for d in deltas),
        ]

    def stop(reason: str) -> dict[str, Any]:
        return {"type": "message_delta", "delta": {"stop_reason": reason}, "usage": {}}

    api.answers["/v1/models"] = [(200, json.dumps({"data": [{"id": "claude-test"}]}))]
    api.answers["/v1/messages"] = [
        (
            200,
            sse(
                *block(
                    0,
                    {"type": "thinking", "thinking": "", "signature": ""},
                    {"type": "thinking_delta", "thinking": "hm"},
                    {"type": "signature_delta", "signature": "sig"},
                ),
                *block(1, {"type": "redacted_thinking", "data": "xyz"}),
                *block(2, {"type": "text", "text": ""}),
                *block(
                    3,
                    {"type": "tool_use", "id": "t1", "name": "web_search", "input": {}},
                    {"type": "input_json_delta", "partial_json": '{"query": '},
                    {"type": "input_json_delta", "partial_json": '"gold"}'},
                ),
                stop("tool_use"),
            ),
        ),
        (
            200,
            sse(
                *block(0, {"type": "text", "text": ""}, {"type": "text_delta", "text": "100"}),
                stop("end_turn"),
            ),
        ),
    ]
    added = await client.post(
        "/api/providers",
        json={
            "name": "Anthropic",
            "kind": "anthropic",
            "base_url": f"http://127.0.0.1:{api.port}/v1",
            "api_key": API_KEY,
        },
    )
    target = {"provider_id": added.json()["id"], "provider_model": "claude-test"}
    events = await send(client, await new_chat(client), content="Gold?", **target)
    assert events["done"]["content"] == "100"
    first, second = api.json_bodies("/v1/messages")
    assert first["max_tokens"] == 32_000
    assert first["tools"][0]["input_schema"]["required"] == ["query"]
    assert second["tools"] == first["tools"] and second["system"] == first["system"]
    assert second["messages"][1]["content"] == [
        {"type": "thinking", "thinking": "hm", "signature": "sig"},
        {"type": "redacted_thinking", "data": "xyz"},
        {"type": "tool_use", "id": "t1", "name": "web_search", "input": {"query": "gold"}},
    ]
    result = second["messages"][2]["content"][0]
    assert (result["type"], result["tool_use_id"]) == ("tool_result", "t1")


# ---------- What the tools may reach ----------


async def test_only_known_pages_can_be_opened(web: dict[str, Any]) -> None:
    session = web_tools.WebSession(room_chars=50_000)
    session.allow_text("Lihat berita di detik.com dan https://www.site.example/a?b=1 ya")

    async def opens(url: str) -> bool:
        step, args = session.plan("open_page", json.dumps({"url": url}))
        return not (await session.run(step, args)).startswith("Error")

    assert await opens("https://news.detik.com/berita/1")
    assert await opens("site.example/other")
    assert not await opens("https://evil.example/?chat=secret")
    assert not await opens("https://notdetik.com/")
    assert not await opens("https://evil.example/detik.com")
    step, args = session.plan("web_search", '{"query": "gold"}')
    await session.run(step, args)
    assert await opens("http://gold.example/today/")
    assert not await opens("https://gold.example/today?chat=secret")


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1", "10.0.0.8", "192.168.1.1", "169.254.169.254", "100.64.0.1", "0.0.0.0",
        "::1", "fe80::1", "fd00::1", "::ffff:127.0.0.1", "224.0.0.1",
    ],
)  # fmt: skip
async def test_addresses_of_this_network_are_refused(address: str) -> None:
    assert not web_tools.is_public(address)
    host = f"[{address}]" if ":" in address else address
    with pytest.raises(web_tools.WebToolError):
        await web_tools.fetch(f"http://{host}/api/chats")


async def test_names_and_redirects_that_lead_here_are_refused(
    api: FakeApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert web_tools.is_public("8.8.8.8")
    for url in ("http://localhost/", "file:///etc/passwd", "https://example.com:8765/"):
        with pytest.raises(web_tools.WebToolError):
            await web_tools.fetch(url)

    checked: list[str] = []

    async def resolve(host: str) -> str:
        checked.append(host)
        if host == "localhost":
            raise web_tools.WebToolError("Only pages on the public internet can be opened.")
        return "127.0.0.1"

    class Redirect(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            assert request.url.host == "127.0.0.1"  # the address that was checked
            assert request.headers["host"] == "public.example"
            assert request.extensions["sni_hostname"] == "public.example"
            return httpx.Response(302, headers={"location": "http://localhost/api/chats"})

    real = httpx.AsyncClient
    monkeypatch.setattr(web_tools, "_public_address", resolve)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **_: real(transport=Redirect()))
    with pytest.raises(web_tools.WebToolError, match="public internet"):
        await web_tools.fetch("https://public.example/")
    assert checked == ["public.example", "localhost"]


def test_pages_are_reduced_to_their_content() -> None:
    article = "Gold rose again today. " * 12
    html = f"""<html><head><title> Gold  news </title><style>p{{}}</style></head><body>
    <nav><a href="/menu">A menu entry of the site</a></nav>
    <main><h1>Gold</h1><ul>{"<li><a href='/l'>Language</a></li>" * 9}</ul><p>{article}</p><ul><li>One</li></ul><script>track()</script>
    <table><tr><td>A</td><td>1</td></tr></table>
    <a href="/next#top">Read what happens next week</a><a href="javascript:x()">A script link</a>
    </main><footer>Imprint</footer></body></html>"""
    page = web_tools.read_html("https://gold.example/a", html.encode(), None)
    assert page.title == "Gold news"
    assert page.text.startswith("# Gold\nGold rose again")
    assert "- One" in page.text and "A | 1 |" in page.text
    assert not any(word in page.text for word in ("menu", "Language", "track", "Imprint", "p{"))
    assert [link.url for link in page.links] == ["https://gold.example/next"]


async def test_long_pages_come_in_parts_that_fit(
    web: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fetch(url: str) -> tuple[str, str, bytes]:
        return url, "text/plain; charset=utf-8", b"0123456789" * 3000

    monkeypatch.setattr(web_tools, "fetch", fetch)
    session = web_tools.WebSession(room_chars=9000)
    session.allow_text("https://long.example/x")
    step, args = session.plan("open_page", '{"url": "https://long.example/x"}')
    text = await session.run(step, args)
    assert "Continue with start=3000" in text
    assert len(text) < 3300
    step, args = session.plan("open_page", '{"url": "https://long.example/x", "start": 29995}')
    assert "56789" in await session.run(step, args)
    while not session.finished:
        await session.run(*session.plan("open_page", '{"url": "https://long.example/x"}'))
    assert session.room_chars > -1000
    last = await session.run(*session.plan("web_search", '{"query": "x"}'))
    assert "Answer with what you have" in last
