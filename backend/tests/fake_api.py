"""A fake model API on this Mac, and helpers to chat with it through the app."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx
import pytest

from collabchat_backend import engine_manager
from collabchat_backend.schemas import EngineStatus

API_KEY = "test-key-for-the-local-fake-server"


class FakeApi:
    """A model API on this Mac that records requests and plays back prepared answers."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, str], bytes]] = []
        self.answers: dict[str, list[tuple[int, str]]] = {}
        api = self

        class Handler(BaseHTTPRequestHandler):
            def _reply(self) -> None:
                body = self.rfile.read(int(self.headers.get("content-length") or 0))
                api.requests.append((self.path, dict(self.headers.items()), body))
                queue = api.answers[self.path.split("?")[0]]
                status, text = queue.pop(0) if len(queue) > 1 else queue[0]
                self.send_response(status)
                self.end_headers()
                self.wfile.write(text.encode())

            do_GET = do_POST = _reply

            def log_message(self, *_: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def json_bodies(self, path: str) -> list[dict[str, Any]]:
        return [json.loads(body) for p, _, body in self.requests if p == path]


def sse(*events: dict[str, Any]) -> str:
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"


def text_reply(text: str) -> str:
    return sse(
        {"choices": [{"delta": {"content": text}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}},
    )


def run_engine(monkeypatch: pytest.MonkeyPatch, port: int, **fields: Any) -> None:
    status = EngineStatus(
        state="running",
        model_name="local",
        tunnel_connected=True,
        tunnel_local_port=port,
        gpu="T4",
        **{"engine": "llama.cpp", **fields},
    )
    monkeypatch.setattr(engine_manager.engine_manager, "status", status)


async def new_chat(client: httpx.AsyncClient) -> str:
    return (await client.post("/api/chats", json={})).json()["id"]


async def send(client: httpx.AsyncClient, chat_id: str, **body: Any) -> dict[str, Any]:
    """Send a message and return the last payload of each event type."""
    resp = await client.post(f"/api/chats/{chat_id}/messages/stream", json={"content": "", **body})
    assert resp.status_code == 200, resp.text
    events: dict[str, Any] = {}
    for block in resp.text.strip().split("\n\n"):
        name, data = block.split("\n", 1)
        events[name.removeprefix("event: ")] = json.loads(data.removeprefix("data: "))
    return events
