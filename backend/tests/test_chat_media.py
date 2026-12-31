"""Attachments, image creation and online providers, against local fake servers."""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import keyring
import pytest
from pypdf import PdfWriter

from collabchat_backend import attachments, chat, engine_manager
from collabchat_backend import main as main_mod
from collabchat_backend.config import settings
from collabchat_backend.db import db
from collabchat_backend.providers import (
    ProviderError,
    clean_base_url,
    describe_model,
    error_text,
    providers,
)
from collabchat_backend.schemas import EngineStatus, ProviderModel

_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)
_KEY = "test-key-for-the-local-fake-server"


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


def _sse(*events: dict[str, Any]) -> str:
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"


def _text_reply(text: str) -> str:
    return _sse(
        {"choices": [{"delta": {"content": text}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}},
    )


@pytest.fixture
def api() -> Iterator[FakeApi]:
    fake = FakeApi()
    yield fake
    fake.server.shutdown()


@pytest.fixture
def keychain(monkeypatch: pytest.MonkeyPatch) -> dict[tuple[str, str], str]:
    stored: dict[tuple[str, str], str] = {}

    def delete(service: str, user: str) -> None:
        if (service, user) not in stored:
            raise keyring.errors.PasswordDeleteError("not found")
        del stored[service, user]

    monkeypatch.setattr(keyring, "get_password", lambda s, u: stored.get((s, u)))
    monkeypatch.setattr(keyring, "set_password", lambda s, u, p: stored.update({(s, u): p}))
    monkeypatch.setattr(keyring, "delete_password", delete)
    return stored


@pytest.fixture
async def client(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, keychain: dict[tuple[str, str], str]
) -> Any:
    monkeypatch.setattr(db, "db_path", tmp_path / "test.sqlite3")
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    await db.init()
    transport = httpx.ASGITransport(app=main_mod.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
        yield c


def _run_engine(monkeypatch: pytest.MonkeyPatch, port: int, **fields: Any) -> None:
    status = EngineStatus(
        state="running",
        model_name="local",
        tunnel_connected=True,
        tunnel_local_port=port,
        gpu="T4",
        **{"engine": "llama.cpp", **fields},
    )
    monkeypatch.setattr(engine_manager.engine_manager, "status", status)


async def _upload(client: httpx.AsyncClient, name: str, data: bytes) -> dict[str, Any]:
    resp = await client.post("/api/attachments", params={"name": name}, content=data)
    assert resp.status_code == 200, resp.text
    return resp.json()


async def _new_chat(client: httpx.AsyncClient) -> str:
    return (await client.post("/api/chats", json={})).json()["id"]


async def _send(client: httpx.AsyncClient, chat_id: str, **body: Any) -> dict[str, Any]:
    """Send a message and return the last payload of each event type."""
    resp = await client.post(f"/api/chats/{chat_id}/messages/stream", json={"content": "", **body})
    assert resp.status_code == 200, resp.text
    events: dict[str, Any] = {}
    for block in resp.text.strip().split("\n\n"):
        name, data = block.split("\n", 1)
        events[name.removeprefix("event: ")] = json.loads(data.removeprefix("data: "))
    return events


# ---------- Attachments ----------


async def test_files_are_converted_to_formats_models_accept(
    client: httpx.AsyncClient, tmp_path: Path
) -> None:
    small = tmp_path / "small.png"
    small.write_bytes(_PNG)
    big = tmp_path / "big.png"
    subprocess.run(["sips", "-z", "100", "3000", small, "--out", big], check=True, stdout=-3)
    heic = tmp_path / "photo.heic"
    subprocess.run(
        ["sips", "-s", "format", "heic", big, "--out", heic], check=True, stdout=-3, stderr=-3
    )

    image = await _upload(client, "big.png", big.read_bytes())
    assert (image["kind"], image["mime"]) == ("image", "image/png")
    stored = attachments.file_path((await db.get_attachments([image["id"]]))[0])
    assert max(await attachments._dimensions(stored)) == attachments.MAX_IMAGE_SIDE
    assert (await _upload(client, "photo.heic", heic.read_bytes()))["mime"] == "image/jpeg"

    system_sound = Path("/System/Library/Sounds/Glass.aiff")
    audio = await _upload(client, "Glass.aiff", system_sound.read_bytes())
    assert (audio["kind"], audio["mime"]) == ("audio", "audio/wav")

    note = await _upload(client, "note.md", "# Héllo".encode())
    assert note["kind"] == "document"
    served = await client.get(f"/api/attachments/{note['id']}")
    assert served.text == "# Héllo"
    assert served.headers["x-content-type-options"] == "nosniff"
    # Only the converted files stay behind.
    assert not list(settings.attachments_dir.glob("*.in.*"))


async def test_unusable_files_are_refused_with_a_reason(client: httpx.AsyncClient) -> None:
    blank = PdfWriter()
    blank.add_blank_page(100, 100)
    pdf = settings.data_dir / "scan.pdf"
    blank.write(pdf)
    cases = {
        "scan.pdf": (pdf.read_bytes(), "no text"),
        "broken.pdf": (b"%PDF-1.4 nonsense", "could not be read"),
        "tool.bin": (b"\0\1\2", "not supported"),
        "fake.png": (b"not an image", ""),
        "empty.txt": (b"", "empty"),
    }
    for name, (data, reason) in cases.items():
        resp = await client.post("/api/attachments", params={"name": name}, content=data)
        assert resp.status_code == 422, name
        assert reason in resp.json()["detail"], resp.text
    assert not list(settings.attachments_dir.iterdir())


async def test_image_and_document_reach_the_model(
    client: httpx.AsyncClient, api: FakeApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run_engine(monkeypatch, api.port, inputs=["image", "video"])
    api.answers["/v1/chat/completions"] = [(200, _text_reply("A dot"))]
    chat_id = await _new_chat(client)
    image = await _upload(client, "a.png", _PNG)
    note = await _upload(client, "note.txt", b"secret word: plum")
    video = await _upload(client, "clip.mp4", b"video bytes")

    events = await _send(
        client,
        chat_id,
        content="What is this?",
        attachment_ids=[image["id"], note["id"], video["id"]],
    )
    assert events["done"]["content"] == "A dot"
    sent = api.json_bodies("/v1/chat/completions")[0]["messages"][-1]["content"]
    assert [p["type"] for p in sent] == ["image_url", "input_video", "text"]
    assert sent[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert base64.b64decode(sent[1]["input_video"]["data"]) == b"video bytes"
    assert "secret word: plum" in sent[2]["text"]
    assert sent[2]["text"].endswith("What is this?")

    # A model without vision still gets the conversation, with a note in place of the image.
    _run_engine(monkeypatch, api.port)
    await _send(client, chat_id, content="And now?")
    first = api.json_bodies("/v1/chat/completions")[1]["messages"][1]["content"]
    assert "Attached image a.png, which you cannot open" in first

    saved = (await client.get(f"/api/chats/{chat_id}")).json()["messages"][0]
    assert [a["name"] for a in saved["attachments"]] == ["a.png", "note.txt", "clip.mp4"]


async def test_new_attachment_the_model_cannot_open_is_an_error(
    client: httpx.AsyncClient, api: FakeApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run_engine(monkeypatch, api.port)
    image = await _upload(client, "a.png", _PNG)
    events = await _send(client, await _new_chat(client), attachment_ids=[image["id"]])
    assert events["error"]["message"] == "local cannot open images. Choose a model that can."
    assert api.requests == []


async def test_files_go_away_with_their_messages(
    client: httpx.AsyncClient, api: FakeApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run_engine(monkeypatch, api.port, inputs=["image"])
    api.answers["/v1/chat/completions"] = [(200, _text_reply("ok"))]
    chat_id = await _new_chat(client)
    sent, waiting = await _upload(client, "a.png", _PNG), await _upload(client, "b.png", _PNG)
    await _send(client, chat_id, attachment_ids=[sent["id"]])

    await client.delete(f"/api/chats/{chat_id}")
    assert (await client.get(f"/api/attachments/{sent['id']}")).status_code == 404
    # One that waits in the composer survives until the next start of the app.
    assert (await client.get(f"/api/attachments/{waiting['id']}")).status_code == 200
    await attachments.remove_unused(include_unsent=True)
    assert not list(settings.attachments_dir.iterdir())


# ---------- Images ----------


async def test_image_model_creates_and_edits_images(
    client: httpx.AsyncClient, api: FakeApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run_engine(monkeypatch, api.port, engine="sd.cpp", creates_images=True, inputs=["image"])
    result = json.dumps({"data": [{"b64_json": base64.b64encode(_PNG).decode()}]})
    api.answers["/v1/images/generations"] = api.answers["/v1/images/edits"] = [(200, result)]
    chat_id = await _new_chat(client)

    events = await _send(client, chat_id, content="A red fox!", image_size="1216x832")
    assert events["status"]["message"] == "Creating the image"
    image = events["done"]["attachments"][0]
    assert (image["kind"], image["name"]) == ("image", "A red fox.png")
    assert (await client.get(f"/api/attachments/{image['id']}")).content == _PNG
    body = api.json_bodies("/v1/images/generations")[0]
    assert (body["prompt"], body["size"]) == ("A red fox!", "1216x832")

    source = await _upload(client, "a.png", _PNG)
    events = await _send(client, chat_id, content="Make it blue", attachment_ids=[source["id"]])
    assert events["status"]["message"] == "Changing the image"
    form = api.requests[-1][2]
    stored = attachments.file_path((await db.get_attachments([source["id"]]))[0]).read_bytes()
    assert b"Make it blue" in form and stored in form and b'name="image[]"' in form

    # Generating again replaces the image and deletes the old file.
    await _send(client, chat_id, regenerate_from_message_id=events["done"]["id"])
    assert len(list(settings.attachments_dir.iterdir())) == 3


def test_edited_images_keep_their_proportions() -> None:
    assert chat._fitting_size(2048, 1024) == "1456x720"
    assert chat._fitting_size(800, 600) == "800x608"


# ---------- Providers ----------


async def test_provider_key_stays_in_the_keychain(
    client: httpx.AsyncClient, api: FakeApi, keychain: dict[tuple[str, str], str]
) -> None:
    api.answers["/v1/models"] = [
        (401, '{"error": {"message": "bad key"}}'),
        (200, json.dumps({"data": [{"id": "small"}, {"id": "text-embedding-3"}]})),
    ]
    api.answers["/v1/chat/completions"] = [
        (400, '{"error": {"message": "Use \'max_completion_tokens\' instead"}}'),
        (400, '{"error": {"message": "Unsupported value: \'temperature\'"}}'),
        (200, _text_reply("Hi")),
    ]
    request = {"name": "Mine", "base_url": f"http://127.0.0.1:{api.port}/v1/", "api_key": _KEY}
    refused = await client.post("/api/providers", json=request)
    assert refused.status_code == 400
    assert "did not accept the API key" in refused.json()["detail"]
    assert keychain == {}
    assert (await client.get("/api/providers")).json() == []

    added = await client.post("/api/providers", json=request)
    provider_id = added.json()["id"]
    assert list(keychain.values()) == [_KEY]
    assert _KEY not in added.text
    assert _KEY.encode() not in db.db_path.read_bytes()
    models = (await client.get(f"/api/providers/{provider_id}/models")).json()
    assert [m["id"] for m in models] == ["small"]

    # Works without any VM, and settings that the model rejects are left out.
    target = {"provider_id": provider_id, "provider_model": "small"}
    events = await _send(client, await _new_chat(client), content="Hello", **target)
    assert events["done"]["content"] == "Hi"
    assert events["done"]["metrics"]["model_id"] == "small"
    final = api.json_bodies("/v1/chat/completions")[-1]
    assert "temperature" not in final and "max_tokens" not in final
    assert final["max_completion_tokens"] == 2048
    assert api.requests[-1][1]["Authorization"] == f"Bearer {_KEY}"

    assert (await client.delete(f"/api/providers/{provider_id}")).status_code == 200
    assert keychain == {}
    events = await _send(client, await _new_chat(client), content="Hello", **target)
    assert "was removed" in events["error"]["message"]


async def test_claude_uses_its_own_api(client: httpx.AsyncClient, api: FakeApi) -> None:
    supported = {"supported": True}
    model = {
        "id": "claude-test",
        "display_name": "Claude Test",
        "max_tokens": 9000,
        "capabilities": {
            "image_input": supported,
            "thinking": {"types": {"adaptive": supported, "disabled": supported}},
        },
    }
    api.answers["/v1/models"] = [(200, json.dumps({"data": [model]}))]
    api.answers["/v1/messages"] = [
        (
            200,
            _sse(
                {"type": "message_start", "message": {"usage": {"input_tokens": 9}}},
                {
                    "type": "content_block_delta",
                    "delta": {"type": "thinking_delta", "thinking": "hm"},
                },
                {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "A dot"}},
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {"output_tokens": 4},
                },
            ),
        )
    ]
    added = await client.post(
        "/api/providers",
        json={
            "name": "Anthropic",
            "kind": "anthropic",
            "base_url": f"http://127.0.0.1:{api.port}/v1",
            "api_key": _KEY,
        },
    )
    target = {"provider_id": added.json()["id"], "provider_model": "claude-test"}
    image = await _upload(client, "a.png", _PNG)
    events = await _send(
        client, await _new_chat(client), content="What?", attachment_ids=[image["id"]], **target
    )
    done = events["done"]
    assert (done["content"], done["reasoning"]) == ("A dot", "hm")
    assert (done["metrics"]["prompt_tokens"], done["metrics"]["completion_tokens"]) == (9, 4)

    path, headers, body = api.requests[-1]
    sent = json.loads(body)
    assert headers["x-api-key"] == _KEY
    assert headers["anthropic-version"] == "2026-10-21"
    assert "temperature" not in sent and "top_p" not in sent
    assert sent["max_tokens"] == 9000  # limited to what the model can write
    assert sent["thinking"]["type"] == "adaptive"
    assert sent["system"].startswith("You are")
    assert sent["messages"][0]["content"][0]["source"]["media_type"] == "image/png"


async def test_reply_cut_off_by_an_error_is_kept(
    client: httpx.AsyncClient, api: FakeApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run_engine(monkeypatch, api.port)
    api.answers["/v1/chat/completions"] = [
        (
            200,
            _sse(
                {"choices": [{"delta": {"content": "Half"}}]}, {"error": {"message": "GPU is gone"}}
            ),
        ),
        (
            200,
            _sse({"choices": [{"delta": {"reasoning_content": "x"}, "finish_reason": "length"}]}),
        ),
    ]
    chat_id = await _new_chat(client)
    events = await _send(client, chat_id, content="Hello")
    assert "GPU is gone" in events["error"]["message"]
    messages = (await client.get(f"/api/chats/{chat_id}")).json()["messages"]
    assert [m["content"] for m in messages] == ["Hello", "Half"]

    events = await _send(client, chat_id, content="Again")
    assert "used up the reply length" in events["error"]["message"]


@pytest.mark.parametrize(
    "url", ["http://api.example.com/v1", "ftp://x", "api.example.com", "https://user:pw@x.com"]
)
def test_unsafe_provider_addresses_are_refused(url: str) -> None:
    with pytest.raises(ProviderError):
        clean_base_url(url)


def test_provider_addresses_are_normalized() -> None:
    assert clean_base_url(" https://x.com/v1/chat/completions ") == "https://x.com/v1"
    assert clean_base_url("http://192.168.1.5:11434/v1/") == "http://192.168.1.5:11434/v1"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ({"id": "gpt-image-2"}, (["image"], True)),
        ({"id": "models/gemini-x-flash"}, (["image", "audio"], False)),
        ({"id": "flux-pro", "type": "image"}, ([], True)),
        ({"id": "mistral", "capabilities": {"vision": False}}, ([], False)),
        (
            {
                "id": "a/omni",
                "architecture": {
                    "input_modalities": ["text", "video", "audio"],
                    "output_modalities": ["text"],
                },
            },
            (["audio", "video"], False),
        ),
        ({"id": "whisper-1"}, None),
        ({"id": "x", "type": "embedding"}, None),
    ],
)
def test_model_abilities_come_from_what_the_provider_reports(
    raw: dict[str, Any], expected: tuple[list[str], bool] | None
) -> None:
    found = describe_model(raw)
    assert (found and (found.inputs, found.creates_images)) == expected


def test_error_text_reads_every_common_format() -> None:
    assert "limiting" in error_text("X", 429, b"")
    assert error_text("X", 500, b'[{"error": {"message": "down"}}]').endswith("error 500. down")
    assert error_text("X", 404, b'{"detail": "nope"}').endswith("nope")
    assert error_text("X", 502, b"<html>").endswith("<html>")


async def test_removed_provider_model_is_reported(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def models(_id: str) -> list[ProviderModel]:
        return []

    monkeypatch.setattr(providers, "list_models", models)
    with pytest.raises(ProviderError, match="no longer offered"):
        await providers.find_model("p", "gone")


def test_macos_tools_used_for_conversion_exist() -> None:
    for tool in ("/usr/bin/sips", "/usr/bin/afconvert", "/usr/bin/textutil"):
        assert shutil.which(tool), tool
