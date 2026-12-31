"""Tests for the guards around user data, compute units, and the local API."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from collabchat_backend import colab_bridge as cb_mod
from collabchat_backend import drive_models as dm_mod
from collabchat_backend import engine_manager as em_mod
from collabchat_backend import main as main_mod
from collabchat_backend.colab_bridge import ColabBridge, ColabBridgeError
from collabchat_backend.config import settings
from collabchat_backend.db import Database, db
from collabchat_backend.drive_models import DriveModelManager
from collabchat_backend.engine_manager import EngineManager
from collabchat_backend.event_bus import event_bus
from collabchat_backend.openai_proxy import StandaloneOpenAIServer
from collabchat_backend.schemas import (
    ColabSessionInfo,
    DownloadJob,
    DriveDownloadRequest,
    HubFileOption,
    HubModelSummary,
    HubRepoDetail,
    LoadModelRequest,
    MountDriveResponse,
    SessionsListResponse,
)
from collabchat_backend.ssh_tunnel import pick_free_port


def _session(name: str, gpu: str = "T4", orphan: bool = False) -> ColabSessionInfo:
    return ColabSessionInfo(
        name=name,
        endpoint=f"ep-{name}",
        accelerator=gpu,
        variant="GPU",
        machine_shape="STANDARD",
        is_orphan=orphan,
        drive_mounted=True,
    )


class FakeBridge:
    """Records what would happen to Colab VMs."""

    def __init__(self, sessions: list[ColabSessionInfo], flush_ok: bool = True) -> None:
        self.sessions = sessions
        self.flush_ok = flush_ok
        self.events: list[str] = []

    async def list_sessions(self) -> SessionsListResponse:
        return SessionsListResponse(sessions=self.sessions)

    async def allocate_session(self, name: str | None = None, gpu: str = "T4", **_: Any):
        created = _session(name or "collabchat-new", gpu)
        self.sessions.append(created)
        self.events.append(f"create {created.name}")
        return created

    async def mount_drive(self, name: str, **_: Any) -> MountDriveResponse:
        return MountDriveResponse(status="mounted", session_name=name, mount_path="/d", message="")

    async def flush_drive(self, name: str, timeout_sec: float = 0) -> bool:
        self.events.append(f"flush {name}")
        return self.flush_ok

    async def stop_session(self, name: str, **_: Any) -> bool:
        self.events.append(f"stop {name}")
        self.sessions = [s for s in self.sessions if s.name != name]
        return True

    async def cancel_session_consents(self, _name: str) -> None:
        return None

    async def execute_code(self, *_: Any, **__: Any) -> tuple[str, str, bool]:
        return "DRIVE_SCAN_JSON=[]\n", "", True

    def is_any_drive_mounted(self) -> bool:
        return True


@pytest.fixture
async def temp_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Database:
    monkeypatch.setattr(db, "db_path", tmp_path / "data" / "t.sqlite3")
    await db.init()
    return db


# --- Local API ---------------------------------------------------------


async def test_event_stream_survives_idle_periods(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main_mod, "_SSE_KEEPALIVE_SEC", 0.02)
    stream = (await main_mod.sse_events()).body_iterator
    assert "engine_status" in await anext(stream)
    for _ in range(3):
        assert await anext(stream) == ": keepalive\n\n"
    event_bus.publish("ping", {"n": 1})
    assert '"n": 1' in await anext(stream)
    await stream.aclose()
    assert not event_bus._subscribers


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ({}, 200),
        ({"Origin": "app://collabchat"}, 200),
        ({"Origin": "https://evil.example"}, 403),
        ({"Origin": "null"}, 403),
        ({"Host": "evil.example"}, 400),
    ],
)
async def test_websites_cannot_use_the_local_api(headers: dict[str, str], status: int) -> None:
    transport = httpx.ASGITransport(app=main_mod.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        resp = await client.delete("/api/engine/logs", headers=headers)
    assert resp.status_code == status


async def test_database_is_private_and_stale_downloads_are_closed(temp_db: Database) -> None:
    assert stat.S_IMODE(temp_db.db_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(temp_db.db_path.parent.stat().st_mode) == 0o700
    await temp_db.create_download_job(
        DownloadJob(
            id="j",
            repo_id="a/b",
            filename="f",
            target_drive_path="/p",
            session_name="s",
            status="downloading",
            created_at="t",
            updated_at="t",
        )
    )
    await temp_db.init()
    job = await temp_db.get_download_job("j")
    assert job is not None and job.status == "failed"


# --- Drive data --------------------------------------------------------


async def test_stop_session_flushes_drive_before_deleting_the_vm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = ColabBridge()
    order: list[str] = []
    record = SimpleNamespace(name="s1", endpoint="ep-1")
    store = SimpleNamespace(
        get=lambda n: record if n == "s1" else None, list=lambda: {"s1": record}, remove=lambda _: 0
    )

    class _Client:
        def __init__(self, *_: Any, **__: Any) -> None: ...

        def unassign(self, *_: Any, **__: Any) -> None:
            order.append("unassign")

    async def flush(name: str, timeout_sec: float) -> bool:
        order.append(f"flush {name}")
        return True

    monkeypatch.setattr(cb_mod.colab_state, "_store", store)
    monkeypatch.setattr(cb_mod.colab_state, "_history", SimpleNamespace(log_event=lambda *_: None))
    monkeypatch.setattr(cb_mod, "Client", _Client)
    monkeypatch.setattr(
        bridge, "_load_credentials_non_interactive", lambda: (SimpleNamespace(), None)
    )
    monkeypatch.setattr(bridge, "flush_drive", flush)
    assert await bridge.stop_session("s1")
    assert order == ["flush s1", "unassign"]


def _patch_downloads(monkeypatch: pytest.MonkeyPatch, bridge: FakeBridge, job: Any) -> None:
    async def detail(_repo: str) -> HubRepoDetail:
        return HubRepoDetail(
            summary=HubModelSummary(repo_id="a/b", name="b", author="a"),
            files=[
                HubFileOption(filename="m-Q2_K.gguf", quantization="Q2_K", size_bytes=1),
                HubFileOption(filename="m-Q4_K_M.gguf", quantization="Q4_K_M", size_bytes=2),
            ],
            safetensors_total_bytes=0,
        )

    monkeypatch.setattr(dm_mod, "colab_bridge", bridge)
    monkeypatch.setattr(dm_mod.hf_hub, "get_repo_detail", detail)
    monkeypatch.setattr(dm_mod, "run_remote_job", job)


@pytest.mark.parametrize("flush_ok", [True, False])
async def test_download_keeps_the_vm_until_drive_has_the_file(
    temp_db: Database, monkeypatch: pytest.MonkeyPatch, flush_ok: bool
) -> None:
    async def job(*_: Any, **__: Any) -> dict[str, Any]:
        return {"bytes": 2}

    bridge = FakeBridge([], flush_ok=flush_ok)
    _patch_downloads(monkeypatch, bridge, job)
    manager = DriveModelManager()
    # A quick download without a file name must choose one Q4 file, not the whole repository.
    started = await manager.start_download_to_drive(
        DriveDownloadRequest(repo_id="a/b", engine_hint="vllm")
    )
    assert started.filename == "m-Q4_K_M.gguf"
    await asyncio.gather(*manager._download_tasks.values())

    done = await temp_db.get_download_job(started.id)
    assert done is not None and done.status == "completed"
    expected = ["create collabchat-dl", "flush collabchat-dl"]
    assert bridge.events == expected + (["stop collabchat-dl"] if flush_ok else [])
    assert ("left running" in done.message) is not flush_ok


async def test_cancelled_download_stops_its_vm(
    temp_db: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    running = asyncio.Event()

    async def job(*_: Any, **__: Any) -> dict[str, Any]:
        running.set()
        await asyncio.sleep(60)
        return {}

    bridge = FakeBridge([])
    _patch_downloads(monkeypatch, bridge, job)
    manager = DriveModelManager()
    started = await manager.start_download_to_drive(DriveDownloadRequest(repo_id="a/b"))
    await asyncio.wait_for(running.wait(), 5)
    await manager.cancel_all()
    done = await temp_db.get_download_job(started.id)
    assert done is not None and done.status == "cancelled"
    assert bridge.events[-1] == "stop collabchat-dl"


async def test_drive_scan_without_result_keeps_the_known_models(
    temp_db: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    bridge = FakeBridge([_session("collabchat-a")])

    async def empty(*_: Any, **__: Any) -> tuple[str, str, bool]:
        return "", "", True

    monkeypatch.setattr(bridge, "execute_code", empty)
    monkeypatch.setattr(dm_mod, "colab_bridge", bridge)
    with pytest.raises(ColabBridgeError, match="returned nothing"):
        await DriveModelManager().sync_from_drive()


async def test_download_uses_a_vm_that_already_has_drive(
    temp_db: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new VM would make Google ask for approval again."""

    async def job(*_: Any, **__: Any) -> dict[str, Any]:
        return {"bytes": 2}

    bridge = FakeBridge([_session("collabchat-gpu")])
    _patch_downloads(monkeypatch, bridge, job)
    manager = DriveModelManager()
    started = await manager.start_download_to_drive(DriveDownloadRequest(repo_id="a/b"))
    await asyncio.gather(*manager._download_tasks.values())
    done = await temp_db.get_download_job(started.id)
    assert done is not None and done.session_name == "collabchat-gpu"
    assert bridge.events == []


async def test_image_model_on_drive_is_one_entry_and_only_when_complete(
    temp_db: Database, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def local_vm(_name: str, code: str, **_: Any) -> tuple[str, str, bool]:
        run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        return run.stdout, run.stderr, run.returncode == 0

    async def paths() -> tuple[str, str]:
        return str(tmp_path), str(tmp_path)

    whole, partial = (
        m.model_copy(update={"parts": [p.model_copy(update={"size_bytes": 3}) for p in m.parts]})
        for m in dm_mod.IMAGE_MODELS[:2]
    )
    for model in (whole, partial):
        for part in model.parts if model is whole else model.parts[:2]:
            file = tmp_path / f"image--{model.id}" / part.filename
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b"abc")
    (tmp_path / "a--b").mkdir()
    (tmp_path / "a--b" / "chat-Q4_K_M.gguf").write_bytes(b"abc")

    bridge = FakeBridge([_session("collabchat-a")])
    monkeypatch.setattr(bridge, "execute_code", local_vm, raising=False)
    monkeypatch.setattr(bridge, "is_any_drive_mounted", lambda: True, raising=False)
    monkeypatch.setattr(dm_mod, "colab_bridge", bridge)
    monkeypatch.setattr(dm_mod, "IMAGE_MODELS", (whole, partial))
    monkeypatch.setattr(DriveModelManager, "_drive_paths", staticmethod(paths))
    found = (await DriveModelManager().sync_from_drive()).models
    assert {(m.name, m.repo_id, m.engine_hint, m.size_bytes) for m in found} == {
        (whole.name, f"image:{whole.id}", "sd.cpp", 9),
        ("chat-Q4_K_M", "a/b", "llama.cpp", 3),
    }


# --- Compute units -----------------------------------------------------


async def test_cancelled_allocation_does_not_leave_a_vm(monkeypatch: pytest.MonkeyPatch) -> None:
    bridge = ColabBridge()
    stopped: list[str] = []
    gate = asyncio.Event()

    async def create(**_: Any) -> ColabSessionInfo:
        await gate.wait()
        return _session("late")

    async def stop(name: str) -> bool:
        stopped.append(name)
        return True

    monkeypatch.setattr(bridge, "create_session", create)
    monkeypatch.setattr(bridge, "stop_session", stop)
    task = asyncio.create_task(bridge.allocate_session(gpu="A100"))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    gate.set()
    await asyncio.gather(*bridge._background)
    assert stopped == ["late"]


@pytest.mark.parametrize("state", ["idle", "error"])
async def test_watchdog_stops_forgotten_vms_but_not_the_users_own(
    temp_db: Database, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    bridge = FakeBridge(
        [_session("collabchat-x"), _session("my-notebook"), _session("collabchat-o", orphan=True)]
    )
    monkeypatch.setattr(em_mod, "colab_bridge", bridge)
    manager = EngineManager()
    manager.status.state = state  # type: ignore[assignment]
    manager.status.session_name = "collabchat-x" if state == "error" else None
    await manager._check_idle()
    assert bridge.events == []
    manager._last_activity_mono = time.monotonic() - 3600
    await manager._check_idle()
    assert bridge.events == ["stop collabchat-x"]


async def test_switching_gpu_releases_the_previous_vm(
    temp_db: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    bridge = FakeBridge([_session("collabchat-x", "A100")])
    monkeypatch.setattr(em_mod, "colab_bridge", bridge)
    manager = EngineManager()
    manager._previous_session = "collabchat-x"
    await manager._release_other_gpu(LoadModelRequest(gpu="A100"))
    assert bridge.events == []
    manager._previous_session = "collabchat-x"
    await manager._release_other_gpu(LoadModelRequest(gpu="T4"))
    assert bridge.events == ["stop collabchat-x"]


def test_engine_port_avoids_colabs_own_server() -> None:
    command = em_mod.build_llama_server_command("/m.gguf")
    assert command[command.index("--port") + 1] == str(settings.remote_engine_port) != "8080"


async def test_openai_server_keeps_the_main_servers_log_level() -> None:
    logger = logging.getLogger("uvicorn")
    before = logger.level
    logger.setLevel(logging.INFO)
    server = StandaloneOpenAIServer()
    try:
        await server.start(port=pick_free_port(12340))
        assert logger.level == logging.INFO
    finally:
        await server.stop()
        logger.setLevel(before)


async def test_backend_exits_when_the_desktop_app_is_gone(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[tuple[int, int]] = []
    monkeypatch.setattr(main_mod.os, "kill", lambda pid, sig: sent.append((pid, sig)))
    alive = asyncio.create_task(main_mod._exit_with_parent(os.getppid(), poll_sec=0.01))
    await asyncio.sleep(0.05)
    assert not sent and not alive.done()
    alive.cancel()
    await main_mod._exit_with_parent(-1)
    assert sent == [(os.getpid(), signal.SIGTERM)]


async def test_warm_up_sends_a_request_and_survives_a_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []

    def reply(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(500)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        em_mod.httpx,
        "AsyncClient",
        lambda **kw: real_client(transport=httpx.MockTransport(reply), **kw),
    )
    await EngineManager()._warm_up(4321)
    assert seen == ["http://127.0.0.1:4321/v1/chat/completions"]
    assert "Warm-up did not finish" in event_bus.get_logs(limit=1)[-1].message


async def test_old_database_gains_the_vision_file_column(tmp_path: Path) -> None:
    database = Database(tmp_path / "old.sqlite3")
    await database.init()
    async with database._connect() as conn:
        await conn.execute("ALTER TABLE download_jobs DROP COLUMN mmproj_filename")
        await conn.commit()
    await database.init()
    job = DownloadJob(
        id="1",
        repo_id="a/b",
        filename="m.gguf",
        mmproj_filename="mmproj-F16.gguf",
        target_drive_path="/d/m.gguf",
        session_name="s",
        status="failed",
        created_at="2026-12-30T00:00:00Z",
        updated_at="2026-12-30T00:00:00Z",
    )
    await database.create_download_job(job)
    stored = await database.get_download_job("1")
    assert stored is not None and stored.mmproj_filename == "mmproj-F16.gguf"


@pytest.mark.parametrize("status", [502, 503, 504])
async def test_no_free_gpu_is_explained_and_names_the_gpu(
    temp_db: Database, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    def assign(*_: Any, **__: Any) -> None:
        response = SimpleNamespace(status_code=status)
        raise cb_mod.ColabRequestError("POST https://colab.example/assign", None, response)

    bridge = ColabBridge()
    monkeypatch.setattr(bridge, "_load_credentials_non_interactive", lambda: (object(), None))
    monkeypatch.setattr(cb_mod, "AuthorizedSession", lambda _creds: None)
    monkeypatch.setattr(cb_mod, "Client", lambda *_, **__: SimpleNamespace(assign=assign))
    monkeypatch.setattr(cb_mod, "colab_state", SimpleNamespace(settings_store=None))

    async def no_sessions() -> SessionsListResponse:
        return SessionsListResponse(sessions=[])

    monkeypatch.setattr(bridge, "list_sessions", no_sessions)
    monkeypatch.setattr(em_mod, "colab_bridge", bridge)
    manager = EngineManager()
    await manager.load_model(LoadModelRequest(gpu="G4", drive_model_id=None, hf_repo_id="org/m"))
    assert manager._load_task is not None
    await manager._load_task
    assert (manager.status.state, manager.status.unavailable_gpu) == ("error", "G4")
    assert "G4" in (manager.status.error_message or "")
    assert "https://" not in (manager.status.error_message or "")
