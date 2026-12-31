"""Keeping a VM's prepared GPU code in Drive, run for real in temporary folders."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest

from collabchat_backend.colab_bridge import ColabBridgeError, colab_bridge
from collabchat_backend.engine_manager import EngineManager
from collabchat_backend.gpu_code import Places, gpu_code_script
from collabchat_backend.schemas import AppSettingsModel
from tests.test_remote_jobs import _run


class Vm:
    """One VM: its own disk, and the Drive that all of them share."""

    def __init__(self, root: Path, drive: Path, build: str = "llama-b1") -> None:
        self.code = root / "code"
        engine = root / "bin"
        engine.mkdir(parents=True)
        (engine / "build.json").write_text(json.dumps({"name": build, "cuda": [12, 8]}))
        self.places = Places(str(engine), str(self.code), str(drive), str(drive / "CollabChat"))

    def prepare(self, *names: str) -> None:
        for name in names:
            path = self.code / name[0] / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)

    def run(self, step: str) -> dict:
        event, err = _run(gpu_code_script(step, self.places))
        assert event["type"] == "done", err
        return event


@pytest.fixture
def drive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    smi = tmp_path / "tools" / "nvidia-smi"
    smi.parent.mkdir()
    smi.write_text("#!/bin/sh\necho 'Tesla T4, 580.82.07'\n")
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{smi.parent}:{os.environ['PATH']}")
    folder = tmp_path / "MyDrive"
    folder.mkdir()
    return folder


def test_a_new_vm_gets_the_code_of_an_earlier_one(tmp_path: Path, drive: Path) -> None:
    first = Vm(tmp_path / "a", drive)
    assert first.run("restore")["source"] == "nothing saved"
    first.prepare("a1", "b2")
    assert first.run("save")["saved"] is True
    saved = drive / "CollabChat" / "gpu-code" / "T4" / "llama-b1_driver-580.82.07.tar.gz"
    assert saved.exists() and (drive / "CollabChat" / "README.txt").exists()
    assert first.run("save")["saved"] is False

    second = Vm(tmp_path / "b", drive)
    assert second.run("check") == {"type": "done", "prepared": False, "drive": True}
    assert second.run("restore")["source"] == "drive"
    assert (second.code / "a" / "a1").read_text() == "a1"
    assert second.run("save")["saved"] is False
    second.prepare("c3")
    assert second.run("save")["saved"] is True
    assert second.run("restore")["source"] == "vm"


def test_a_new_engine_build_starts_from_the_code_of_the_last_one(
    tmp_path: Path, drive: Path
) -> None:
    old, new = Vm(tmp_path / "a", drive), Vm(tmp_path / "b", drive, build="llama-b2")
    old.prepare("a1")
    old.run("save")
    assert new.run("restore")["source"] == "drive"
    new.prepare("b2")
    assert new.run("save")["name"].startswith("llama-b2_")


def test_less_code_never_replaces_more(tmp_path: Path, drive: Path) -> None:
    rich, poor = Vm(tmp_path / "a", drive), Vm(tmp_path / "b", drive)
    rich.prepare("a1", "b2", "c3")
    rich.run("save")
    # This one made its own because Drive was connected too late.
    poor.prepare("a1")
    assert poor.run("save")["saved"] is False


def test_a_damaged_file_is_removed_and_made_again(tmp_path: Path, drive: Path) -> None:
    vm = Vm(tmp_path / "a", drive)
    saved = drive / "CollabChat" / "gpu-code" / "T4" / "llama-b1_driver-580.82.07.tar.gz"
    saved.parent.mkdir(parents=True)
    saved.write_bytes(b"not an archive")
    assert vm.run("restore")["source"] == "damaged"
    assert not saved.exists() and not vm.code.exists()
    vm.prepare("a1")
    assert vm.run("save")["saved"] is True


def test_only_the_latest_builds_are_kept(tmp_path: Path, drive: Path) -> None:
    for number in range(3):
        vm = Vm(tmp_path / str(number), drive, build=f"llama-b{number}")
        vm.prepare("a1")
        vm.run("save")
        saved = next((drive / "CollabChat/gpu-code/T4").glob(f"llama-b{number}_*"))
        os.utime(saved, (number, number))
    names = {p.name[:8] for p in (drive / "CollabChat/gpu-code/T4").iterdir()}
    # The newest by date when the third was written: itself and the second.
    assert names == {"llama-b1", "llama-b2"}


def test_without_drive_nothing_happens(tmp_path: Path, drive: Path) -> None:
    vm = Vm(tmp_path / "a", drive)
    vm.prepare("a1")
    drive.rmdir()
    assert vm.run("save")["saved"] is False
    assert not drive.exists()


async def test_a_failed_step_does_not_stop_the_load(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fail(*_args: object, **_kwargs: object) -> None:
        raise ColabBridgeError("no contact")

    monkeypatch.setattr("collabchat_backend.engine_manager.run_remote_job", fail)
    assert await EngineManager()._run_gpu_code_job("restore", "vm") == {}


async def test_unloading_ends_a_save_that_waits_for_the_user(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(colab_bridge, "is_mounting", lambda _name: True)

    async def never(*_args: object) -> bool:
        await asyncio.sleep(60)
        return False

    monkeypatch.setattr(colab_bridge, "wait_for_mount_completion", never)
    manager = EngineManager()
    manager._gpu_code_task = task = asyncio.create_task(manager._save_gpu_code_when_mounted("vm"))
    await asyncio.sleep(0.05)
    await asyncio.wait_for(manager._finish_gpu_code(), timeout=1)
    assert task.cancelled()


@pytest.mark.parametrize(("state", "saves"), [("running", ["vm"]), ("error", [])])
async def test_code_made_while_chatting_is_saved_on_unload(
    monkeypatch: pytest.MonkeyPatch, state: str, saves: list[str]
) -> None:
    manager = EngineManager()
    manager.status.state = state
    manager.status.engine = "llama.cpp"
    manager.status.session_name = "vm"
    order: list[str] = []

    async def kill(*_args: object, **_kwargs: object) -> tuple[str, str, bool]:
        order.append("engine stopped")
        return "", "", True

    async def save(session_name: str) -> None:
        order.append(session_name)

    monkeypatch.setattr(colab_bridge, "execute_code", kill)
    monkeypatch.setattr(manager, "_save_gpu_code", save)
    await manager._stop_running_engine_only()
    assert order == ["engine stopped", *saves]


@pytest.mark.parametrize(
    ("gpu", "enabled", "found", "asks"),
    [
        ("T4", True, {"prepared": False, "drive": False}, True),
        ("T4", True, {"prepared": True, "drive": False}, False),
        ("T4", True, {"prepared": False, "drive": True}, False),
        ("T4", True, {}, False),
        ("T4", False, {"prepared": False, "drive": False}, False),
        ("L4", True, {"prepared": False, "drive": False}, False),
    ],
)
async def test_drive_is_offered_only_where_it_saves_time(
    monkeypatch: pytest.MonkeyPatch, gpu: str, enabled: bool, found: dict, asks: bool
) -> None:
    manager = EngineManager()
    manager.status.gpu = gpu
    calls: list[bool] = []

    async def settings() -> AppSettingsModel:
        return AppSettingsModel(keep_gpu_code=enabled)

    async def check(*_args: object) -> dict:
        return found

    async def mount(_name: str, *, path: str, in_background: bool) -> None:
        calls.append(in_background)

    monkeypatch.setattr("collabchat_backend.engine_manager.db.get_settings", settings)
    monkeypatch.setattr(manager, "_run_gpu_code_job", check)
    monkeypatch.setattr(colab_bridge, "mount_drive", mount)
    await manager._offer_drive_for_gpu_code("vm")
    await asyncio.sleep(0)
    assert calls == ([True] if asks else [])
