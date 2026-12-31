"""Remote job tests: the generated VM scripts really run, in local subprocesses."""

from __future__ import annotations

import asyncio
import hashlib
import json
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Any

import pytest

from collabchat_backend import remote_jobs
from collabchat_backend.colab_bridge import ColabBridgeError
from collabchat_backend.llama_release import pick_cuda_builds

# macOS has no /proc, so liveness comes from ps here; everything else runs unmodified.
_PS_ALIVE = """
def cc_alive(pid):
    import subprocess
    out = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True)
    return bool(out.stdout.strip()) and not out.stdout.strip().startswith("Z")
"""


class LocalVm:
    """Stands in for the notebook kernel by running each snippet in its own Python process."""

    def __init__(self) -> None:
        self.calls = 0

    async def execute_code(
        self, _session: str, code: str, timeout: float = 30.0
    ) -> tuple[str, str, bool]:
        self.calls += 1
        code = code.replace(
            remote_jobs.PROCESS_HELPERS, remote_jobs.PROCESS_HELPERS + _PS_ALIVE
        ).replace("['python3',", f"[{sys.executable!r},")
        proc = await asyncio.to_thread(
            subprocess.run,
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return proc.stdout, proc.stderr, proc.returncode == 0


@pytest.fixture
def vm(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> LocalVm:
    fake = LocalVm()
    monkeypatch.setattr(remote_jobs, "colab_bridge", fake)
    monkeypatch.setattr(remote_jobs, "JOB_DIR", str(tmp_path / "jobs"))
    return fake


def _run(script: str) -> tuple[dict, str]:
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    events = [json.loads(x) for x in proc.stdout.splitlines() if x.startswith("{")]
    return events[-1], proc.stderr


async def test_job_reports_progress_env_and_result(vm: LocalVm) -> None:
    script = remote_jobs.job_script(
        """
def main():
    emit("progress", phase="x", done=1, total=2, pct=50.0, speed_mbps=1.0)
    emit("done", token=os.environ["HF_TOKEN"])
run(main)
""",
        {},
    )
    seen: list[dict] = []

    async def on_progress(event: dict) -> None:
        seen.append(event)

    result = await remote_jobs.run_remote_job(
        "s", script, on_progress, env={"HF_TOKEN": "quote'\"$x"}, poll_sec=0.05
    )
    assert result["token"] == "quote'\"$x"
    assert [e["pct"] for e in seen] == [50.0]


async def test_job_error_and_early_death_are_reported(vm: LocalVm) -> None:
    failing = remote_jobs.job_script("def main():\n    raise ValueError('boom')\nrun(main)\n", {})
    with pytest.raises(ColabBridgeError, match="ValueError: boom"):
        await remote_jobs.run_remote_job("s", failing, poll_sec=0.05)
    with pytest.raises(ColabBridgeError, match="last words"):
        await remote_jobs.run_remote_job(
            "s", "import os\nprint('last words', flush=True)\nos._exit(3)\n", poll_sec=0.05
        )


async def test_cancelling_a_job_kills_it_and_removes_partial_files(
    vm: LocalVm, tmp_path: Path
) -> None:
    src, dst = tmp_path / "src.bin", tmp_path / "out" / "dst.bin"
    src.write_bytes(b"x" * 1000)
    script = remote_jobs.job_script(
        """
def main():
    copy_file(CFG["src"], CFG["dst"], lambda n: (emit("progress", phase="p"), time.sleep(60)))
run(main)
""",
        {"src": str(src), "dst": str(dst)},
    )
    started = asyncio.Event()

    async def on_progress(_event: dict) -> None:
        started.set()

    task = asyncio.create_task(remote_jobs.run_remote_job("s", script, on_progress, poll_sec=0.05))
    await asyncio.wait_for(started.wait(), 20)
    assert (tmp_path / "out" / "dst.bin.part").exists()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert list((tmp_path / "out").iterdir()) == []
    assert list((tmp_path / "jobs").iterdir()) == []


def test_stage_copies_every_shard_and_projector(tmp_path: Path) -> None:
    drive = tmp_path / "drive"
    repo = drive / "models" / "a--b"
    repo.mkdir(parents=True)
    for i in (1, 2):
        (repo / f"m-Q4-0000{i}-of-00002.gguf").write_bytes(b"s" * i)
    (repo / "m-Q8-00001-of-00002.gguf").write_bytes(b"other quant")
    (repo / "mmproj.gguf").write_bytes(b"mm")
    first = str(repo / "m-Q4-00001-of-00002.gguf")

    event, err = _run(
        remote_jobs.stage_script(first, str(repo / "mmproj.gguf"), str(drive), str(tmp_path / "vm"))
    )
    assert event["type"] == "done", err
    out = Path(event["path"]).parent
    assert sorted(p.name for p in out.iterdir()) == [
        "m-Q4-00001-of-00002.gguf",
        "m-Q4-00002-of-00002.gguf",
        "mmproj.gguf",
    ]
    assert Path(event["mmproj"]).read_bytes() == b"mm"

    (repo / "m-Q4-00002-of-00002.gguf").unlink()
    event, _ = _run(remote_jobs.stage_script(first, None, str(drive), str(tmp_path / "vm2")))
    assert event["type"] == "error" and "1 of 2 shards" in event["error"]


_FAKE_HF = """
import sys, types, os, time
FILES = {files!r}
hub = types.ModuleType("huggingface_hub")
class HfApi:
    def __init__(self, token=None): pass
    def model_info(self, repo, files_metadata):
        ns = types.SimpleNamespace
        return ns(siblings=[ns(rfilename=k, size=v) for k, v in FILES.items()])
def hf_hub_download(repo, name, local_dir, token=None):
    p = os.path.join(local_dir, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "wb").write(b"z" * FILES[name])
    return p
hub.HfApi, hub.hf_hub_download = HfApi, hf_hub_download
sys.modules["huggingface_hub"] = hub
"""


@pytest.mark.parametrize("via_scratch", [True, False])
def test_download_fetches_only_the_chosen_quant(tmp_path: Path, via_scratch: bool) -> None:
    files = {
        "Q4/m-Q4-00001-of-00002.gguf": 10,
        "Q4/m-Q4-00002-of-00002.gguf": 20,
        "m-Q8.gguf": 99,
        "mmproj.gguf": 5,
    }
    dest, scratch = tmp_path / "dest", tmp_path / "scratch"
    script = _FAKE_HF.format(files=files) + remote_jobs.download_script(
        [("a/b", ["Q4/m-Q4-00001-of-00002.gguf", "mmproj.gguf"])],
        str(dest),
        str(scratch) if via_scratch else None,
    )
    event, err = _run(script)
    assert event["type"] == "done", err
    assert event["bytes"] == 35
    assert event["path"] == str(dest / "Q4/m-Q4-00001-of-00002.gguf")
    got = {str(p.relative_to(dest)): p.stat().st_size for p in dest.rglob("*") if p.is_file()}
    assert got == {k: v for k, v in files.items() if k != "m-Q8.gguf"}


def _llama_archive(folder: Path, name: str, server: str) -> Path:
    payload = folder / "llama-b1"
    payload.mkdir(parents=True)
    exe = payload / "llama-server"
    exe.write_text(server)
    exe.chmod(0o755)
    archive = folder / name
    with tarfile.open(archive, "w:gz") as t:
        t.add(payload, arcname="llama-b1")
    return archive


@pytest.mark.parametrize("sees_gpu", [True, False])
def test_llama_install_requires_a_visible_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sees_gpu: bool
) -> None:
    tools = tmp_path / "tools"
    tools.mkdir()
    smi = tools / "nvidia-smi"
    smi.write_text("#!/bin/sh\necho 'Driver Version: 580.1  CUDA Version: 13.0'\n")
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tools}:/usr/bin:/bin")
    device = "  CUDA0: Tesla T4 (15 GB)" if sees_gpu else "Available devices:"
    name = "llama-b1-bin-ubuntu-cuda-12.8-x64.tar.gz"
    archive = _llama_archive(tmp_path / "rel", name, f"#!/bin/sh\necho '{device}'\n")
    drive = tmp_path / "drive"
    before = drive / "app" / "bin" / "llama-cpp"
    before.mkdir(parents=True)
    # Not a usable archive, so it has to be replaced.
    (before / "llama-old.tar.gz").write_bytes(b"")
    asset = {"name": name, "url": archive.as_uri(), "size": archive.stat().st_size}
    # Left by an earlier install: it lists the GPU, but nothing says that it suits the driver.
    old = tmp_path / "bin" / "llama-server"
    old.parent.mkdir()
    old.write_text("#!/bin/sh\necho '  CUDA0: old build'\n")
    old.chmod(0o755)
    newer = {"name": "llama-too-new", "url": "file:///missing", "size": 1}

    event, err = _run(
        remote_jobs.llama_install_script(
            [
                {"cuda": [12, 8], "server": asset, "runtime": None},
                # The driver reports 13.0: same major version, still too new.
                {"cuda": [13, 5], "server": newer, "runtime": None},
            ],
            bin_dir=str(tmp_path / "bin"),
            ld_library_path=str(tmp_path / "bin"),
            drive_cache=str(drive / "app" / "engines"),
            old_drive_cache=str(drive / "app" / "bin" / "llama-cpp"),
            drive_root=str(drive),
            app_folder=str(drive / "app"),
        )
    )
    # Moved from where the first versions of the app kept it.
    assert not (drive / "app" / "bin").exists()
    if sees_gpu:
        assert event["type"] == "done", err
        assert [p.name for p in (drive / "app" / "engines").iterdir()] == [name]
        assert "engines" in (drive / "app" / "README.txt").read_text()
        build = json.loads((tmp_path / "bin" / "build.json").read_text())
        assert build == {"name": name.removesuffix(".tar.gz"), "cuda": [12, 8]}
        assert "Tesla T4" in event["devices"]
    else:
        assert event["type"] == "error" and "cannot see the GPU" in event["error"]
        assert [p.name for p in (drive / "app" / "engines").iterdir()] == ["llama-old.tar.gz"]


def test_pick_cuda_builds_ignores_runtime_only_and_cpu_archives() -> None:
    names = [
        "cudart-llama-b9-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "llama-b9-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "llama-b9-bin-ubuntu-x64.tar.gz",
        "llama-b9-bin-ubuntu-cuda-13.5-arm64.tar.gz",
        "llama-b9-bin-win-cuda-12.4-x64.zip",
    ]
    release = {"assets": [{"name": n, "browser_download_url": n, "size": 1} for n in names]}
    builds = pick_cuda_builds(release)
    assert [b["cuda"] for b in builds] == [[12, 8]]
    assert builds[0]["server"]["name"] == names[1]
    assert builds[0]["runtime"]["name"] == names[0]


async def test_start_is_repeated_when_the_connection_drops(
    vm: LocalVm, monkeypatch: pytest.MonkeyPatch
) -> None:
    real, attempts = vm.execute_code, []

    async def flaky(session: str, code: str, timeout: float = 30.0) -> tuple[str, str, bool]:
        attempts.append(code)
        if len(attempts) == 1:
            return "", "Connection was lost.", False
        return await real(session, code, timeout)

    async def no_wait(_sec: float) -> None:
        pass

    monkeypatch.setattr(vm, "execute_code", flaky)
    monkeypatch.setattr(remote_jobs.asyncio, "sleep", no_wait)
    assert await remote_jobs.start_process("s", "print('PID=1')") == "PID=1\n"
    assert len(attempts) == 2


def test_download_collects_files_of_several_repositories(tmp_path: Path) -> None:
    dest = tmp_path / "image--x"
    sizes = {"m.gguf": 4, "vae/v.safetensors": 5}
    script = _FAKE_HF.format(files=sizes) + remote_jobs.download_script(
        [("a/model", ["m.gguf"]), ("b/vae", ["vae/v.safetensors"])], str(dest)
    )
    event, err = _run(script)
    assert event["type"] == "done", err
    assert event["path"] == str(dest)
    assert (dest / "m.gguf").stat().st_size == 4
    assert (dest / "vae/v.safetensors").stat().st_size == 5


def test_image_engine_install_restores_links_and_checks_the_file(tmp_path: Path) -> None:
    archive = tmp_path / "sd-test.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("sd-server", '#!/bin/sh\ncat "$(dirname "$0")/lib.so.1"\n')
        z.writestr("lib.so.1.2", "library")
        link = zipfile.ZipInfo("lib.so.1")
        link.external_attr = 0o120777 << 16
        z.writestr(link, "lib.so.1.2")
    build = {
        "name": "sd-test-download.zip",
        "url": archive.as_uri(),
        "size": archive.stat().st_size,
        "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
    }
    bin_dir = tmp_path / "bin"

    def install(build: dict[str, Any]) -> dict[str, Any]:
        cfg = {"build": build, "bin_dir": str(bin_dir), "ld_library_path": ""}
        return _run(remote_jobs.job_script(remote_jobs._SD_BODY, cfg))[0]

    assert "damaged" in install({**build, "sha256": "0" * 64})["error"]
    assert install(build)["type"] == "done"
    assert (bin_dir / "lib.so.1").read_text() == "library"
    archive.unlink()
    assert install(build)["type"] == "done"  # already there, so nothing is downloaded


async def test_user_code_streams_output_and_returns_its_exit_code(
    vm: LocalVm, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(remote_jobs, "WORK_DIR", str(tmp_path))
    seen: list[str] = []
    code = "echo \"it's $((1+1))\"; pwd; printf 'no newline'; exit 7"
    result = await remote_jobs.run_user_code(
        "s", code, "bash", seen.append, timeout_sec=20, poll_sec=0.05
    )
    assert result == 7
    assert "".join(seen).splitlines() == ["it's 2", str(tmp_path.resolve()), "no newline"]
    assert list((tmp_path / "jobs").iterdir()) == []


async def test_user_code_is_stopped_at_its_time_limit(
    vm: LocalVm, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(remote_jobs, "WORK_DIR", str(tmp_path))
    code = "echo $$ > pid; sleep 60"
    with pytest.raises(ColabBridgeError, match="time limit"):
        await remote_jobs.run_user_code(
            "s", code, "bash", lambda _t: None, timeout_sec=1.5, poll_sec=0.05
        )
    pid = (tmp_path / "pid").read_text().strip()
    assert subprocess.run(["ps", "-p", pid], capture_output=True).returncode == 1
