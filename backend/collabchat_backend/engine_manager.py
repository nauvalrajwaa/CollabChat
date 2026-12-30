"""Dual inference engine orchestrator (llama.cpp & vLLM) on Colab VMs."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import posixpath
import shlex
import time
from typing import Any

from collabchat_backend.colab_bridge import ColabBridgeError, colab_bridge
from collabchat_backend.config import settings
from collabchat_backend.db import db
from collabchat_backend.event_bus import event_bus, utc_now_iso
from collabchat_backend.schemas import (
    EngineStatus,
    GpuTelemetry,
    IdlePolicyRequest,
    LoadModelRequest,
)
from collabchat_backend.ssh_tunnel import SshTunnelManager

logger = logging.getLogger(__name__)


def build_llama_server_command(
    model_path: str,
    *,
    binary_path: str = "/content/bin/llama-cpp/llama-server",
    host: str = "127.0.0.1",
    port: int = 8080,
    context_length: int = 8192,
    gpu_layers: int = -1,
    flash_attention: bool = True,
    kv_cache_quant: str = "q8_0",
    mmproj_path: str | None = None,
    alias: str | None = None,
    extra_args: list[str] | None = None,
) -> list[str]:
    """Build exact llama-server CLI arguments."""
    ngl = 999 if gpu_layers == -1 else int(gpu_layers)
    cmd: list[str] = [
        binary_path,
        "--model",
        model_path,
        "--host",
        host,
        "--port",
        str(port),
        "--ctx-size",
        str(context_length),
        "--n-gpu-layers",
        str(ngl),
    ]
    if flash_attention:
        cmd.extend(["--flash-attn", "on"])
    if kv_cache_quant:
        cmd.extend(["--cache-type-k", kv_cache_quant, "--cache-type-v", kv_cache_quant])
    cmd.extend(["--jinja", "--reasoning-format", "deepseek", "--metrics"])
    if mmproj_path:
        cmd.extend(["--mmproj", mmproj_path])
    if alias:
        cmd.extend(["--alias", alias])
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def build_llama_bootstrap_script(
    drive_bin_dir: str = "/content/drive/MyDrive/CollabChat/bin/llama-cpp",
) -> str:
    """Build remote bootstrap script that restores or installs CUDA llama-server."""
    quoted_drive_dir = shlex.quote(drive_bin_dir)
    return f"""#!/usr/bin/env bash
set -euo pipefail

LOCAL_BIN_DIR="/content/bin/llama-cpp"
DRIVE_BIN_DIR={quoted_drive_dir}
mkdir -p "$LOCAL_BIN_DIR"

export LD_LIBRARY_PATH="$LOCAL_BIN_DIR:${{LD_LIBRARY_PATH:-}}"

if [[ -x "$LOCAL_BIN_DIR/llama-server" ]] && "$LOCAL_BIN_DIR/llama-server" --version >/dev/null 2>&1; then
  echo "LLAMA_READY_LOCAL"
  exit 0
fi

if [[ -x "$DRIVE_BIN_DIR/llama-server" ]]; then
  echo "Restoring cached llama.cpp binary from Google Drive..."
  cp -a "$DRIVE_BIN_DIR/." "$LOCAL_BIN_DIR/"
  chmod +x "$LOCAL_BIN_DIR/llama-server" || true
  if "$LOCAL_BIN_DIR/llama-server" --version >/dev/null 2>&1; then
    echo "LLAMA_READY_FROM_DRIVE"
    exit 0
  fi
fi

echo "Fetching latest llama.cpp Ubuntu CUDA release from GitHub..."
ARCHIVE_URL=$(python3 - <<'PY'
import json, urllib.request
req = urllib.request.Request(
    "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest",
    headers={{"User-Agent": "CollabChat"}},
)
with urllib.request.urlopen(req, timeout=20) as r:
    data = json.loads(r.read().decode("utf-8"))
assets = data.get("assets", [])
picked = ""
for a in assets:
    name = a.get("name", "").lower()
    if "ubuntu" in name and "x64" in name and "cuda" in name and name.endswith(".tar.gz"):
        picked = a.get("browser_download_url", "")
        break
if not picked:
    for a in assets:
        name = a.get("name", "").lower()
        if "ubuntu" in name and "x64" in name and name.endswith(".tar.gz"):
            picked = a.get("browser_download_url", "")
            break
print(picked)
PY
)

BINARY_OK=0
if [[ -n "$ARCHIVE_URL" ]]; then
  echo "Downloading $ARCHIVE_URL..."
  rm -rf /tmp/llama-release && mkdir -p /tmp/llama-release
  curl -fL "$ARCHIVE_URL" -o /tmp/llama-release/llama.tar.gz
  tar -xzf /tmp/llama-release/llama.tar.gz -C /tmp/llama-release
  FOUND_BIN=$(find /tmp/llama-release -type f -name "llama-server" | head -n 1 || true)
  if [[ -n "$FOUND_BIN" ]]; then
    BIN_PARENT=$(dirname "$FOUND_BIN")
    cp -a "$BIN_PARENT/." "$LOCAL_BIN_DIR/"
    chmod +x "$LOCAL_BIN_DIR/llama-server"
    if "$LOCAL_BIN_DIR/llama-server" --version >/dev/null 2>&1; then
      BINARY_OK=1
    fi
  fi
fi

if [[ "$BINARY_OK" -eq 0 ]]; then
  echo "Prebuilt binary incompatible or missing; compiling llama.cpp with GGML_CUDA=ON..."
  rm -rf /tmp/llama-src
  git clone --depth 1 https://github.com/ggml-org/llama.cpp /tmp/llama-src
  cmake -S /tmp/llama-src -B /tmp/llama-src/build -DGGML_CUDA=ON -DLLAMA_BUILD_SERVER=ON -DCMAKE_CUDA_ARCHITECTURES="75;80;89;90"
  cmake --build /tmp/llama-src/build --target llama-server -j"$(nproc)"
  cp -a /tmp/llama-src/build/bin/* "$LOCAL_BIN_DIR/"
  chmod +x "$LOCAL_BIN_DIR/llama-server"
fi

"$LOCAL_BIN_DIR/llama-server" --version

if [[ -d "/content/drive/MyDrive" ]]; then
  echo "Caching llama.cpp binary to Google Drive..."
  mkdir -p "$DRIVE_BIN_DIR"
  cp -a "$LOCAL_BIN_DIR/." "$DRIVE_BIN_DIR/" || true
fi
echo "LLAMA_READY_INSTALLED"
"""


def build_vllm_server_command(
    model_path: str,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    gpu_memory_utilization: float = 0.90,
    max_model_len: int = 8192,
    quantization: str | None = None,
    enable_auto_tool_choice: bool = False,
    reasoning_parser: str | None = None,
    served_model_name: str | None = None,
    extra_args: list[str] | None = None,
) -> list[str]:
    """Build exact vLLM OpenAI API server command arguments."""
    cmd: list[str] = [
        "python3",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model_path,
        "--host",
        host,
        "--port",
        str(port),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--max-model-len",
        str(max_model_len),
    ]
    if quantization:
        cmd.extend(["--quantization", quantization])
    if enable_auto_tool_choice:
        cmd.append("--enable-auto-tool-choice")
    if reasoning_parser:
        cmd.extend(["--reasoning-parser", reasoning_parser])
    if served_model_name:
        cmd.extend(["--served-model-name", served_model_name])
    if extra_args:
        cmd.extend(extra_args)
    return cmd


class EngineManager:
    """Manages Colab VM allocation, model staging, engine launch, SSH tunnel, and idle watchdog."""

    def __init__(self) -> None:
        self.status = EngineStatus(
            state="idle",
            tunnel_local_port=settings.tunnel_local_port,
            remote_port=settings.remote_engine_port,
            idle_timeout_min=settings.default_idle_timeout_min,
        )
        self.tunnel = SshTunnelManager(
            local_port=settings.tunnel_local_port,
            remote_port=settings.remote_engine_port,
            should_keep_alive=lambda: self.status.state == "running",
            on_status_change=self._on_tunnel_status_change,
        )
        self._load_task: asyncio.Task[None] | None = None
        self._log_tail_task: asyncio.Task[None] | None = None
        self._idle_watchdog_task: asyncio.Task[None] | None = None
        self._last_activity_mono: float = time.monotonic()

    def _on_tunnel_status_change(self, connected: bool) -> None:
        self.status.tunnel_connected = connected
        self._emit_status()

    def _emit_status(self) -> None:
        event_bus.publish("engine_status", self.status.model_dump())

    def _set_state(self, state: Any, message: str = "", error: str | None = None) -> None:
        self.status.state = state
        self.status.progress_message = message
        self.status.error_message = error
        self._emit_status()

    def touch_activity(self) -> None:
        """Reset idle timer when chat or OpenAI proxy handles a request."""
        self._last_activity_mono = time.monotonic()
        self.status.last_activity_at = utc_now_iso()

    async def start_watchdog(self) -> None:
        """Start background auto-idle shutdown watchdog loop."""
        app_cfg = await db.get_settings()
        self.status.idle_timeout_min = app_cfg.idle_timeout_min
        self.status.stop_vm_on_idle = app_cfg.stop_vm_on_idle
        if self._idle_watchdog_task is None or self._idle_watchdog_task.done():
            self._idle_watchdog_task = asyncio.create_task(self._idle_watchdog_loop())

    async def stop_watchdog(self) -> None:
        if self._idle_watchdog_task is not None:
            self._idle_watchdog_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._idle_watchdog_task
            self._idle_watchdog_task = None

    async def _idle_watchdog_loop(self) -> None:
        while True:
            await asyncio.sleep(60)
            if self.status.state != "running" or self.status.idle_timeout_min <= 0:
                continue
            idle_sec = time.monotonic() - self._last_activity_mono
            if idle_sec >= self.status.idle_timeout_min * 60:
                event_bus.add_log(
                    "warn",
                    "watchdog",
                    f"Engine idle for {int(idle_sec // 60)}m (limit {self.status.idle_timeout_min}m). Shutting down to save Compute Units.",
                )
                await self.unload_model(stop_vm=self.status.stop_vm_on_idle)

    async def set_idle_policy(self, req: IdlePolicyRequest) -> EngineStatus:
        self.status.idle_timeout_min = req.idle_timeout_min
        self.status.stop_vm_on_idle = req.stop_vm_on_idle
        self._emit_status()
        return self.status

    async def load_model(self, req: LoadModelRequest) -> EngineStatus:
        """Begin asynchronous model loading onto a Colab GPU VM."""
        if self._load_task is not None and not self._load_task.done():
            self._load_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._load_task

        await self._stop_running_engine_only()

        model_name = req.model_path or req.hf_filename or req.hf_repo_id or "model"
        model_id = req.drive_model_id or req.hf_repo_id or model_name
        if req.drive_model_id:
            record = await db.get_drive_model(req.drive_model_id)
            if record is not None:
                model_name = record.name
                model_id = record.id

        self.status = EngineStatus(
            state="provisioning",
            engine=req.engine,
            session_name=req.session_name,
            gpu=req.gpu,
            model_id=model_id,
            model_name=model_name,
            model_path=req.model_path,
            storage_mode=req.storage_mode,
            tunnel_connected=False,
            tunnel_local_port=settings.tunnel_local_port,
            remote_port=settings.remote_engine_port,
            context_length=req.context_length,
            gpu_layers=req.gpu_layers,
            flash_attention=req.flash_attention,
            kv_cache_quant=req.kv_cache_quant,
            idle_timeout_min=self.status.idle_timeout_min,
            stop_vm_on_idle=self.status.stop_vm_on_idle,
            progress_message="Preparing Colab VM session...",
        )
        self._emit_status()
        self._load_task = asyncio.create_task(self._run_load_pipeline(req))
        return self.status

    async def _run_load_pipeline(self, req: LoadModelRequest) -> None:
        try:
            session_name = await self._ensure_session(req)
            self.status.session_name = session_name

            drive_model = (
                await db.get_drive_model(req.drive_model_id) if req.drive_model_id else None
            )
            source_path = req.model_path or (drive_model.drive_path if drive_model else None)
            mmproj_path = req.mmproj_path or (drive_model.mmproj_path if drive_model else None)
            drive_required_for_model = req.model_source == "drive" or bool(
                source_path and source_path.startswith(settings.drive_mount_path)
            )
            needs_drive = drive_required_for_model or req.engine == "llama.cpp"

            if needs_drive and req.auto_mount_drive:
                self._set_state("mounting_drive", f"Mounting Google Drive on '{session_name}'...")
                mount_res = await colab_bridge.mount_drive(
                    session_name, path=settings.drive_mount_path
                )
                if mount_res.status == "consent_required":
                    self._set_state(
                        "mounting_drive",
                        "Waiting for 1-click Google Drive consent in UI...",
                    )
                    mounted_ok = await colab_bridge.wait_for_mount_completion(
                        session_name, timeout_sec=300.0
                    )
                    if not mounted_ok:
                        if drive_required_for_model:
                            raise ColabBridgeError("Google Drive mount consent was not completed.")
                        event_bus.add_log(
                            "warn",
                            "drive",
                            "Continuing Hugging Face load without Drive binary cache.",
                        )
                elif mount_res.status == "error":
                    if drive_required_for_model:
                        raise ColabBridgeError(mount_res.message)
                    event_bus.add_log(
                        "warn",
                        "drive",
                        f"Skipping optional Drive mount ({mount_res.message}).",
                    )

            # Resolve model path on VM (stage to NVMe or download from HF if needed)
            self._set_state("staging", "Preparing model files & inference engine...")
            resolved_model_path, resolved_mmproj_path = await self._prepare_model_on_vm(
                session_name, req, source_path, mmproj_path
            )
            self.status.model_path = resolved_model_path

            # Bootstrap engine runtime
            if req.engine == "llama.cpp":
                await self._bootstrap_llama_cpp(session_name)
                cmd = build_llama_server_command(
                    resolved_model_path,
                    host="127.0.0.1",
                    port=settings.remote_engine_port,
                    context_length=req.context_length,
                    gpu_layers=req.gpu_layers,
                    flash_attention=req.flash_attention,
                    kv_cache_quant=req.kv_cache_quant,
                    mmproj_path=resolved_mmproj_path,
                    alias=self.status.model_name,
                    extra_args=req.extra_args,
                )
                env_prefix = "LD_LIBRARY_PATH=/content/bin/llama-cpp:${LD_LIBRARY_PATH:-} "
            else:
                await self._bootstrap_vllm(session_name)
                reasoning_parser = None
                if any(
                    k in (self.status.model_name or "").lower()
                    for k in ("qwen3", "deepseek", "qwq", "r1")
                ):
                    reasoning_parser = "deepseek_r1"
                cmd = build_vllm_server_command(
                    resolved_model_path,
                    host="127.0.0.1",
                    port=settings.remote_engine_port,
                    gpu_memory_utilization=req.gpu_memory_utilization,
                    max_model_len=req.max_model_len,
                    quantization=req.quantization,
                    reasoning_parser=reasoning_parser,
                    served_model_name=self.status.model_name,
                    extra_args=req.extra_args,
                )
                hf_token = await db.get_hf_token()
                env_prefix = f"HF_TOKEN={shlex.quote(hf_token)} " if hf_token else ""

            self._set_state("starting", f"Starting {req.engine} server on '{session_name}'...")
            await self._launch_remote_server(session_name, env_prefix, cmd)

            # Start background log tailer & wait for remote server health
            self._log_tail_task = asyncio.create_task(self._tail_remote_logs(session_name))
            await self._wait_remote_health(session_name, timeout_sec=360.0)

            self._set_state("starting", "Opening encrypted SSH tunnel...")
            tunnel_ok = await self.tunnel.start(
                session_name,
                local_port=settings.tunnel_local_port,
                remote_port=settings.remote_engine_port,
            )
            if not tunnel_ok:
                raise ColabBridgeError("Failed to establish local SSH tunnel to Colab VM.")

            # Verify /v1/models through the SSH tunnel
            healthy = False
            for _ in range(15):
                if await self.tunnel.probe_remote_health(timeout=3.0):
                    healthy = True
                    break
                await asyncio.sleep(1.0)
            if not healthy:
                raise ColabBridgeError(
                    "SSH tunnel opened, but inference server did not answer on /v1/models."
                )

            self.status.tunnel_connected = True
            self.status.started_at = utc_now_iso()
            self.touch_activity()
            self._set_state(
                "running", f"{req.engine} ready on 127.0.0.1:{settings.tunnel_local_port}"
            )
            event_bus.add_log(
                "info",
                "engine",
                f"Model '{self.status.model_name}' running on {session_name} ({req.engine}).",
            )
        except asyncio.CancelledError:
            self._set_state("idle", "Model loading cancelled.")
            raise
        except Exception as exc:
            logger.exception("Engine load failed")
            event_bus.add_log("error", "engine", f"Failed to load model: {exc}")
            self._set_state("error", "Model load failed", error=str(exc))

    async def _ensure_session(self, req: LoadModelRequest) -> str:
        listed = await colab_bridge.list_sessions()
        if req.session_name:
            found = next((s for s in listed.sessions if s.name == req.session_name), None)
            if found is not None:
                self.status.gpu = found.accelerator
                return found.name
            if not req.auto_create_session:
                raise ColabBridgeError(f"Colab session '{req.session_name}' does not exist.")
            created = await colab_bridge.create_session(
                name=req.session_name, gpu=req.gpu, high_mem=req.high_mem
            )
            self.status.gpu = created.accelerator
            return created.name

        # Reuse matching GPU session if already active
        matching = next((s for s in listed.sessions if s.accelerator == req.gpu), None)
        if matching is not None:
            self.status.gpu = matching.accelerator
            return matching.name

        if not req.auto_create_session:
            raise ColabBridgeError("No matching active Colab session found.")

        self._set_state("provisioning", f"Allocating Colab {req.gpu} VM...")
        created = await colab_bridge.create_session(gpu=req.gpu, high_mem=req.high_mem)
        self.status.gpu = created.accelerator
        return created.name

    async def _prepare_model_on_vm(
        self,
        session_name: str,
        req: LoadModelRequest,
        source_path: str | None,
        mmproj_path: str | None,
    ) -> tuple[str, str | None]:
        if req.model_source == "huggingface":
            if not req.hf_repo_id:
                raise ColabBridgeError("hf_repo_id is required when model_source='huggingface'.")
            if req.engine == "vllm" and not req.hf_filename:
                return req.hf_repo_id, None

            hf_token = await db.get_hf_token()
            target_dir = f"/content/models/{req.hf_repo_id.replace('/', '--')}"
            filename = req.hf_filename or ""
            py_code = f"""
import os, subprocess, sys
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
try:
    import huggingface_hub, hf_transfer
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "hf_transfer"])
from huggingface_hub import hf_hub_download, snapshot_download
os.makedirs({target_dir!r}, exist_ok=True)
token = {hf_token!r} or None
if {bool(filename)!r}:
    out = hf_hub_download(repo_id={req.hf_repo_id!r}, filename={filename!r}, local_dir={target_dir!r}, token=token)
else:
    out = snapshot_download(repo_id={req.hf_repo_id!r}, local_dir={target_dir!r}, token=token)
print("MODEL_PATH=" + out)
"""
            stdout, stderr, ok = await colab_bridge.execute_code(
                session_name, py_code, timeout=1800.0
            )
            if not ok:
                raise ColabBridgeError(f"Hugging Face download on VM failed: {stderr}")
            for line in stdout.splitlines():
                if line.startswith("MODEL_PATH="):
                    return line.split("=", 1)[1].strip(), mmproj_path
            raise ColabBridgeError("Could not determine downloaded model path on VM.")

        if not source_path:
            raise ColabBridgeError(
                "model_path or drive_model_id is required when model_source='drive'."
            )

        if req.storage_mode == "direct_drive" or not source_path.startswith(
            settings.drive_mount_path
        ):
            return source_path, mmproj_path

        # Stage model (and shards / mmproj) from Google Drive to fast local NVMe (/content/models)
        event_bus.add_log(
            "info", "staging", f"Staging {source_path} to VM NVMe (/content/models)..."
        )
        py_stage = f"""
import glob, os, re, shutil
src = {source_path!r}
mmproj_src = {mmproj_path!r}
dst_root = "/content/models"
os.makedirs(dst_root, exist_ok=True)

def copy_file(s, d):
    os.makedirs(os.path.dirname(d), exist_ok=True)
    if os.path.exists(d) and os.path.getsize(d) == os.path.getsize(s):
        return d
    shutil.copy2(s, d)
    return d

rel = os.path.relpath(src, "/content/drive/MyDrive") if src.startswith("/content/drive/MyDrive") else os.path.basename(src)
dst = os.path.join(dst_root, rel)

if os.path.isdir(src):
    if not os.path.exists(dst):
        shutil.copytree(src, dst)
    else:
        for root, _, files in os.walk(src):
            for f in files:
                sf = os.path.join(root, f)
                df = os.path.join(dst, os.path.relpath(sf, src))
                copy_file(sf, df)
else:
    m = re.match(r"^(.+)-(\\d{{5}})-of-(\\d{{5}})\\.gguf$", os.path.basename(src), re.I)
    if m:
        prefix = m.group(1)
        src_dir = os.path.dirname(src)
        dst_dir = os.path.dirname(dst)
        for shard in sorted(glob.glob(os.path.join(src_dir, f"{{prefix}}-*-of-*.gguf"))):
            copy_file(shard, os.path.join(dst_dir, os.path.basename(shard)))
    else:
        copy_file(src, dst)

mm_dst = None
if mmproj_src and os.path.exists(mmproj_src):
    mm_rel = os.path.relpath(mmproj_src, "/content/drive/MyDrive") if mmproj_src.startswith("/content/drive/MyDrive") else os.path.basename(mmproj_src)
    mm_dst = copy_file(mmproj_src, os.path.join(dst_root, mm_rel))

print("STAGED_MODEL=" + dst)
if mm_dst:
    print("STAGED_MMPROJ=" + mm_dst)
"""
        stdout, stderr, ok = await colab_bridge.execute_code(session_name, py_stage, timeout=1800.0)
        if not ok:
            raise ColabBridgeError(f"NVMe staging failed: {stderr}")

        staged_model = source_path
        staged_mmproj = mmproj_path
        for line in stdout.splitlines():
            if line.startswith("STAGED_MODEL="):
                staged_model = line.split("=", 1)[1].strip()
            elif line.startswith("STAGED_MMPROJ="):
                staged_mmproj = line.split("=", 1)[1].strip()
        return staged_model, staged_mmproj

    async def _bootstrap_llama_cpp(self, session_name: str) -> None:
        script = build_llama_bootstrap_script(
            posixpath.join(settings.drive_bin_full_path, "llama-cpp")
        )
        py_code = (
            "import subprocess, pathlib\n"
            f"p = pathlib.Path('/tmp/bootstrap_llama.sh')\n"
            f"p.write_text({script!r})\n"
            "p.chmod(0o755)\n"
            "res = subprocess.run(['bash', str(p)], text=True, capture_output=True)\n"
            "print(res.stdout)\n"
            "if res.returncode != 0:\n"
            "    raise RuntimeError(res.stderr or 'llama.cpp bootstrap failed')\n"
        )
        stdout, stderr, ok = await colab_bridge.execute_code(session_name, py_code, timeout=900.0)
        if stdout.strip():
            for line in stdout.strip().splitlines()[-8:]:
                event_bus.add_log("info", "llama.cpp", line)
        if not ok:
            raise ColabBridgeError(f"llama.cpp bootstrap failed: {stderr}")

    async def _bootstrap_vllm(self, session_name: str) -> None:
        py_code = """
import importlib.util, subprocess, sys
if importlib.util.find_spec("vllm") is None:
    print("Installing vLLM on Colab VM...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "vllm"])
print("VLLM_READY")
"""
        stdout, stderr, ok = await colab_bridge.execute_code(session_name, py_code, timeout=900.0)
        if stdout.strip():
            event_bus.add_log("info", "vllm", stdout.strip().splitlines()[-1])
        if not ok:
            raise ColabBridgeError(f"vLLM install failed: {stderr}")

    async def _launch_remote_server(
        self, session_name: str, env_prefix: str, cmd: list[str]
    ) -> None:
        quoted_cmd = " ".join(shlex.quote(arg) for arg in cmd)
        bash_cmd = (
            "pkill -f '/content/bin/llama-cpp/llama-server' >/dev/null 2>&1 || true; "
            "pkill -f 'vllm.entrypoints.openai.api_server' >/dev/null 2>&1 || true; "
            "rm -f /tmp/collabchat_engine.log /tmp/collabchat_engine.pid; "
            f"{env_prefix}nohup {quoted_cmd} > /tmp/collabchat_engine.log 2>&1 < /dev/null & "
            "echo $! > /tmp/collabchat_engine.pid; "
            "sleep 1; cat /tmp/collabchat_engine.pid"
        )
        py_code = (
            "import subprocess\n"
            f"out = subprocess.check_output(['bash', '-lc', {bash_cmd!r}], text=True)\n"
            "print('PID=' + out.strip())\n"
        )
        stdout, stderr, ok = await colab_bridge.execute_code(session_name, py_code, timeout=30.0)
        if not ok:
            raise ColabBridgeError(f"Failed launching remote inference server: {stderr}")
        event_bus.add_log("info", "engine", f"Remote process started ({stdout.strip()})")

    async def _tail_remote_logs(self, session_name: str) -> None:
        offset = 0
        while self.status.state in ("starting", "running"):
            py_code = f"""
import os
p = "/tmp/collabchat_engine.log"
if os.path.exists(p):
    with open(p, "r", errors="replace") as f:
        f.seek({offset})
        chunk = f.read(16384)
        new_off = f.tell()
    print(f"OFFSET={{new_off}}")
    print(chunk, end="")
"""
            try:
                stdout, _, ok = await colab_bridge.execute_code(session_name, py_code, timeout=15.0)
                if ok and stdout:
                    lines = stdout.splitlines()
                    if lines and lines[0].startswith("OFFSET="):
                        offset = int(lines[0].split("=", 1)[1])
                        for log_line in lines[1:]:
                            if log_line.strip():
                                event_bus.add_log("info", self.status.engine or "engine", log_line)
            except Exception:
                pass
            await asyncio.sleep(3.0)

    async def _wait_remote_health(self, session_name: str, timeout_sec: float = 300.0) -> None:
        deadline = time.monotonic() + timeout_sec
        port = settings.remote_engine_port
        while time.monotonic() < deadline:
            py_code = f"""
import os, urllib.request
pid_alive = False
if os.path.exists("/tmp/collabchat_engine.pid"):
    pid = open("/tmp/collabchat_engine.pid").read().strip()
    pid_alive = bool(pid and os.path.exists(f"/proc/{{pid}}"))
healthy = False
for path in ("/v1/models", "/health"):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{{path}}", timeout=2) as r:
            if r.status == 200:
                healthy = True
                break
    except Exception:
        pass
print(f"ALIVE={{pid_alive}} HEALTHY={{healthy}}")
"""
            stdout, _, ok = await colab_bridge.execute_code(session_name, py_code, timeout=15.0)
            if ok:
                if "HEALTHY=True" in stdout:
                    return
                if "ALIVE=False" in stdout:
                    tail_out, _, _ = await colab_bridge.execute_code(
                        session_name,
                        "import pathlib; p=pathlib.Path('/tmp/collabchat_engine.log'); print(p.read_text(errors='replace')[-2000:] if p.exists() else '')",
                        timeout=15.0,
                    )
                    raise ColabBridgeError(
                        f"Inference server exited unexpectedly:\n{tail_out.strip()}"
                    )
            await asyncio.sleep(2.5)
        raise ColabBridgeError(
            f"Timed out waiting for remote engine health after {int(timeout_sec)}s."
        )

    async def _stop_running_engine_only(self) -> None:
        if self._log_tail_task is not None:
            self._log_tail_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._log_tail_task
            self._log_tail_task = None

        await self.tunnel.stop()

        if self.status.session_name:
            kill_code = (
                "import os, signal, subprocess\n"
                "p = '/tmp/collabchat_engine.pid'\n"
                "if os.path.exists(p):\n"
                "    try:\n"
                "        os.kill(int(open(p).read().strip()), signal.SIGTERM)\n"
                "    except Exception:\n"
                "        pass\n"
                "subprocess.run(['bash', '-lc', 'pkill -f llama-server || pkill -f vllm.entrypoints.openai.api_server || true'])\n"
            )
            with contextlib.suppress(Exception):
                await colab_bridge.execute_code(self.status.session_name, kill_code, timeout=15.0)

    async def unload_model(self, stop_vm: bool = False) -> EngineStatus:
        """Stop local tunnel + remote inference server, and optionally terminate Colab VM."""
        if self._load_task is not None and not self._load_task.done():
            self._load_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._load_task

        target_session = self.status.session_name
        await self._stop_running_engine_only()

        if stop_vm and target_session:
            with contextlib.suppress(Exception):
                await colab_bridge.stop_session(target_session)

        self.status = EngineStatus(
            state="idle",
            tunnel_local_port=settings.tunnel_local_port,
            remote_port=settings.remote_engine_port,
            idle_timeout_min=self.status.idle_timeout_min,
            stop_vm_on_idle=self.status.stop_vm_on_idle,
            progress_message="Idle",
        )
        self._emit_status()
        event_bus.add_log("info", "engine", "Engine unloaded.")
        return self.status

    async def reconnect_tunnel(self) -> bool:
        """Reconnect SSH tunnel without restarting the remote inference server."""
        if not self.status.session_name:
            return False
        ok = await self.tunnel.reconnect()
        self.status.tunnel_connected = ok
        self._emit_status()
        return ok

    async def get_gpu_telemetry(self, session_name: str | None = None) -> GpuTelemetry:
        """Sample live nvidia-smi, system RAM, and disk/Drive free space from the active VM."""
        sampled_at = utc_now_iso()
        target = session_name or self.status.session_name
        if not target:
            listed = await colab_bridge.list_sessions()
            if listed.sessions:
                target = listed.sessions[0].name

        if not target:
            return GpuTelemetry(available=False, sampled_at=sampled_at)

        py_code = f"""
import json, os, shutil, subprocess
data = {{
    "available": False,
    "gpu_name": "CPU Only",
    "vram_used_mb": 0.0,
    "vram_total_mb": 0.0,
    "gpu_util_pct": 0.0,
    "temp_c": 0.0,
    "power_w": 0.0,
    "power_limit_w": 0.0,
    "ram_used_gb": 0.0,
    "ram_total_gb": 0.0,
    "disk_free_gb": 0.0,
    "drive_free_gb": None,
}}
try:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        stderr=subprocess.DEVNULL,
    ).strip()
    if out:
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        def _f(v):
            try:
                return float(v)
            except Exception:
                return 0.0
        data["available"] = True
        data["gpu_name"] = parts[0]
        data["vram_used_mb"] = _f(parts[1])
        data["vram_total_mb"] = _f(parts[2])
        data["gpu_util_pct"] = _f(parts[3])
        data["temp_c"] = _f(parts[4])
        data["power_w"] = _f(parts[5])
        data["power_limit_w"] = _f(parts[6])
except Exception:
    pass

try:
    mem = {{}}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            mem[k] = float(v.strip().split()[0]) / (1024.0 * 1024.0)
    total_gb = mem.get("MemTotal", 0.0)
    avail_gb = mem.get("MemAvailable", 0.0)
    data["ram_total_gb"] = round(total_gb, 2)
    data["ram_used_gb"] = round(max(0.0, total_gb - avail_gb), 2)
except Exception:
    pass

try:
    du = shutil.disk_usage("/content")
    data["disk_free_gb"] = round(du.free / (1024.0 ** 3), 2)
except Exception:
    pass

drive_root = {settings.drive_mount_path!r} + "/MyDrive"
if os.path.isdir(drive_root):
    try:
        ddu = shutil.disk_usage(drive_root)
        data["drive_free_gb"] = round(ddu.free / (1024.0 ** 3), 2)
    except Exception:
        pass

print(json.dumps(data))
"""
        stdout, _, ok = await colab_bridge.execute_code(target, py_code, timeout=15.0)
        if not ok or not stdout.strip():
            return GpuTelemetry(available=False, session_name=target, sampled_at=sampled_at)

        try:
            payload = json.loads(stdout.strip().splitlines()[-1])
        except ValueError:
            return GpuTelemetry(available=False, session_name=target, sampled_at=sampled_at)

        return GpuTelemetry(
            available=bool(payload.get("available", False)),
            session_name=target,
            gpu_name=str(payload.get("gpu_name", "No GPU attached")),
            vram_used_mb=float(payload.get("vram_used_mb", 0.0)),
            vram_total_mb=float(payload.get("vram_total_mb", 0.0)),
            gpu_util_pct=float(payload.get("gpu_util_pct", 0.0)),
            temp_c=float(payload.get("temp_c", 0.0)),
            power_w=float(payload.get("power_w", 0.0)),
            power_limit_w=float(payload.get("power_limit_w", 0.0)),
            ram_used_gb=float(payload.get("ram_used_gb", 0.0)),
            ram_total_gb=float(payload.get("ram_total_gb", 0.0)),
            disk_free_gb=float(payload.get("disk_free_gb", 0.0)),
            drive_free_gb=payload.get("drive_free_gb"),
            sampled_at=sampled_at,
        )


engine_manager = EngineManager()
