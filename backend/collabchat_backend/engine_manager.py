"""Dual inference engine orchestrator (llama.cpp & vLLM) on Colab VMs."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import posixpath
import re
import time
from typing import Any, Literal

import httpx

from collabchat_backend.colab_bridge import ColabBridgeError, GpuUnavailableError, colab_bridge
from collabchat_backend.config import settings
from collabchat_backend.db import db
from collabchat_backend.event_bus import event_bus, utc_now_iso
from collabchat_backend.gpu_code import SLOW_GPUS, VM_FOLDER, Places, gpu_code_script
from collabchat_backend.image_models import (
    FOLDER_PREFIX,
    build_sd_server_command,
    get_image_model,
    image_note,
)
from collabchat_backend.llama_release import get_cuda_builds
from collabchat_backend.model_plan import vllm_tool_parser
from collabchat_backend.remote_jobs import (
    PROCESS_HELPERS,
    download_script,
    launch_code,
    llama_install_script,
    parse_last_json,
    run_remote_job,
    sd_install_script,
    stage_script,
    start_process,
    tail_code,
    vllm_install_script,
)
from collabchat_backend.schemas import (
    EngineStatus,
    EngineType,
    GpuTelemetry,
    IdlePolicyRequest,
    ImageModel,
    LoadModelRequest,
    MediaKind,
)
from collabchat_backend.ssh_tunnel import SshTunnelManager

logger = logging.getLogger(__name__)

_LLAMA_BIN_DIR = "/content/bin/llama-cpp"
_LLAMA_LIBRARY_PATH = f"{_LLAMA_BIN_DIR}:/usr/lib64-nvidia:/usr/local/cuda/lib64"
_SD_BIN_DIR = "/content/bin/stable-diffusion"
_SD_LIBRARY_PATH = f"{_SD_BIN_DIR}:/usr/lib64-nvidia:/usr/local/cuda/lib64"
# How long a load waits for an approval that would make it minutes shorter.
_DRIVE_GRACE_SEC = 30.0
# A save takes seconds; a VM that does not answer must not hold up an unload for longer.
_GPU_CODE_SAVE_SEC = 60.0
_VM_MODELS_DIR = "/content/models"
_ENGINE_LOG = "/tmp/collabchat_engine.log"
_ENGINE_PID = "/tmp/collabchat_engine.pid"
_ACTIVE_DOWNLOADS = ("queued", "provisioning", "mounting_drive", "downloading", "finalizing")
# States in which the kernel is unavailable, so sampling the VM would only queue up behind it.
_KERNEL_BUSY_STATES = ("provisioning", "mounting_drive")


def explain_engine_log(log: str, limit: int = 8) -> str:
    """Pick the lines of a dead engine's log that say why it died."""
    lines = [
        # llama.cpp starts every line with a "0.01.204.696 E " time stamp.
        re.sub(r"^[\d.]+ ([A-Z] )", r"\1", line.strip())
        for line in log.splitlines()
        if line.strip() and not re.search(r"\[0x[0-9a-f]+\]$", line)
    ]
    errors = [x for x in lines if re.search(r"^E |error|exception|failed|out of memory", x, re.I)]
    return "\n".join(re.sub(r"^E\s+", "", x) for x in (errors or lines)[-limit:])


def build_llama_server_command(
    model_path: str,
    *,
    binary_path: str = "/content/bin/llama-cpp/llama-server",
    host: str = "127.0.0.1",
    port: int = settings.remote_engine_port,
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


def build_vllm_server_command(
    model_path: str,
    *,
    host: str = "127.0.0.1",
    port: int = settings.remote_engine_port,
    gpu_memory_utilization: float = 0.90,
    max_model_len: int = 8192,
    quantization: str | None = None,
    tool_call_parser: str | None = None,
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
    if tool_call_parser:
        cmd.extend(["--enable-auto-tool-choice", "--tool-call-parser", tool_call_parser])
    if reasoning_parser:
        cmd.extend(["--reasoning-parser", reasoning_parser])
    if served_model_name:
        cmd.extend(["--served-model-name", served_model_name])
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def llama_inputs(modalities: dict[str, Any]) -> list[MediaKind]:
    """Media accepted by a llama-server, from the `modalities` it reports."""
    names: dict[str, MediaKind] = {"vision": "image", "audio": "audio", "video": "video"}
    return [kind for name, kind in names.items() if modalities.get(name)]


def config_inputs(config: dict[str, Any]) -> list[MediaKind]:
    """Media accepted by a transformers model (served by vLLM), from its config.json."""
    found: list[MediaKind] = []
    # Omni models keep these in a nested section.
    config = config.get("thinker_config") or config
    if config.get("vision_config"):
        found.append("image")
    if config.get("audio_config"):
        found.append("audio")
    if config.get("vision_config") and any(
        config.get(key) is not None for key in ("video_token_id", "video_token_index")
    ):
        found.append("video")
    return found


def _config_code(model: str) -> str:
    """Kernel code that prints the config.json of a model folder or Hugging Face repository."""
    return f"""
import json, os
cc_path = os.path.join({model!r}, "config.json")
if not os.path.exists(cc_path):
    from huggingface_hub import hf_hub_download
    cc_path = hf_hub_download({model!r}, "config.json")
with open(cc_path) as cc_f:
    print(json.dumps(json.load(cc_f)))
"""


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
            on_vm_lost=lambda: self._set_state(
                "error",
                "VM ended",
                error="Colab ended this VM (time limit or idle). Load the model again to continue.",
            ),
        )
        self._load_task: asyncio.Task[None] | None = None
        self._log_tail_task: asyncio.Task[None] | None = None
        self._drive_task: asyncio.Task[Any] | None = None
        self._gpu_code_task: asyncio.Task[None] | None = None
        self._saving_gpu_code = False
        self._idle_watchdog_task: asyncio.Task[None] | None = None
        self._last_activity_mono: float = time.monotonic()
        self._previous_session: str | None = None

    def _on_tunnel_status_change(self, connected: bool) -> None:
        self.status.tunnel_connected = connected
        self._emit_status()

    def _emit_status(self) -> None:
        event_bus.publish("engine_status", self.status.model_dump())

    def _set_state(self, state: Any, message: str = "", error: str | None = None) -> None:
        self.status.state = state
        self.status.progress_message = message
        self.status.progress_pct = None
        self.status.error_message = error
        self._emit_status()

    async def _on_job_progress(self, event: dict[str, Any]) -> None:
        phase = str(event.get("phase") or "working")
        speed = float(event.get("speed_mbps") or 0.0)
        self.status.progress_pct = float(event["pct"]) if event.get("total") else None
        self.status.progress_message = phase.capitalize() + (
            f" at {speed:.0f} MB/s" if speed >= 1 else ""
        )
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
            try:
                await self._check_idle()
            except Exception:
                # The guard protects the user's balance, so one failed check must not end it.
                logger.exception("Idle check failed")

    async def _check_idle(self) -> None:
        """Stop the engine, or VMs left without one, once the idle limit is reached."""
        limit_sec = self.status.idle_timeout_min * 60
        if limit_sec <= 0 or time.monotonic() - self._last_activity_mono < limit_sec:
            return
        if self.status.state in ("running", "error"):
            event_bus.add_log(
                "warn",
                "watchdog",
                f"Idle for {self.status.idle_timeout_min} min. Unloading to save compute units.",
            )
            downloading = self.status.session_name in await self._download_sessions()
            await self.unload_model(stop_vm=self.status.stop_vm_on_idle and not downloading)
        elif self.status.state == "idle" and self.status.stop_vm_on_idle:
            for name in await self._idle_app_sessions():
                event_bus.add_log("warn", "watchdog", f"Stopping unused VM '{name}'.")
                await colab_bridge.stop_session(name)

    @staticmethod
    async def _download_sessions() -> set[str]:
        """VMs that a download to Drive is using."""
        jobs = await db.list_download_jobs(50)
        return {j.session_name for j in jobs if j.status in _ACTIVE_DOWNLOADS}

    async def _idle_app_sessions(self) -> list[str]:
        """VMs this app created that no download is using; never the user's own notebooks."""
        listed = await colab_bridge.list_sessions()
        busy = await self._download_sessions()
        prefix = f"{settings.default_session_prefix}-"
        return [
            s.name
            for s in listed.sessions
            if not s.is_orphan and s.name.startswith(prefix) and s.name not in busy
        ]

    async def set_idle_policy(self, req: IdlePolicyRequest) -> EngineStatus:
        self.status.idle_timeout_min = req.idle_timeout_min
        self.status.stop_vm_on_idle = req.stop_vm_on_idle
        self._emit_status()
        return self.status

    async def cancel_load(self) -> None:
        """Cancel a load in progress and wait for its cleanup."""
        if self._load_task is not None and not self._load_task.done():
            self._load_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._load_task

    async def load_model(self, req: LoadModelRequest) -> EngineStatus:
        """Begin asynchronous model loading onto a Colab GPU VM."""
        await self.cancel_load()

        await self._stop_running_engine_only()

        model_name = req.hf_repo_id or "model"
        if req.model_path or req.hf_filename:
            file_name = posixpath.basename(req.model_path or req.hf_filename or "")
            model_name = re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", file_name)
        model_id = req.drive_model_id or req.hf_repo_id or model_name
        repo_id = req.hf_repo_id
        if image_model := get_image_model(req.hf_repo_id or ""):
            model_name = image_model.name
        if req.drive_model_id:
            record = await db.get_drive_model(req.drive_model_id)
            if record is not None:
                model_name = record.name
                model_id = record.id
                repo_id = record.repo_id or repo_id

        self._previous_session = self.status.session_name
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
            context_length=req.max_model_len if req.engine == "vllm" else req.context_length,
            gpu_layers=req.gpu_layers,
            flash_attention=req.flash_attention,
            kv_cache_quant=req.kv_cache_quant,
            image_note=image_note(repo_id),
            idle_timeout_min=self.status.idle_timeout_min,
            stop_vm_on_idle=self.status.stop_vm_on_idle,
            progress_message="Looking for a VM",
        )
        self._emit_status()
        self._load_task = asyncio.create_task(self._run_load_pipeline(req))
        return self.status

    async def _release_other_gpu(self, req: LoadModelRequest) -> None:
        """Stop the VM of the previous model when the new one runs elsewhere, so it stops billing."""
        previous, self._previous_session = self._previous_session, None
        if previous is None or req.session_name == previous:
            return
        listed = await colab_bridge.list_sessions()
        old = next((s for s in listed.sessions if s.name == previous), None)
        if old is None or (req.session_name is None and old.accelerator == req.gpu):
            return
        if previous in await self._idle_app_sessions():
            self._set_state("provisioning", f"Stopping the {old.accelerator} VM")
            await colab_bridge.stop_session(previous)

    async def _run_load_pipeline(self, req: LoadModelRequest) -> None:
        try:
            await self._release_other_gpu(req)
            session_name = await self._ensure_session(req)
            self.status.session_name = session_name

            drive_model = (
                await db.get_drive_model(req.drive_model_id) if req.drive_model_id else None
            )
            source_path = req.model_path or (drive_model.drive_path if drive_model else None)
            mmproj_path = req.mmproj_path or (drive_model.mmproj_path if drive_model else None)
            # Models from Hugging Face go straight to the VM, so they need no Drive permission.
            if req.model_source == "drive" and req.auto_mount_drive:
                self._set_state("mounting_drive", "Connecting Google Drive")
                mount_res = await colab_bridge.mount_drive(
                    session_name, path=settings.drive_mount_path
                )
                if mount_res.status == "consent_required":
                    self._set_state(
                        "mounting_drive",
                        "Waiting for your Google Drive approval",
                    )
                    mounted_ok = await colab_bridge.wait_for_mount_completion(
                        session_name, timeout_sec=300.0
                    )
                    if not mounted_ok:
                        raise ColabBridgeError("Google Drive access was not approved.")
                elif mount_res.status == "error":
                    raise ColabBridgeError(mount_res.message)

            elif req.engine == "llama.cpp" and req.auto_mount_drive:
                await self._offer_drive_for_gpu_code(session_name)

            # Resolve model path on VM (stage to NVMe or download from HF if needed)
            self._set_state("staging", "Preparing model files")
            resolved_model_path, resolved_mmproj_path = await self._prepare_model_on_vm(
                session_name, req, source_path, mmproj_path
            )
            self.status.model_path = resolved_model_path

            image_model = None
            # Bootstrap engine runtime
            if req.engine == "llama.cpp":
                await self._await_optional_drive(session_name)
                await self._bootstrap_llama_cpp(session_name)
                await self._restore_gpu_code(session_name)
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
                engine_env = {
                    "LD_LIBRARY_PATH": _LLAMA_LIBRARY_PATH,
                    # Keeps compiled GPU code for the next model on this VM; the default
                    # size limit is too small for all of it.
                    "CUDA_CACHE_PATH": VM_FOLDER,
                    "CUDA_CACHE_MAXSIZE": str(4 * 1024**3),
                }
            elif req.engine == "sd.cpp":
                image_model = self._requested_image_model(
                    req, drive_model.repo_id if drive_model else None
                )
                await self._bootstrap_sd_cpp(session_name)
                cmd = build_sd_server_command(
                    image_model,
                    resolved_model_path,
                    binary_path=posixpath.join(_SD_BIN_DIR, "sd-server"),
                    host="127.0.0.1",
                    port=settings.remote_engine_port,
                )
                engine_env = {"LD_LIBRARY_PATH": _SD_LIBRARY_PATH}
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
                    tool_call_parser=vllm_tool_parser(
                        f"{req.hf_repo_id or ''} {self.status.model_name or ''}"
                    ),
                    served_model_name=self.status.model_name,
                    extra_args=req.extra_args,
                )
                hf_token = await db.get_hf_token()
                engine_env = {"HF_TOKEN": hf_token} if hf_token else {}

            self._set_state("starting", "Loading the model into GPU memory")
            await self._launch_remote_server(session_name, engine_env, cmd)

            # Start background log tailer & wait for remote server health
            self._log_tail_task = asyncio.create_task(self._tail_remote_logs(session_name))
            await self._wait_remote_health(session_name, req.engine, timeout_sec=900.0)

            self._set_state("starting", "Connecting to this Mac")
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

            if req.engine != "vllm":
                self._set_state("starting", "Warming up the GPU")
                await self._warm_up(self.tunnel.local_port, req.engine)
            if image_model:
                self.status.creates_images = True
                self.status.inputs = ["image"] if image_model.can_edit else []
            else:
                await self._detect_inputs(session_name, req.engine, resolved_model_path)

            self.status.tunnel_connected = True
            self.status.tunnel_local_port = self.tunnel.local_port
            self.status.started_at = utc_now_iso()
            self.touch_activity()
            self._set_state("running", "Ready")
            event_bus.add_log(
                "info",
                "engine",
                f"Model '{self.status.model_name}' running on {session_name} ({req.engine}).",
            )
            if req.engine == "llama.cpp":
                self._gpu_code_task = asyncio.create_task(
                    self._save_gpu_code_when_mounted(session_name)
                )
        except asyncio.CancelledError:
            if self.status.session_name:
                await colab_bridge.cancel_session_consents(self.status.session_name)
            self._set_state("idle", "Cancelled")
            raise
        except GpuUnavailableError as exc:
            event_bus.add_log("error", "engine", f"Failed to load model: {exc}")
            self.status.unavailable_gpu = exc.gpu
            self._set_state("error", f"No {exc.gpu} available right now", error=str(exc))
        except Exception as exc:
            logger.exception("Engine load failed")
            event_bus.add_log("error", "engine", f"Failed to load model: {exc}")
            self._set_state("error", "Model load failed", error=str(exc))
            # Starts the idle countdown for a VM that is up but has no working engine.
            self.touch_activity()

    @staticmethod
    def _requested_image_model(req: LoadModelRequest, drive_repo_id: str | None) -> ImageModel:
        model = get_image_model(req.hf_repo_id or drive_repo_id or "")
        if model is None:
            raise ColabBridgeError("This image model is not known to CollabChat.")
        return model

    async def _detect_inputs(self, session_name: str, engine: EngineType, model_path: str) -> None:
        """Find out which media the engine accepts, so that the UI offers only those."""
        try:
            if engine == "llama.cpp":
                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await client.get(f"http://127.0.0.1:{self.tunnel.local_port}/props")
                    resp.raise_for_status()
                found = resp.json().get("modalities") or {}
                self.status.inputs = llama_inputs(found)
            else:
                stdout, _, ok = await colab_bridge.execute_code(
                    session_name, _config_code(model_path), timeout=60.0
                )
                self.status.inputs = config_inputs((parse_last_json(stdout) if ok else None) or {})
        except (httpx.HTTPError, ValueError) as exc:
            # Text still works, so this is not a failed load.
            event_bus.add_log("warn", "engine", f"Could not read what the model accepts: {exc!r}")

    async def _ensure_session(self, req: LoadModelRequest) -> str:
        listed = await colab_bridge.list_sessions()
        if req.session_name:
            found = next((s for s in listed.sessions if s.name == req.session_name), None)
            if found is not None:
                self.status.gpu = found.accelerator
                return found.name
            if not req.auto_create_session:
                raise ColabBridgeError(f"Colab session '{req.session_name}' does not exist.")
            created = await colab_bridge.allocate_session(
                name=req.session_name, gpu=req.gpu, high_mem=req.high_mem
            )
            self.status.gpu = created.accelerator
            return created.name

        # Reuse matching GPU session if already active
        matching = next(
            (s for s in listed.sessions if s.accelerator == req.gpu and not s.is_orphan), None
        )
        if matching is not None:
            self.status.gpu = matching.accelerator
            return matching.name

        if not req.auto_create_session:
            raise ColabBridgeError("No matching active Colab session found.")

        self._set_state("provisioning", f"Asking Google for {req.gpu}")
        created = await colab_bridge.allocate_session(gpu=req.gpu, high_mem=req.high_mem)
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
            wanted = [f for f in (req.hf_filename, req.hf_mmproj_filename) if f]
            sources = [(req.hf_repo_id, wanted)]
            folder = f"{_VM_MODELS_DIR}/{req.hf_repo_id.replace('/', '--')}"
            if req.engine == "sd.cpp":
                image_model = self._requested_image_model(req, None)
                sources = [(p.repo_id, [p.filename]) for p in image_model.parts]
                folder = f"{_VM_MODELS_DIR}/{FOLDER_PREFIX}{image_model.id}"
            result = await run_remote_job(
                session_name,
                download_script(sources, folder),
                self._on_job_progress,
                env={"HF_TOKEN": hf_token} if hf_token else None,
            )
            if req.hf_mmproj_filename:
                mmproj_path = posixpath.join(folder, req.hf_mmproj_filename)
            return str(result["path"]), mmproj_path

        if not source_path:
            raise ColabBridgeError(
                "model_path or drive_model_id is required when model_source='drive'."
            )
        if req.storage_mode == "direct_drive" or not source_path.startswith(
            settings.drive_mount_path
        ):
            return source_path, mmproj_path

        result = await run_remote_job(
            session_name,
            stage_script(
                source_path, mmproj_path, f"{settings.drive_mount_path}/MyDrive", _VM_MODELS_DIR
            ),
            self._on_job_progress,
        )
        return str(result["path"]), result.get("mmproj") or mmproj_path

    async def _bootstrap_llama_cpp(self, session_name: str) -> None:
        self._set_state("staging", "Preparing the inference engine")
        result = await run_remote_job(
            session_name,
            llama_install_script(
                await get_cuda_builds(),
                bin_dir=_LLAMA_BIN_DIR,
                ld_library_path=_LLAMA_LIBRARY_PATH,
            ),
            self._on_job_progress,
        )
        event_bus.add_log(
            "info", "llama.cpp", f"Engine {result.get('source')}: {result.get('devices')}"
        )

    async def _run_gpu_code_job(
        self, step: Literal["check", "restore", "save"], session_name: str
    ) -> dict[str, Any]:
        """Run one step; it only saves time, so a failure is logged and the load goes on."""
        try:
            return await run_remote_job(
                session_name, gpu_code_script(step, Places(bin_dir=_LLAMA_BIN_DIR))
            )
        except ColabBridgeError as exc:
            event_bus.add_log("warn", "gpu code", f"Could not {step} the GPU code: {exc}")
            return {}

    async def _offer_drive_for_gpu_code(self, session_name: str) -> None:
        """Ask for Drive while the model downloads, where that makes the start faster."""
        if self.status.gpu not in SLOW_GPUS or not (await db.get_settings()).keep_gpu_code:
            return
        if colab_bridge.is_mounting(session_name):
            return
        found = await self._run_gpu_code_job("check", session_name)
        if found and not found["prepared"] and not found["drive"]:
            self._drive_task = asyncio.create_task(
                colab_bridge.mount_drive(
                    session_name, path=settings.drive_mount_path, in_background=True
                )
            )

    async def _await_optional_drive(self, session_name: str) -> None:
        """Give the user a moment to approve Drive.

        This comes before the engine is installed, because the saved code fits the engine build
        that is on Drive, and not necessarily the latest one.
        """
        if colab_bridge.is_mounting(session_name):
            self._set_state("staging", "Waiting for your Google Drive approval")
            await colab_bridge.wait_for_mount_completion(session_name, _DRIVE_GRACE_SEC)

    async def _restore_gpu_code(self, session_name: str) -> None:
        if not (await db.get_settings()).keep_gpu_code:
            return
        result = await self._run_gpu_code_job("restore", session_name)
        event_bus.add_log("info", "gpu code", f"GPU code from: {result.get('source')}")

    async def _save_gpu_code_when_mounted(self, session_name: str) -> None:
        """Save after a load, also when the user approves Drive only now."""
        if colab_bridge.is_mounting(session_name):
            await colab_bridge.wait_for_mount_completion(session_name)
        await self._save_gpu_code(session_name)

    async def _save_gpu_code(self, session_name: str) -> None:
        """Keep what this VM prepared, if Drive is connected and has less of it."""
        if not (await db.get_settings()).keep_gpu_code:
            return
        self._saving_gpu_code = True
        try:
            result = await self._run_gpu_code_job("save", session_name)
        finally:
            self._saving_gpu_code = False
        if result.get("saved"):
            size_mb = result["bytes"] / 1e6
            event_bus.add_log("info", "gpu code", f"Saved {size_mb:.0f} MB of GPU code to Drive.")

    async def _finish_gpu_code(self) -> None:
        """Let a running save finish, and end one that still waits for the user."""
        task, self._gpu_code_task = self._gpu_code_task, None
        if task is None or task.done():
            return
        if self._saving_gpu_code:
            await asyncio.wait({task}, timeout=_GPU_CODE_SAVE_SEC)
        task.cancel()
        # Unlike `await task`, this never passes a failed save on to whoever unloads the model.
        await asyncio.wait({task})

    async def _bootstrap_sd_cpp(self, session_name: str) -> None:
        self._set_state("staging", "Preparing the image engine")
        await run_remote_job(
            session_name,
            sd_install_script(bin_dir=_SD_BIN_DIR, ld_library_path=_SD_LIBRARY_PATH),
            self._on_job_progress,
        )

    async def _bootstrap_vllm(self, session_name: str) -> None:
        self._set_state("staging", "Preparing the inference engine")
        await run_remote_job(session_name, vllm_install_script(), self._on_job_progress)

    async def _launch_remote_server(
        self, session_name: str, env: dict[str, str], cmd: list[str]
    ) -> None:
        code = launch_code(cmd, log_path=_ENGINE_LOG, pid_path=_ENGINE_PID, env=env)
        stdout = await start_process(session_name, code)
        event_bus.add_log("info", "engine", f"Remote process started ({stdout.strip()})")

    async def _tail_remote_logs(self, session_name: str) -> None:
        """Mirror the engine log locally and notice when a running engine dies."""
        offset = 0
        while self.status.state in ("starting", "running"):
            try:
                stdout, _, ok = await colab_bridge.execute_code(
                    session_name, tail_code(_ENGINE_LOG, _ENGINE_PID, offset), timeout=15.0
                )
                info = parse_last_json(stdout) if ok else None
            except Exception as exc:
                logger.debug("Log tail failed: %s", exc)
                info = None
            if info is not None:
                offset = info["offset"]
                for line in info["text"].splitlines():
                    if line.strip():
                        event_bus.add_log("info", self.status.engine or "engine", line)
                if not info["alive"] and self.status.state == "running":
                    self._set_state(
                        "error",
                        "Engine stopped",
                        error="The engine on the VM stopped (often out of GPU memory). "
                        "See the log, then load the model again.",
                    )
                    self.touch_activity()
                    return
            await asyncio.sleep(3.0 if self.status.state == "starting" else 10.0)

    async def _wait_remote_health(
        self, session_name: str, engine: EngineType, timeout_sec: float = 300.0
    ) -> None:
        deadline = time.monotonic() + timeout_sec
        # /v1/models answers before the weights are in; /health does not, but sd-server has none.
        paths = ("/v1/models",) if engine == "sd.cpp" else ("/health", "/v1/models")
        health_code = f"""{PROCESS_HELPERS}
import json, urllib.request
cc_pid = cc_read_pid({_ENGINE_PID!r})
cc_ok = False
try:
    for cc_path in {paths!r}:
        with urllib.request.urlopen(f"http://127.0.0.1:{settings.remote_engine_port}{{cc_path}}", timeout=3) as r:
            cc_ok = r.status == 200
        if not cc_ok:
            break
except OSError:
    cc_ok = False
cc_tail = ""
if not cc_ok and not (cc_pid and cc_alive(cc_pid)) and os.path.exists({_ENGINE_LOG!r}):
    cc_tail = open({_ENGINE_LOG!r}, errors="replace").read()[-20000:]
print(json.dumps({{"alive": bool(cc_pid and cc_alive(cc_pid)), "healthy": cc_ok, "tail": cc_tail}}))
"""
        while time.monotonic() < deadline:
            stdout, _, ok = await colab_bridge.execute_code(session_name, health_code, timeout=20.0)
            info = parse_last_json(stdout) if ok else None
            if info is not None:
                if info["healthy"]:
                    return
                if not info["alive"]:
                    raise ColabBridgeError(
                        f"The engine could not start:\n{explain_engine_log(info['tail'])}"
                    )
            await asyncio.sleep(2.5)
        raise ColabBridgeError(f"The engine was not ready after {int(timeout_sec)}s.")

    async def _warm_up(
        self, port: int, engine: EngineType = "llama.cpp", timeout_sec: float = 300.0
    ) -> None:
        """Generate a few tokens or a small image, so that the user's first message is not the slow one.

        On older GPUs such as the T4 the driver compiles llama.cpp's kernels on first use,
        which takes over a minute.
        """
        body = {
            "messages": [{"role": "user", "content": "Count from one to fifty. " * 20}],
            "max_tokens": 32,
        }
        path = "/v1/chat/completions"
        if engine == "sd.cpp":
            # sd-server also loads its weights with the first image.
            path, body = "/v1/images/generations", {"prompt": "a dot", "n": 1, "size": "256x256"}
        try:
            async with httpx.AsyncClient(timeout=timeout_sec) as client:
                resp = await client.post(f"http://127.0.0.1:{port}{path}", json=body)
                resp.raise_for_status()
        except httpx.HTTPError as exc:
            # The model may still answer real messages, so this is not a failed load.
            event_bus.add_log("warn", "engine", f"Warm-up did not finish: {exc!r}")

    async def _stop_running_engine_only(self) -> None:
        await self._finish_gpu_code()
        if self._log_tail_task is not None:
            self._log_tail_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._log_tail_task
            self._log_tail_task = None

        await self.tunnel.stop()

        if self.status.session_name:
            kill_code = f"{PROCESS_HELPERS}\ncc_kill({_ENGINE_PID!r})\n"
            with contextlib.suppress(Exception):
                await colab_bridge.execute_code(self.status.session_name, kill_code, timeout=30.0)
            if self.status.state == "running" and self.status.engine == "llama.cpp":
                # The first image or long prompt makes the GPU prepare more than the warm-up did.
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(
                        self._save_gpu_code(self.status.session_name), _GPU_CODE_SAVE_SEC
                    )

    async def unload_model(self, stop_vm: bool = False) -> EngineStatus:
        """Stop local tunnel + remote inference server, and optionally terminate Colab VM."""
        await self.cancel_load()

        target_session = self.status.session_name
        await self._stop_running_engine_only()

        stop_error: str | None = None
        if stop_vm and target_session:
            try:
                await colab_bridge.stop_session(target_session)
            except Exception as exc:
                stop_error = f"VM '{target_session}' may still be running: {exc}"
                event_bus.add_log("error", "colab", stop_error)

        self.status = EngineStatus(
            state="idle",
            tunnel_local_port=settings.tunnel_local_port,
            remote_port=settings.remote_engine_port,
            idle_timeout_min=self.status.idle_timeout_min,
            stop_vm_on_idle=self.status.stop_vm_on_idle,
        )
        self.touch_activity()
        self._emit_status()
        event_bus.add_log("info", "engine", "Engine unloaded.")
        if stop_error:
            raise ColabBridgeError(stop_error)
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
        if self.status.state in _KERNEL_BUSY_STATES:
            return GpuTelemetry(available=False, session_name=target, sampled_at=sampled_at)
        if not target:
            listed = await colab_bridge.list_sessions()
            target = next((s.name for s in listed.sessions if not s.is_orphan), None)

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
        try:
            stdout, _, ok = await colab_bridge.execute_code(target, py_code, timeout=15.0)
        except Exception as exc:
            logger.debug("Telemetry unavailable: %s", exc)
            stdout, ok = "", False
        payload = parse_last_json(stdout) if ok else None
        if payload is None:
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
