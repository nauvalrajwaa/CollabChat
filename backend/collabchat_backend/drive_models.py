"""Google Drive model library cache, VM scanner, and cheap-CPU-VM HF downloader."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import posixpath
import re
import uuid
from typing import Any

from collabchat_backend.colab_bridge import ColabBridgeError, colab_bridge
from collabchat_backend.config import settings
from collabchat_backend.db import db
from collabchat_backend.engine_manager import engine_manager
from collabchat_backend.event_bus import event_bus, utc_now_iso
from collabchat_backend.gpu_catalog import extract_quantization
from collabchat_backend.hf_hub import hf_hub
from collabchat_backend.schemas import (
    DownloadJob,
    DriveDownloadRequest,
    DriveModelRecord,
    DriveModelsResponse,
)

logger = logging.getLogger(__name__)

_CPU_DL_SESSION = "collabchat-dl"
_SPLIT_SHARD_RE = re.compile(r"^(.+)-\d{5}-of-\d{5}\.gguf$", re.IGNORECASE)


class DriveModelManager:
    """Coordinates Drive model discovery, SQLite metadata cache, and remote downloads."""

    def __init__(self) -> None:
        self._download_tasks: dict[str, asyncio.Task[None]] = {}
        self._cancelled_jobs: set[str] = set()

    @staticmethod
    async def _drive_paths() -> tuple[str, str]:
        cfg = await db.get_settings()
        mount_path = cfg.drive_mount_path.rstrip("/") or settings.drive_mount_path
        subpath = cfg.drive_models_subpath.lstrip("/") or settings.drive_models_subpath
        return mount_path, f"{mount_path}/{subpath}"

    async def list_models(self) -> DriveModelsResponse:
        """Return cached Drive models (works even while no Colab VM is running)."""
        models = await db.list_drive_models()
        _, drive_root = await self._drive_paths()
        staged_path = (
            engine_manager.status.model_path if engine_manager.status.state == "running" else None
        )
        for m in models:
            if (
                staged_path
                and m.drive_path == staged_path
                and engine_manager.status.storage_mode == "stage_nvme"
            ):
                m.is_staged_nvme = True
        total_size = sum(m.size_bytes for m in models)
        last_synced = max((m.synced_at for m in models), default=None)
        return DriveModelsResponse(
            models=models,
            drive_root=drive_root,
            drive_mounted=colab_bridge.is_any_drive_mounted(),
            last_synced_at=last_synced,
            total_size_bytes=total_size,
        )

    async def _pick_mounted_session(self, preferred: str | None = None) -> str:
        listed = await colab_bridge.list_sessions()
        if preferred:
            match = next((s for s in listed.sessions if s.name == preferred), None)
            if match is None:
                raise ColabBridgeError(f"Colab session '{preferred}' not found.")
            if not match.drive_mounted:
                mount_res = await colab_bridge.mount_drive(
                    preferred, path=settings.drive_mount_path
                )
                if mount_res.status == "consent_required":
                    ok = await colab_bridge.wait_for_mount_completion(preferred, timeout_sec=300.0)
                    if not ok:
                        raise ColabBridgeError("Google Drive consent was not completed.")
                elif mount_res.status == "error":
                    raise ColabBridgeError(mount_res.message)
            return preferred

        mounted = next((s for s in listed.sessions if s.drive_mounted), None)
        if mounted:
            return mounted.name
        if listed.sessions:
            first = listed.sessions[0].name
            mount_res = await colab_bridge.mount_drive(first, path=settings.drive_mount_path)
            if mount_res.status == "consent_required":
                ok = await colab_bridge.wait_for_mount_completion(first, timeout_sec=300.0)
                if not ok:
                    raise ColabBridgeError("Google Drive consent was not completed.")
            elif mount_res.status == "error":
                raise ColabBridgeError(mount_res.message)
            return first

        raise ColabBridgeError(
            "No active Colab VM session found to scan Google Drive. Start a session or use cached models."
        )

    async def sync_from_drive(self, session_name: str | None = None) -> DriveModelsResponse:
        """Scan configured Google Drive models folder on Colab VM and refresh SQLite cache."""
        target = await self._pick_mounted_session(session_name)
        _, drive_root = await self._drive_paths()

        scanner_py = f"""
import json, os, re

root = {drive_root!r}
os.makedirs(root, exist_ok=True)
items = []
split_re = re.compile(r"^(.+)-(\\d{{5}})-of-(\\d{{5}})\\.gguf$", re.I)

for dirpath, dirnames, filenames in os.walk(root):
    rel_dir = os.path.relpath(dirpath, root)
    repo_guess = None if rel_dir == "." else rel_dir.split(os.sep)[0].replace("--", "/", 1)

    # Check safetensors directory
    st_files = [f for f in filenames if f.endswith(".safetensors")]
    if "config.json" in filenames and st_files:
        total_bytes = sum(os.path.getsize(os.path.join(dirpath, f)) for f in filenames)
        folder_name = os.path.basename(dirpath)
        items.append({{
            "name": folder_name.replace("--", "/"),
            "repo_id": repo_guess,
            "filename": folder_name,
            "drive_path": dirpath,
            "format": "safetensors",
            "size_bytes": total_bytes,
            "engine_hint": "vllm",
            "mmproj_path": None,
        }})
        continue

    mmproj_files = sorted(f for f in filenames if f.lower().endswith(".gguf") and "mmproj" in f.lower())
    mmproj_path = os.path.join(dirpath, mmproj_files[0]) if mmproj_files else None

    split_groups = {{}}
    for fname in sorted(filenames):
        if not fname.lower().endswith(".gguf") or "mmproj" in fname.lower():
            continue
        full = os.path.join(dirpath, fname)
        size = os.path.getsize(full)
        m = split_re.match(fname)
        if m:
            prefix = m.group(1)
            grp = split_groups.setdefault(prefix, {{"files": [], "size": 0}})
            grp["files"].append((fname, full))
            grp["size"] += size
        else:
            items.append({{
                "name": os.path.splitext(fname)[0],
                "repo_id": repo_guess,
                "filename": fname,
                "drive_path": full,
                "format": "gguf",
                "size_bytes": size,
                "engine_hint": "llama.cpp",
                "mmproj_path": mmproj_path,
            }})

    for prefix, grp in split_groups.items():
        grp["files"].sort(key=lambda x: x[0])
        first_name, first_path = grp["files"][0]
        items.append({{
            "name": prefix,
            "repo_id": repo_guess,
            "filename": first_name,
            "drive_path": first_path,
            "format": "gguf",
            "size_bytes": grp["size"],
            "engine_hint": "llama.cpp",
            "mmproj_path": mmproj_path,
        }})

print("DRIVE_SCAN_JSON=" + json.dumps(items))
"""
        stdout, stderr, ok = await colab_bridge.execute_code(target, scanner_py, timeout=60.0)
        if not ok:
            raise ColabBridgeError(f"Drive scan failed on '{target}': {stderr}")

        raw_list: list[dict[str, Any]] = []
        for line in stdout.splitlines():
            if line.startswith("DRIVE_SCAN_JSON="):
                raw_list = json.loads(line.split("=", 1)[1])
                break

        now = utc_now_iso()
        records: list[DriveModelRecord] = []
        for entry in raw_list:
            fname = str(entry.get("filename") or "model")
            fmt = entry.get("format", "gguf")
            records.append(
                DriveModelRecord(
                    id=uuid.uuid4().hex[:16],
                    name=str(entry.get("name") or fname),
                    repo_id=entry.get("repo_id"),
                    filename=fname,
                    drive_path=str(entry["drive_path"]),
                    format=fmt,
                    quantization=extract_quantization(fname)
                    if fmt == "gguf"
                    else extract_quantization(str(entry.get("name") or "")),
                    size_bytes=int(entry.get("size_bytes") or 0),
                    engine_hint=entry.get("engine_hint", "llama.cpp"),
                    mmproj_path=entry.get("mmproj_path"),
                    synced_at=now,
                )
            )

        await db.upsert_drive_models(records, replace_all=True)
        resp = await self.list_models()
        event_bus.publish("drive_models_updated", resp.model_dump())
        event_bus.add_log(
            "info", "drive", f"Synced {len(resp.models)} model(s) from Google Drive ({target})."
        )
        return resp

    async def list_downloads(self) -> list[DownloadJob]:
        return await db.list_download_jobs(limit=50)

    async def start_download_to_drive(self, req: DriveDownloadRequest) -> DownloadJob:
        """Create a persistent DownloadJob and spawn remote HF->Drive download."""
        _, drive_root = await self._drive_paths()
        repo_slug = req.repo_id.replace("/", "--")
        target_dir = posixpath.join(drive_root, repo_slug)
        resolved_filename = req.filename
        total_bytes = 0

        if not resolved_filename and req.engine_hint == "llama.cpp":
            try:
                detail = await hf_hub.get_repo_detail(req.repo_id)
                if req.quantization:
                    match = next(
                        (
                            f
                            for f in detail.files
                            if req.quantization.upper() in f.quantization.upper()
                        ),
                        None,
                    )
                    if match:
                        resolved_filename = match.filename
                        total_bytes = match.size_bytes
                if not resolved_filename and detail.files:
                    pick = next(
                        (f for f in detail.files if "Q4" in f.quantization),
                        detail.files[0],
                    )
                    resolved_filename = pick.filename
                    total_bytes = pick.size_bytes
            except Exception as exc:
                logger.warning("Could not pre-resolve HF file size for %s: %s", req.repo_id, exc)
        elif resolved_filename:
            try:
                detail = await hf_hub.get_repo_detail(req.repo_id)
                match = next((f for f in detail.files if f.filename == resolved_filename), None)
                if match:
                    total_bytes = match.size_bytes
            except Exception:
                pass

        if not resolved_filename:
            resolved_filename = "snapshot" if req.engine_hint == "vllm" else "model.gguf"

        target_path = (
            target_dir
            if resolved_filename == "snapshot"
            else posixpath.join(target_dir, resolved_filename)
        )
        now = utc_now_iso()
        job = DownloadJob(
            id=uuid.uuid4().hex[:16],
            repo_id=req.repo_id,
            filename=resolved_filename,
            target_drive_path=target_path,
            engine_hint=req.engine_hint,
            session_name=req.session_name or (_CPU_DL_SESSION if req.use_cheap_cpu_vm else "auto"),
            used_cpu_vm=bool(req.use_cheap_cpu_vm and not req.session_name),
            status="queued",
            progress_pct=0.0,
            downloaded_bytes=0,
            total_bytes=total_bytes,
            speed_mbps=0.0,
            message="Queued for Google Drive download",
            created_at=now,
            updated_at=now,
        )
        await db.create_download_job(job)
        event_bus.publish("download_progress", job.model_dump())

        task = asyncio.create_task(self._run_download_job(job.id, req))
        self._download_tasks[job.id] = task
        task.add_done_callback(lambda _t, jid=job.id: self._download_tasks.pop(jid, None))
        return job

    async def _update_and_emit(self, job_id: str, **fields: Any) -> DownloadJob | None:
        updated = await db.update_download_job(job_id, **fields)
        if updated is not None:
            event_bus.publish("download_progress", updated.model_dump())
        return updated

    async def _run_download_job(self, job_id: str, req: DriveDownloadRequest) -> None:
        session_name: str | None = None
        used_cpu_vm = False
        try:
            if req.session_name:
                session_name = req.session_name
                listed = await colab_bridge.list_sessions()
                match = next((s for s in listed.sessions if s.name == session_name), None)
                if match is None:
                    raise ColabBridgeError(f"Requested session '{session_name}' not found.")
                used_cpu_vm = match.accelerator == "CPU"
            else:
                listed = await colab_bridge.list_sessions()
                if req.use_cheap_cpu_vm:
                    cpu_sess = next(
                        (s for s in listed.sessions if s.name == _CPU_DL_SESSION),
                        None,
                    )
                    if cpu_sess is None:
                        await self._update_and_emit(
                            job_id,
                            status="provisioning",
                            message="Allocating cheap Colab CPU VM (~0.10 CU/hr)...",
                        )
                        cpu_sess = await colab_bridge.create_session(
                            name=_CPU_DL_SESSION, gpu="CPU", high_mem=False
                        )
                    session_name = cpu_sess.name
                    used_cpu_vm = True
                elif listed.sessions:
                    session_name = listed.sessions[0].name
                    used_cpu_vm = listed.sessions[0].accelerator == "CPU"
                else:
                    await self._update_and_emit(
                        job_id,
                        status="provisioning",
                        message="Allocating Colab CPU VM for download...",
                    )
                    created = await colab_bridge.create_session(name=_CPU_DL_SESSION, gpu="CPU")
                    session_name = created.name
                    used_cpu_vm = True

            await self._update_and_emit(
                job_id,
                session_name=session_name,
                used_cpu_vm=used_cpu_vm,
                status="mounting_drive",
                message=f"Mounting Google Drive on '{session_name}'...",
            )

            mount_res = await colab_bridge.mount_drive(session_name, path=settings.drive_mount_path)
            if mount_res.status == "consent_required":
                await self._update_and_emit(
                    job_id,
                    status="mounting_drive",
                    message="Waiting for Google Drive 1-click consent in UI...",
                )
                mounted_ok = await colab_bridge.wait_for_mount_completion(
                    session_name, timeout_sec=300.0
                )
                if not mounted_ok:
                    raise ColabBridgeError("Google Drive mount consent was cancelled or timed out.")
            elif mount_res.status == "error":
                raise ColabBridgeError(mount_res.message)

            if job_id in self._cancelled_jobs:
                await self._update_and_emit(job_id, status="cancelled", message="Cancelled")
                return

            job = await db.get_download_job(job_id)
            assert job is not None
            _, drive_root = await self._drive_paths()
            repo_slug = req.repo_id.replace("/", "--")
            target_dir = posixpath.join(drive_root, repo_slug)
            hf_token = req.hf_token or await db.get_hf_token()

            await self._update_and_emit(
                job_id,
                status="downloading",
                message="Installing hf_transfer & starting download to Drive...",
            )

            # Determine if split GGUF shard pattern is needed
            allow_patterns: list[str] | None = None
            single_file = None if job.filename == "snapshot" else job.filename
            if single_file:
                split_m = _SPLIT_SHARD_RE.match(posixpath.basename(single_file))
                if split_m:
                    prefix = split_m.group(1)
                    parent = posixpath.dirname(single_file)
                    pat = f"{prefix}-*-of-*.gguf"
                    allow_patterns = [posixpath.join(parent, pat) if parent else pat]

            dl_script = f"""
import json, os, subprocess, sys, threading, time
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
try:
    import huggingface_hub, hf_transfer
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "hf_transfer"])
from huggingface_hub import hf_hub_download, snapshot_download

repo_id = {req.repo_id!r}
target_dir = {target_dir!r}
single_file = {single_file!r}
mmproj_file = {req.mmproj_filename!r}
allow_patterns = {allow_patterns!r}
total_expected = {int(job.total_bytes)!r}
token = {hf_token!r} or None

os.makedirs(target_dir, exist_ok=True)
stop_evt = threading.Event()
start_t = time.monotonic()

def dir_size(p):
    total = 0
    for r, _, fs in os.walk(p):
        for fn in fs:
            if fn.endswith(".lock"):
                continue
            try:
                total += os.path.getsize(os.path.join(r, fn))
            except OSError:
                pass
    return total

def monitor():
    prev_b = 0
    prev_t = time.monotonic()
    while not stop_evt.is_set():
        cur_b = dir_size(target_dir)
        now_t = time.monotonic()
        dt = max(0.1, now_t - prev_t)
        speed = max(0.0, (cur_b - prev_b) / (1024 * 1024) / dt)
        pct = min(99.5, (cur_b / total_expected) * 100.0) if total_expected > 0 else 0.0
        print(json.dumps({{
            "type": "progress",
            "downloaded": cur_b,
            "total": total_expected,
            "pct": round(pct, 1),
            "speed_mbps": round(speed, 2),
        }}), flush=True)
        prev_b = cur_b
        prev_t = now_t
        stop_evt.wait(2.0)

mon = threading.Thread(target=monitor, daemon=True)
mon.start()
try:
    if allow_patterns:
        snapshot_download(repo_id=repo_id, local_dir=target_dir, allow_patterns=allow_patterns, token=token)
    elif single_file:
        hf_hub_download(repo_id=repo_id, filename=single_file, local_dir=target_dir, token=token)
    else:
        snapshot_download(repo_id=repo_id, local_dir=target_dir, token=token)
    if mmproj_file:
        hf_hub_download(repo_id=repo_id, filename=mmproj_file, local_dir=target_dir, token=token)
    final_b = dir_size(target_dir)
    print(json.dumps({{"type": "done", "downloaded": final_b}}), flush=True)
except Exception as exc:
    print(json.dumps({{"type": "error", "error": str(exc)}}), flush=True)
    raise
finally:
    stop_evt.set()
    mon.join(timeout=2.0)
"""
            script_path = f"/tmp/dl_{job_id}.py"
            log_path = f"/tmp/dl_{job_id}.log"
            pid_path = f"/tmp/dl_{job_id}.pid"
            launch_py = (
                "import pathlib, subprocess\n"
                f"pathlib.Path({script_path!r}).write_text({dl_script!r})\n"
                f"cmd = 'nohup python3 -u {script_path} > {log_path} 2>&1 < /dev/null & echo $! > {pid_path}'\n"
                "subprocess.check_call(['bash', '-lc', cmd])\n"
            )
            _, stderr, ok = await colab_bridge.execute_code(session_name, launch_py, timeout=30.0)
            if not ok:
                raise ColabBridgeError(f"Failed starting remote download: {stderr}")

            # Poll remote download progress until done, failed, or cancelled
            offset = 0
            while True:
                if job_id in self._cancelled_jobs:
                    kill_py = (
                        "import os, signal\n"
                        f"p = {pid_path!r}\n"
                        "if os.path.exists(p):\n"
                        "    try: os.kill(int(open(p).read().strip()), signal.SIGTERM)\n"
                        "    except Exception: pass\n"
                    )
                    with contextlib.suppress(Exception):
                        await colab_bridge.execute_code(session_name, kill_py, timeout=15.0)
                    await self._update_and_emit(
                        job_id, status="cancelled", message="Download cancelled by user."
                    )
                    return

                poll_py = f"""
import json, os
alive = False
if os.path.exists({pid_path!r}):
    pid = open({pid_path!r}).read().strip()
    alive = bool(pid and os.path.exists(f"/proc/{{pid}}"))
chunk = ""
new_off = {offset}
if os.path.exists({log_path!r}):
    with open({log_path!r}, "r", errors="replace") as f:
        f.seek({offset})
        chunk = f.read(32768)
        new_off = f.tell()
print(json.dumps({{"alive": alive, "offset": new_off, "chunk": chunk}}))
"""
                p_out, _, p_ok = await colab_bridge.execute_code(
                    session_name, poll_py, timeout=20.0
                )
                if p_ok and p_out.strip():
                    info = json.loads(p_out.strip().splitlines()[-1])
                    offset = int(info.get("offset", offset))
                    chunk = str(info.get("chunk", ""))
                    done_seen = False
                    error_seen: str | None = None

                    for line in chunk.splitlines():
                        line = line.strip()
                        if not line.startswith("{"):
                            continue
                        try:
                            ev = json.loads(line)
                        except ValueError:
                            continue
                        ev_type = ev.get("type")
                        if ev_type == "progress":
                            dl_b = int(ev.get("downloaded") or 0)
                            tot_b = int(ev.get("total") or 0)
                            pct = float(ev.get("pct") or 0.0)
                            spd = float(ev.get("speed_mbps") or 0.0)
                            await self._update_and_emit(
                                job_id,
                                status="downloading",
                                downloaded_bytes=dl_b,
                                total_bytes=tot_b,
                                progress_pct=pct,
                                speed_mbps=spd,
                                message=f"Downloading to Drive ({pct:.1f}% · {spd:.1f} MB/s)",
                            )
                        elif ev_type == "done":
                            done_seen = True
                            dl_b = int(ev.get("downloaded") or 0)
                            await self._update_and_emit(
                                job_id,
                                status="completed",
                                downloaded_bytes=dl_b,
                                total_bytes=max(dl_b, job.total_bytes),
                                progress_pct=100.0,
                                speed_mbps=0.0,
                                message="Saved permanently to Google Drive.",
                            )
                        elif ev_type == "error":
                            error_seen = str(ev.get("error") or "Unknown download error")

                    if error_seen:
                        raise ColabBridgeError(error_seen)
                    if done_seen:
                        break
                    if not info.get("alive", False):
                        raise ColabBridgeError(
                            f"Download worker exited prematurely:\n{chunk[-1000:]}"
                        )

                await asyncio.sleep(2.5)

            with contextlib.suppress(Exception):
                await self.sync_from_drive(session_name)

        except asyncio.CancelledError:
            await self._update_and_emit(job_id, status="cancelled", message="Cancelled.")
        except Exception as exc:
            logger.exception("Download job %s failed", job_id)
            await self._update_and_emit(
                job_id,
                status="failed",
                error=str(exc),
                message="Download failed",
            )
            event_bus.add_log("error", "drive", f"Download {req.repo_id} failed: {exc}")
        finally:
            self._cancelled_jobs.discard(job_id)
            if used_cpu_vm and req.auto_stop_cpu_vm and session_name:
                other_active = any(
                    jid != job_id and not t.done() for jid, t in self._download_tasks.items()
                )
                if not other_active:
                    with contextlib.suppress(Exception):
                        await colab_bridge.stop_session(session_name)
                        event_bus.add_log(
                            "info",
                            "drive",
                            f"Auto-stopped temporary CPU download VM '{session_name}' (0 CU waste).",
                        )

    async def cancel_download(self, job_id: str) -> DownloadJob | None:
        job = await db.get_download_job(job_id)
        if job is None:
            return None
        self._cancelled_jobs.add(job_id)
        if job.status in ("queued", "provisioning", "mounting_drive"):
            return await self._update_and_emit(
                job_id, status="cancelled", message="Cancelled by user."
            )
        return job

    async def delete_model(self, model_id: str, delete_from_drive: bool = True) -> bool:
        model = await db.get_drive_model(model_id)
        if model is None:
            return False

        if delete_from_drive:
            target_session = await self._pick_mounted_session()
            py_rm = f"""
import glob, os, re, shutil
p = {model.drive_path!r}
if os.path.isdir(p):
    shutil.rmtree(p, ignore_errors=True)
elif os.path.exists(p):
    m = re.match(r"^(.+)-(\\d{{5}})-of-(\\d{{5}})\\.gguf$", os.path.basename(p), re.I)
    if m:
        for shard in glob.glob(os.path.join(os.path.dirname(p), f"{{m.group(1)}}-*-of-*.gguf")):
            if os.path.exists(shard):
                os.remove(shard)
    else:
        os.remove(p)
"""
            _, stderr, ok = await colab_bridge.execute_code(target_session, py_rm, timeout=30.0)
            if not ok:
                raise ColabBridgeError(f"Failed deleting Drive files: {stderr}")

        deleted = await db.delete_drive_model(model_id)
        if deleted:
            resp = await self.list_models()
            event_bus.publish("drive_models_updated", resp.model_dump())
        return deleted


drive_models = DriveModelManager()
