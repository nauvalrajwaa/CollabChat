"""Google Drive model library cache, VM scanner, and cheap-CPU-VM HF downloader."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import posixpath
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx

from collabchat_backend.colab_bridge import ColabBridgeError, colab_bridge
from collabchat_backend.config import settings
from collabchat_backend.db import db
from collabchat_backend.engine_manager import engine_manager
from collabchat_backend.event_bus import event_bus, utc_now_iso
from collabchat_backend.gpu_catalog import extract_quantization
from collabchat_backend.hf_hub import hf_hub, is_helper_file
from collabchat_backend.image_models import (
    FOLDER_PREFIX,
    IMAGE_MODELS,
    REPO_PREFIX,
    get_image_model,
    image_note,
)
from collabchat_backend.remote_jobs import download_script, run_remote_job
from collabchat_backend.schemas import (
    DownloadJob,
    DriveDownloadRequest,
    DriveModelRecord,
    DriveModelsResponse,
)

logger = logging.getLogger(__name__)

_CPU_DL_SESSION = "collabchat-dl"
_SNAPSHOT = "snapshot"
NO_VM_MESSAGE = "Google Drive can only be read from a running Colab VM, and none is running."


def _folder_name(repo_id: str) -> str:
    """Folder of a model inside the Drive library."""
    if repo_id.startswith(REPO_PREFIX):
        return FOLDER_PREFIX + repo_id.removeprefix(REPO_PREFIX)
    return repo_id.replace("/", "--")


class DriveModelManager:
    """Coordinates Drive model discovery, SQLite metadata cache, and remote downloads."""

    def __init__(self) -> None:
        self._download_tasks: dict[str, asyncio.Task[None]] = {}
        # Serializes picking, starting and stopping the shared download VM.
        self._vm_lock = asyncio.Lock()

    @staticmethod
    async def _drive_paths() -> tuple[str, str]:
        cfg = await db.get_settings()
        mount_path = cfg.drive_mount_path.rstrip("/") or settings.drive_mount_path
        subpath = cfg.drive_models_subpath.lstrip("/") or settings.drive_models_subpath
        return mount_path, f"{mount_path}/{subpath}"

    async def list_models(self) -> DriveModelsResponse:
        """Return cached Drive models (works even while no Colab VM is running)."""
        # Helper files stay in the Drive, but loading one as a model would fail.
        models = [m for m in await db.list_drive_models() if not is_helper_file(m.filename)]
        _, drive_root = await self._drive_paths()
        staged_path = (
            engine_manager.status.model_path if engine_manager.status.state == "running" else None
        )
        for m in models:
            m.image_note = image_note(m.repo_id)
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

    async def _ensure_mounted(self, session_name: str) -> None:
        """Mount Drive on a VM, waiting for the user's approval when Google asks for it."""
        res = await colab_bridge.mount_drive(session_name, path=settings.drive_mount_path)
        if res.status == "consent_required":
            if not await colab_bridge.wait_for_mount_completion(session_name, timeout_sec=300.0):
                raise ColabBridgeError("Google Drive access was not approved.")
        elif res.status == "error":
            raise ColabBridgeError(res.message)

    @contextlib.asynccontextmanager
    async def _drive_vm(self, preferred: str | None, allow_temp_vm: bool) -> AsyncIterator[str]:
        """Yield a VM with Drive mounted; a temporary CPU VM is flushed and stopped afterwards."""
        listed = await colab_bridge.list_sessions()
        usable = [s for s in listed.sessions if not s.is_orphan]
        if preferred:
            usable = [s for s in usable if s.name == preferred]
            if not usable:
                raise ColabBridgeError(f"Colab VM '{preferred}' was not found.")
        # Loading and downloading keep the kernel or the mount busy only briefly, so sharing is fine.
        pick = next((s for s in usable if s.drive_mounted), usable[0] if usable else None)
        if pick is not None:
            if not pick.drive_mounted:
                await self._ensure_mounted(pick.name)
            yield pick.name
            return
        if not allow_temp_vm:
            raise ColabBridgeError(NO_VM_MESSAGE)
        created = await colab_bridge.allocate_session(name=_CPU_DL_SESSION, gpu="CPU")
        try:
            await self._ensure_mounted(created.name)
            yield created.name
        finally:
            await colab_bridge.cancel_session_consents(created.name)
            if not self._download_tasks:
                await colab_bridge.stop_session(created.name)

    async def sync_from_drive(
        self, session_name: str | None = None, allow_temp_vm: bool = False
    ) -> DriveModelsResponse:
        """Refresh the local model list from the Drive folder, which only a VM can read."""
        async with self._drive_vm(session_name, allow_temp_vm) as target:
            return await self._scan(target)

    async def _scan(self, target: str) -> DriveModelsResponse:
        _, drive_root = await self._drive_paths()

        image_models = {
            FOLDER_PREFIX + m.id: {
                "name": m.name,
                "repo_id": REPO_PREFIX + m.id,
                "files": {p.filename: p.size_bytes for p in m.parts},
            }
            for m in IMAGE_MODELS
        }
        scanner_py = f"""
import json, os, re

root = {drive_root!r}
os.makedirs(root, exist_ok=True)
items = []
image_models = {image_models!r}
split_re = re.compile(r"^(.+)-(\\d{{5}})-of-(\\d{{5}})\\.gguf$", re.I)

for dirpath, dirnames, filenames in os.walk(root):
    rel_dir = os.path.relpath(dirpath, root)
    if rel_dir.startswith({FOLDER_PREFIX!r}):
        # Several files make one image model; its text encoder is not a chat model.
        dirnames[:] = []
        known = image_models.get(rel_dir)
        paths = {{os.path.join(dirpath, f): n for f, n in known["files"].items()}} if known else {{}}
        if known and all(os.path.exists(p) and os.path.getsize(p) == n for p, n in paths.items()):
            items.append({{
                "name": known["name"],
                "repo_id": known["repo_id"],
                "filename": rel_dir,
                "drive_path": dirpath,
                "format": "other",
                "size_bytes": sum(paths.values()),
                "engine_hint": "sd.cpp",
                "mmproj_path": None,
            }})
        continue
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
        stdout, stderr, ok = await colab_bridge.execute_code(target, scanner_py, timeout=180.0)
        if not ok:
            raise ColabBridgeError(f"Drive scan failed on '{target}': {stderr}")

        raw_list: list[dict[str, Any]] = []
        for line in stdout.splitlines():
            if line.startswith("DRIVE_SCAN_JSON="):
                raw_list = json.loads(line.split("=", 1)[1])
                break
        else:
            # Treating a missing result as "no models" would wipe the list.
            raise ColabBridgeError(f"Drive scan on '{target}' returned nothing.")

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

    @staticmethod
    async def _resolve_file(req: DriveDownloadRequest) -> tuple[str, int]:
        """Return the file to fetch and its size, never a whole repository of GGUF variants."""
        if req.repo_id.startswith(REPO_PREFIX):
            image_model = get_image_model(req.repo_id)
            if image_model is None:
                raise ColabBridgeError(f"There is no image model {req.repo_id}.")
            return _SNAPSHOT, image_model.size_bytes
        try:
            detail = await hf_hub.get_repo_detail(req.repo_id)
        except httpx.HTTPError as exc:
            raise ColabBridgeError(f"Could not read {req.repo_id} on Hugging Face: {exc}") from exc
        if req.filename:
            match = next((f for f in detail.files if f.filename == req.filename), None)
            if match is None:
                raise ColabBridgeError(f"{req.filename} is not in {req.repo_id}.")
            return match.filename, match.size_bytes
        if detail.files and not (req.engine_hint == "vllm" and detail.safetensors_total_bytes):
            wanted = (req.quantization or "Q4_K_M").upper()
            pick = next(
                (f for f in detail.files if wanted in f.quantization.upper()),
                next((f for f in detail.files if "Q4" in f.quantization.upper()), None),
            )
            if pick is None:
                raise ColabBridgeError(f"Pick a file: {req.repo_id} has no Q4 version.")
            return pick.filename, pick.size_bytes
        if detail.safetensors_total_bytes:
            return _SNAPSHOT, detail.safetensors_total_bytes
        raise ColabBridgeError(f"{req.repo_id} has no GGUF or safetensors model files.")

    async def start_download_to_drive(self, req: DriveDownloadRequest) -> DownloadJob:
        """Create a persistent DownloadJob and spawn remote HF->Drive download."""
        _, drive_root = await self._drive_paths()
        target_dir = posixpath.join(drive_root, _folder_name(req.repo_id))
        resolved_filename, total_bytes = await self._resolve_file(req)

        target_path = (
            target_dir
            if resolved_filename == _SNAPSHOT
            else posixpath.join(target_dir, resolved_filename)
        )
        now = utc_now_iso()
        job = DownloadJob(
            id=uuid.uuid4().hex[:16],
            repo_id=req.repo_id,
            filename=resolved_filename,
            mmproj_filename=req.mmproj_filename,
            target_drive_path=target_path,
            engine_hint=req.engine_hint,
            session_name=req.session_name or (_CPU_DL_SESSION if req.use_cheap_cpu_vm else "auto"),
            used_cpu_vm=bool(req.use_cheap_cpu_vm and not req.session_name),
            status="queued",
            progress_pct=0.0,
            downloaded_bytes=0,
            total_bytes=total_bytes,
            speed_mbps=0.0,
            message="Waiting to start",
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

    async def _pick_download_vm(self, job_id: str, req: DriveDownloadRequest) -> tuple[str, bool]:
        """Return the VM to download on and whether we may stop it afterwards."""
        listed = await colab_bridge.list_sessions()
        usable = [s for s in listed.sessions if not s.is_orphan]
        if req.session_name:
            if not any(s.name == req.session_name for s in usable):
                raise ColabBridgeError(f"Colab VM '{req.session_name}' was not found.")
            return req.session_name, req.session_name == _CPU_DL_SESSION
        # Google asks for approval on every new VM, so one that has Drive already comes first.
        wanted = (
            [s for s in usable if s.name == _CPU_DL_SESSION]
            or [s for s in usable if s.drive_mounted]
            or ([] if req.use_cheap_cpu_vm else usable)
        )
        if wanted:
            return wanted[0].name, wanted[0].name == _CPU_DL_SESSION
        await self._update_and_emit(
            job_id, status="provisioning", message="Starting a CPU VM for the download"
        )
        created = await colab_bridge.allocate_session(name=_CPU_DL_SESSION, gpu="CPU")
        return created.name, True

    async def _run_download_job(self, job_id: str, req: DriveDownloadRequest) -> None:
        session_name: str | None = None
        temporary_vm = False
        try:
            async with self._vm_lock:
                session_name, temporary_vm = await self._pick_download_vm(job_id, req)
                await self._update_and_emit(
                    job_id,
                    session_name=session_name,
                    used_cpu_vm=temporary_vm,
                    status="mounting_drive",
                    message="Connecting Google Drive",
                )
                await self._ensure_mounted(session_name)

            job = await db.get_download_job(job_id)
            if job is None:
                raise ColabBridgeError("The download record is missing.")
            _, drive_root = await self._drive_paths()
            hf_token = req.hf_token or await db.get_hf_token()
            files = [] if job.filename == _SNAPSHOT else [job.filename]
            if req.mmproj_filename:
                files.append(req.mmproj_filename)
            sources = [(req.repo_id, files)]
            if image_model := get_image_model(req.repo_id):
                sources = [(p.repo_id, [p.filename]) for p in image_model.parts]
            await self._update_and_emit(job_id, status="downloading", message="Downloading")

            async def on_progress(event: dict[str, Any]) -> None:
                fields: dict[str, Any] = {"speed_mbps": float(event.get("speed_mbps") or 0.0)}
                if event.get("phase") == "saving":
                    fields["message"] = "Copying to Google Drive"
                else:
                    fields |= {
                        "message": "Downloading",
                        "downloaded_bytes": int(event.get("done") or 0),
                        "total_bytes": int(event.get("total") or 0),
                        # 100 is reserved for "safely on Drive".
                        "progress_pct": min(99.0, float(event.get("pct") or 0.0)),
                    }
                await self._update_and_emit(job_id, **fields)

            result = await run_remote_job(
                session_name,
                download_script(
                    sources,
                    posixpath.join(drive_root, _folder_name(req.repo_id)),
                    f"/content/collabchat_dl/{job_id}",
                ),
                on_progress,
                env={"HF_TOKEN": hf_token} if hf_token else None,
            )
            try:
                await self._scan(session_name)
            except Exception as exc:
                event_bus.add_log("warn", "drive", f"Model list not refreshed: {exc}")

            message = "Saved to Google Drive"
            if temporary_vm and not self._others_active(job_id):
                await self._update_and_emit(
                    job_id,
                    status="finalizing",
                    speed_mbps=0.0,
                    message="Google Drive is finishing the upload",
                )
                if not await colab_bridge.flush_drive(session_name, timeout_sec=1800.0):
                    # Stopping now could lose the file, so the VM stays up for Drive to finish.
                    temporary_vm = False
                    message = (
                        f"Saved, but Drive has not confirmed the upload. VM '{session_name}' "
                        "was left running; stop it once the file shows up in Drive."
                    )
            elif not temporary_vm:
                message = "Saved. Drive finishes uploading in the background or when the VM stops."
            await self._update_and_emit(
                job_id,
                status="completed",
                downloaded_bytes=int(result.get("bytes") or 0),
                total_bytes=int(result.get("bytes") or 0),
                progress_pct=100.0,
                speed_mbps=0.0,
                message=message,
            )
        except asyncio.CancelledError:
            if session_name:
                await colab_bridge.cancel_session_consents(session_name)
            await self._update_and_emit(
                job_id, status="cancelled", speed_mbps=0.0, message="Cancelled"
            )
        except Exception as exc:
            logger.exception("Download job %s failed", job_id)
            await self._update_and_emit(
                job_id, status="failed", speed_mbps=0.0, error=str(exc), message="Download failed"
            )
            event_bus.add_log("error", "drive", f"Download {req.repo_id} failed: {exc}")
        finally:
            if temporary_vm and req.auto_stop_cpu_vm and session_name:
                await self._stop_download_vm(job_id, session_name)

    def _others_active(self, job_id: str) -> bool:
        return any(jid != job_id and not t.done() for jid, t in self._download_tasks.items())

    async def _stop_download_vm(self, job_id: str, session_name: str) -> None:
        async with self._vm_lock:
            # Checked under the lock so a download that is just starting keeps its VM.
            if self._others_active(job_id):
                return
            try:
                await colab_bridge.stop_session(session_name)
            except Exception as exc:
                event_bus.add_log(
                    "error", "drive", f"VM '{session_name}' may still be running: {exc}"
                )

    async def cancel_download(self, job_id: str) -> DownloadJob | None:
        """Cancel a download; the job reports `cancelled` once the VM work has stopped."""
        task = self._download_tasks.get(job_id)
        if task is not None and not task.done() and not task.cancelling():
            task.cancel()
            await self._update_and_emit(job_id, message="Cancelling")
        return await db.get_download_job(job_id)

    async def cancel_all(self) -> None:
        """Cancel every download and wait until each has cleaned up."""
        tasks = [t for t in self._download_tasks.values() if not t.done()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def delete_model(
        self, model_id: str, delete_from_drive: bool = True, allow_temp_vm: bool = False
    ) -> bool:
        """Forget a model and, by default, delete its files (every shard) from Drive."""
        model = await db.get_drive_model(model_id)
        if model is None:
            return False

        if delete_from_drive:
            py_rm = f"""
import glob, os, re, shutil
p = {model.drive_path!r}
if os.path.isdir(p):
    shutil.rmtree(p)
elif os.path.exists(p):
    m = re.match(r"^(.+)-(\\d{{5}})-of-(\\d{{5}})\\.gguf$", os.path.basename(p), re.I)
    if m:
        for shard in glob.glob(os.path.join(os.path.dirname(p), f"{{m.group(1)}}-*-of-*.gguf")):
            if os.path.exists(shard):
                os.remove(shard)
    else:
        os.remove(p)
"""
            async with self._drive_vm(None, allow_temp_vm) as target:
                _, stderr, ok = await colab_bridge.execute_code(target, py_rm, timeout=60.0)
            if not ok:
                raise ColabBridgeError(f"Failed deleting Drive files: {stderr}")

        deleted = await db.delete_drive_model(model_id)
        if deleted:
            resp = await self.list_models()
            event_bus.publish("drive_models_updated", resp.model_dump())
        return deleted


drive_models = DriveModelManager()
