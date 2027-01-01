"""FastAPI entrypoint for the CollabChat local orchestrator sidecar."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import signal
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from collabchat_backend import __version__, attachments
from collabchat_backend.agent_api import router as agent_router
from collabchat_backend.agents import agent_desk
from collabchat_backend.chat import add_user_message, answer
from collabchat_backend.colab_bridge import ColabBridgeError, colab_bridge
from collabchat_backend.config import settings
from collabchat_backend.db import db
from collabchat_backend.drive_models import drive_models
from collabchat_backend.engine_manager import engine_manager
from collabchat_backend.event_bus import event_bus
from collabchat_backend.gpu_catalog import GPU_CATALOG
from collabchat_backend.hf_hub import hf_hub
from collabchat_backend.image_models import IMAGE_MODELS
from collabchat_backend.model_plan import model_planner, plan_summary
from collabchat_backend.openai_proxy import create_openai_router, openai_server
from collabchat_backend.providers import PRESETS, ProviderError, providers
from collabchat_backend.schemas import (
    AddProviderRequest,
    ApiRequestLog,
    AppSettingsModel,
    Attachment,
    AuthVerificationReport,
    ColabSessionInfo,
    ConversationDetail,
    ConversationSummary,
    CreateConversationRequest,
    CreateSessionRequest,
    DownloadJob,
    DriveConsentPrompt,
    DriveDownloadRequest,
    DriveModelsResponse,
    EngineLogEntry,
    EngineStatus,
    GpuSpec,
    GpuTelemetry,
    GpuTier,
    HealthResponse,
    HubModelSummary,
    HubRepoDetail,
    IdlePolicyRequest,
    ImageModel,
    LoadModelRequest,
    ModelPlan,
    MountDriveRequest,
    MountDriveResponse,
    OAuthCompleteRequest,
    OAuthStartResponse,
    OpenAIServerStatus,
    Provider,
    ProviderModel,
    ProviderPreset,
    SessionsListResponse,
    SshKeyGenerateRequest,
    SshKeyGenerateResponse,
    StartOpenAIServerRequest,
    StreamMessageRequest,
    UnloadModelRequest,
    UpdateAppSettingsRequest,
    UpdateConversationRequest,
    UsageInfo,
)

logger = logging.getLogger(__name__)

_SSE_KEEPALIVE_SEC = 20.0
# The packaged app, then the Vite dev server.
_UI_ORIGINS = ("app://collabchat", "http://127.0.0.1:5173", "http://localhost:5173")


async def _exit_with_parent(parent_pid: int | None, poll_sec: float = 2.0) -> None:
    """Shut down once the desktop app has died without stopping this process."""
    if parent_pid is None:
        return
    while os.getppid() == parent_pid:
        await asyncio.sleep(poll_sec)
    logger.warning("The desktop app is gone; shutting down.")
    os.kill(os.getpid(), signal.SIGTERM)


@contextlib.contextmanager
def _published_address() -> Iterator[None]:
    """Tell agents' bridges how to reach this process, for as long as it runs."""
    file = settings.address_file
    own = json.dumps({"url": f"http://{settings.host}:{settings.port}", "pid": os.getpid()})
    file.write_text(own, encoding="utf-8")
    try:
        yield
    finally:
        # Another copy of the app may have replaced it in the meantime.
        with contextlib.suppress(OSError):
            if file.read_text(encoding="utf-8") == own:
                file.unlink()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize SQLite DB, bind event loop, start idle watchdog and optional OpenAI server."""
    event_bus.bind_loop(asyncio.get_running_loop())
    await db.init()
    await attachments.remove_unused(include_unsent=True)
    await engine_manager.start_watchdog()

    app_cfg = await db.get_settings()
    if app_cfg.openai_auto_start and openai_server.is_port_free("127.0.0.1", app_cfg.openai_port):
        with contextlib.suppress(Exception):
            await openai_server.start(host="127.0.0.1", port=app_cfg.openai_port)

    parent_watch = asyncio.create_task(_exit_with_parent(settings.parent_pid))
    try:
        with _published_address():
            yield
    finally:
        parent_watch.cancel()
        await agent_desk.cancel_all()
        await openai_server.stop()
        await engine_manager.stop_watchdog()
        # A half-finished load or download would leave a VM that nothing watches any more.
        await drive_models.cancel_all()
        await engine_manager.cancel_load()
        await engine_manager.tunnel.stop()
        await colab_bridge.wait_background()


app = FastAPI(
    title="CollabChat Backend",
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(_UI_ORIGINS),
    allow_methods=["*"],
    allow_headers=["*"],
)
# Rejects DNS-rebinding requests, which reach us with a foreign Host header.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])


@app.middleware("http")
async def _reject_foreign_origins(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Stop websites from triggering side effects here: CORS only hides the response from them."""
    origin = request.headers.get("origin")
    if origin is not None and origin not in _UI_ORIGINS:
        return JSONResponse({"detail": "Origin not allowed."}, status_code=403)
    return await call_next(request)


@app.exception_handler(ColabBridgeError)
async def _colab_error(_request: Request, exc: ColabBridgeError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=400)


app.include_router(create_openai_router())
app.include_router(agent_router)


def _sse_format(event_name: str, payload: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload)}\n\n"


# ----------------------------------------------------------------------
# Health & Live Event Stream
# ----------------------------------------------------------------------


@app.get("/api/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    _, cli_version = colab_bridge.resolve_colab_cli_info()
    return HealthResponse(
        status="ok",
        version=__version__,
        backend_port=settings.port,
        openai_server_running=openai_server.is_running,
        openai_server_port=openai_server.port,
        colab_cli_version=cli_version,
    )


@app.get("/api/events")
async def sse_events() -> StreamingResponse:
    async def _gen() -> AsyncIterator[str]:
        with event_bus.subscription() as queue:
            yield _sse_format("engine_status", engine_manager.status.model_dump())
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=_SSE_KEEPALIVE_SEC)
                except TimeoutError:
                    yield ": keepalive\n\n"
                else:
                    yield _sse_format(item["event"], item["data"])

    return StreamingResponse(_gen(), media_type="text/event-stream")


# ----------------------------------------------------------------------
# Auth & Permission Health Center
# ----------------------------------------------------------------------


@app.get("/api/auth/verify", response_model=AuthVerificationReport)
async def auth_verify() -> AuthVerificationReport:
    return await colab_bridge.verify_all_permissions()


@app.post("/api/auth/oauth/start", response_model=OAuthStartResponse)
async def auth_oauth_start() -> OAuthStartResponse:
    try:
        return await colab_bridge.start_oauth_flow()
    except ColabBridgeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/auth/oauth/complete", response_model=AuthVerificationReport)
async def auth_oauth_complete(req: OAuthCompleteRequest) -> AuthVerificationReport:
    try:
        return await colab_bridge.complete_oauth_flow(req.flow_id, req.code)
    except ColabBridgeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/auth/logout")
async def auth_logout() -> dict[str, Any]:
    try:
        return await colab_bridge.logout()
    except ColabBridgeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/auth/ssh-key/generate", response_model=SshKeyGenerateResponse)
async def auth_ssh_key_generate(req: SshKeyGenerateRequest) -> SshKeyGenerateResponse:
    try:
        return await colab_bridge.generate_ed25519_key(key_path=req.key_path, force=req.force)
    except ColabBridgeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# ----------------------------------------------------------------------
# Colab GPUs, Usage, Sessions & DriveFS Consent
# ----------------------------------------------------------------------


@app.get("/api/colab/gpus", response_model=list[GpuSpec])
async def colab_gpus() -> list[GpuSpec]:
    order: list[GpuTier] = ["CPU", "T4", "L4", "G4", "A100", "H100"]
    return [GPU_CATALOG[tier] for tier in order]


@app.get("/api/colab/usage", response_model=UsageInfo)
async def colab_usage() -> UsageInfo:
    return await colab_bridge.get_usage()


@app.get("/api/colab/official-api")
async def colab_official_api() -> dict[str, list[str]]:
    """Check the user's Google Cloud project, and list the GPUs it gives access to."""
    try:
        return {"gpus": await colab_bridge.check_official_api()}
    except ColabBridgeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/colab/sessions", response_model=SessionsListResponse)
async def colab_sessions() -> SessionsListResponse:
    return await colab_bridge.list_sessions()


@app.post("/api/colab/sessions", response_model=ColabSessionInfo)
async def colab_create_session(req: CreateSessionRequest) -> ColabSessionInfo:
    try:
        created = await colab_bridge.create_session(
            name=req.name, gpu=req.gpu, high_mem=req.high_mem
        )
        engine_manager.touch_activity()
        if req.auto_mount_drive:
            mount_res = await colab_bridge.mount_drive(created.name, path=settings.drive_mount_path)
            created.drive_mounted = mount_res.status == "mounted"
        listed = await colab_bridge.list_sessions()
        event_bus.publish("sessions_updated", listed.model_dump())
        return created
    except ColabBridgeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/colab/sessions/{name}")
async def colab_stop_session(name: str) -> dict[str, Any]:
    if name == engine_manager.status.session_name:
        await engine_manager.unload_model(stop_vm=True)
        stopped = True
    else:
        stopped = await colab_bridge.stop_session(name)
    if not stopped:
        raise HTTPException(status_code=404, detail=f"Session '{name}' not found.")
    listed = await colab_bridge.list_sessions()
    event_bus.publish("sessions_updated", listed.model_dump())
    return {"ok": True, "name": name}


@app.post("/api/colab/sessions/stop-all")
async def colab_stop_all_sessions() -> dict[str, Any]:
    # Ends loads and downloads first, or they would keep using (or re-create) a VM.
    await drive_models.cancel_all()
    await engine_manager.unload_model(stop_vm=False)
    count = await colab_bridge.stop_all_sessions()
    listed = await colab_bridge.list_sessions()
    event_bus.publish("sessions_updated", listed.model_dump())
    return {"ok": True, "stopped_count": count}


@app.get("/api/colab/sessions/{name}/url")
async def colab_session_url(name: str) -> dict[str, str]:
    try:
        url = await colab_bridge.get_session_colab_url(name)
        return {"name": name, "url": url}
    except ColabBridgeError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/colab/sessions/{name}/mount-drive", response_model=MountDriveResponse)
async def colab_mount_drive(name: str, req: MountDriveRequest | None = None) -> MountDriveResponse:
    body = req or MountDriveRequest()
    return await colab_bridge.mount_drive(name, path=body.path, timeout_sec=body.timeout_sec)


@app.post("/api/colab/drive-consent/{request_id}/confirm", response_model=DriveConsentPrompt)
async def colab_drive_consent_confirm(request_id: str) -> DriveConsentPrompt:
    try:
        return await colab_bridge.confirm_drive_consent(request_id)
    except ColabBridgeError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/colab/drive-consent/{request_id}/cancel", response_model=DriveConsentPrompt)
async def colab_drive_consent_cancel(request_id: str) -> DriveConsentPrompt:
    try:
        return await colab_bridge.cancel_drive_consent(request_id)
    except ColabBridgeError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/colab/drive-consent/pending", response_model=list[DriveConsentPrompt])
async def colab_drive_consent_pending() -> list[DriveConsentPrompt]:
    return colab_bridge.get_pending_drive_consents()


# ----------------------------------------------------------------------
# Inference Engine, SSH Tunnel, GPU Telemetry & Logs
# ----------------------------------------------------------------------


@app.get("/api/engine/status", response_model=EngineStatus)
async def engine_status() -> EngineStatus:
    return engine_manager.status


@app.post("/api/engine/load", response_model=EngineStatus)
async def engine_load(req: LoadModelRequest) -> EngineStatus:
    return await engine_manager.load_model(req)


@app.post("/api/engine/unload", response_model=EngineStatus)
async def engine_unload(req: UnloadModelRequest | None = None) -> EngineStatus:
    stop_vm = req.stop_vm if req else False
    return await engine_manager.unload_model(stop_vm=stop_vm)


@app.post("/api/engine/tunnel/reconnect")
async def engine_tunnel_reconnect() -> dict[str, Any]:
    ok = await engine_manager.reconnect_tunnel()
    return {"ok": ok, "status": engine_manager.status.model_dump()}


@app.get("/api/engine/telemetry", response_model=GpuTelemetry)
async def engine_telemetry(session_name: str | None = Query(default=None)) -> GpuTelemetry:
    return await engine_manager.get_gpu_telemetry(session_name=session_name)


@app.get("/api/engine/logs", response_model=list[EngineLogEntry])
async def engine_logs(limit: int = Query(default=200, ge=1, le=500)) -> list[EngineLogEntry]:
    return event_bus.get_logs(limit=limit)


@app.delete("/api/engine/logs")
async def engine_clear_logs() -> dict[str, Any]:
    cleared = event_bus.clear_logs()
    return {"ok": True, "cleared": cleared}


@app.put("/api/engine/idle-policy", response_model=EngineStatus)
async def engine_idle_policy(req: IdlePolicyRequest) -> EngineStatus:
    return await engine_manager.set_idle_policy(req)


# ----------------------------------------------------------------------
# Hugging Face / Unsloth Model Hub
# ----------------------------------------------------------------------


@app.get("/api/hub/curated", response_model=list[HubModelSummary])
async def hub_curated() -> list[HubModelSummary]:
    return hf_hub.get_curated()


@app.get("/api/hub/search", response_model=list[HubModelSummary])
async def hub_search(
    q: str = Query(default=""),
    filter_tag: str = Query(default="all"),
    gpu: GpuTier = Query(default="L4"),
    limit: int = Query(default=24, ge=1, le=60),
    image_models: bool = Query(default=False),
) -> list[HubModelSummary]:
    return await hf_hub.search_models(
        q=q, filter_tag=filter_tag, gpu=gpu, limit=limit, image_models=image_models
    )


@app.get("/api/hub/image-models", response_model=list[ImageModel])
async def hub_image_models() -> list[ImageModel]:
    return list(IMAGE_MODELS)


@app.get("/api/hub/repo/{repo_id:path}", response_model=HubRepoDetail)
async def hub_repo_detail(repo_id: str) -> HubRepoDetail:
    try:
        return await hf_hub.get_repo_detail(repo_id)
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=exc.response.status_code,
            detail=f"Hugging Face API error: {exc}",
        ) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get("/api/plan", response_model=ModelPlan)
async def model_plan(
    repo_id: str | None = None,
    filename: str | None = None,
    drive_model_id: str | None = None,
    media: bool = True,
) -> ModelPlan:
    """Longest context and recommended setups of a Hugging Face or Drive model."""
    if drive_model_id:
        record = await db.get_drive_model(drive_model_id)
        if record is None:
            raise HTTPException(status_code=404, detail="This model is not in your library.")
        return await model_planner.for_drive(record)
    if not repo_id:
        raise HTTPException(status_code=400, detail="Name a model.")
    try:
        return await model_planner.for_repo(repo_id, filename=filename, media=media)
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        raise HTTPException(status_code=status, detail=f"Hugging Face answered {status}.") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail="Hugging Face did not answer.") from exc


@app.get("/api/plan/summary")
async def model_plan_summary(repo_id: str) -> dict[str, Any]:
    """The same in short, for agents."""
    return plan_summary(await model_plan(repo_id=repo_id))


# ----------------------------------------------------------------------
# Google Drive Model Library & Downloads
# ----------------------------------------------------------------------


@app.get("/api/drive/models", response_model=DriveModelsResponse)
async def drive_list_models() -> DriveModelsResponse:
    return await drive_models.list_models()


@app.post("/api/drive/sync", response_model=DriveModelsResponse)
async def drive_sync(
    session_name: str | None = Query(default=None),
    allow_temp_vm: bool = Query(default=False),
) -> DriveModelsResponse:
    return await drive_models.sync_from_drive(session_name, allow_temp_vm=allow_temp_vm)


@app.post("/api/drive/download", response_model=DownloadJob)
async def drive_download(req: DriveDownloadRequest) -> DownloadJob:
    return await drive_models.start_download_to_drive(req)


@app.get("/api/drive/downloads", response_model=list[DownloadJob])
async def drive_downloads() -> list[DownloadJob]:
    return await drive_models.list_downloads()


@app.post("/api/drive/downloads/{job_id}/cancel", response_model=DownloadJob)
async def drive_download_cancel(job_id: str) -> DownloadJob:
    job = await drive_models.cancel_download(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Download job '{job_id}' not found.")
    return job


@app.delete("/api/drive/models/{model_id}")
async def drive_delete_model(
    model_id: str,
    delete_from_drive: bool = Query(default=True),
    allow_temp_vm: bool = Query(default=False),
) -> dict[str, Any]:
    ok = await drive_models.delete_model(
        model_id, delete_from_drive=delete_from_drive, allow_temp_vm=allow_temp_vm
    )
    if not ok:
        raise HTTPException(status_code=404, detail=f"Drive model '{model_id}' not found.")
    return {"ok": True, "id": model_id}


# ----------------------------------------------------------------------
# Chat Conversations & SSE Streaming
# ----------------------------------------------------------------------


@app.get("/api/chats", response_model=list[ConversationSummary])
async def chats_list() -> list[ConversationSummary]:
    return await db.list_conversations()


@app.post("/api/chats", response_model=ConversationDetail)
async def chats_create(req: CreateConversationRequest | None = None) -> ConversationDetail:
    body = req or CreateConversationRequest()
    model_id = (
        engine_manager.status.model_name if engine_manager.status.state == "running" else None
    )
    return await db.create_conversation(body, model_id=model_id)


@app.get("/api/chats/{chat_id}", response_model=ConversationDetail)
async def chats_get(chat_id: str) -> ConversationDetail:
    conv = await db.get_conversation(chat_id)
    if conv is None:
        raise HTTPException(status_code=404, detail=f"Conversation '{chat_id}' not found.")
    return conv


@app.patch("/api/chats/{chat_id}", response_model=ConversationDetail)
async def chats_update(chat_id: str, req: UpdateConversationRequest) -> ConversationDetail:
    conv = await db.update_conversation(chat_id, req)
    if conv is None:
        raise HTTPException(status_code=404, detail=f"Conversation '{chat_id}' not found.")
    return conv


@app.delete("/api/chats/{chat_id}")
async def chats_delete(chat_id: str) -> dict[str, Any]:
    ok = await db.delete_conversation(chat_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Conversation '{chat_id}' not found.")
    await attachments.remove_unused()
    return {"ok": True, "id": chat_id}


@app.delete("/api/chats/{chat_id}/messages/{message_id}")
async def chats_delete_message(chat_id: str, message_id: str) -> dict[str, Any]:
    ok = await db.delete_message(chat_id, message_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Message not found.")
    await attachments.remove_unused()
    return {"ok": True, "id": message_id}


@app.post("/api/chats/{chat_id}/messages/stream")
async def chats_stream_message(chat_id: str, req: StreamMessageRequest) -> StreamingResponse:
    if req.regenerate_from_message_id:
        await db.delete_messages_from(chat_id, req.regenerate_from_message_id)
        await attachments.remove_unused()
    chat = await db.get_conversation(chat_id)
    if chat is None:
        raise HTTPException(status_code=404, detail=f"Conversation '{chat_id}' not found.")
    user_message = await add_user_message(chat, req)

    async def _stream_events() -> AsyncIterator[str]:
        if user_message is not None:
            yield _sse_format("user_message", user_message.model_dump())
        current = await db.get_conversation(chat_id)
        if current is None:
            return
        async with contextlib.aclosing(answer(current, req)) as events:
            async for name, payload in events:
                yield _sse_format(name, payload)

    return StreamingResponse(_stream_events(), media_type="text/event-stream")


# ----------------------------------------------------------------------
# Attachments
# ----------------------------------------------------------------------


@app.post("/api/attachments", response_model=Attachment)
async def attachments_upload(
    request: Request, name: str = Query(min_length=1, max_length=255)
) -> Attachment:
    """Store a file, sent as the raw request body, for the next message."""
    limit = attachments.MAX_BYTES[attachments.kind_of(name)]
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > limit:
            break  # save_upload reports the limit
    try:
        return await attachments.save_upload(name, bytes(data))
    except attachments.AttachmentError as exc:
        raise HTTPException(status_code=422, detail=f"{name}: {exc}") from exc


@app.get("/api/attachments/{attachment_id}")
async def attachments_get(attachment_id: str) -> FileResponse:
    found = await db.get_attachments([attachment_id])
    if not found or not attachments.file_path(found[0]).exists():
        raise HTTPException(status_code=404, detail="This file no longer exists.")
    return FileResponse(
        attachments.file_path(found[0]),
        media_type=found[0].mime,
        filename=found[0].name,
        content_disposition_type="inline",
        headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private, max-age=86400"},
    )


# ----------------------------------------------------------------------
# Online Providers
# ----------------------------------------------------------------------


@app.exception_handler(ProviderError)
async def _provider_error(_request: Request, exc: ProviderError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=400)


@app.get("/api/providers/presets", response_model=list[ProviderPreset])
async def providers_presets() -> list[ProviderPreset]:
    return list(PRESETS)


@app.get("/api/providers", response_model=list[Provider])
async def providers_list() -> list[Provider]:
    return await db.list_providers()


@app.post("/api/providers", response_model=Provider)
async def providers_add(req: AddProviderRequest) -> Provider:
    return await providers.add(req)


@app.delete("/api/providers/{provider_id}")
async def providers_remove(provider_id: str) -> dict[str, Any]:
    if not await providers.remove(provider_id):
        raise HTTPException(status_code=404, detail="This provider was already removed.")
    return {"ok": True, "id": provider_id}


@app.get("/api/providers/{provider_id}/models", response_model=list[ProviderModel])
async def providers_models(provider_id: str) -> list[ProviderModel]:
    return await providers.list_models(provider_id)


# ----------------------------------------------------------------------
# Developer OpenAI Local Server & Request Logs
# ----------------------------------------------------------------------


@app.get("/api/server/status", response_model=OpenAIServerStatus)
async def server_status() -> OpenAIServerStatus:
    return await openai_server.status()


@app.post("/api/server/start", response_model=OpenAIServerStatus)
async def server_start(req: StartOpenAIServerRequest | None = None) -> OpenAIServerStatus:
    body = req or StartOpenAIServerRequest()
    try:
        status = await openai_server.start(
            host=body.host, port=body.port, cors_enabled=body.cors_enabled
        )
        event_bus.publish("openai_server", status.model_dump())
        return status
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/server/stop", response_model=OpenAIServerStatus)
async def server_stop() -> OpenAIServerStatus:
    status = await openai_server.stop()
    event_bus.publish("openai_server", status.model_dump())
    return status


@app.get("/api/server/logs", response_model=list[ApiRequestLog])
async def server_logs(limit: int = Query(default=200, ge=1, le=500)) -> list[ApiRequestLog]:
    return await db.list_api_logs(limit=limit)


@app.delete("/api/server/logs")
async def server_clear_logs() -> dict[str, Any]:
    deleted = await db.clear_api_logs()
    return {"ok": True, "deleted": deleted}


# ----------------------------------------------------------------------
# Application Settings
# ----------------------------------------------------------------------


@app.get("/api/settings", response_model=AppSettingsModel)
async def get_app_settings() -> AppSettingsModel:
    return await db.get_settings()


@app.patch("/api/settings", response_model=AppSettingsModel)
async def update_app_settings(req: UpdateAppSettingsRequest) -> AppSettingsModel:
    updated = await db.update_settings(req)
    await engine_manager.set_idle_policy(
        IdlePolicyRequest(
            idle_timeout_min=updated.idle_timeout_min,
            stop_vm_on_idle=updated.stop_vm_on_idle,
        )
    )
    return updated


def run() -> None:
    """CLI entrypoint for launching the CollabChat sidecar."""
    uvicorn.run(
        "collabchat_backend.main:app",
        host=settings.host,
        port=settings.port,
        log_level="info",
    )


if __name__ == "__main__":
    run()
