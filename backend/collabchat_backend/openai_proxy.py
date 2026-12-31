"""OpenAI-compatible /v1/* proxy router, <think> parser, and toggleable standalone server."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import socket
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx
import uvicorn
from fastapi import APIRouter, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse

from collabchat_backend.config import settings
from collabchat_backend.db import db
from collabchat_backend.engine_manager import engine_manager
from collabchat_backend.event_bus import event_bus, utc_now_iso
from collabchat_backend.schemas import ApiRequestLog, OpenAIServerStatus

logger = logging.getLogger(__name__)

_OPEN_TAG = "<think>"
_CLOSE_TAG = "</think>"


def extract_think_stream_chunk(
    delta_content: str,
    delta_reasoning: str | None,
    in_think: bool,
) -> tuple[str, str, bool]:
    """Separate reasoning text from assistant content for a single delta chunk.

    Returns ``(visible_content, reasoning_text, next_in_think)``.
    Handles explicit ``delta.reasoning_content`` as well as inline
    ``<think>...</think>`` blocks.
    """
    reasoning_parts: list[str] = []
    if delta_reasoning:
        reasoning_parts.append(delta_reasoning)

    content_parts: list[str] = []
    text = delta_content or ""
    idx = 0
    while idx < len(text):
        if in_think:
            close_pos = text.find(_CLOSE_TAG, idx)
            if close_pos == -1:
                reasoning_parts.append(text[idx:])
                break
            reasoning_parts.append(text[idx:close_pos])
            idx = close_pos + len(_CLOSE_TAG)
            in_think = False
        else:
            open_pos = text.find(_OPEN_TAG, idx)
            if open_pos == -1:
                content_parts.append(text[idx:])
                break
            content_parts.append(text[idx:open_pos])
            idx = open_pos + len(_OPEN_TAG)
            in_think = True

    return "".join(content_parts), "".join(reasoning_parts), in_think


class ThinkStreamBuffer:
    """Stateful stream splitter handling <think> / </think> tags split across SSE chunks."""

    def __init__(self) -> None:
        self.in_think = False
        self._carry = ""

    def feed(self, delta_content: str, delta_reasoning: str | None = None) -> tuple[str, str]:
        """Feed one streamed delta and return ``(visible_content, reasoning_chunk)``."""
        combined = self._carry + (delta_content or "")
        self._carry = ""

        # Hold back trailing partial prefix of "<think>" or "</think>" so split tags never leak.
        target_tag = _CLOSE_TAG if self.in_think else _OPEN_TAG
        for prefix_len in range(min(len(target_tag) - 1, len(combined)), 0, -1):
            if combined.endswith(target_tag[:prefix_len]):
                self._carry = combined[-prefix_len:]
                combined = combined[:-prefix_len]
                break

        visible, reasoning, self.in_think = extract_think_stream_chunk(
            combined, delta_reasoning, self.in_think
        )
        return visible, reasoning

    def flush(self) -> tuple[str, str]:
        """Flush any buffered trailing characters at end of stream."""
        if not self._carry:
            return "", ""
        rem = self._carry
        self._carry = ""
        visible, reasoning, self.in_think = extract_think_stream_chunk(rem, None, self.in_think)
        return visible, reasoning


def _upstream_base_url() -> str:
    return f"http://127.0.0.1:{engine_manager.status.tunnel_local_port}/v1"


def _engine_unavailable_response() -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={
            "error": {
                "message": "CollabChat inference engine is not running or SSH tunnel is disconnected.",
                "type": "service_unavailable",
                "code": "engine_not_ready",
            }
        },
    )


async def _record_api_log(
    *,
    method: str,
    path: str,
    model: str | None,
    status_code: int,
    duration_ms: float,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    tok_per_sec: float | None = None,
    stream: bool = False,
    client_ip: str = "127.0.0.1",
    error: str | None = None,
) -> None:
    entry = ApiRequestLog(
        id=uuid.uuid4().hex[:16],
        timestamp=utc_now_iso(),
        method=method,
        path=path,
        model=model,
        status_code=status_code,
        duration_ms=round(duration_ms, 2),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        tok_per_sec=round(tok_per_sec, 2) if tok_per_sec is not None else None,
        stream=stream,
        client_ip=client_ip,
        error=error,
    )
    await db.add_api_log(entry)
    event_bus.publish("api_request_log", entry.model_dump())


def _token_counts(usage: dict[str, Any]) -> tuple[int | None, int | None]:
    """Tokens sent and received, as OpenAI's or Anthropic's format names them."""
    sent = usage.get("prompt_tokens", usage.get("input_tokens"))
    if sent is not None:
        # Anthropic's format leaves out what came from the cache; OpenAI's includes it.
        sent += usage.get("cache_read_input_tokens") or 0
    return (
        sent,
        usage.get("completion_tokens", usage.get("output_tokens")),
    )


def _blocks(content: Any) -> list[Any]:
    return [{"type": "text", "text": content}] if isinstance(content, str) else list(content or [])


def fold_late_system_messages(messages: list[Any], *, first_may_stay: bool) -> list[Any]:
    """Turn system messages inside a conversation into text of the user's message there.

    Agents such as Claude Code send them, but the chat templates of many open models only allow
    one at the start and fail otherwise. They stay in their place, so that the engine can reuse
    what it has already read. Neighbouring user messages are joined, because other templates
    insist on alternating roles.
    """
    result: list[Any] = []
    joins_next = False
    for index, message in enumerate(messages):
        role = message.get("role") if isinstance(message, dict) else None
        is_late = role in ("system", "developer") and not (first_may_stay and index == 0)
        if is_late:
            text = [
                {**block, "text": f"<system>\n{block['text']}\n</system>"}
                for block in _blocks(message.get("content"))
                if block.get("type") == "text"
            ]
            message = {"role": "user", "content": text}
        previous = result[-1] if result else None
        follows_user = isinstance(previous, dict) and previous.get("role") == "user"
        if (is_late or (joins_next and role == "user")) and follows_user:
            joined = _blocks(previous.get("content")) + _blocks(message.get("content"))
            result[-1] = {**previous, "content": joined}
        else:
            result.append(message)
        joins_next = is_late
    return result


def _bad_gateway_body(exc: Exception) -> bytes:
    return json.dumps(
        {"error": {"message": f"Upstream error: {exc}", "type": "bad_gateway"}}
    ).encode()


def create_openai_router() -> APIRouter:
    """Create FastAPI APIRouter exposing /v1/models, chat/completions, completions, embeddings."""
    router = APIRouter(prefix="/v1", tags=["openai-proxy"])

    @router.get("/models")
    async def list_models(request: Request) -> Response:
        start = time.perf_counter()
        client_ip = request.client.host if request.client else "127.0.0.1"
        if engine_manager.status.state != "running" or not engine_manager.status.tunnel_connected:
            await _record_api_log(
                method="GET",
                path="/v1/models",
                model=None,
                status_code=503,
                duration_ms=(time.perf_counter() - start) * 1000.0,
                client_ip=client_ip,
                error="Engine not ready",
            )
            return _engine_unavailable_response()

        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.get(f"{_upstream_base_url()}/models")
            elapsed = (time.perf_counter() - start) * 1000.0
            await _record_api_log(
                method="GET",
                path="/v1/models",
                model=engine_manager.status.model_name,
                status_code=resp.status_code,
                duration_ms=elapsed,
                client_ip=client_ip,
            )
            return Response(
                content=resp.content,
                status_code=resp.status_code,
                media_type=resp.headers.get("content-type", "application/json"),
            )
        except Exception as exc:
            elapsed = (time.perf_counter() - start) * 1000.0
            await _record_api_log(
                method="GET",
                path="/v1/models",
                model=engine_manager.status.model_name,
                status_code=502,
                duration_ms=elapsed,
                client_ip=client_ip,
                error=str(exc),
            )
            return JSONResponse(
                status_code=502,
                content={"error": {"message": f"Upstream error: {exc}", "type": "bad_gateway"}},
            )

    async def _proxy_post(request: Request, subpath: str) -> Response:
        start = time.perf_counter()
        client_ip = request.client.host if request.client else "127.0.0.1"
        raw_body = await request.body()
        content_type = request.headers.get("content-type", "application/json")
        # Image edits are uploaded as forms, which are passed on as they are.
        is_form = content_type.startswith("multipart/form-data")
        try:
            payload = json.loads(raw_body.decode("utf-8")) if raw_body and not is_form else {}
        except ValueError:
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "message": "Invalid JSON request body.",
                        "type": "invalid_request_error",
                    }
                },
            )

        if isinstance(messages := payload.get("messages"), list):
            # In the Anthropic format the system prompt is a field of its own.
            folded = fold_late_system_messages(
                messages, first_may_stay=not subpath.startswith("/messages")
            )
            if folded != messages:
                raw_body = json.dumps({**payload, "messages": folded}).encode("utf-8")

        model_name = payload.get("model") or engine_manager.status.model_name
        is_stream = bool(payload.get("stream", False))

        if engine_manager.status.state != "running" or not engine_manager.status.tunnel_connected:
            await _record_api_log(
                method="POST",
                path=f"/v1{subpath}",
                model=model_name,
                status_code=503,
                duration_ms=(time.perf_counter() - start) * 1000.0,
                stream=is_stream,
                client_ip=client_ip,
                error="Engine not ready",
            )
            return _engine_unavailable_response()

        engine_manager.touch_activity()
        upstream_url = f"{_upstream_base_url()}{subpath}"
        forward_headers = {"Content-Type": content_type if is_form else "application/json"}
        if auth := request.headers.get("authorization"):
            forward_headers["Authorization"] = auth

        if not is_stream:
            try:
                async with httpx.AsyncClient(timeout=None) as client:
                    resp = await client.post(
                        upstream_url, content=raw_body, headers=forward_headers
                    )
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                prompt_toks = None
                comp_toks = None
                tps = None
                try:
                    data = resp.json()
                    usage = data.get("usage") or {}
                    prompt_toks, comp_toks = _token_counts(usage)
                    if comp_toks and elapsed_ms > 0:
                        tps = comp_toks / (elapsed_ms / 1000.0)
                except ValueError:
                    pass
                await _record_api_log(
                    method="POST",
                    path=f"/v1{subpath}",
                    model=model_name,
                    status_code=resp.status_code,
                    duration_ms=elapsed_ms,
                    prompt_tokens=prompt_toks,
                    completion_tokens=comp_toks,
                    tok_per_sec=tps,
                    stream=False,
                    client_ip=client_ip,
                )
                return Response(
                    content=resp.content,
                    status_code=resp.status_code,
                    media_type=resp.headers.get("content-type", "application/json"),
                )
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                await _record_api_log(
                    method="POST",
                    path=f"/v1{subpath}",
                    model=model_name,
                    status_code=502,
                    duration_ms=elapsed_ms,
                    stream=False,
                    client_ip=client_ip,
                    error=str(exc),
                )
                return JSONResponse(
                    status_code=502,
                    content={"error": {"message": f"Upstream error: {exc}", "type": "bad_gateway"}},
                )

        # Opened before replying so that an engine error keeps its HTTP status.
        client = httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10.0))
        try:
            upstream_resp = await client.send(
                client.build_request(
                    "POST", upstream_url, content=raw_body, headers=forward_headers
                ),
                stream=True,
            )
            error_body = await upstream_resp.aread() if upstream_resp.status_code >= 400 else None
        except httpx.HTTPError as exc:
            await client.aclose()
            upstream_resp, error_body = None, _bad_gateway_body(exc)
        if upstream_resp is None or error_body is not None:
            await client.aclose()
            status = upstream_resp.status_code if upstream_resp is not None else 502
            await _record_api_log(
                method="POST",
                path=f"/v1{subpath}",
                model=model_name,
                status_code=status,
                duration_ms=(time.perf_counter() - start) * 1000.0,
                stream=True,
                client_ip=client_ip,
                error=(error_body or b"")[:400].decode("utf-8", "replace"),
            )
            return Response(content=error_body, status_code=status, media_type="application/json")

        async def _stream_generator() -> AsyncIterator[bytes]:
            first_token_time: float | None = None
            chunk_tokens = 0
            prompt_toks: int | None = None
            comp_toks: int | None = None
            status_code = upstream_resp.status_code
            err_msg: str | None = None

            try:
                async with contextlib.aclosing(client), contextlib.aclosing(upstream_resp):
                    async for line in upstream_resp.aiter_lines():
                        if not line:
                            yield b"\n"
                            continue
                        yield (line + "\n").encode("utf-8")
                        if line.startswith("data: "):
                            data_part = line[6:].strip()
                            if data_part == "[DONE]":
                                continue
                            try:
                                chunk_json = json.loads(data_part)
                                # The Anthropic format sends typed events, one per piece of text.
                                if chunk_json.get("type") == "content_block_delta":
                                    first_token_time = first_token_time or time.perf_counter()
                                    chunk_tokens += 1
                                choices = chunk_json.get("choices") or []
                                if choices:
                                    delta = choices[0].get("delta") or {}
                                    if (
                                        delta.get("content")
                                        or delta.get("reasoning_content")
                                        or delta.get("tool_calls")
                                        or choices[0].get("text")
                                    ):
                                        if first_token_time is None:
                                            first_token_time = time.perf_counter()
                                        chunk_tokens += 1
                                # Anthropic's format reports the input in its first event.
                                opening = chunk_json.get("message") or {}
                                usage = chunk_json.get("usage") or opening.get("usage")
                                if isinstance(usage, dict):
                                    sent, received = _token_counts(usage)
                                    prompt_toks = prompt_toks if sent is None else sent
                                    comp_toks = comp_toks if received is None else received
                            except ValueError:
                                pass
            except Exception as exc:
                err_msg = str(exc)
                status_code = 502
                yield b"data: " + _bad_gateway_body(exc) + b"\n\n"
            finally:
                total_ms = (time.perf_counter() - start) * 1000.0
                final_comp = comp_toks if comp_toks is not None else (chunk_tokens or None)
                gen_sec = (
                    max(0.05, time.perf_counter() - first_token_time)
                    if first_token_time is not None
                    else max(0.05, total_ms / 1000.0)
                )
                tps = (final_comp / gen_sec) if final_comp else None
                engine_manager.touch_activity()
                await _record_api_log(
                    method="POST",
                    path=f"/v1{subpath}",
                    model=model_name,
                    status_code=status_code,
                    duration_ms=total_ms,
                    prompt_tokens=prompt_toks,
                    completion_tokens=final_comp,
                    tok_per_sec=tps,
                    stream=True,
                    client_ip=client_ip,
                    error=err_msg,
                )

        return StreamingResponse(_stream_generator(), media_type="text/event-stream")

    @router.post("/chat/completions")
    async def chat_completions(request: Request) -> Response:
        return await _proxy_post(request, "/chat/completions")

    # The Anthropic format, which lets Claude Code and similar agents use the loaded model.
    @router.post("/messages")
    async def messages(request: Request) -> Response:
        return await _proxy_post(request, "/messages")

    @router.post("/messages/count_tokens")
    async def count_tokens(request: Request) -> Response:
        return await _proxy_post(request, "/messages/count_tokens")

    @router.post("/responses")
    async def responses(request: Request) -> Response:
        return await _proxy_post(request, "/responses")

    @router.post("/completions")
    async def completions(request: Request) -> Response:
        return await _proxy_post(request, "/completions")

    @router.post("/embeddings")
    async def embeddings(request: Request) -> Response:
        return await _proxy_post(request, "/embeddings")

    @router.post("/images/generations")
    async def image_generations(request: Request) -> Response:
        return await _proxy_post(request, "/images/generations")

    @router.post("/images/edits")
    async def image_edits(request: Request) -> Response:
        return await _proxy_post(request, "/images/edits")

    return router


class StandaloneOpenAIServer:
    """Manages a toggleable secondary uvicorn OpenAI API server on localhost:<port>."""

    def __init__(self) -> None:
        self.host: str = "127.0.0.1"
        self.port: int = settings.openai_default_port
        self.cors_enabled: bool = False
        self._server: uvicorn.Server | None = None
        self._task: asyncio.Task[None] | None = None

    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    @staticmethod
    def is_port_free(host: str, port: int) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, port))
                return True
            except OSError:
                return False

    async def status(self) -> OpenAIServerStatus:
        req_count = await db.count_api_logs()
        return OpenAIServerStatus(
            running=self.is_running,
            host=self.host,
            port=self.port,
            base_url=f"http://{self.host}:{self.port}/v1",
            cors_enabled=self.cors_enabled,
            active_model=engine_manager.status.model_name
            if engine_manager.status.state == "running"
            else None,
            tunnel_ready=engine_manager.status.tunnel_connected,
            request_count=req_count,
        )

    async def start(
        self,
        host: str = "127.0.0.1",
        port: int = settings.openai_default_port,
        cors_enabled: bool = False,
    ) -> OpenAIServerStatus:
        if (
            self.is_running
            and self.host == host
            and self.port == port
            and self.cors_enabled == cors_enabled
        ):
            return await self.status()

        await self.stop()

        if not self.is_port_free(host, port):
            raise RuntimeError(f"Port {port} on {host} is already in use.")

        self.host = host
        self.port = port
        self.cors_enabled = cors_enabled

        sub_app = FastAPI(title="CollabChat OpenAI Local API", version="0.1.0")
        if cors_enabled:
            sub_app.add_middleware(
                CORSMiddleware,
                allow_origins=["*"],
                allow_credentials=False,
                allow_methods=["*"],
                allow_headers=["*"],
            )
        sub_app.include_router(create_openai_router())

        config = uvicorn.Config(
            sub_app,
            host=host,
            port=port,
            # The logging setup is process-wide, so it stays with the main server.
            log_config=None,
            access_log=False,
        )
        server = uvicorn.Server(config)
        # Prevent uvicorn from hijacking SIGINT/SIGTERM of the primary FastAPI process.
        server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        self._server = server

        async def _serve() -> None:
            try:
                await server.serve()
            except SystemExit:
                logger.warning("Standalone OpenAI server exited (port=%s)", port)
            except Exception as exc:
                logger.warning("Standalone OpenAI server error: %s", exc)

        self._task = asyncio.create_task(_serve())
        # Give uvicorn a moment to bind socket
        for _ in range(20):
            if server.started or self._task.done():
                break
            await asyncio.sleep(0.05)

        event_bus.add_log(
            "info",
            "openai-server",
            f"Standalone OpenAI API server listening on http://{host}:{port}/v1",
        )
        return await self.status()

    async def stop(self) -> OpenAIServerStatus:
        if self._server is not None:
            self._server.should_exit = True
        if self._task is not None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(self._task, timeout=5.0)
        self._server = None
        self._task = None
        return await self.status()


openai_server = StandaloneOpenAIServer()
