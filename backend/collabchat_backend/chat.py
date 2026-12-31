"""Answers chat messages with the model on the Colab GPU or one of an online provider."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import anyio
import httpx

from collabchat_backend import attachments as files
from collabchat_backend.db import db
from collabchat_backend.engine_manager import engine_manager
from collabchat_backend.openai_proxy import ThinkStreamBuffer
from collabchat_backend.providers import ProviderError, error_text, providers
from collabchat_backend.schemas import (
    Attachment,
    ChatMessage,
    ConversationDetail,
    EngineType,
    InferenceParams,
    MessageMetrics,
    Provider,
    ProviderModel,
    StreamMessageRequest,
    UpdateConversationRequest,
)

logger = logging.getLogger(__name__)

# (event name, payload) pairs for the UI's event stream.
Event = tuple[str, dict[str, Any]]

_MEDIA_NAMES = {"image": "images", "audio": "audio", "video": "videos"}
# Thinking counts towards Claude's output limit, so it gets room beyond the wanted reply length.
_CLAUDE_THINKING_TOKENS = 8192
# Dropped, one by one, when a model rejects them: which are allowed differs per model.
_OPTIONAL_FIELDS = (
    "temperature", "top_p", "seed", "stop", "stream_options", "size", "response_format",
)  # fmt: skip


class ChatError(RuntimeError):
    """The message cannot be answered; the text is written for the user."""


@dataclass(frozen=True)
class Target:
    """The model that answers, wherever it runs."""

    name: str
    base_url: str
    model: ProviderModel
    provider: Provider | None = None
    engine: EngineType | None = None
    gpu: str | None = None
    headers: dict[str, str] = field(default_factory=dict)


@dataclass
class Delta:
    """One step of a streamed reply, in the same form for every kind of API."""

    text: str = ""
    reasoning: str = ""
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish: str | None = None


async def _resolve_target(req: StreamMessageRequest) -> Target:
    if req.provider_id and req.provider_model:
        provider = await providers.get(req.provider_id)
        return Target(
            name=provider.name,
            base_url=provider.base_url,
            model=await providers.find_model(provider.id, req.provider_model),
            provider=provider,
            headers=await providers.headers(provider),
        )
    status = engine_manager.status
    if status.state != "running" or not status.tunnel_connected:
        raise ChatError("No model is currently loaded on a Colab GPU. Load a model first.")
    name = status.model_name or "local-model"
    return Target(
        name="The engine",
        base_url=f"http://127.0.0.1:{status.tunnel_local_port}/v1",
        model=ProviderModel(
            id=name, name=name, inputs=status.inputs, creates_images=status.creates_images
        ),
        engine=status.engine,
        gpu=status.gpu,
    )


# ----------------------------------------------------------------------
# Building requests
# ----------------------------------------------------------------------


def _with_documents(message: ChatMessage, model: ProviderModel) -> str:
    """The message text, preceded by its documents and notes about media the model cannot take."""
    parts = []
    for item in message.attachments:
        if item.kind == "document":
            text = files.file_path(item).read_text(encoding="utf-8")
            parts.append(f'<document name="{item.name}">\n{text}\n</document>')
        elif message.role == "assistant":
            parts.append(f"[You created the image {item.name}]")
        elif item.kind not in model.inputs:
            parts.append(f"[Attached {item.kind} {item.name}, which you cannot open]")
    return "\n\n".join([*parts, message.content] if message.content else parts)


def _media(message: ChatMessage, model: ProviderModel) -> list[Attachment]:
    if message.role != "user":
        return []
    return [a for a in message.attachments if a.kind in model.inputs]


def _openai_part(item: Attachment, engine: EngineType | None) -> dict[str, Any]:
    data = files.read_base64(item)
    if item.kind == "image":
        return {"type": "image_url", "image_url": {"url": f"data:{item.mime};base64,{data}"}}
    if item.kind == "audio":
        audio_format = "mp3" if item.mime == "audio/mpeg" else "wav"
        return {"type": "input_audio", "input_audio": {"data": data, "format": audio_format}}
    if engine == "llama.cpp":
        return {"type": "input_video", "input_video": {"data": data}}
    return {"type": "video_url", "video_url": {"url": f"data:{item.mime};base64,{data}"}}


def _claude_part(item: Attachment) -> dict[str, Any]:
    source = {"type": "base64", "media_type": item.mime, "data": files.read_base64(item)}
    return {"type": "image", "source": source}


def build_messages(messages: list[ChatMessage], target: Target) -> list[dict[str, Any]]:
    """Convert stored messages to the target's format, leaving out empty ones."""
    claude = target.provider is not None and target.provider.kind == "anthropic"
    result: list[dict[str, Any]] = []
    for message in messages:
        text = _with_documents(message, target.model)
        media = [
            _claude_part(a) if claude else _openai_part(a, target.engine)
            for a in _media(message, target.model)
        ]
        if media:
            content = [*media, *([{"type": "text", "text": text}] if text else [])]
            result.append({"role": message.role, "content": content})
        elif text:
            result.append({"role": message.role, "content": text})
    return result


def _openai_payload(
    target: Target, messages: list[dict[str, Any]], system: str, params: InferenceParams
) -> dict[str, Any]:
    if system.strip():
        messages = [{"role": "system", "content": system}, *messages]
    payload: dict[str, Any] = {
        "model": target.model.id,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": params.temperature,
        "top_p": params.top_p,
        "max_tokens": params.max_tokens,
    }
    if params.seed is not None:
        payload["seed"] = params.seed
    if params.stop:
        payload["stop"] = params.stop
    if target.engine == "llama.cpp":
        payload["top_k"] = params.top_k
        payload["repeat_penalty"] = params.repeat_penalty
        payload["chat_template_kwargs"] = {"enable_thinking": params.enable_thinking}
    return payload


def _claude_payload(
    target: Target, messages: list[dict[str, Any]], system: str, params: InferenceParams
) -> dict[str, Any]:
    # This API version takes no temperature, top_p or top_k.
    payload: dict[str, Any] = {"model": target.model.id, "messages": messages, "stream": True}
    if system.strip():
        payload["system"] = system
    if params.stop:
        payload["stop_sequences"] = params.stop
    max_tokens = params.max_tokens
    if params.enable_thinking and "adaptive" in target.model.thinking_modes:
        payload["thinking"] = {"type": "adaptive", "display": "summarized"}
        max_tokens += _CLAUDE_THINKING_TOKENS
    elif not params.enable_thinking and "disabled" in target.model.thinking_modes:
        payload["thinking"] = {"type": "disabled"}
    payload["max_tokens"] = min(max_tokens, target.model.max_output_tokens or max_tokens)
    return payload


def adapt_payload(payload: dict[str, Any], error: str) -> dict[str, Any] | None:
    """The request without the setting that `error` complains about; None if it is not that."""
    if "max_tokens" in payload and "max_completion_tokens" in error:
        changed = {k: v for k, v in payload.items() if k != "max_tokens"}
        return {**changed, "max_completion_tokens": payload["max_tokens"]}
    rejected = next((k for k in _OPTIONAL_FIELDS if k in payload and k in error), None)
    return {k: v for k, v in payload.items() if k != rejected} if rejected else None


# ----------------------------------------------------------------------
# Talking to the model
# ----------------------------------------------------------------------


async def _events(
    client: httpx.AsyncClient, url: str, payload: dict[str, Any], target: Target
) -> AsyncIterator[dict[str, Any]]:
    """POST a streaming request and yield the JSON of each event."""
    request: dict[str, Any] | None = payload
    while request is not None:
        async with client.stream("POST", url, json=request, headers=target.headers) as resp:
            if resp.status_code >= 400:
                body = await resp.aread()
                if resp.status_code == 400:
                    request = adapt_payload(request, body.decode("utf-8", "replace"))
                    if request is not None:
                        continue
                raise ChatError(error_text(target.name, resp.status_code, body))
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                try:
                    event = json.loads(line[5:])
                except ValueError:
                    continue  # "[DONE]"
                if not isinstance(event, dict):
                    continue
                if event.get("error"):
                    body = json.dumps(event).encode()
                    raise ChatError(error_text(target.name, resp.status_code, body))
                yield event
            return


async def _stream_openai(
    client: httpx.AsyncClient, target: Target, payload: dict[str, Any]
) -> AsyncIterator[Delta]:
    splitter = ThinkStreamBuffer()
    async for event in _events(client, f"{target.base_url}/chat/completions", payload, target):
        usage = event.get("usage") or {}
        step = Delta(
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )
        if choices := event.get("choices"):
            delta = choices[0].get("delta") or {}
            step.text, step.reasoning = splitter.feed(
                delta.get("content") or "",
                delta.get("reasoning_content") or delta.get("reasoning"),
            )
            step.finish = choices[0].get("finish_reason")
        yield step
    text, reasoning = splitter.flush()
    yield Delta(text=text, reasoning=reasoning)


async def _stream_claude(
    client: httpx.AsyncClient, target: Target, payload: dict[str, Any]
) -> AsyncIterator[Delta]:
    async for event in _events(client, f"{target.base_url}/messages", payload, target):
        kind = event.get("type")
        if kind == "message_start":
            usage = event["message"].get("usage") or {}
            yield Delta(prompt_tokens=usage.get("input_tokens"))
        elif kind == "content_block_delta":
            delta = event["delta"]
            yield Delta(text=delta.get("text") or "", reasoning=delta.get("thinking") or "")
        elif kind == "message_delta":
            reason = event["delta"].get("stop_reason")
            yield Delta(
                completion_tokens=(event.get("usage") or {}).get("output_tokens"),
                finish="length" if reason == "max_tokens" else reason,
            )


def _fitting_size(width: int, height: int, area: int = 1024 * 1024) -> str:
    """A size with the same proportions, about one megapixel at most, that the model can make."""
    scale = min(1.0, (area / (width * height)) ** 0.5)
    sides = [max(256, round(side * scale / 16) * 16) for side in (width, height)]
    return f"{sides[0]}x{sides[1]}"


async def _create_image(
    client: httpx.AsyncClient, target: Target, message: ChatMessage, size: str | None
) -> bytes:
    """Create an image from the message, or change the images attached to it."""
    sources = _media(message, target.model)
    fields: dict[str, Any] = {"model": target.model.id, "prompt": message.content, "n": 1}
    if not sources:
        fields["size"] = size or "1024x1024"
        if target.provider:
            fields["response_format"] = "b64_json"
    elif target.engine:
        fields["size"] = _fitting_size(*await files.image_dimensions(sources[0]))

    while True:
        if sources:
            uploads = [
                ("image[]", (a.stored_name, files.file_path(a).read_bytes(), a.mime))
                for a in sources
            ]
            data = {k: str(v) for k, v in fields.items()}
            request = {"url": f"{target.base_url}/images/edits", "data": data, "files": uploads}
        else:
            request = {"url": f"{target.base_url}/images/generations", "json": fields}
        resp = await client.post(**request, headers=target.headers)
        changed = adapt_payload(fields, resp.text) if resp.status_code == 400 else None
        if changed is None:
            break
        fields = changed
    if resp.status_code >= 400:
        raise ChatError(error_text(target.name, resp.status_code, resp.content))
    try:
        result = resp.json()["data"][0]
        if result.get("b64_json"):
            return base64.b64decode(result["b64_json"])
        url = httpx.URL(result["url"])
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise ChatError(f"{target.name} returned no image.") from exc
    if url.scheme != "https":
        raise ChatError(f"{target.name} returned an image address that is not secure.")
    # A storage link, so the API key is not sent along.
    image = await client.get(url, follow_redirects=True)
    image.raise_for_status()
    return image.content


# ----------------------------------------------------------------------
# Answering
# ----------------------------------------------------------------------


async def add_user_message(
    chat: ConversationDetail, req: StreamMessageRequest
) -> ChatMessage | None:
    """Store the new message; None when `req` only asks for another reply to the last one."""
    attached = await db.get_attachments(req.attachment_ids)
    text = req.content.strip()
    last = chat.messages[-1] if chat.messages else None
    repeated = last is not None and last.role == "user" and last.content == req.content
    if not attached and (not text or repeated):
        return None
    message = await db.add_message(chat.id, "user", req.content, attachments=attached)
    if chat.title == "New Chat":
        title = text or attached[0].name
        short = title[:48] + ("..." if len(title) > 48 else "")
        await db.update_conversation(chat.id, UpdateConversationRequest(title=short))
    return message


def _check_attachments(message: ChatMessage, model: ProviderModel) -> None:
    for item in message.attachments:
        if item.kind == "document" and not model.creates_images:
            continue
        if item.kind not in model.inputs:
            what = _MEDIA_NAMES.get(item.kind, "documents")
            raise ChatError(f"{model.name} cannot open {what}. Choose a model that can.")


async def answer(chat: ConversationDetail, req: StreamMessageRequest) -> AsyncIterator[Event]:
    """Reply to the last message of `chat`, store the reply, and yield its progress."""
    # Local models can take minutes to read a long prompt, so only connecting has a limit.
    timeout = httpx.Timeout(None, connect=15.0)
    try:
        last = chat.messages[-1] if chat.messages else None
        if last is None or last.role != "user":
            raise ChatError("There is no message to answer.")
        target = await _resolve_target(req)
        if target.engine:
            engine_manager.touch_activity()
        await db.set_conversation_model(chat.id, target.model.name)
        _check_attachments(last, target.model)
        async with httpx.AsyncClient(timeout=timeout) as client:
            reply = _answer_with_image if target.model.creates_images else _answer_with_text
            async with contextlib.aclosing(reply(client, target, chat, req)) as events:
                async for event in events:
                    yield event
        if target.engine:
            engine_manager.touch_activity()
    except (ChatError, ProviderError) as exc:
        yield "error", {"message": str(exc)}
    except httpx.HTTPError as exc:
        logger.warning("Chat request failed: %r", exc)
        yield "error", {"message": f"The connection to the model was lost. {exc}".strip()}
    except Exception as exc:
        logger.exception("Chat failed")
        yield "error", {"message": str(exc)}


async def _answer_with_image(
    client: httpx.AsyncClient, target: Target, chat: ConversationDetail, req: StreamMessageRequest
) -> AsyncIterator[Event]:
    message = chat.messages[-1]
    if not message.content.strip():
        raise ChatError("Describe the image you want.")
    editing = bool(_media(message, target.model))
    yield "status", {"message": "Changing the image" if editing else "Creating the image"}
    start = time.perf_counter()
    data = await _create_image(client, target, message, req.image_size)
    image = await files.save_generated_image(data, message.content)
    metrics = MessageMetrics(
        total_ms=round((time.perf_counter() - start) * 1000.0, 1),
        model_id=target.model.name,
        gpu=target.gpu,
    )
    saved = await db.add_message(chat.id, "assistant", "", metrics=metrics, attachments=[image])
    yield "done", saved.model_dump()


async def _answer_with_text(
    client: httpx.AsyncClient, target: Target, chat: ConversationDetail, req: StreamMessageRequest
) -> AsyncIterator[Event]:
    params = req.params or chat.params
    system = req.system_prompt if req.system_prompt is not None else chat.system_prompt
    messages = await asyncio.to_thread(build_messages, chat.messages, target)
    if target.provider and target.provider.kind == "anthropic":
        stream = _stream_claude(client, target, _claude_payload(target, messages, system, params))
    else:
        stream = _stream_openai(client, target, _openai_payload(target, messages, system, params))

    text: list[str] = []
    reasoning: list[str] = []
    prompt_tokens = completion_tokens = None
    finish: str | None = None
    steps = 0
    start = time.perf_counter()
    first: float | None = None
    stored = False
    try:
        async with contextlib.aclosing(stream):
            async for delta in stream:
                prompt_tokens = delta.prompt_tokens or prompt_tokens
                completion_tokens = delta.completion_tokens or completion_tokens
                finish = delta.finish or finish
                if delta.text or delta.reasoning:
                    first = first or time.perf_counter()
                    steps += 1
                if delta.reasoning:
                    reasoning.append(delta.reasoning)
                    yield "reasoning", {"delta": delta.reasoning}
                if delta.text:
                    text.append(delta.text)
                    yield "token", {"delta": delta.text}

        end = time.perf_counter()
        tokens = completion_tokens or steps
        metrics = MessageMetrics(
            tok_per_sec=round(tokens / max(0.05, end - (first or start)), 2),
            ttft_ms=round(((first or end) - start) * 1000.0, 1),
            prompt_tokens=prompt_tokens,
            completion_tokens=tokens or None,
            total_ms=round((end - start) * 1000.0, 1),
            model_id=target.model.name,
            gpu=target.gpu,
        )
        if not text:
            _explain_empty_reply(target, finish)
        saved = await db.add_message(
            chat.id, "assistant", "".join(text), "".join(reasoning) or None, metrics
        )
        stored = True
        yield "metrics", metrics.model_dump()
        yield "done", saved.model_dump()
    finally:
        # Stopped by the user or cut off: keep what was written so far.
        if not stored and (text or reasoning):
            # The surrounding scope may be cancelled, so an unshielded await would not run.
            with anyio.CancelScope(shield=True):
                await db.add_message(
                    chat.id, "assistant", "".join(text), "".join(reasoning) or None
                )


def _explain_empty_reply(target: Target, finish: str | None) -> None:
    if finish == "length":
        raise ChatError(
            "The model used up the reply length before it answered. "
            "Raise the longest reply in the chat settings, or turn thinking off."
        )
    if finish in ("refusal", "content_filter"):
        raise ChatError(f"{target.model.name} declined to answer this message.")
    raise ChatError(f"{target.model.name} returned an empty reply.")
