"""Online model providers, used with the user's own API keys.

Keys are kept in the macOS Keychain. They are never written to the database or the logs, and
the UI can set them but not read them back.
"""

from __future__ import annotations

import asyncio
import ipaddress
import re
import time
import uuid
from typing import Any
from urllib.parse import urlsplit

import httpx
import keyring
from keyring.errors import KeyringError, PasswordDeleteError

from collabchat_backend.db import db
from collabchat_backend.schemas import (
    AddProviderRequest,
    MediaKind,
    Provider,
    ProviderModel,
    ProviderPreset,
)

PRESETS: tuple[ProviderPreset, ...] = tuple(
    ProviderPreset(name=name, kind=kind, base_url=base_url, key_url=key_url)
    for name, kind, base_url, key_url in (
        (
            "OpenAI",
            "openai",
            "https://api.openai.com/v1",
            "https://platform.openai.com/api-keys",
        ),
        (
            "Anthropic",
            "anthropic",
            "https://api.anthropic.com/v1",
            "https://platform.claude.com/settings/keys",
        ),
        (
            "Google Gemini",
            "openai",
            "https://generativelanguage.googleapis.com/v1beta/openai",
            "https://aistudio.google.com/apikey",
        ),
        (
            "OpenRouter",
            "openai",
            "https://openrouter.ai/api/v1",
            "https://openrouter.ai/settings/keys",
        ),
        (
            "Groq",
            "openai",
            "https://api.groq.com/openai/v1",
            "https://console.groq.com/keys",
        ),
        (
            "Mistral",
            "openai",
            "https://api.mistral.ai/v1",
            "https://console.mistral.ai/api-keys",
        ),
        (
            "DeepSeek",
            "openai",
            "https://api.deepseek.com/v1",
            "https://platform.deepseek.com/api_keys",
        ),
        ("xAI", "openai", "https://api.x.ai/v1", "https://console.x.ai"),
        (
            "Together AI",
            "openai",
            "https://api.together.xyz/v1",
            "https://api.together.ai/settings/api-keys",
        ),
    )
)

ANTHROPIC_VERSION = "2026-10-21"
_KEYCHAIN_SERVICE = "CollabChat"
_MODELS_CACHE_SEC = 600.0
# Listed next to chat models, but of no use in a chat.
_NOT_CHAT = re.compile(
    r"embed|whisper|transcri|tts|speech|moderation|realtime|rerank|guard|davinci|babbage"
    r"|sora|veo|video|ocr|live|aqa|computer-use|instruct-0914",
    re.I,
)
_MAKES_IMAGES = re.compile(
    r"dall-e|imagen|image|flux|stable-diffusion|sdxl|seedream|recraft|ideogram", re.I
)


class ProviderError(RuntimeError):
    """A provider cannot be used; the message is written for the user."""


def clean_base_url(url: str) -> str:
    """Normalize a base URL. The key is sent there, so plain http only works on own networks."""
    cleaned = re.sub(r"/(chat/completions|messages|models)$", "", url.strip().rstrip("/"))
    parts = urlsplit(cleaned)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username:
        raise ProviderError("Enter a full address, such as https://api.example.com/v1.")
    if parts.scheme == "http" and not _is_local(parts.hostname):
        raise ProviderError("Use an https address. With http, others could read your API key.")
    return cleaned


def _is_local(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_private
    except ValueError:
        return host == "localhost" or host.endswith(".local")


def error_text(name: str, status: int, body: bytes) -> str:
    """Turn an error response of a provider or engine into one readable sentence or two."""
    if status in (401, 403):
        hint = f"{name} did not accept the API key. Check it in Settings."
    elif status == 429:
        hint = f"{name} is limiting your requests, or your credit there has run out."
    else:
        hint = f"{name} answered with error {status}."
    try:
        found: Any = httpx.Response(status, content=body).json()
    except ValueError:
        found = body.decode("utf-8", "replace")
    if isinstance(found, list) and found:  # Gemini wraps its errors in a list
        found = found[0]
    if isinstance(found, dict):
        found = found.get("error") or found.get("message") or found.get("detail") or ""
    if isinstance(found, dict):
        found = found.get("message") or ""
    detail = str(found).strip()[:400]
    return f"{hint} {detail}".strip()


def describe_model(raw: dict[str, Any], *, always_image: bool = False) -> ProviderModel | None:
    """Read one entry of an OpenAI-style model list; None if it cannot be used in a chat.

    Providers differ in what they report, so names decide where nothing better is given.
    """
    model_id = str(raw.get("id") or "").removeprefix("models/")
    if not model_id:
        return None
    arch = raw.get("architecture") or {}
    outputs = arch.get("output_modalities") or []
    kind = str(raw.get("type") or "")
    if outputs:
        makes_images = "image" in outputs and "text" not in outputs
    else:
        makes_images = kind == "image" or bool(_MAKES_IMAGES.search(model_id))
    makes_images = makes_images or always_image
    if not makes_images and (
        _NOT_CHAT.search(model_id) or kind in ("embedding", "moderation", "rerank", "audio")
    ):
        return None

    inputs: list[MediaKind]
    if makes_images:
        # Editing needs OpenAI's own request format, which other providers do not share.
        inputs = ["image"] if model_id.startswith("gpt-image") else []
    elif "input_modalities" in arch:
        accepted = arch["input_modalities"]
        inputs = [m for m in ("image", "audio", "video") if m in accepted]
    elif "vision" in (raw.get("capabilities") or {}):
        inputs = ["image"] if raw["capabilities"]["vision"] else []
    else:
        inputs = ["image"]
        if "gemini" in model_id or "audio" in model_id:
            inputs.append("audio")
    return ProviderModel(
        id=model_id,
        name=str(raw.get("name") or raw.get("display_name") or model_id),
        inputs=inputs,
        creates_images=makes_images,
    )


def _describe_claude(raw: dict[str, Any]) -> ProviderModel:
    caps = raw.get("capabilities") or {}
    thinking = (caps.get("thinking") or {}).get("types") or {}
    return ProviderModel(
        id=raw["id"],
        name=raw.get("display_name") or raw["id"],
        inputs=["image"] if (caps.get("image_input") or {}).get("supported", True) else [],
        max_output_tokens=raw.get("max_tokens") or None,
        thinking_modes=[mode for mode, info in thinking.items() if info.get("supported")],
    )


class ProviderManager:
    """Stores providers and their keys, and lists their models."""

    def __init__(self) -> None:
        # Reading the Keychain can prompt the user, so each key is read once per run.
        self._keys: dict[str, str] = {}
        self._models: dict[str, tuple[float, list[ProviderModel]]] = {}

    async def get(self, provider_id: str) -> Provider:
        found = next((p for p in await db.list_providers() if p.id == provider_id), None)
        if found is None:
            raise ProviderError("This provider was removed. Choose another model.")
        return found

    async def _key(self, provider_id: str) -> str:
        if provider_id not in self._keys:
            try:
                key = await asyncio.to_thread(keyring.get_password, _KEYCHAIN_SERVICE, provider_id)
            except KeyringError as exc:
                raise ProviderError(f"macOS did not give access to the API key: {exc}") from exc
            self._keys[provider_id] = key or ""
        return self._keys[provider_id]

    async def headers(self, provider: Provider) -> dict[str, str]:
        """Authentication headers for a request to the provider."""
        return self._headers(provider, await self._key(provider.id))

    @staticmethod
    def _headers(provider: Provider, key: str) -> dict[str, str]:
        if provider.kind == "anthropic":
            return {"x-api-key": key, "anthropic-version": ANTHROPIC_VERSION}
        return {"Authorization": f"Bearer {key}"} if key else {}

    async def add(self, req: AddProviderRequest) -> Provider:
        """Check the key by listing the provider's models, then save both."""
        key = req.api_key.strip()
        if not key.isascii() or any(c.isspace() for c in key):
            raise ProviderError("This API key contains spaces or special characters.")
        provider = Provider(
            id=uuid.uuid4().hex[:16],
            name=req.name.strip(),
            kind=req.kind,
            base_url=clean_base_url(req.base_url),
        )
        models = await self._fetch(provider, self._headers(provider, key))
        if key:
            try:
                await asyncio.to_thread(keyring.set_password, _KEYCHAIN_SERVICE, provider.id, key)
            except KeyringError as exc:
                raise ProviderError(f"The Keychain did not store the key: {exc}") from exc
        self._keys[provider.id] = key
        self._models[provider.id] = (time.monotonic(), models)
        await db.add_provider(provider)
        return provider

    async def remove(self, provider_id: str) -> bool:
        try:
            await asyncio.to_thread(keyring.delete_password, _KEYCHAIN_SERVICE, provider_id)
        except PasswordDeleteError:
            pass  # added without a key
        except KeyringError as exc:
            raise ProviderError(f"The Keychain did not delete the key: {exc}") from exc
        self._keys.pop(provider_id, None)
        self._models.pop(provider_id, None)
        return await db.delete_provider(provider_id)

    async def list_models(self, provider_id: str) -> list[ProviderModel]:
        """Chat and image models of a provider, cached for some minutes."""
        cached = self._models.get(provider_id)
        if cached and time.monotonic() - cached[0] < _MODELS_CACHE_SEC:
            return cached[1]
        provider = await self.get(provider_id)
        models = await self._fetch(provider, await self.headers(provider))
        self._models[provider_id] = (time.monotonic(), models)
        return models

    async def find_model(self, provider_id: str, model_id: str) -> ProviderModel:
        models = await self.list_models(provider_id)
        found = next((m for m in models if m.id == model_id), None)
        if found is None:
            raise ProviderError(f"{model_id} is no longer offered. Choose another model.")
        return found

    async def _fetch(self, provider: Provider, headers: dict[str, str]) -> list[ProviderModel]:
        async with httpx.AsyncClient(timeout=20.0, headers=headers) as client:

            async def fetch(path: str) -> list[dict[str, Any]]:
                try:
                    resp = await client.get(f"{provider.base_url}{path}")
                    if resp.status_code != 200:
                        raise ProviderError(
                            error_text(provider.name, resp.status_code, resp.content)
                        )
                    data = resp.json()
                except httpx.HTTPError as exc:
                    raise ProviderError(f"{provider.name} could not be reached: {exc}") from exc
                except ValueError as exc:
                    raise ProviderError(f"{provider.base_url} is not a model API.") from exc
                entries = data if isinstance(data, list) else data.get("data")
                return [e for e in entries or [] if isinstance(e, dict)]

            if provider.kind == "anthropic":
                return [_describe_claude(m) for m in await fetch("/models?limit=1000")]
            entries = await fetch("/models")
            image_entries: list[dict[str, Any]] = []
            if urlsplit(provider.base_url).hostname == "openrouter.ai":
                # Its model list is public, so only this request proves that the key works.
                await fetch("/key")
                image_entries = await fetch("/images/models")
        found = [describe_model(e) for e in entries]
        found += [describe_model(e, always_image=True) for e in image_entries]
        unique = {m.id: m for m in found if m is not None}
        return sorted(unique.values(), key=lambda m: m.name.lower())


providers = ProviderManager()
