"""Hugging Face Hub & Unsloth Dynamic GGUF / vLLM discovery client."""

from __future__ import annotations

import logging
import re
from typing import Any
from urllib.parse import quote

import httpx

from collabchat_backend.db import db
from collabchat_backend.gpu_catalog import (
    build_fit_matrix,
    extract_quantization,
    get_curated_models,
)
from collabchat_backend.image_models import image_note
from collabchat_backend.schemas import (
    EngineType,
    GpuTier,
    HubFileOption,
    HubModelSummary,
    HubRepoDetail,
)

logger = logging.getLogger(__name__)

# Image, video, speech and embedding models are published as GGUF too, but cannot chat.
_CHAT_PIPELINES = {
    None,
    "text-generation",
    "image-text-to-text",
    "any-to-any",
    "text2text-generation",
}
_IMAGE_PIPELINES = {"text-to-image", "image-to-image", "image-text-to-image"}
# Filters that are applied here, because Hugging Face has no label for them.
_OWN_FILTERS = ("tools", "reasoning", "coding")
_CODING_RE = re.compile(
    r"(?<![a-z])cod(er|e|ing)(?![a-z])|codestral|devstral|starcoder|codellama|codegemma", re.I
)
_THINKING_SWITCH_RE = re.compile(r"enable_thinking|reasoning_effort")
_THINKING_NAME_RE = re.compile(r"(?<![a-z0-9])(r1|qwq)(?![a-z0-9])|thinking|reasoning", re.I)
_EXPAND = ("downloads", "likes", "tags", "pipeline_tag", "gguf", "safetensors")
_HF_API_BASE = "https://huggingface.co/api"
_PARAMS_B_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[bB]\b")
# Speculative-decoding heads, lookup tables and calibration data: GGUF files that are not models
# by themselves. They are marked at the start of the name, by their folder, or before the quant.
# An adapter (LoRA) has no quant after its mark; with one, it is a model merged with its adapter.
_HELPER = r"(mtp|dflash\d*|draft|eagle\d*|imatrix|engram)"
_HELPER_RE = re.compile(
    rf"(^|/){_HELPER}[-_./]|[-_.](dflash\d*|engram)[-_.][^/]*$|[-_.]lora\.gguf$"
)
_SPLIT_SHARD_RE = re.compile(
    r"^(?P<prefix>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE
)


def is_helper_file(path: str) -> bool:
    """Whether a GGUF file only assists a model and cannot be loaded as one."""
    return _HELPER_RE.search(path.lower()) is not None


def aggregate_gguf_files(
    file_sizes: dict[str, int],
) -> tuple[list[HubFileOption], list[HubFileOption], int]:
    """Group split GGUF shards so VRAM fit reflects total model size, and sum safetensors."""
    gguf_files: list[HubFileOption] = []
    mmproj_files: list[HubFileOption] = []
    safetensors_total_bytes = 0
    split_groups: dict[str, list[tuple[str, int]]] = {}
    # Some repositories carry the same weights again, in a subfolder or as one "consolidated" file.
    has_own_weights = any(
        f.endswith(".safetensors") and "/" not in f and not f.startswith("consolidated")
        for f in file_sizes
    )

    for fname, size_bytes in sorted(file_sizes.items()):
        lower_name = fname.lower()
        if lower_name.endswith(".safetensors"):
            is_copy = "/" in fname or lower_name.startswith("consolidated")
            if not (has_own_weights and is_copy):
                safetensors_total_bytes += size_bytes
            continue
        if not lower_name.endswith(".gguf") or is_helper_file(fname):
            continue

        is_mmproj = "mmproj" in lower_name
        if is_mmproj:
            mmproj_files.append(
                HubFileOption(
                    filename=fname,
                    quantization="MMPROJ",
                    size_bytes=size_bytes,
                    is_mmproj=True,
                    is_split=False,
                    recommended_engine="llama.cpp",
                    fit_by_gpu=build_fit_matrix(size_bytes / 1e9) if size_bytes > 0 else {},
                )
            )
            continue

        split_match = _SPLIT_SHARD_RE.match(fname)
        if split_match:
            prefix = split_match.group("prefix")
            split_groups.setdefault(prefix, []).append((fname, size_bytes))
            continue

        quant = extract_quantization(fname)
        fit_map = build_fit_matrix(size_bytes / 1e9) if size_bytes > 0 else {}
        gguf_files.append(
            HubFileOption(
                filename=fname,
                quantization=quant,
                size_bytes=size_bytes,
                is_mmproj=False,
                is_split=False,
                recommended_engine="llama.cpp",
                fit_by_gpu=fit_map,
            )
        )

    for _prefix, shards in sorted(split_groups.items()):
        shards.sort(key=lambda item: item[0])
        first_fname = shards[0][0]
        total_size = sum(sz for _, sz in shards)
        quant = extract_quantization(first_fname)
        fit_map = build_fit_matrix(total_size / 1e9) if total_size > 0 else {}
        gguf_files.append(
            HubFileOption(
                filename=first_fname,
                quantization=quant,
                size_bytes=total_size,
                is_mmproj=False,
                is_split=True,
                recommended_engine="llama.cpp",
                fit_by_gpu=fit_map,
            )
        )

    gguf_files.sort(key=lambda item: (item.size_bytes == 0, item.size_bytes, item.filename))
    return gguf_files, mmproj_files, safetensors_total_bytes


def choose_projector(files: list[HubFileOption]) -> HubFileOption | None:
    """Prefer 16-bit float, which every GPU here can use at full speed."""
    usual = [f for f in files if re.search(r"(^|[^B])F16", f.filename, re.IGNORECASE)]
    return next(iter(usual or files), None)


def _extract_params_b(text: str) -> float | None:
    match = _PARAMS_B_RE.search(text)
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _approx_size_gb(params_b: float | None, tags: list[str], repo_id: str) -> float:
    lower = f"{repo_id} {' '.join(tags)}".lower()
    if params_b is None:
        return 8.0
    if "fp8" in lower or "q8" in lower:
        return round(params_b * 1.05, 1)
    if "bf16" in lower or "f16" in lower:
        return round(params_b * 2.0, 1)
    # Default ~Q4_K_M / AWQ 4-bit (~0.62 GB per B params)
    return round(max(1.0, params_b * 0.62), 1)


def _infer_flags(repo_id: str, tags: list[str]) -> tuple[bool, bool, bool, bool, EngineType]:
    lower_repo = repo_id.lower()
    lower_tags = {t.lower() for t in tags}
    is_unsloth = repo_id.lower().startswith("unsloth/") or "unsloth" in lower_tags
    is_gguf = "gguf" in lower_tags or "gguf" in lower_repo
    supports_reasoning = any(
        kw in lower_repo or kw in " ".join(lower_tags)
        for kw in ("qwen3", "qwq", "deepseek-r1", "r1-", "thinking", "reason")
    )
    supports_vision = (
        any(
            kw in lower_repo or kw in " ".join(lower_tags)
            for kw in ("vision", "vl", "gemma-3", "gemma3", "pixtral", "llava", "multimodal")
        )
        or "image-text-to-text" in lower_tags
    )
    recommended_engine: EngineType = (
        "llama.cpp"
        if is_gguf
        or (not any(k in lower_repo for k in ("fp8", "awq", "gptq")) and "vllm" not in lower_tags)
        else "vllm"
    )
    return is_unsloth, is_gguf, supports_reasoning, supports_vision, recommended_engine


def template_supports_tools(template: Any) -> bool | None:
    """Whether a chat template has a place for tool definitions; None without a template."""
    return bool(re.search(r"\btools\b", template)) if isinstance(template, str) else None


def _thinks_first(repo_id: str, template: Any, guess: bool) -> bool:
    """Whether a model can think before it answers; `guess` counts only without a template."""
    if _THINKING_NAME_RE.search(repo_id):
        return True
    if not isinstance(template, str):
        return guess
    if _THINKING_SWITCH_RE.search(template):
        return True
    # Instruct versions keep the tag only to remove old thoughts from the history.
    return "<think>" in template and "instruct" not in repo_id.lower()


def _creates_images(item: dict[str, Any]) -> bool:
    repo_id, tags = str(item.get("id") or ""), map(str, item.get("tags") or [])
    return item.get("pipeline_tag") in _IMAGE_PIPELINES and image_note(repo_id, tags) is None


def _has_ability(model: HubModelSummary, tag: str) -> bool:
    """Whether a model belongs under one of the filters that are applied here."""
    if tag not in _OWN_FILTERS:
        return True
    if model.creates_images or model.image_note:
        return False
    if tag == "tools":
        return model.supports_tools is True
    if tag == "reasoning":
        return model.supports_reasoning
    return bool(_CODING_RE.search(" ".join([model.repo_id, *model.tags])))


def _filter_curated(q: str, filter_tag: str, gpu: GpuTier, limit: int) -> list[HubModelSummary]:
    items = get_curated_models()
    query = q.strip().lower()
    tag = filter_tag.strip().lower()

    filtered: list[HubModelSummary] = []
    for item in items:
        if query:
            haystack = (
                f"{item.repo_id} {item.name} {item.description} {' '.join(item.tags)}".lower()
            )
            if query not in haystack:
                continue
        if (
            tag
            and tag != "all"
            and (
                (tag == "unsloth" and not item.is_unsloth)
                or (tag == "gguf" and not item.is_gguf)
                or (tag == "vllm" and item.recommended_engine != "vllm")
                or (tag == "reasoning" and not item.supports_reasoning)
                or (tag == "vision" and not item.supports_vision)
                or (
                    tag not in ("unsloth", "gguf", "vllm", "reasoning", "vision")
                    and tag not in [c.lower() for c in item.categories + item.tags]
                )
            )
        ):
            continue
        filtered.append(item)

    if gpu != "CPU":
        fit_rank = {"full_gpu": 0, "tight_fit": 1, "partial_offload": 2, "too_large": 3}
        filtered.sort(
            key=lambda m: (
                fit_rank.get(m.fit_by_gpu[gpu].fit, 9) if gpu in m.fit_by_gpu else 9,
                -m.downloads,
            )
        )
    return filtered[:limit]


def _is_chat_model(item: dict[str, Any], tag: str) -> bool:
    if item.get("pipeline_tag") not in _CHAT_PIPELINES or not item.get("id"):
        return False
    # Only language models carry a context length in their GGUF header.
    return tag == "vllm" or bool((item.get("gguf") or {}).get("context_length"))


def _summary_from_listing(item: dict[str, Any]) -> HubModelSummary:
    repo_id = str(item["id"])
    author, _, short_name = repo_id.partition("/")
    tags = [str(t) for t in (item.get("tags") or [])]
    gguf = item.get("gguf") or {}
    tensors = item.get("safetensors") or {}
    is_unsloth, _, supports_reasoning, supports_vision, _ = _infer_flags(repo_id, tags)
    total_params = gguf.get("total") or tensors.get("total")
    params_b = round(total_params / 1e9, 1) if total_params else _extract_params_b(repo_id)
    est_gb = (
        round(tensors["totalFileSize"] / 1e9, 1)
        if not gguf and tensors.get("totalFileSize")
        else _approx_size_gb(params_b, tags, repo_id)
    )
    return HubModelSummary(
        repo_id=repo_id,
        name=short_name or repo_id,
        author=author,
        tags=tags[:10],
        downloads=int(item.get("downloads") or 0),
        likes=int(item.get("likes") or 0),
        params_b=params_b,
        context_length=gguf.get("context_length"),
        is_unsloth=is_unsloth,
        is_gguf=bool(gguf),
        supports_reasoning=_thinks_first(repo_id, gguf.get("chat_template"), supports_reasoning),
        supports_vision=supports_vision
        or item.get("pipeline_tag") in ("image-text-to-text", "any-to-any"),
        supports_tools=template_supports_tools(gguf.get("chat_template")),
        image_note=image_note(repo_id, tags),
        creates_images=_creates_images(item),
        recommended_engine="llama.cpp" if gguf else "vllm",
        default_quant="Q4_K_M" if gguf else extract_quantization(repo_id),
        est_size_gb=est_gb,
        fit_by_gpu=build_fit_matrix(est_gb),
    )


class HfHubClient:
    """Async Hugging Face Hub discovery and file/quantization metadata resolver."""

    async def auth_headers(self) -> dict[str, str]:
        token = await db.get_hf_token()
        if token:
            return {"Authorization": f"Bearer {token}"}
        return {}

    def get_curated(self) -> list[HubModelSummary]:
        return get_curated_models()

    async def search_models(
        self,
        q: str = "",
        filter_tag: str = "all",
        gpu: GpuTier = "L4",
        limit: int = 24,
        image_models: bool = False,
    ) -> list[HubModelSummary]:
        """Search Hugging Face models with curated fallback when offline or rate-limited.

        With `image_models`, a search by name also returns models that create images. They are
        marked, so that the user sees why they are not among the chat models.
        """
        query = q.strip()
        tag = filter_tag.strip().lower()
        params: dict[str, Any] = {
            "sort": "downloads" if query else "trendingScore",
            "direction": "-1",
            # Over-fetch, because models that cannot chat are dropped below.
            "limit": 100 if tag in _OWN_FILTERS else min(limit * 2, 100),
            "expand[]": list(_EXPAND),
            "filter": "safetensors" if tag == "vllm" else "gguf",
        }
        if query:
            params["search"] = query
        if tag == "vision":
            params["pipeline_tag"] = "image-text-to-text"
        elif tag == "vllm":
            params["pipeline_tag"] = "text-generation"
        if tag == "coding" and not query:
            params["search"] = "coder"
        if tag == "unsloth" or (tag in ("all", *_OWN_FILTERS) and not query):
            params["author"] = "unsloth"

        try:
            headers = await self.auth_headers()
            async with httpx.AsyncClient(timeout=12.0, headers=headers) as client:
                resp = await client.get(f"{_HF_API_BASE}/models", params=params)
                resp.raise_for_status()
                raw_items = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("HF Hub search failed (%s); falling back to curated list.", exc)
            return _filter_curated(q, filter_tag, gpu, limit)

        with_images = image_models and bool(query) and tag in ("all", "unsloth")
        found = (
            _summary_from_listing(item)
            for item in raw_items
            if _is_chat_model(item, tag) or (with_images and _creates_images(item))
        )
        return [model for model in found if _has_ability(model, tag)][:limit]

    async def get_repo_detail(self, repo_id: str) -> HubRepoDetail:
        """Fetch exact GGUF quantizations, mmproj files, and safetensors sizes for a repo."""
        encoded = quote(repo_id, safe="/")
        headers = await self.auth_headers()
        model_data: dict[str, Any] = {}
        tree_entries: list[dict[str, Any]] = []

        async with httpx.AsyncClient(timeout=15.0, headers=headers) as client:
            resp = await client.get(f"{_HF_API_BASE}/models/{encoded}", params={"blobs": "true"})
            resp.raise_for_status()
            model_data = resp.json()

            siblings = model_data.get("siblings") or []
            needs_tree = any(s.get("size") is None for s in siblings) or not siblings
            if needs_tree:
                tree_resp = await client.get(
                    f"{_HF_API_BASE}/models/{encoded}/tree/main",
                    params={"recursive": "true"},
                )
                if tree_resp.status_code == 200 and isinstance(tree_resp.json(), list):
                    tree_entries = tree_resp.json()

        file_sizes: dict[str, int] = {}
        for sib in model_data.get("siblings") or []:
            rfilename = sib.get("rfilename")
            if rfilename:
                size = sib.get("size") or (sib.get("lfs") or {}).get("size") or 0
                file_sizes[str(rfilename)] = int(size)
        for entry in tree_entries:
            if entry.get("type") == "file" and entry.get("path"):
                size = entry.get("size") or (entry.get("lfs") or {}).get("size") or 0
                file_sizes[str(entry["path"])] = int(size)

        gguf_files, mmproj_files, safetensors_total_bytes = aggregate_gguf_files(file_sizes)

        tags = [str(t) for t in (model_data.get("tags") or [])]
        author, _, short_name = repo_id.partition("/")
        is_unsloth, is_gguf, supports_reasoning, supports_vision, rec_engine = _infer_flags(
            repo_id, tags
        )
        if gguf_files:
            is_gguf = True
            rec_engine = "llama.cpp"
        elif safetensors_total_bytes > 0:
            is_gguf = False
            rec_engine = "vllm"
        if mmproj_files:
            supports_vision = True

        gguf_meta = model_data.get("gguf") or {}
        params_b = (
            round(gguf_meta["total"] / 1e9, 1)
            if gguf_meta.get("total")
            else _extract_params_b(repo_id)
        )
        default_opt = next(
            (f for f in gguf_files if "Q4" in f.quantization or "UD-Q4" in f.quantization),
            gguf_files[0] if gguf_files else None,
        )
        est_size_gb = (
            round(default_opt.size_bytes / 1e9, 2)
            if default_opt and default_opt.size_bytes > 0
            else (
                round(safetensors_total_bytes / 1e9, 2)
                if safetensors_total_bytes > 0
                else _approx_size_gb(params_b, tags, repo_id)
            )
        )
        vllm_fit = (
            build_fit_matrix(safetensors_total_bytes / 1e9) if safetensors_total_bytes > 0 else {}
        )

        summary = HubModelSummary(
            repo_id=repo_id,
            name=short_name or repo_id,
            author=author or "community",
            tags=tags[:12],
            downloads=int(model_data.get("downloads") or 0),
            likes=int(model_data.get("likes") or 0),
            params_b=params_b,
            context_length=gguf_meta.get("context_length"),
            is_unsloth=is_unsloth,
            is_gguf=is_gguf,
            supports_reasoning=_thinks_first(
                repo_id, gguf_meta.get("chat_template"), supports_reasoning
            ),
            supports_vision=supports_vision,
            supports_tools=template_supports_tools(gguf_meta.get("chat_template")),
            image_note=image_note(repo_id, tags),
            creates_images=_creates_images({**model_data, "id": repo_id}),
            recommended_engine=rec_engine,
            default_quant=default_opt.quantization if default_opt else None,
            default_filename=default_opt.filename if default_opt else None,
            est_size_gb=est_size_gb,
            fit_by_gpu=build_fit_matrix(est_size_gb),
        )
        return HubRepoDetail(
            summary=summary,
            files=gguf_files,
            mmproj_files=mmproj_files,
            projector=choose_projector(mmproj_files),
            safetensors_total_bytes=safetensors_total_bytes,
            vllm_fit_by_gpu=vllm_fit,
        )


hf_hub = HfHubClient()
