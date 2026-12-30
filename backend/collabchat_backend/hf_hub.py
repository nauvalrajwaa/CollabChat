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
from collabchat_backend.schemas import (
    EngineType,
    GpuTier,
    HubFileOption,
    HubModelSummary,
    HubRepoDetail,
)

logger = logging.getLogger(__name__)

_HF_API_BASE = "https://huggingface.co/api"
_PARAMS_B_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[bB]\b")
_SPLIT_SHARD_RE = re.compile(
    r"^(?P<prefix>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE
)


def aggregate_gguf_files(
    file_sizes: dict[str, int],
) -> tuple[list[HubFileOption], list[HubFileOption], int]:
    """Group split GGUF shards so VRAM fit reflects total model size, and sum safetensors."""
    gguf_files: list[HubFileOption] = []
    mmproj_files: list[HubFileOption] = []
    safetensors_total_bytes = 0
    split_groups: dict[str, list[tuple[str, int]]] = {}

    for fname, size_bytes in sorted(file_sizes.items()):
        lower_name = fname.lower()
        if lower_name.endswith(".safetensors"):
            safetensors_total_bytes += size_bytes
            continue
        if not lower_name.endswith(".gguf"):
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


class HfHubClient:
    """Async Hugging Face Hub discovery and file/quantization metadata resolver."""

    async def _auth_headers(self) -> dict[str, str]:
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
    ) -> list[HubModelSummary]:
        """Search Hugging Face models with curated fallback when offline or rate-limited."""
        if not q.strip() and filter_tag.lower() in ("all", "unsloth"):
            return _filter_curated(q, filter_tag, gpu, limit)

        params: dict[str, Any] = {
            "sort": "downloads",
            "direction": "-1",
            "limit": min(max(limit, 1), 60),
        }
        search_terms: list[str] = []
        if q.strip():
            search_terms.append(q.strip())
        tag_lower = filter_tag.strip().lower()
        if tag_lower == "unsloth":
            params["author"] = "unsloth"
        elif tag_lower == "gguf":
            params["filter"] = "gguf"
        elif tag_lower == "vllm":
            search_terms.append("FP8 OR AWQ")
        elif tag_lower == "vision":
            params["pipeline_tag"] = "image-text-to-text"
        elif tag_lower == "reasoning":
            search_terms.append("R1 OR Qwen3 OR thinking")

        if search_terms:
            params["search"] = " ".join(search_terms)

        try:
            headers = await self._auth_headers()
            async with httpx.AsyncClient(timeout=12.0, headers=headers) as client:
                resp = await client.get(f"{_HF_API_BASE}/models", params=params)
                resp.raise_for_status()
                raw_items = resp.json()
        except Exception as exc:
            logger.warning("HF Hub search failed (%s); falling back to curated list.", exc)
            return _filter_curated(q, filter_tag, gpu, limit)

        if not isinstance(raw_items, list):
            return _filter_curated(q, filter_tag, gpu, limit)

        results: list[HubModelSummary] = []
        for item in raw_items:
            repo_id = str(item.get("id") or item.get("modelId") or "")
            if not repo_id:
                continue
            author, _, short_name = repo_id.partition("/")
            tags = [str(t) for t in (item.get("tags") or [])]
            is_unsloth, is_gguf, supports_reasoning, supports_vision, rec_engine = _infer_flags(
                repo_id, tags
            )
            params_b = _extract_params_b(repo_id)
            est_gb = _approx_size_gb(params_b, tags, repo_id)
            results.append(
                HubModelSummary(
                    repo_id=repo_id,
                    name=short_name or repo_id,
                    author=author or "community",
                    description=f"Hugging Face repository {repo_id}",
                    tags=tags[:10],
                    categories=[t for t in (tag_lower,) if t and t != "all"],
                    downloads=int(item.get("downloads") or 0),
                    likes=int(item.get("likes") or 0),
                    params_b=params_b,
                    is_unsloth=is_unsloth,
                    is_gguf=is_gguf,
                    supports_reasoning=supports_reasoning,
                    supports_vision=supports_vision,
                    recommended_engine=rec_engine,
                    default_quant=extract_quantization(repo_id) if not is_gguf else "Q4_K_M",
                    est_size_gb=est_gb,
                    fit_by_gpu=build_fit_matrix(est_gb),
                )
            )

        if not results:
            return _filter_curated(q, filter_tag, gpu, limit)
        return results[:limit]

    async def get_repo_detail(self, repo_id: str) -> HubRepoDetail:
        """Fetch exact GGUF quantizations, mmproj files, and safetensors sizes for a repo."""
        encoded = quote(repo_id, safe="/")
        headers = await self._auth_headers()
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

        params_b = _extract_params_b(repo_id)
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
            description=f"Hugging Face repository {repo_id}",
            tags=tags[:12],
            downloads=int(model_data.get("downloads") or 0),
            likes=int(model_data.get("likes") or 0),
            params_b=params_b,
            is_unsloth=is_unsloth,
            is_gguf=is_gguf,
            supports_reasoning=supports_reasoning,
            supports_vision=supports_vision,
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
            safetensors_total_bytes=safetensors_total_bytes,
            vllm_fit_by_gpu=vllm_fit,
        )


hf_hub = HfHubClient()
