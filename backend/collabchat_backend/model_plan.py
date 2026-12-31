"""Works out what a model can do on each Colab GPU, and which combination to recommend."""

from __future__ import annotations

import asyncio
import logging
import posixpath
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import httpx

from collabchat_backend.db import db
from collabchat_backend.gpu_catalog import GPU_BANDWIDTH_GBS, GPU_CATALOG
from collabchat_backend.hf_hub import hf_hub
from collabchat_backend.model_shape import (
    LOOKUP_TABLE,
    ModelShape,
    lookup_table_bytes,
    read_gguf_header,
    shape_from_config,
    shape_from_gguf,
)
from collabchat_backend.schemas import (
    DriveModelRecord,
    EngineType,
    GpuReach,
    GpuTier,
    HubFileOption,
    HubRepoDetail,
    ModelPlan,
    PlanOption,
    PlanPick,
    PlanPurpose,
)

logger = logging.getLogger(__name__)

_GIB = 1024**3
_HEADER_BYTES = 256 * 1024
# The list of tensors comes after the vocabulary, which takes about 11 MB in large models.
_TENSOR_LIST_BYTES = 24 * 1024**2
_GPUS: tuple[GpuTier, ...] = ("T4", "L4", "G4", "A100", "H100")

# Bytes per cached value. The quantized types store 32 values with a scale.
KV_BYTES = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}
DEFAULT_KV = "q8_0"

# Memory the engine may plan with; the rest covers the driver and rounding.
_USABLE = {"llama.cpp": 0.96, "vllm": 0.90}
_ENGINE_BYTES = {"llama.cpp": 0.4 * _GIB, "vllm": 1.5 * _GIB}
_BATCH_TOKENS = 512
_PROJECTOR_WORK_BYTES = 0.3 * _GIB

_MIN_CONTEXT = 2048
# Tokens per second: comfortable for long answers, then just bearable. A smaller version is
# faster, so quality is only preferred while the first is reached.
_SPEED_GOALS = (20, 10)
# Share of the memory bandwidth that generation reaches. Measured on a T4: Qwen3.5 9B Q6_K, 7.5 GB,
# writes 17 to 20 tokens per second.
_BANDWIDTH_SHARE = 0.5
CONTEXT_STEPS = (
    *(2048, 4096, 8192, 16384, 24576, 32768, 49152, 65536),
    *(98304, 131072, 196608, 262144, 524288, 1048576),
)
# An agent sends its instructions, tools and files along with every request.
PURPOSES: dict[PlanPurpose, int] = {"chat": 16384, "agents": 65536, "documents": 131072}


@dataclass(frozen=True)
class _File:
    """One version of a model that can be loaded."""

    filename: str | None
    label: str
    size_bytes: int
    # The part that llama.cpp keeps off the GPU.
    table_bytes: int = 0

    @property
    def gpu_bytes(self) -> int:
        return self.size_bytes - self.table_bytes


def round_context(tokens: int) -> int:
    """The largest usual context length that is not above `tokens`."""
    return max((s for s in CONTEXT_STEPS if s <= tokens), default=0)


def _memory(
    size_bytes: int, projector_bytes: int, shape: ModelShape | None, engine: EngineType, kv: str
) -> tuple[int, float]:
    """Bytes needed without any context, and bytes for each token of context."""
    fixed = size_bytes + _ENGINE_BYTES[engine]
    if projector_bytes:
        fixed += projector_bytes + _PROJECTOR_WORK_BYTES
    width = KV_BYTES[kv]
    if shape is None:
        # Nothing is known about the model, so this goes by its size alone.
        return int(fixed + 0.5 * _GIB), (0.6e9 + size_bytes * 0.03) / 8192 * width
    fixed += shape.window_cells * shape.windowed * width
    if engine == "llama.cpp":
        # Working memory for one batch: results, activations, and the attention mask.
        fixed += (shape.vocab + 3 * shape.embedding) * _BATCH_TOKENS * 4
        return int(fixed), shape.full * width + _BATCH_TOKENS * 4
    return int(fixed), max(1.0, shape.full * width)


def _speed(size_bytes: int, shape: ModelShape | None, gpu: GpuTier) -> int:
    """Rough tokens per second: how often the GPU can read the needed weights."""
    active = size_bytes * (shape.active_share if shape else 1.0) / 1e9
    return int(min(150.0, GPU_BANDWIDTH_GBS[gpu] * _BANDWIDTH_SHARE / max(active, 0.5)))


def _option(
    file: _File, projector_bytes: int, shape: ModelShape | None, engine: EngineType
) -> PlanOption:
    kinds = KV_BYTES if engine == "llama.cpp" else {"f16": 2.0}
    memory = {kv: _memory(file.gpu_bytes, projector_bytes, shape, engine, kv) for kv in kinds}
    limit = shape.max_context if shape else 131072

    def reach(gpu: GpuTier, kv: str) -> int:
        fixed, per_token = memory[kv]
        room = GPU_CATALOG[gpu].vram_gb * _GIB * _USABLE[engine] - fixed
        tokens = min(limit, int(room / per_token)) if room > 0 else 0
        return tokens // 256 * 256 if tokens >= _MIN_CONTEXT else 0

    return PlanOption(
        filename=file.filename,
        label=file.label,
        size_bytes=file.size_bytes,
        fixed_bytes={kv: m[0] for kv, m in memory.items()},
        token_bytes={kv: round(m[1], 1) for kv, m in memory.items()},
        gpus={
            gpu: GpuReach(
                max_context={kv: reach(gpu, kv) for kv in memory},
                tok_per_sec=_speed(file.gpu_bytes, shape, gpu),
            )
            for gpu in _GPUS
        },
    )


# Noticeably worse answers, files that are only bigger beyond 8 bits, and formats that a
# newer one of the same size has replaced.
_UNUSUAL = ("Q1", "Q2", "Q3", "F16", "F32", "Q4_0", "Q4_1", "Q5_0", "Q5_1")


def _is_usual(label: str) -> bool:
    return not any(part in label.upper() for part in _UNUSUAL)


def pick(options: list[PlanOption], purpose: PlanPurpose, limit: int, kv: str) -> PlanPick | None:
    """The cheapest GPU that is good enough, with the best version that still leaves the context."""
    target = min(PURPOSES[purpose], limit)
    usual = [o for o in options if _is_usual(o.label)]
    by_price = sorted(_GPUS, key=lambda g: GPU_CATALOG[g].est_cu_per_hour)

    def chosen(option: PlanOption, gpu: GpuTier, meets: bool) -> PlanPick:
        reach = option.gpus[gpu]
        longest = reach.max_context[kv]
        return PlanPick(
            purpose=purpose,
            filename=option.filename,
            label=option.label,
            gpu=gpu,
            # A model's own limit may lie between two usual lengths.
            context_length=limit if longest >= limit else round_context(longest),
            tok_per_sec=reach.tok_per_sec,
            units_per_hour=GPU_CATALOG[gpu].est_cu_per_hour,
            meets_target=meets,
        )

    for candidates in (usual, options):
        for gpu, speed in ((g, s) for g in by_price for s in _SPEED_GOALS):
            fitting = [
                o
                for o in candidates
                if o.gpus[gpu].max_context[kv] >= target and o.gpus[gpu].tok_per_sec >= speed
            ]
            if fitting:
                return chosen(max(fitting, key=lambda o: o.size_bytes), gpu, True)
    # Nothing reaches the goal, so take what comes closest.
    best = max(
        ((o, g) for o in options for g in by_price if o.gpus[g].max_context[kv] > 0),
        key=lambda og: (og[0].gpus[og[1]].max_context[kv], og[0].size_bytes),
        default=None,
    )
    return chosen(*best, False) if best else None


def build_plan(
    files: list[_File],
    shape: ModelShape | None,
    engine: EngineType,
    *,
    projector_bytes: int = 0,
    repo_id: str | None = None,
    tools: bool | None = None,
) -> ModelPlan:
    """Compare every version of a model on every GPU."""
    options = [_option(f, projector_bytes, shape, engine) for f in files if f.size_bytes > 0]
    kv = DEFAULT_KV if engine == "llama.cpp" else "f16"
    limit = shape.max_context if shape else 131072
    picks = [pick(options, purpose, limit, kv) for purpose in PURPOSES] if options else []
    return ModelPlan(
        repo_id=repo_id,
        engine=engine,
        max_context=shape.max_context if shape else None,
        exact=shape is not None,
        supports_tools=tools,
        options=options,
        picks=[p for p in picks if p],
    )


class ModelPlanner:
    """Builds plans for Hugging Face and Drive models, remembering what it read about each."""

    def __init__(self) -> None:
        self._shapes: dict[str, ModelShape | None] = {}

    async def _fetch(
        self,
        repo_id: str,
        filename: str,
        max_bytes: int,
        *,
        start: int = 0,
        until: bytes | None = None,
    ) -> bytes:
        """Part of a file, ending early (with some bytes to spare) once `until` was seen."""
        url = f"https://huggingface.co/{quote(repo_id)}/resolve/main/{quote(filename)}"
        headers = await hf_hub.auth_headers()
        headers["Range"] = f"bytes={start}-{start + max_bytes - 1}"
        async with (
            httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client,
            client.stream("GET", url, headers=headers) as resp,
        ):
            resp.raise_for_status()
            data = bytearray()
            async for chunk in resp.aiter_bytes():
                # The text may begin in one chunk and end in the next.
                searched = max(0, len(data) - 1024)
                data += chunk
                # A server may ignore the range and send the whole model.
                if len(data) >= max_bytes:
                    break
                if until and 0 <= data.find(until, searched) < len(data) - 256:
                    break
            return bytes(data[:max_bytes])

    async def shape_of(self, repo_id: str, gguf_file: str | None) -> ModelShape | None:
        """How the model is built, or None when that cannot be found out."""
        if repo_id in self._shapes:
            return self._shapes[repo_id]
        try:
            if gguf_file:
                header = read_gguf_header(await self._fetch(repo_id, gguf_file, _HEADER_BYTES))
                shape = shape_from_gguf(header)
            else:
                config = httpx.Response(
                    200, content=await self._fetch(repo_id, "config.json", 4 * _HEADER_BYTES)
                ).json()
                shape = shape_from_config(config)
        except httpx.HTTPError as exc:
            # Not remembered: the next try may get through.
            logger.warning("Could not read how %s is built: %s", repo_id, exc)
            return None
        except (ValueError, TypeError, AttributeError) as exc:
            logger.warning("Could not understand how %s is built: %s", repo_id, exc)
            shape = None
        self._shapes[repo_id] = shape
        return shape

    async def _table_sizes(self, repo_id: str, files: list[HubFileOption]) -> dict[str, int]:
        """How much of each version stays off the GPU; unreadable ones are left out."""
        key = f"lookup-tables:{repo_id}"
        # A version that was replaced has another size.
        ids = {f.filename: f"{f.filename}:{f.size_bytes}" for f in files}
        known: dict[str, int] = await db.recall(key) or {}
        missing = [name for name, file_id in ids.items() if file_id not in known]
        if missing:
            first, *others = missing
            try:
                head = await self._fetch(repo_id, first, _TENSOR_LIST_BYTES, until=LOOKUP_TABLE)
                known[ids[first]] = lookup_table_bytes(head)
                # The versions differ in little before this place, so a part of the rest will do.
                start = max(0, head.find(LOOKUP_TABLE) - _HEADER_BYTES)
                parts = await asyncio.gather(
                    *(self._fetch(repo_id, f, 2 * _HEADER_BYTES, start=start) for f in others)
                )
                known.update(
                    {ids[f]: lookup_table_bytes(p) for f, p in zip(others, parts, strict=True)}
                )
            except httpx.HTTPError as exc:
                # The whole file then counts as GPU memory, which is only too careful.
                logger.warning("Could not read the tensors of %s: %s", repo_id, exc)
            await db.remember(key, known)
        return {name: known[file_id] for name, file_id in ids.items() if file_id in known}

    async def for_repo(
        self, repo_id: str, *, filename: str | None = None, media: bool = True
    ) -> ModelPlan:
        """Plan for every version in a Hugging Face repository, or for one file of it."""
        detail = await hf_hub.get_repo_detail(repo_id)
        if filename:
            detail.files = [f for f in detail.files if f.filename == filename]
        return await self._from_detail(detail, media=media)

    async def _from_detail(self, detail: HubRepoDetail, *, media: bool) -> ModelPlan:
        repo_id = detail.summary.repo_id
        if detail.files:
            shape = await self.shape_of(repo_id, detail.files[0].filename)
            has_table = shape is not None and shape.has_table
            tables = await self._table_sizes(repo_id, detail.files) if has_table else {}
            files = [
                _File(f.filename, f.quantization, f.size_bytes, tables.get(f.filename, 0))
                for f in detail.files
            ]
            projector = detail.projector if media else None
            return build_plan(
                files,
                shape,
                "llama.cpp",
                projector_bytes=projector.size_bytes if projector else 0,
                repo_id=repo_id,
                tools=detail.summary.supports_tools,
            )
        total = detail.safetensors_total_bytes
        files = [_File(None, detail.summary.default_quant or "Full model", total)] if total else []
        return build_plan(
            files,
            await self.shape_of(repo_id, None),
            "vllm",
            repo_id=repo_id,
            tools=vllm_tool_parser(repo_id) is not None,
        )

    async def for_drive(self, record: DriveModelRecord) -> ModelPlan:
        """Plan for one model saved in Google Drive."""
        shape, tools, projector_bytes, table_bytes = None, None, 0, 0
        name = posixpath.basename(record.filename)
        engine = record.engine_hint
        if record.repo_id:
            try:
                detail = await hf_hub.get_repo_detail(record.repo_id)
                same = [f for f in detail.files if posixpath.basename(f.filename) == name]
                detail.files = same or detail.files
                whole = await self._from_detail(detail, media=False)
                shape, tools = self._shapes.get(record.repo_id), whole.supports_tools
                if detail.projector and record.mmproj_path:
                    projector_bytes = detail.projector.size_bytes
                if same and shape and shape.has_table:
                    tables = await self._table_sizes(record.repo_id, same)
                    table_bytes = tables.get(same[0].filename, 0)
            except (httpx.HTTPError, ValueError) as exc:
                logger.warning("No details for %s: %s", record.repo_id, exc)
        file = _File(name, record.quantization, record.size_bytes, table_bytes)
        return build_plan(
            [file],
            shape,
            engine,
            projector_bytes=projector_bytes or (10**9 if record.mmproj_path else 0),
            repo_id=record.repo_id,
            tools=tools,
        )


def vllm_tool_parser(model: str) -> str | None:
    """The vLLM parser that understands how this model family writes tool calls."""
    name = model.lower()
    families: tuple[tuple[str, str], ...] = (
        ("qwen3-coder", "qwen3_xml"),
        ("qwen3.5", ""),
        ("qwen3", "hermes"),
        ("qwen2.5", "hermes"),
        ("qwq", "hermes"),
        ("hermes", "hermes"),
        ("gpt-oss", "openai"),
        ("glm-4.7", "glm47"),
    )
    return next((parser or None for part, parser in families if part in name), None)


def plan_summary(plan: ModelPlan) -> dict[str, Any]:
    """A short form of a plan, for agents."""
    kv = DEFAULT_KV if plan.engine == "llama.cpp" else "f16"
    return {
        "repo_id": plan.repo_id,
        "model_max_context": plan.max_context,
        "supports_tool_calls": plan.supports_tools,
        "recommended": [p.model_dump() for p in plan.picks],
        "versions": [
            {
                "filename": o.filename,
                "quantization": o.label,
                "size_gb": round(o.size_bytes / 1e9, 1),
                "max_context_by_gpu": {g: r.max_context[kv] for g, r in o.gpus.items()},
                "tokens_per_sec_by_gpu": {g: r.tok_per_sec for g, r in o.gpus.items()},
            }
            for o in plan.options
        ],
    }


model_planner = ModelPlanner()
