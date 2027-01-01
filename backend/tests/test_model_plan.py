"""Context planning: numbers read from real file layouts, checked against llama.cpp's rules."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import pytest

from collabchat_backend import model_plan as mp_mod
from collabchat_backend.db import Database
from collabchat_backend.hf_hub import (
    aggregate_gguf_files,
    is_helper_file,
    template_supports_tools,
)
from collabchat_backend.model_plan import (
    ModelPlanner,
    _File,
    build_plan,
    round_context,
    vllm_tool_parser,
)
from collabchat_backend.model_shape import (
    LOOKUP_TABLE,
    lookup_table_bytes,
    read_gguf_header,
    shape_from_config,
    shape_from_gguf,
)
from collabchat_backend.schemas import HubFileOption

# As published in the headers of these models' GGUF files.
QWEN3_8B = {
    "general.architecture": "qwen3",
    "qwen3.block_count": 36,
    "qwen3.context_length": 40960,
    "qwen3.embedding_length": 4096,
    "qwen3.attention.head_count": 32,
    "qwen3.attention.head_count_kv": 8,
    "qwen3.attention.key_length": 128,
    "qwen3.attention.value_length": 128,
}
GEMMA4_E4B = {
    "general.architecture": "gemma4",
    "gemma4.block_count": 42,
    "gemma4.context_length": 131072,
    "gemma4.embedding_length": 2560,
    "gemma4.attention.head_count": 8,
    "gemma4.attention.head_count_kv": 2,
    "gemma4.attention.key_length": 512,
    "gemma4.attention.value_length": 512,
    "gemma4.attention.key_length_swa": 256,
    "gemma4.attention.value_length_swa": 256,
    "gemma4.attention.sliding_window": 512,
    "gemma4.attention.sliding_window_pattern": [(i + 1) % 6 != 0 for i in range(42)],
    "gemma4.attention.shared_kv_layers": 18,
}
QWEN35_9B = {
    "general.architecture": "qwen35",
    "qwen35.block_count": 32,
    "qwen35.context_length": 262144,
    "qwen35.embedding_length": 4096,
    "qwen35.attention.head_count": 16,
    "qwen35.attention.head_count_kv": 4,
    "qwen35.attention.key_length": 256,
    "qwen35.attention.value_length": 256,
    "qwen35.full_attention_interval": 4,
}

# A mixture of experts with a 20 GiB lookup table and sparse attention.
QWEN4_35B = {
    "general.architecture": "qwen4exp",
    "qwen4exp.block_count": 40,
    "qwen4exp.context_length": 1048576,
    "qwen4exp.embedding_length": 2048,
    "qwen4exp.attention.head_count": 16,
    "qwen4exp.attention.head_count_kv": 2,
    "qwen4exp.attention.key_length": 256,
    "qwen4exp.attention.value_length": 256,
    "qwen4exp.expert_count": 256,
    "qwen4exp.expert_used_count": 8,
    "qwen4exp.full_attention_interval": 4,
    "qwen4exp.attention.indexer.key_length": 128,
    "qwen4exp.attention.compress_ratios": [0, 0, 0, 4] * 10,
    "qwen4exp.embedding_length_per_layer_input": 128,
    "vocab_size": 248320,
}
# How the list of tensors describes that table: two dimensions, 8-bit, and its place in the file.
TABLE_ENTRY = (
    struct.pack("<Q", len(LOOKUP_TABLE))
    + LOOKUP_TABLE
    + struct.pack("<IQQIQ", 2, 128, 160003584, 8, 548765696)
)
TABLE_BYTES = 21_760_487_424


def _string(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def _gguf(meta: dict[str, Any], tokens: int) -> bytes:
    out = b"GGUF" + struct.pack("<IQQ", 3, 0, len(meta) + 1)
    for key, value in meta.items():
        out += _string(key)
        if isinstance(value, str):
            out += struct.pack("<I", 8) + _string(value)
        elif isinstance(value, list):
            out += struct.pack("<IIQ", 9, 7, len(value)) + bytes(value)
        else:
            out += struct.pack("<II", 4, value)
    out += _string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, tokens)
    return out + _string("<pad>") * 3  # cut off in the vocabulary, as a partial download is


def test_header_is_read_from_the_start_of_a_file() -> None:
    meta = read_gguf_header(_gguf(GEMMA4_E4B, 262144))
    assert meta["vocab_size"] == 262144
    assert {k: v for k, v in meta.items() if k != "vocab_size"} == GEMMA4_E4B
    with pytest.raises(ValueError, match="not a GGUF"):
        read_gguf_header(b"<html>")


def test_only_layers_that_see_everything_grow_with_the_context() -> None:
    plain = shape_from_gguf(QWEN3_8B)
    assert plain and (plain.full, plain.windowed) == (36 * 8 * 256, 0)

    # 24 of 42 layers keep a cache, and every sixth of those sees the whole context.
    sliding = shape_from_gguf(GEMMA4_E4B)
    assert sliding and (sliding.full, sliding.windowed) == (4 * 2 * 1024, 20 * 2 * 512)

    hybrid = shape_from_gguf(QWEN35_9B)
    assert hybrid and hybrid.full == 8 * 4 * 512

    assert shape_from_gguf({"general.architecture": "clip"}) is None


def test_transformers_config_gives_the_same_shape_as_the_gguf() -> None:
    config = {
        "num_hidden_layers": 36,
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "max_position_embeddings": 40960,
        "vocab_size": 151936,
    }
    from_config, from_gguf = shape_from_config(config), shape_from_gguf(QWEN3_8B)
    assert from_config and from_gguf
    assert (from_config.full, from_config.max_context) == (from_gguf.full, from_gguf.max_context)


FILES = [
    _File("q2.gguf", "Q2_K", 3_300_000_000),
    _File("q4.gguf", "Q4_K_M", 5_000_000_000),
    _File("q6.gguf", "Q6_K", 6_700_000_000),
    _File("q8.gguf", "Q8_0", 8_700_000_000),
    _File("f16.gguf", "F16", 16_400_000_000),
]


def test_recommendation_is_cheap_fast_enough_and_within_reach() -> None:
    plan = build_plan(FILES, shape_from_gguf(QWEN3_8B), "llama.cpp")
    for chosen in plan.picks:
        option = next(o for o in plan.options if o.filename == chosen.filename)
        assert chosen.context_length <= option.gpus[chosen.gpu].max_context["q8_0"]
        assert (chosen.gpu, chosen.label, chosen.meets_target) == ("T4", "Q6_K", True)
        # The model's own limit, although it is not one of the usual steps.
        assert chosen.context_length == 40960


def test_reach_shrinks_with_size_and_cache_precision() -> None:
    plan = build_plan(FILES, shape_from_gguf(QWEN35_9B), "llama.cpp")
    reach = [o.gpus["T4"].max_context for o in plan.options]
    assert reach[3]["f16"] < reach[3]["q8_0"] <= reach[3]["q4_0"] <= 262144
    assert [r["q8_0"] for r in reach] == sorted((r["q8_0"] for r in reach), reverse=True)
    assert reach[-1]["q8_0"] == 0  # 16 GB of weights do not fit on a T4


def test_too_large_models_get_the_closest_setup_or_none() -> None:
    shape = shape_from_gguf(QWEN3_8B)
    tight = build_plan([_File("a.gguf", "Q4_K_M", 96_000_000_000)], shape, "llama.cpp")
    assert [p.meets_target for p in tight.picks] == [False] * 3
    assert {p.gpu for p in tight.picks} == {"G4"}
    assert build_plan([_File("a.gguf", "Q4_K_M", 10**12)], shape, "llama.cpp").picks == []
    assert build_plan([], shape, "llama.cpp").picks == []


def test_unknown_models_fall_back_to_an_estimate_by_size() -> None:
    plan = build_plan(FILES, None, "llama.cpp")
    assert plan.exact is False and plan.max_context is None
    assert plan.options[1].gpus["T4"].max_context["q8_0"] >= 16384


def test_copies_of_the_weights_are_not_counted_twice() -> None:
    own = {"model-00001.safetensors": 10, "model-00002.safetensors": 5}
    copies = {"original/model.safetensors": 15, "consolidated.safetensors": 15}
    assert aggregate_gguf_files(own | copies)[2] == 15
    assert aggregate_gguf_files({"weights/model.safetensors": 7})[2] == 7


def test_tool_support_is_read_from_template_and_family() -> None:
    assert template_supports_tools("{%- if tools %}...") is True
    assert template_supports_tools("{{ messages }}") is False
    assert template_supports_tools(None) is None
    assert vllm_tool_parser("openai/gpt-oss-20b") == "openai"
    assert vllm_tool_parser("Qwen/Qwen3-14B-FP8") == "hermes"
    assert vllm_tool_parser("Qwen/Qwen3-Coder-30B-A3B-Instruct") == "qwen3_xml"
    assert vllm_tool_parser("someone/new-model") is None


def test_context_is_rounded_down_to_a_usual_length() -> None:
    assert [round_context(n) for n in (1000, 2048, 40000, 131072)] == [0, 2048, 32768, 131072]


def test_lookup_table_does_not_count_as_gpu_memory() -> None:
    assert lookup_table_bytes(b"other tensors" + TABLE_ENTRY + b"more") == TABLE_BYTES
    assert lookup_table_bytes(TABLE_ENTRY[:50]) == lookup_table_bytes(b"none here") == 0

    shape = shape_from_gguf(QWEN4_35B)
    # 10 of 40 layers keep a cache: 2 heads of 512 values, and a search key in two forms.
    assert shape and shape.has_table and shape.full == 10 * (2 * 512 + 2 * 128)
    size = 59_422_371_200
    whole = build_plan([_File("q8.gguf", "Q8_0", size)], shape, "llama.cpp").options[0]
    split = build_plan([_File("q8.gguf", "Q8_0", size, TABLE_BYTES)], shape, "llama.cpp").options[0]
    assert whole.gpus["A100"].max_context["q8_0"] == 0
    assert split.gpus["A100"].max_context["q8_0"] >= 32768
    assert split.gpus["L4"].max_context["q8_0"] == 0
    assert split.size_bytes == size


async def test_tables_of_all_versions_are_found_without_reading_each_vocabulary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    contents = {name: b"v" * (900_000 + i) + TABLE_ENTRY for i, name in enumerate(("a", "b"))}
    files = [
        HubFileOption(filename=n, quantization="Q8_0", size_bytes=len(c), fit_by_gpu={})
        for n, c in contents.items()
    ]
    read: list[tuple[str, int]] = []

    async def fetch(
        _repo: str, name: str, max_bytes: int, *, start: int = 0, until: bytes | None = None
    ) -> bytes:
        part = contents[name][start : start + max_bytes]
        read.append((name, len(part)))
        return part

    database = Database(tmp_path / "test.db")
    await database.init()
    monkeypatch.setattr(mp_mod, "db", database)
    monkeypatch.setattr(ModelPlanner, "_fetch", staticmethod(fetch))
    expected = {"a": TABLE_BYTES, "b": TABLE_BYTES}
    assert await ModelPlanner()._table_sizes("org/repo", files) == expected
    assert dict(read)["b"] < 300_000 < dict(read)["a"]

    # Another start of the app does not read them again.
    read.clear()
    assert await ModelPlanner()._table_sizes("org/repo", files) == expected
    assert read == []


@pytest.mark.parametrize(
    ("name", "helper"),
    [
        ("dflash2/Qwen4-35B-A3B-Dflash2-Q8_0.gguf", True),
        ("Qwen4-35B-A3B-Dflash2-Q8_0.gguf", True),
        ("engram/Qwen4-35B-A3B-engram-Q5_1.gguf", True),
        ("mtp-Qwen4-35B-A3B-Q8_0.gguf", True),
        ("MTP/head.gguf", True),
        ("FLUX-3-Image-Klein-pup-LoRA.gguf", True),
        ("Muse-Glimmer-Hermes-LoRA-Q4_K_M.gguf", False),
        ("Qwen4-35B-A3B-Q8_0.gguf", False),
        ("Q4_K_M/model-Q4_K_M.gguf", False),
    ],
)
def test_helper_files_are_not_offered_as_models(name: str, helper: bool) -> None:
    assert is_helper_file(name) is helper
    assert bool(aggregate_gguf_files({name: 10**9})[0]) is not helper
