"""Tests for GPU catalog, quantization extraction, and VRAM fit calculations."""

from __future__ import annotations

from collabchat_backend.gpu_catalog import (
    GPU_CATALOG,
    build_fit_matrix,
    estimate_vram_fit,
    extract_quantization,
    get_curated_models,
)


def test_extract_quantization_variants() -> None:
    assert extract_quantization("Qwen3-32B-UD-Q4_K_XL.gguf") == "UD-Q4_K_XL"
    assert extract_quantization("DeepSeek-R1-Distill-Llama-70B-UD-IQ3_XXS.gguf") == "UD-IQ3_XXS"
    assert extract_quantization("Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf") == "Q4_K_M"
    assert extract_quantization("Qwen3-14B-FP8") == "FP8"
    assert extract_quantization("custom-weights.gguf") == "GGUF"
    assert extract_quantization("model-dir") == "SAFETENSORS"


def test_estimate_vram_fit_tiers() -> None:
    small_t4 = estimate_vram_fit(5.2, "T4", context_length=8192)
    assert small_t4.fit == "full_gpu"
    assert small_t4.vram_gb == GPU_CATALOG["T4"].vram_gb

    tight_l4 = estimate_vram_fit(18.5, "L4", context_length=8192)
    assert tight_l4.fit == "tight_fit"

    too_big_t4 = estimate_vram_fit(31.2, "T4", context_length=8192)
    assert too_big_t4.fit == "too_large"
    assert too_big_t4.est_tok_per_sec == "N/A"

    cpu_fit = estimate_vram_fit(9.0, "CPU", context_length=8192)
    assert cpu_fit.vram_gb == 0.0
    assert cpu_fit.fit == "partial_offload"


def test_build_fit_matrix_contains_primary_gpus() -> None:
    matrix = build_fit_matrix(9.3)
    assert set(matrix.keys()) == {"T4", "L4", "G4", "A100", "H100"}
    assert matrix["L4"].fit == "full_gpu"
    assert matrix["A100"].fit == "full_gpu"


def test_get_curated_models_populated() -> None:
    models = get_curated_models()
    assert len(models) >= 10
    repo_ids = {m.repo_id for m in models}
    assert "unsloth/Qwen3-32B-GGUF" in repo_ids
    assert "Qwen/Qwen3-14B-FP8" in repo_ids
    for m in models:
        assert "T4" in m.fit_by_gpu
        assert "L4" in m.fit_by_gpu
