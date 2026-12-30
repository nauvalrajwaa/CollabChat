"""Colab GPU specs, VRAM fit calculator, and curated Unsloth / GGUF / vLLM model catalog."""

from __future__ import annotations

import re

from collabchat_backend.schemas import (
    GpuSpec,
    GpuTier,
    HubModelSummary,
    VramFitAssessment,
    VramFitLevel,
)

GPU_CATALOG: dict[GpuTier, GpuSpec] = {
    "CPU": GpuSpec(
        id="CPU",
        name="Colab CPU (Download / Staging)",
        vram_gb=0.0,
        system_ram_gb=12.7,
        high_mem_ram_gb=51.0,
        est_cu_per_hour=0.10,
        est_cu_range="0.07–0.26 CU/hr",
        supports_high_mem=True,
        recommended_params="Download model ke Drive (hemat CU)",
        supported_engines=["llama.cpp"],
        best_for="Downloading huge GGUF/safetensors models directly to Google Drive at datacenter speed",
    ),
    "T4": GpuSpec(
        id="T4",
        name="NVIDIA Tesla T4",
        vram_gb=15.0,
        system_ram_gb=12.7,
        high_mem_ram_gb=51.0,
        est_cu_per_hour=1.96,
        est_cu_range="~1.96 CU/hr",
        supports_high_mem=True,
        recommended_params="7B–14B (Q4/Q6) · 24B (Q4 tight)",
        supported_engines=["llama.cpp", "vllm"],
        best_for="Daily driver & hemat CU: Qwen3-8B/14B, Gemma-3-12B, DeepSeek-R1-Distill-14B",
    ),
    "L4": GpuSpec(
        id="L4",
        name="NVIDIA L4 Ada",
        vram_gb=22.5,
        system_ram_gb=53.0,
        high_mem_ram_gb=None,
        est_cu_per_hour=4.82,
        est_cu_range="~4.82 CU/hr",
        supports_high_mem=False,
        recommended_params="14B–32B (Q4/Q5) · 7B–14B FP8/BF16",
        supported_engines=["llama.cpp", "vllm"],
        best_for="Sweet-spot performance/CU: Qwen3-32B UD-Q4_K_XL, Gemma-3-27B, QwQ-32B, FP8 vLLM",
    ),
    "G4": GpuSpec(
        id="G4",
        name="NVIDIA RTX PRO / G4",
        vram_gb=24.0,
        system_ram_gb=53.0,
        high_mem_ram_gb=None,
        est_cu_per_hour=5.50,
        est_cu_range="~5.5 CU/hr",
        supports_high_mem=False,
        recommended_params="14B–32B (Q4/Q6)",
        supported_engines=["llama.cpp", "vllm"],
        best_for="High-speed Ada/Blackwell mid-tier inference",
    ),
    "A100": GpuSpec(
        id="A100",
        name="NVIDIA A100 (40GB / 80GB)",
        vram_gb=40.0,
        system_ram_gb=83.5,
        high_mem_ram_gb=167.0,
        est_cu_per_hour=11.77,
        est_cu_range="~11.5–13.5 CU/hr",
        supports_high_mem=True,
        recommended_params="32B Q8 / 70B UD-Q4_K_XL · 32B vLLM AWQ/FP8",
        supported_engines=["llama.cpp", "vllm"],
        best_for="Heavy reasoning & flagship local models: Llama-3.3-70B, DeepSeek-R1-70B, Qwen3-32B Q8",
    ),
    "H100": GpuSpec(
        id="H100",
        name="NVIDIA H100 80GB",
        vram_gb=80.0,
        system_ram_gb=167.0,
        high_mem_ram_gb=None,
        est_cu_per_hour=24.0,
        est_cu_range="~22–28 CU/hr",
        supports_high_mem=False,
        recommended_params="70B–123B Q4/Q6/FP8 · Long Context 128k",
        supported_engines=["llama.cpp", "vllm"],
        best_for="Maximum throughput FP8/BF16 vLLM & ultra-large reasoning models",
    ),
}

QUANT_PATTERN = re.compile(
    r"(UD-IQ\d+_[A-Z0-9_]+|UD-Q\d+_[A-Z0-9_]+|IQ\d+_[A-Z0-9_]+|Q\d+_[A-Z0-9_]+|BF16|F16|F32|FP8|AWQ|GPTQ)",
    re.IGNORECASE,
)

# Relative memory bandwidth (GB/s) for rough single-user tok/s intuition
_GPU_BANDWIDTH_GBS: dict[GpuTier, float] = {
    "CPU": 40.0,
    "T4": 300.0,
    "L4": 300.0,
    "G4": 450.0,
    "A100": 1555.0,
    "H100": 3350.0,
}


def extract_quantization(filename: str) -> str:
    """Extract canonical quantization label from a GGUF or model filename."""
    match = QUANT_PATTERN.search(filename)
    if match:
        return match.group(1).upper()
    if filename.lower().endswith(".gguf"):
        return "GGUF"
    return "SAFETENSORS"


def estimate_vram_fit(
    model_size_gb: float,
    gpu: GpuTier,
    context_length: int = 8192,
) -> VramFitAssessment:
    """Estimate VRAM consumption and fit status on a given Colab GPU tier."""
    spec = GPU_CATALOG[gpu]
    # Add KV cache + CUDA workspace overhead (scales gently with context)
    kv_overhead_gb = max(0.8, (context_length / 8192.0) * (0.9 + model_size_gb * 0.045))
    est_vram = round(model_size_gb * 1.08 + kv_overhead_gb, 2)

    if gpu == "CPU" or spec.vram_gb <= 0:
        return VramFitAssessment(
            gpu=gpu,
            vram_gb=0.0,
            estimated_vram_gb=est_vram,
            fit="partial_offload",
            label="CPU Only (Slow / Download VM)",
            est_tok_per_sec="2–6 tok/s",
        )

    ratio = est_vram / spec.vram_gb
    bw = _GPU_BANDWIDTH_GBS[gpu]
    raw_tps = max(3.0, (bw / max(model_size_gb, 1.5)) * 0.62)

    if ratio <= 0.85:
        fit: VramFitLevel = "full_gpu"
        label = f"Full GPU Offload ({est_vram:.1f}/{spec.vram_gb:.0f} GB)"
        tps_str = f"~{int(raw_tps * 0.8)}–{int(raw_tps * 1.1)} tok/s"
    elif ratio <= 0.98:
        fit = "tight_fit"
        label = f"Tight GPU Fit ({est_vram:.1f}/{spec.vram_gb:.0f} GB)"
        tps_str = f"~{int(raw_tps * 0.65)}–{int(raw_tps * 0.9)} tok/s"
    elif ratio <= 1.45:
        fit = "partial_offload"
        label = f"Partial Offload ({est_vram:.1f} GB > {spec.vram_gb:.0f} GB)"
        tps_str = f"~{max(3, int(raw_tps * 0.22))}–{max(6, int(raw_tps * 0.38))} tok/s"
    else:
        fit = "too_large"
        label = f"Exceeds {gpu} VRAM ({est_vram:.1f} GB)"
        tps_str = "N/A"

    return VramFitAssessment(
        gpu=gpu,
        vram_gb=spec.vram_gb,
        estimated_vram_gb=est_vram,
        fit=fit,
        label=label,
        est_tok_per_sec=tps_str,
    )


def build_fit_matrix(
    model_size_gb: float, context_length: int = 8192
) -> dict[str, VramFitAssessment]:
    """Compute fit scores across the primary Colab GPU tiers."""
    tiers: list[GpuTier] = ["T4", "L4", "A100", "H100"]
    return {tier: estimate_vram_fit(model_size_gb, tier, context_length) for tier in tiers}


def get_curated_models() -> list[HubModelSummary]:
    """Return curated Unsloth Dynamic 2.0 GGUF and vLLM-ready models tuned for Colab GPUs."""
    raw_entries = [
        {
            "repo_id": "unsloth/Qwen3-8B-GGUF",
            "name": "Qwen3 8B (Unsloth Dynamic 2.0)",
            "author": "unsloth",
            "description": "Fast hybrid thinking/non-thinking flagship 8B model. Ultra-crisp on T4 16GB with room for 32K context.",
            "tags": ["unsloth", "gguf", "thinking", "qwen3", "t4-ready"],
            "categories": ["unsloth", "t4", "reasoning", "general"],
            "params_b": 8.0,
            "is_unsloth": True,
            "is_gguf": True,
            "supports_reasoning": True,
            "recommended_engine": "llama.cpp",
            "default_quant": "UD-Q4_K_XL",
            "default_filename": "Qwen3-8B-UD-Q4_K_XL.gguf",
            "est_size_gb": 5.2,
            "downloads": 420000,
            "likes": 950,
        },
        {
            "repo_id": "unsloth/Qwen3-14B-GGUF",
            "name": "Qwen3 14B (Unsloth Dynamic 2.0)",
            "author": "unsloth",
            "description": "Sweet-spot reasoning & coding powerhouse. Fits T4 (Q4) and flies at high speed on L4 24GB.",
            "tags": ["unsloth", "gguf", "thinking", "coding", "t4-ready", "l4-ready"],
            "categories": ["unsloth", "t4", "l4", "reasoning", "coding"],
            "params_b": 14.8,
            "is_unsloth": True,
            "is_gguf": True,
            "supports_reasoning": True,
            "recommended_engine": "llama.cpp",
            "default_quant": "UD-Q4_K_XL",
            "default_filename": "Qwen3-14B-UD-Q4_K_XL.gguf",
            "est_size_gb": 9.3,
            "downloads": 385000,
            "likes": 880,
        },
        {
            "repo_id": "unsloth/Qwen3-32B-GGUF",
            "name": "Qwen3 32B (Unsloth Dynamic 2.0)",
            "author": "unsloth",
            "description": "Frontier-grade 32B reasoning & instruction model. Ideal match for Colab L4 24GB or A100 40GB.",
            "tags": ["unsloth", "gguf", "thinking", "l4-ready", "a100-ready"],
            "categories": ["unsloth", "l4", "a100", "reasoning", "coding"],
            "params_b": 32.8,
            "is_unsloth": True,
            "is_gguf": True,
            "supports_reasoning": True,
            "recommended_engine": "llama.cpp",
            "default_quant": "UD-Q4_K_XL",
            "default_filename": "Qwen3-32B-UD-Q4_K_XL.gguf",
            "est_size_gb": 19.8,
            "downloads": 510000,
            "likes": 1240,
        },
        {
            "repo_id": "unsloth/Qwen3-30B-A3B-GGUF",
            "name": "Qwen3 30B-A3B MoE (Unsloth Dynamic 2.0)",
            "author": "unsloth",
            "description": "Sparse MoE (30B total, only 3B active parameters!) — blistering tokens/sec on L4 & A100.",
            "tags": ["unsloth", "gguf", "moe", "thinking", "fast", "l4-ready"],
            "categories": ["unsloth", "l4", "a100", "reasoning"],
            "params_b": 30.5,
            "is_unsloth": True,
            "is_gguf": True,
            "supports_reasoning": True,
            "recommended_engine": "llama.cpp",
            "default_quant": "UD-Q4_K_XL",
            "default_filename": "Qwen3-30B-A3B-UD-Q4_K_XL.gguf",
            "est_size_gb": 17.7,
            "downloads": 620000,
            "likes": 1410,
        },
        {
            "repo_id": "unsloth/gemma-3-12b-it-GGUF",
            "name": "Gemma 3 12B Instruct (Unsloth GGUF)",
            "author": "unsloth",
            "description": "Google's crisp 12B multimodal-capable model with 128K context window. Great fit on T4 & L4.",
            "tags": ["unsloth", "gguf", "gemma3", "vision", "t4-ready"],
            "categories": ["unsloth", "t4", "l4", "vision", "general"],
            "params_b": 12.2,
            "is_unsloth": True,
            "is_gguf": True,
            "supports_vision": True,
            "recommended_engine": "llama.cpp",
            "default_quant": "UD-Q4_K_XL",
            "default_filename": "gemma-3-12b-it-UD-Q4_K_XL.gguf",
            "est_size_gb": 7.7,
            "downloads": 310000,
            "likes": 760,
        },
        {
            "repo_id": "unsloth/gemma-3-27b-it-GGUF",
            "name": "Gemma 3 27B Instruct (Unsloth GGUF)",
            "author": "unsloth",
            "description": "High-accuracy 27B general & multilingual assistant with strong Indonesian fluency. Built for L4 / A100.",
            "tags": ["unsloth", "gguf", "gemma3", "vision", "l4-ready", "a100-ready"],
            "categories": ["unsloth", "l4", "a100", "vision", "general"],
            "params_b": 27.4,
            "is_unsloth": True,
            "is_gguf": True,
            "supports_vision": True,
            "recommended_engine": "llama.cpp",
            "default_quant": "UD-Q4_K_XL",
            "default_filename": "gemma-3-27b-it-UD-Q4_K_XL.gguf",
            "est_size_gb": 16.9,
            "downloads": 445000,
            "likes": 1120,
        },
        {
            "repo_id": "unsloth/DeepSeek-R1-Distill-Qwen-14B-GGUF",
            "name": "DeepSeek-R1 Distill Qwen 14B (Unsloth)",
            "author": "unsloth",
            "description": "Chain-of-thought reasoning specialist with native <think> traces. Smooth on T4 16GB.",
            "tags": ["unsloth", "gguf", "deepseek-r1", "thinking", "t4-ready"],
            "categories": ["unsloth", "t4", "l4", "reasoning"],
            "params_b": 14.8,
            "is_unsloth": True,
            "is_gguf": True,
            "supports_reasoning": True,
            "recommended_engine": "llama.cpp",
            "default_quant": "Q4_K_M",
            "default_filename": "DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf",
            "est_size_gb": 9.0,
            "downloads": 790000,
            "likes": 1650,
        },
        {
            "repo_id": "unsloth/DeepSeek-R1-Distill-Llama-70B-GGUF",
            "name": "DeepSeek-R1 Distill Llama 70B (Unsloth)",
            "author": "unsloth",
            "description": "Heavyweight 70B reasoning model tailored for Colab A100 40GB (IQ3/Q4) & H100 80GB (Q6/Q8).",
            "tags": ["unsloth", "gguf", "deepseek-r1", "70b", "a100-ready"],
            "categories": ["unsloth", "a100", "reasoning"],
            "params_b": 70.6,
            "is_unsloth": True,
            "is_gguf": True,
            "supports_reasoning": True,
            "recommended_engine": "llama.cpp",
            "default_quant": "UD-IQ3_XXS",
            "default_filename": "DeepSeek-R1-Distill-Llama-70B-UD-IQ3_XXS.gguf",
            "est_size_gb": 31.2,
            "downloads": 510000,
            "likes": 1300,
        },
        {
            "repo_id": "unsloth/Qwen2.5-Coder-14B-Instruct-GGUF",
            "name": "Qwen2.5-Coder 14B Instruct (Unsloth)",
            "author": "unsloth",
            "description": "Top-tier local coding assistant for Cursor/Cline/OpenCode via localhost:1234/v1. Fits T4 & L4.",
            "tags": ["unsloth", "gguf", "coding", "t4-ready", "l4-ready"],
            "categories": ["unsloth", "t4", "l4", "coding"],
            "params_b": 14.8,
            "is_unsloth": True,
            "is_gguf": True,
            "recommended_engine": "llama.cpp",
            "default_quant": "Q4_K_M",
            "default_filename": "Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf",
            "est_size_gb": 9.0,
            "downloads": 460000,
            "likes": 1080,
        },
        {
            "repo_id": "unsloth/Qwen2.5-Coder-32B-Instruct-GGUF",
            "name": "Qwen2.5-Coder 32B Instruct (Unsloth)",
            "author": "unsloth",
            "description": "Gold-standard 32B code generation & refactoring model for L4 24GB and A100 40GB.",
            "tags": ["unsloth", "gguf", "coding", "l4-ready", "a100-ready"],
            "categories": ["unsloth", "l4", "a100", "coding"],
            "params_b": 32.8,
            "is_unsloth": True,
            "is_gguf": True,
            "recommended_engine": "llama.cpp",
            "default_quant": "Q4_K_M",
            "default_filename": "Qwen2.5-Coder-32B-Instruct-Q4_K_M.gguf",
            "est_size_gb": 19.9,
            "downloads": 610000,
            "likes": 1520,
        },
        {
            "repo_id": "unsloth/Llama-3.3-70B-Instruct-GGUF",
            "name": "Llama 3.3 70B Instruct (Unsloth Dynamic)",
            "author": "unsloth",
            "description": "Meta's flagship 70B assistant. Runs smoothly on A100 (UD-IQ3_XXS/IQ4_XS) and H100 (Q6_K).",
            "tags": ["unsloth", "gguf", "llama3", "70b", "a100-ready"],
            "categories": ["unsloth", "a100", "general"],
            "params_b": 70.6,
            "is_unsloth": True,
            "is_gguf": True,
            "recommended_engine": "llama.cpp",
            "default_quant": "UD-IQ3_XXS",
            "default_filename": "Llama-3.3-70B-Instruct-UD-IQ3_XXS.gguf",
            "est_size_gb": 31.2,
            "downloads": 530000,
            "likes": 1480,
        },
        {
            "repo_id": "Qwen/Qwen3-14B-FP8",
            "name": "Qwen3 14B FP8 (vLLM Native)",
            "author": "Qwen",
            "description": "Native FP8 safetensors for ultra-high throughput batched serving via vLLM on Colab L4 / A100 / H100.",
            "tags": ["vllm", "fp8", "safetensors", "thinking", "l4-ready", "a100-ready"],
            "categories": ["vllm", "l4", "a100", "reasoning"],
            "params_b": 14.8,
            "is_unsloth": False,
            "is_gguf": False,
            "supports_reasoning": True,
            "recommended_engine": "vllm",
            "default_quant": "FP8",
            "default_filename": None,
            "est_size_gb": 15.2,
            "downloads": 215000,
            "likes": 540,
        },
        {
            "repo_id": "Qwen/Qwen3-32B-AWQ",
            "name": "Qwen3 32B AWQ 4-bit (vLLM Native)",
            "author": "Qwen",
            "description": "AWQ 4-bit safetensors built for fast vLLM serving with tool calling & reasoning parser on L4 / A100.",
            "tags": ["vllm", "awq", "safetensors", "thinking", "l4-ready", "a100-ready"],
            "categories": ["vllm", "l4", "a100", "reasoning", "coding"],
            "params_b": 32.8,
            "is_unsloth": False,
            "is_gguf": False,
            "supports_reasoning": True,
            "recommended_engine": "vllm",
            "default_quant": "AWQ",
            "default_filename": None,
            "est_size_gb": 18.5,
            "downloads": 180000,
            "likes": 470,
        },
    ]

    result: list[HubModelSummary] = []
    for item in raw_entries:
        size_gb = float(item["est_size_gb"])
        result.append(
            HubModelSummary(
                **item,
                fit_by_gpu=build_fit_matrix(size_gb),
            )
        )
    return result
