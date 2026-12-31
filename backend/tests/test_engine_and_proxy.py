"""Tests for engine command builders, <think> stream parser, and FastAPI endpoints."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from collabchat_backend.db import db
from collabchat_backend.engine_manager import (
    build_llama_server_command,
    build_vllm_server_command,
    config_inputs,
    engine_manager,
    explain_engine_log,
    llama_inputs,
)
from collabchat_backend.hf_hub import aggregate_gguf_files
from collabchat_backend.image_models import build_sd_server_command, get_image_model
from collabchat_backend.main import app
from collabchat_backend.openai_proxy import ThinkStreamBuffer, extract_think_stream_chunk


def test_build_llama_server_command_flags() -> None:
    cmd = build_llama_server_command(
        "/content/models/qwen3.gguf",
        context_length=16384,
        gpu_layers=-1,
        flash_attention=True,
        kv_cache_quant="q8_0",
        mmproj_path="/content/models/mmproj.gguf",
        alias="Qwen3-14B",
        extra_args=["--threads", "8"],
    )
    assert cmd[0] == "/content/bin/llama-cpp/llama-server"
    assert "--n-gpu-layers" in cmd and cmd[cmd.index("--n-gpu-layers") + 1] == "999"
    assert "--flash-attn" in cmd and cmd[cmd.index("--flash-attn") + 1] == "on"
    assert "--cache-type-k" in cmd and cmd[cmd.index("--cache-type-k") + 1] == "q8_0"
    assert "--jinja" in cmd
    assert "--reasoning-format" in cmd and cmd[cmd.index("--reasoning-format") + 1] == "deepseek"
    assert "--mmproj" in cmd
    assert "--alias" in cmd
    assert "--metrics" in cmd
    assert cmd[-2:] == ["--threads", "8"]


def test_aggregate_split_gguf_shards_computes_total_size() -> None:
    gguf_files, mmproj_files, st_bytes = aggregate_gguf_files(
        {
            "Llama-3.3-70B-Q4_K_M-00001-of-00003.gguf": 15_000_000_000,
            "Llama-3.3-70B-Q4_K_M-00002-of-00003.gguf": 15_000_000_000,
            "Llama-3.3-70B-Q4_K_M-00003-of-00003.gguf": 12_000_000_000,
            "mmproj-F16.gguf": 900_000_000,
            "MTP/dflash-Llama-3.3-70B-Q4_K_M.gguf": 240_000_000,
            "mtp-Llama-3.3-70B.gguf": 500_000_000,
            "imatrix_unsloth.gguf": 5_000_000,
            "model-00001.safetensors": 4_000_000_000,
        }
    )
    assert len(gguf_files) == 1
    assert gguf_files[0].filename == "Llama-3.3-70B-Q4_K_M-00001-of-00003.gguf"
    assert gguf_files[0].is_split is True
    assert gguf_files[0].size_bytes == 42_000_000_000
    assert gguf_files[0].fit_by_gpu["T4"].fit == "too_large"
    assert len(mmproj_files) == 1
    assert st_bytes == 4_000_000_000


def test_build_vllm_server_command_flags() -> None:
    cmd = build_vllm_server_command(
        "Qwen/Qwen3-14B-FP8",
        gpu_memory_utilization=0.92,
        max_model_len=16384,
        quantization="fp8",
        enable_auto_tool_choice=True,
        reasoning_parser="deepseek_r1",
        served_model_name="qwen3-fp8",
    )
    assert cmd[:3] == ["python3", "-m", "vllm.entrypoints.openai.api_server"]
    assert "--gpu-memory-utilization" in cmd
    assert "--quantization" in cmd and "fp8" in cmd
    assert "--enable-auto-tool-choice" in cmd
    assert "--reasoning-parser" in cmd and "deepseek_r1" in cmd


def test_extract_think_stream_chunk_and_split_tags() -> None:
    vis, reason, in_think = extract_think_stream_chunk("<think>step 1", None, False)
    assert vis == ""
    assert reason == "step 1"
    assert in_think is True

    vis2, reason2, in_think2 = extract_think_stream_chunk(" step 2</think>Answer!", None, in_think)
    assert vis2 == "Answer!"
    assert reason2 == " step 2"
    assert in_think2 is False

    # Stateful buffer handles tags split across chunks
    buf = ThinkStreamBuffer()
    parts = ["<thi", "nk>deliberate", "</th", "ink>Final ", "text"]
    vis_out, reason_out = [], []
    for p in parts:
        v, r = buf.feed(p)
        vis_out.append(v)
        reason_out.append(r)
    v_end, r_end = buf.flush()
    vis_out.append(v_end)
    reason_out.append(r_end)
    assert "".join(reason_out) == "deliberate"
    assert "".join(vis_out) == "Final text"


async def test_fastapi_endpoints_and_openai_proxy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db.db_path = tmp_path / "api_test.sqlite3"
    await db.init()

    # Reset engine to idle
    engine_manager.status.state = "idle"
    engine_manager.status.tunnel_connected = False

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        r_health = await client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_gpus = await client.get("/api/colab/gpus")
        assert r_gpus.status_code == 200
        gpu_ids = [g["id"] for g in r_gpus.json()]
        assert gpu_ids == ["CPU", "T4", "L4", "G4", "A100", "H100"]

        r_curated = await client.get("/api/hub/curated")
        assert r_curated.status_code == 200
        assert len(r_curated.json()) >= 10

        # Chat CRUD
        r_create = await client.post("/api/chats", json={"title": "Smoke Chat"})
        assert r_create.status_code == 200
        chat_id = r_create.json()["id"]

        r_list = await client.get("/api/chats")
        assert r_list.status_code == 200
        assert any(c["id"] == chat_id for c in r_list.json())

        r_patch = await client.patch(f"/api/chats/{chat_id}", json={"title": "Updated Smoke"})
        assert r_patch.status_code == 200
        assert r_patch.json()["title"] == "Updated Smoke"

        r_del = await client.delete(f"/api/chats/{chat_id}")
        assert r_del.status_code == 200

        # Engine logs clear endpoint
        r_clear_logs = await client.delete("/api/engine/logs")
        assert r_clear_logs.status_code == 200
        assert r_clear_logs.json()["ok"] is True

        # /v1/models when idle -> 503
        r_v1_idle = await client.get("/v1/models")
        assert r_v1_idle.status_code == 503

        # /v1/models when running with mocked upstream
        engine_manager.status.state = "running"
        engine_manager.status.tunnel_connected = True
        engine_manager.status.model_name = "Qwen3-8B"

        from collabchat_backend import openai_proxy

        real_async_client = httpx.AsyncClient
        mock_transport = httpx.MockTransport(
            lambda _req: httpx.Response(
                200, json={"object": "list", "data": [{"id": "Qwen3-8B", "object": "model"}]}
            )
        )
        monkeypatch.setattr(
            openai_proxy.httpx,
            "AsyncClient",
            lambda *args, **kwargs: real_async_client(transport=mock_transport, **kwargs),
        )
        r_v1_ok = await client.get("/v1/models")
        assert r_v1_ok.status_code == 200
        assert r_v1_ok.json()["data"][0]["id"] == "Qwen3-8B"

        # Reset engine status cleanly
        engine_manager.status.state = "idle"
        engine_manager.status.tunnel_connected = False


def test_engine_error_names_the_cause_without_the_backtrace() -> None:
    log = """0.01.155.119 I cmn          init: llama threadpool init, n_threads = 1
0.01.204.696 E CUDA error: the provided PTX was compiled with an unsupported toolchain.
/content/bin/llama-cpp/libggml-base.so.1(ggml_abort+0x15b)[0x7cb4b05e83fb]
/lib/x86_64-linux-gnu/libc.so.6(__libc_start_main+0x8b)[0x7cb4b155a28b]
"""
    expected = "CUDA error: the provided PTX was compiled with an unsupported toolchain."
    assert explain_engine_log(log) == expected
    assert explain_engine_log("starting\nKilled\n") == "starting\nKilled"


def test_accepted_media_are_read_from_the_engine_or_config() -> None:
    assert llama_inputs({"vision": True, "audio": False, "video": True}) == ["image", "video"]
    assert config_inputs({"model_type": "qwen3"}) == []
    assert config_inputs({"vision_config": {"x": 1}, "video_token_id": 5}) == ["image", "video"]
    omni = {"thinker_config": {"vision_config": {"x": 1}, "audio_config": {"x": 1}}}
    assert config_inputs(omni) == ["image", "audio"]


def test_image_server_gets_every_file_of_the_model() -> None:
    model = get_image_model("image:flux2-klein-4b")
    assert model is not None and get_image_model("flux2-klein-4b") is None
    cmd = build_sd_server_command(model, "/m", binary_path="/b/sd-server", host="h", port=1)
    assert cmd[:5] == ["/b/sd-server", "--listen-ip", "h", "--listen-port", "1"]
    assert cmd[cmd.index("--vae") + 1] == "/m/split_files/vae/flux2-vae.safetensors"
    assert cmd[cmd.index("--steps") + 1] == "4"
    assert model.size_bytes == sum(p.size_bytes for p in model.parts) > 7e9
