"""Tests for async SQLite Database persistence."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from collabchat_backend.db import Database
from collabchat_backend.schemas import (
    ApiRequestLog,
    CreateConversationRequest,
    DownloadJob,
    DriveModelRecord,
    InferenceParams,
    MessageMetrics,
    UpdateAppSettingsRequest,
    UpdateConversationRequest,
)


async def test_conversations_and_messages_crud(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.sqlite3")
    await db.init()

    created = await db.create_conversation(
        CreateConversationRequest(
            title="Test Chat",
            system_prompt="Be concise.",
            params=InferenceParams(temperature=0.3, max_tokens=512),
        ),
        model_id="qwen3-8b",
    )
    assert created.title == "Test Chat"
    assert created.params.temperature == 0.3

    msg1 = await db.add_message(created.id, "user", "Hello?")
    msg2 = await db.add_message(
        created.id,
        "assistant",
        "Hi there!",
        reasoning="Thinking briefly.",
        metrics=MessageMetrics(tok_per_sec=42.5, ttft_ms=120.0, completion_tokens=3),
    )

    detail = await db.get_conversation(created.id)
    assert detail is not None
    assert detail.message_count == 2
    assert len(detail.messages) == 2
    assert detail.messages[1].reasoning == "Thinking briefly."
    assert detail.messages[1].metrics is not None
    assert detail.messages[1].metrics.tok_per_sec == 42.5

    updated = await db.update_conversation(
        created.id, UpdateConversationRequest(title="Renamed Chat")
    )
    assert updated is not None
    assert updated.title == "Renamed Chat"

    # Regenerate truncation removes msg2 while preserving msg1
    assert await db.delete_messages_from(created.id, msg2.id) is True
    detail_after = await db.get_conversation(created.id)
    assert detail_after is not None
    assert [m.id for m in detail_after.messages] == [msg1.id]

    summaries = await db.list_conversations()
    assert len(summaries) == 1
    assert summaries[0].message_count == 1

    assert await db.delete_conversation(created.id) is True
    assert await db.get_conversation(created.id) is None


async def test_drive_models_and_download_jobs(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.sqlite3")
    await db.init()
    now = datetime.now(UTC).isoformat()

    rec = DriveModelRecord(
        id="m1",
        name="Qwen3 8B",
        repo_id="unsloth/Qwen3-8B-GGUF",
        filename="Qwen3-8B-UD-Q4_K_XL.gguf",
        drive_path="/content/drive/MyDrive/CollabChat/models/unsloth--Qwen3-8B-GGUF/Qwen3-8B-UD-Q4_K_XL.gguf",
        format="gguf",
        quantization="UD-Q4_K_XL",
        size_bytes=5_200_000_000,
        engine_hint="llama.cpp",
        synced_at=now,
    )
    models = await db.upsert_drive_models([rec], replace_all=True)
    assert len(models) == 1
    assert "T4" in models[0].fit_by_gpu

    job = DownloadJob(
        id="job1",
        repo_id="unsloth/Qwen3-8B-GGUF",
        filename="Qwen3-8B-UD-Q4_K_XL.gguf",
        target_drive_path=rec.drive_path,
        session_name="collabchat-dl",
        status="queued",
        created_at=now,
        updated_at=now,
    )
    await db.create_download_job(job)
    updated = await db.update_download_job(
        "job1", status="downloading", progress_pct=55.5, speed_mbps=120.4
    )
    assert updated is not None
    assert updated.status == "downloading"
    assert updated.progress_pct == 55.5
    assert len(await db.list_download_jobs()) == 1
    assert await db.delete_drive_model("m1") is True


async def test_api_logs_and_private_hf_token_settings(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.sqlite3")
    await db.init()

    log = ApiRequestLog(
        id="req1",
        timestamp=datetime.now(UTC).isoformat(),
        method="POST",
        path="/v1/chat/completions",
        model="Qwen3-8B",
        status_code=200,
        duration_ms=410.5,
        prompt_tokens=15,
        completion_tokens=40,
        tok_per_sec=97.4,
        stream=True,
    )
    await db.add_api_log(log)
    assert await db.count_api_logs() == 1
    assert len(await db.list_api_logs()) == 1
    assert await db.clear_api_logs() == 1
    assert await db.count_api_logs() == 0

    cfg_before = await db.get_settings()
    assert cfg_before.hf_token_set is False

    cfg_after = await db.update_settings(
        UpdateAppSettingsRequest(default_gpu="A100", openai_port=2345, hf_token="hf_secret_123")
    )
    assert cfg_after.default_gpu == "A100"
    assert cfg_after.openai_port == 2345
    assert cfg_after.hf_token_set is True
    assert "hf_secret_123" not in cfg_after.model_dump_json()
    assert await db.get_hf_token() == "hf_secret_123"

    cfg_cleared = await db.update_settings(UpdateAppSettingsRequest(hf_token=""))
    assert cfg_cleared.hf_token_set is False
    assert await db.get_hf_token() is None
