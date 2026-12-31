"""Async SQLite persistence layer for CollabChat."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import aiosqlite
from pydantic import TypeAdapter

from collabchat_backend.config import settings
from collabchat_backend.gpu_catalog import build_fit_matrix
from collabchat_backend.schemas import (
    ApiRequestLog,
    AppSettingsModel,
    Attachment,
    ChatMessage,
    ConversationDetail,
    ConversationSummary,
    CreateConversationRequest,
    DownloadJob,
    DriveModelRecord,
    InferenceParams,
    MessageMetrics,
    Provider,
    ToolStep,
    UpdateAppSettingsRequest,
    UpdateConversationRequest,
)

_SETTINGS_KEY = "app_settings_json"
_HF_TOKEN_KEY = "hf_token_secret"
# Counts changes to stored values that must be made only once.
_DATA_VERSION = 1
_TOOL_STEPS = TypeAdapter(list[ToolStep])


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class Database:
    """Async SQLite wrapper managing conversations, models, jobs, logs, and settings."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or settings.db_path

    @asynccontextmanager
    async def _connect(self) -> AsyncIterator[aiosqlite.Connection]:
        self.db_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        conn = await aiosqlite.connect(self.db_path)
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
        finally:
            await conn.close()

    async def init(self) -> None:
        """Initialize SQLite schema and WAL mode."""
        async with self._connect() as conn:
            await conn.execute("PRAGMA journal_mode = WAL;")
            await conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    model_id TEXT,
                    system_prompt TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    reasoning TEXT,
                    metrics_json TEXT,
                    steps_json TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conv_created
                    ON messages(conversation_id, created_at);

                -- `sent` marks files that were part of a message, so that one whose message is
                -- gone (message_id NULL) can be told from one still waiting in the composer.
                CREATE TABLE IF NOT EXISTS attachments (
                    id TEXT PRIMARY KEY,
                    message_id TEXT REFERENCES messages(id) ON DELETE SET NULL,
                    sent INTEGER NOT NULL DEFAULT 0,
                    name TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    mime TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    stored_name TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_attachments_message
                    ON attachments(message_id);

                CREATE TABLE IF NOT EXISTS providers (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    base_url TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS drive_models (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    repo_id TEXT,
                    filename TEXT NOT NULL,
                    drive_path TEXT UNIQUE NOT NULL,
                    format TEXT NOT NULL,
                    quantization TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    engine_hint TEXT NOT NULL DEFAULT 'llama.cpp',
                    mmproj_path TEXT,
                    synced_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS download_jobs (
                    id TEXT PRIMARY KEY,
                    repo_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    target_drive_path TEXT NOT NULL,
                    engine_hint TEXT NOT NULL DEFAULT 'llama.cpp',
                    session_name TEXT NOT NULL,
                    used_cpu_vm INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL,
                    progress_pct REAL NOT NULL DEFAULT 0.0,
                    downloaded_bytes INTEGER NOT NULL DEFAULT 0,
                    total_bytes INTEGER NOT NULL DEFAULT 0,
                    speed_mbps REAL NOT NULL DEFAULT 0.0,
                    message TEXT NOT NULL DEFAULT '',
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    mmproj_filename TEXT
                );

                CREATE TABLE IF NOT EXISTS api_logs (
                    id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    method TEXT NOT NULL,
                    path TEXT NOT NULL,
                    model TEXT,
                    status_code INTEGER NOT NULL,
                    duration_ms REAL NOT NULL,
                    prompt_tokens INTEGER,
                    completion_tokens INTEGER,
                    tok_per_sec REAL,
                    stream INTEGER NOT NULL DEFAULT 0,
                    client_ip TEXT NOT NULL DEFAULT '127.0.0.1',
                    error TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_api_logs_ts
                    ON api_logs(timestamp DESC);

                CREATE TABLE IF NOT EXISTS app_settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL
                );
                """
            )
            # Databases from before these columns existed.
            for table, column in (
                ("download_jobs", "mmproj_filename"),
                ("messages", "steps_json"),
            ):
                columns = await conn.execute_fetchall(f"PRAGMA table_info({table})")
                if column not in {row[1] for row in columns}:
                    await conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} TEXT")
            await self._update_old_values(conn)
            # Nothing is downloading at startup, so such rows are left over from an earlier run.
            await conn.execute(
                """
                UPDATE download_jobs
                SET status = 'failed', message = 'Interrupted',
                    error = 'CollabChat closed during this download. Start it again to resume.'
                WHERE status NOT IN ('completed', 'failed', 'cancelled')
                """
            )
            await conn.commit()
        # Holds chats and, if set, the Hugging Face token.
        self.db_path.parent.chmod(0o700)
        self.db_path.chmod(0o600)

    @staticmethod
    async def _update_old_values(conn: aiosqlite.Connection) -> None:
        (version,) = next(iter(await conn.execute_fetchall("PRAGMA user_version")))
        if version < 1:
            # Every chat had this limit, which cut long replies off. Now there is none by default.
            await conn.execute(
                """
                UPDATE conversations SET params_json = json_set(params_json, '$.max_tokens', NULL)
                WHERE json_extract(params_json, '$.max_tokens') = 2048
                """
            )
        await conn.execute(f"PRAGMA user_version = {_DATA_VERSION}")

    # ------------------------------------------------------------------
    # Conversations & Messages
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_summary(
        row: aiosqlite.Row, message_count: int | None = None
    ) -> ConversationSummary:
        params = InferenceParams.model_validate_json(row["params_json"])
        count = message_count if message_count is not None else int(row["message_count"])
        return ConversationSummary(
            id=row["id"],
            title=row["title"],
            model_id=row["model_id"],
            system_prompt=row["system_prompt"],
            params=params,
            message_count=count,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _row_to_attachment(row: aiosqlite.Row) -> Attachment:
        return Attachment(**{key: row[key] for key in Attachment.model_fields})

    @staticmethod
    def _row_to_message(
        row: aiosqlite.Row, attachments: list[Attachment] | None = None
    ) -> ChatMessage:
        metrics = (
            MessageMetrics.model_validate_json(row["metrics_json"]) if row["metrics_json"] else None
        )
        return ChatMessage(
            id=row["id"],
            conversation_id=row["conversation_id"],
            role=row["role"],
            content=row["content"],
            reasoning=row["reasoning"],
            metrics=metrics,
            attachments=attachments or [],
            steps=_TOOL_STEPS.validate_json(row["steps_json"]) if row["steps_json"] else [],
            created_at=row["created_at"],
        )

    async def list_conversations(self) -> list[ConversationSummary]:
        async with self._connect() as conn:
            cursor = await conn.execute(
                """
                SELECT c.*, COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                GROUP BY c.id
                ORDER BY c.updated_at DESC
                """
            )
            rows = await cursor.fetchall()
            return [self._row_to_summary(row) for row in rows]

    async def create_conversation(
        self, req: CreateConversationRequest, model_id: str | None = None
    ) -> ConversationDetail:
        conv_id = uuid.uuid4().hex[:16]
        now = _utc_now_iso()
        params = req.params or InferenceParams()
        async with self._connect() as conn:
            await conn.execute(
                """
                INSERT INTO conversations (id, title, model_id, system_prompt, params_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    conv_id,
                    req.title,
                    model_id,
                    req.system_prompt,
                    params.model_dump_json(),
                    now,
                    now,
                ),
            )
            await conn.commit()
        return ConversationDetail(
            id=conv_id,
            title=req.title,
            model_id=model_id,
            system_prompt=req.system_prompt,
            params=params,
            message_count=0,
            created_at=now,
            updated_at=now,
            messages=[],
        )

    async def get_conversation(self, chat_id: str) -> ConversationDetail | None:
        async with self._connect() as conn:
            cursor = await conn.execute(
                "SELECT * FROM conversations WHERE id = ?",
                (chat_id,),
            )
            conv_row = await cursor.fetchone()
            if conv_row is None:
                return None
            msg_cursor = await conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at ASC, rowid ASC",
                (chat_id,),
            )
            msg_rows = await msg_cursor.fetchall()
            files_cursor = await conn.execute(
                """
                SELECT a.* FROM attachments a JOIN messages m ON m.id = a.message_id
                WHERE m.conversation_id = ? ORDER BY a.rowid
                """,
                (chat_id,),
            )
            files: dict[str, list[Attachment]] = {}
            for row in await files_cursor.fetchall():
                files.setdefault(row["message_id"], []).append(self._row_to_attachment(row))
            messages = [self._row_to_message(row, files.get(row["id"])) for row in msg_rows]
            summary = self._row_to_summary(conv_row, message_count=len(messages))
            return ConversationDetail(**summary.model_dump(), messages=messages)

    async def update_conversation(
        self, chat_id: str, req: UpdateConversationRequest
    ) -> ConversationDetail | None:
        existing = await self.get_conversation(chat_id)
        if existing is None:
            return None

        title = req.title if req.title is not None else existing.title
        system_prompt = (
            req.system_prompt if req.system_prompt is not None else existing.system_prompt
        )
        params = req.params if req.params is not None else existing.params
        now = _utc_now_iso()

        async with self._connect() as conn:
            await conn.execute(
                """
                UPDATE conversations
                SET title = ?, system_prompt = ?, params_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (title, system_prompt, params.model_dump_json(), now, chat_id),
            )
            await conn.commit()
        return await self.get_conversation(chat_id)

    async def set_conversation_model(self, chat_id: str, model_id: str | None) -> None:
        async with self._connect() as conn:
            await conn.execute(
                "UPDATE conversations SET model_id = ?, updated_at = ? WHERE id = ?",
                (model_id, _utc_now_iso(), chat_id),
            )
            await conn.commit()

    async def delete_conversation(self, chat_id: str) -> bool:
        async with self._connect() as conn:
            cursor = await conn.execute("DELETE FROM conversations WHERE id = ?", (chat_id,))
            await conn.commit()
            return cursor.rowcount > 0

    async def add_message(
        self,
        conversation_id: str,
        role: Literal["system", "user", "assistant"],
        content: str,
        reasoning: str | None = None,
        metrics: MessageMetrics | None = None,
        attachments: list[Attachment] | None = None,
        steps: list[ToolStep] | None = None,
    ) -> ChatMessage:
        msg_id = uuid.uuid4().hex[:16]
        now = _utc_now_iso()
        metrics_json = metrics.model_dump_json() if metrics is not None else None
        steps_json = _TOOL_STEPS.dump_json(steps).decode() if steps else None
        async with self._connect() as conn:
            await conn.execute(
                """
                INSERT INTO messages (id, conversation_id, role, content, reasoning, metrics_json,
                                      steps_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (msg_id, conversation_id, role, content, reasoning, metrics_json, steps_json, now),
            )
            await conn.executemany(
                "UPDATE attachments SET message_id = ?, sent = 1 WHERE id = ?",
                [(msg_id, a.id) for a in attachments or []],
            )
            await conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
            await conn.commit()
        return ChatMessage(
            id=msg_id,
            conversation_id=conversation_id,
            role=role,
            content=content,
            reasoning=reasoning,
            metrics=metrics,
            attachments=attachments or [],
            steps=steps or [],
            created_at=now,
        )

    async def delete_message(self, conversation_id: str, message_id: str) -> bool:
        async with self._connect() as conn:
            cursor = await conn.execute(
                "DELETE FROM messages WHERE id = ? AND conversation_id = ?",
                (message_id, conversation_id),
            )
            await conn.commit()
            return cursor.rowcount > 0

    async def delete_messages_from(self, conversation_id: str, message_id: str) -> bool:
        """Delete the specified message and any subsequent messages in the conversation."""
        async with self._connect() as conn:
            cursor = await conn.execute(
                "SELECT rowid FROM messages WHERE id = ? AND conversation_id = ?",
                (message_id, conversation_id),
            )
            row = await cursor.fetchone()
            if row is None:
                return False
            await conn.execute(
                "DELETE FROM messages WHERE conversation_id = ? AND rowid >= ?",
                (conversation_id, row["rowid"]),
            )
            await conn.commit()
            return True

    # ------------------------------------------------------------------
    # Attachments & Providers
    # ------------------------------------------------------------------

    async def add_attachment(self, attachment: Attachment) -> None:
        async with self._connect() as conn:
            await conn.execute(
                """
                INSERT INTO attachments (id, name, kind, mime, size_bytes, stored_name)
                VALUES (:id, :name, :kind, :mime, :size_bytes, :stored_name)
                """,
                attachment.model_dump(),
            )
            await conn.commit()

    async def get_attachments(self, ids: list[str]) -> list[Attachment]:
        """Return the attachments in the order of `ids`, leaving out unknown ones."""
        async with self._connect() as conn:
            marks = ",".join("?" * len(ids))
            cursor = await conn.execute(f"SELECT * FROM attachments WHERE id IN ({marks})", ids)
            found = {row["id"]: self._row_to_attachment(row) for row in await cursor.fetchall()}
        return [found[i] for i in ids if i in found]

    async def take_unused_attachments(self, include_unsent: bool = False) -> list[Attachment]:
        """Forget attachments whose message is gone and return them, so their files can go too."""
        where = "message_id IS NULL" + ("" if include_unsent else " AND sent = 1")
        async with self._connect() as conn:
            cursor = await conn.execute(f"DELETE FROM attachments WHERE {where} RETURNING *")
            rows = await cursor.fetchall()
            await conn.commit()
            return [self._row_to_attachment(row) for row in rows]

    async def list_providers(self) -> list[Provider]:
        async with self._connect() as conn:
            cursor = await conn.execute("SELECT * FROM providers ORDER BY name COLLATE NOCASE")
            return [Provider(**dict(row)) for row in await cursor.fetchall()]

    async def add_provider(self, provider: Provider) -> None:
        async with self._connect() as conn:
            await conn.execute(
                "INSERT INTO providers (id, name, kind, base_url)"
                " VALUES (:id, :name, :kind, :base_url)",
                provider.model_dump(),
            )
            await conn.commit()

    async def delete_provider(self, provider_id: str) -> bool:
        async with self._connect() as conn:
            cursor = await conn.execute("DELETE FROM providers WHERE id = ?", (provider_id,))
            await conn.commit()
            return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Drive Models Cache
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_drive_model(row: aiosqlite.Row) -> DriveModelRecord:
        size_bytes = int(row["size_bytes"] or 0)
        return DriveModelRecord(
            id=row["id"],
            name=row["name"],
            repo_id=row["repo_id"],
            filename=row["filename"],
            drive_path=row["drive_path"],
            format=row["format"],
            quantization=row["quantization"],
            size_bytes=size_bytes,
            engine_hint=row["engine_hint"],
            mmproj_path=row["mmproj_path"],
            synced_at=row["synced_at"],
            is_staged_nvme=False,
            fit_by_gpu=build_fit_matrix(size_bytes / 1e9) if size_bytes > 0 else {},
        )

    async def list_drive_models(self) -> list[DriveModelRecord]:
        async with self._connect() as conn:
            cursor = await conn.execute(
                "SELECT * FROM drive_models ORDER BY synced_at DESC, name ASC"
            )
            rows = await cursor.fetchall()
            return [self._row_to_drive_model(row) for row in rows]

    async def get_drive_model(self, model_id: str) -> DriveModelRecord | None:
        async with self._connect() as conn:
            cursor = await conn.execute(
                "SELECT * FROM drive_models WHERE id = ?",
                (model_id,),
            )
            row = await cursor.fetchone()
            return self._row_to_drive_model(row) if row else None

    async def upsert_drive_models(
        self, records: list[DriveModelRecord], replace_all: bool = True
    ) -> list[DriveModelRecord]:
        async with self._connect() as conn:
            existing_cursor = await conn.execute("SELECT id, drive_path FROM drive_models")
            existing_by_path = {
                row["drive_path"]: row["id"] for row in await existing_cursor.fetchall()
            }
            if replace_all:
                await conn.execute("DELETE FROM drive_models")

            for rec in records:
                stable_id = existing_by_path.get(rec.drive_path, rec.id)
                await conn.execute(
                    """
                    INSERT INTO drive_models (
                        id, name, repo_id, filename, drive_path, format,
                        quantization, size_bytes, engine_hint, mmproj_path, synced_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(drive_path) DO UPDATE SET
                        name = excluded.name,
                        repo_id = excluded.repo_id,
                        filename = excluded.filename,
                        format = excluded.format,
                        quantization = excluded.quantization,
                        size_bytes = excluded.size_bytes,
                        engine_hint = excluded.engine_hint,
                        mmproj_path = excluded.mmproj_path,
                        synced_at = excluded.synced_at
                    """,
                    (
                        stable_id,
                        rec.name,
                        rec.repo_id,
                        rec.filename,
                        rec.drive_path,
                        rec.format,
                        rec.quantization,
                        rec.size_bytes,
                        rec.engine_hint,
                        rec.mmproj_path,
                        rec.synced_at,
                    ),
                )
            await conn.commit()
        return await self.list_drive_models()

    async def delete_drive_model(self, model_id: str) -> bool:
        async with self._connect() as conn:
            cursor = await conn.execute("DELETE FROM drive_models WHERE id = ?", (model_id,))
            await conn.commit()
            return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Download Jobs
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_download_job(row: aiosqlite.Row) -> DownloadJob:
        return DownloadJob(
            id=row["id"],
            repo_id=row["repo_id"],
            filename=row["filename"],
            mmproj_filename=row["mmproj_filename"],
            target_drive_path=row["target_drive_path"],
            engine_hint=row["engine_hint"],
            session_name=row["session_name"],
            used_cpu_vm=bool(row["used_cpu_vm"]),
            status=row["status"],
            progress_pct=float(row["progress_pct"]),
            downloaded_bytes=int(row["downloaded_bytes"]),
            total_bytes=int(row["total_bytes"]),
            speed_mbps=float(row["speed_mbps"]),
            message=row["message"],
            error=row["error"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    async def create_download_job(self, job: DownloadJob) -> DownloadJob:
        async with self._connect() as conn:
            await conn.execute(
                """
                INSERT INTO download_jobs (
                    id, repo_id, filename, target_drive_path, engine_hint, session_name,
                    used_cpu_vm, status, progress_pct, downloaded_bytes, total_bytes,
                    speed_mbps, message, error, created_at, updated_at, mmproj_filename
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job.id,
                    job.repo_id,
                    job.filename,
                    job.target_drive_path,
                    job.engine_hint,
                    job.session_name,
                    int(job.used_cpu_vm),
                    job.status,
                    job.progress_pct,
                    job.downloaded_bytes,
                    job.total_bytes,
                    job.speed_mbps,
                    job.message,
                    job.error,
                    job.created_at,
                    job.updated_at,
                    job.mmproj_filename,
                ),
            )
            await conn.commit()
        return job

    async def update_download_job(self, job_id: str, **fields: Any) -> DownloadJob | None:
        if not fields:
            return await self.get_download_job(job_id)
        allowed = {
            "session_name",
            "used_cpu_vm",
            "status",
            "progress_pct",
            "downloaded_bytes",
            "total_bytes",
            "speed_mbps",
            "message",
            "error",
            "target_drive_path",
            "filename",
        }
        updates: dict[str, Any] = {k: v for k, v in fields.items() if k in allowed}
        if "used_cpu_vm" in updates:
            updates["used_cpu_vm"] = int(bool(updates["used_cpu_vm"]))
        updates["updated_at"] = _utc_now_iso()

        assignments = ", ".join(f"{col} = ?" for col in updates)
        values = list(updates.values()) + [job_id]
        async with self._connect() as conn:
            await conn.execute(
                f"UPDATE download_jobs SET {assignments} WHERE id = ?",
                values,
            )
            await conn.commit()
        return await self.get_download_job(job_id)

    async def get_download_job(self, job_id: str) -> DownloadJob | None:
        async with self._connect() as conn:
            cursor = await conn.execute("SELECT * FROM download_jobs WHERE id = ?", (job_id,))
            row = await cursor.fetchone()
            return self._row_to_download_job(row) if row else None

    async def list_download_jobs(self, limit: int = 50) -> list[DownloadJob]:
        async with self._connect() as conn:
            cursor = await conn.execute(
                "SELECT * FROM download_jobs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            )
            rows = await cursor.fetchall()
            return [self._row_to_download_job(row) for row in rows]

    # ------------------------------------------------------------------
    # OpenAI API Request Logs
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_api_log(row: aiosqlite.Row) -> ApiRequestLog:
        return ApiRequestLog(
            id=row["id"],
            timestamp=row["timestamp"],
            method=row["method"],
            path=row["path"],
            model=row["model"],
            status_code=int(row["status_code"]),
            duration_ms=float(row["duration_ms"]),
            prompt_tokens=row["prompt_tokens"],
            completion_tokens=row["completion_tokens"],
            tok_per_sec=row["tok_per_sec"],
            stream=bool(row["stream"]),
            client_ip=row["client_ip"],
            error=row["error"],
        )

    async def add_api_log(self, entry: ApiRequestLog) -> ApiRequestLog:
        async with self._connect() as conn:
            await conn.execute(
                """
                INSERT INTO api_logs (
                    id, timestamp, method, path, model, status_code, duration_ms,
                    prompt_tokens, completion_tokens, tok_per_sec, stream, client_ip, error
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.id,
                    entry.timestamp,
                    entry.method,
                    entry.path,
                    entry.model,
                    entry.status_code,
                    entry.duration_ms,
                    entry.prompt_tokens,
                    entry.completion_tokens,
                    entry.tok_per_sec,
                    int(entry.stream),
                    entry.client_ip,
                    entry.error,
                ),
            )
            await conn.commit()
        return entry

    async def list_api_logs(self, limit: int = 200) -> list[ApiRequestLog]:
        async with self._connect() as conn:
            cursor = await conn.execute(
                "SELECT * FROM api_logs ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            )
            rows = await cursor.fetchall()
            return [self._row_to_api_log(row) for row in rows]

    async def count_api_logs(self) -> int:
        async with self._connect() as conn:
            cursor = await conn.execute("SELECT COUNT(*) AS cnt FROM api_logs")
            row = await cursor.fetchone()
            return int(row["cnt"]) if row else 0

    async def clear_api_logs(self) -> int:
        async with self._connect() as conn:
            cursor = await conn.execute("DELETE FROM api_logs")
            await conn.commit()
            return cursor.rowcount

    # ------------------------------------------------------------------
    # Application Settings & Private HF Token
    # ------------------------------------------------------------------

    async def get_hf_token(self) -> str | None:
        async with self._connect() as conn:
            cursor = await conn.execute(
                "SELECT value_json FROM app_settings WHERE key = ?",
                (_HF_TOKEN_KEY,),
            )
            row = await cursor.fetchone()
            if row is None:
                return None
            try:
                token = json.loads(row["value_json"])
            except ValueError:
                return None
            return token if isinstance(token, str) and token.strip() else None

    async def get_settings(self) -> AppSettingsModel:
        async with self._connect() as conn:
            cursor = await conn.execute(
                "SELECT key, value_json FROM app_settings WHERE key IN (?, ?)",
                (_SETTINGS_KEY, _HF_TOKEN_KEY),
            )
            rows = {row["key"]: row["value_json"] for row in await cursor.fetchall()}

        base_data: dict[str, Any] = {
            "drive_mount_path": settings.drive_mount_path,
            "drive_models_subpath": settings.drive_models_subpath,
            "idle_timeout_min": settings.default_idle_timeout_min,
            "openai_port": settings.openai_default_port,
        }
        if _SETTINGS_KEY in rows:
            try:
                stored = json.loads(rows[_SETTINGS_KEY])
                if isinstance(stored, dict):
                    base_data.update(stored)
            except ValueError:
                pass

        hf_token_set = False
        if _HF_TOKEN_KEY in rows:
            try:
                token = json.loads(rows[_HF_TOKEN_KEY])
                hf_token_set = isinstance(token, str) and bool(token.strip())
            except ValueError:
                hf_token_set = False

        base_data["hf_token_set"] = hf_token_set
        return AppSettingsModel.model_validate(base_data)

    async def update_settings(self, req: UpdateAppSettingsRequest) -> AppSettingsModel:
        current = await self.get_settings()
        patch = req.model_dump(exclude_none=True, exclude={"hf_token"})
        merged = current.model_copy(update=patch)
        payload_dict = merged.model_dump(exclude={"hf_token_set"})

        async with self._connect() as conn:
            await conn.execute(
                """
                INSERT INTO app_settings (key, value_json)
                VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json
                """,
                (_SETTINGS_KEY, json.dumps(payload_dict)),
            )
            if req.hf_token is not None:
                cleaned_token = req.hf_token.strip()
                if cleaned_token:
                    await conn.execute(
                        """
                        INSERT INTO app_settings (key, value_json)
                        VALUES (?, ?)
                        ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json
                        """,
                        (_HF_TOKEN_KEY, json.dumps(cleaned_token)),
                    )
                else:
                    await conn.execute(
                        "DELETE FROM app_settings WHERE key = ?",
                        (_HF_TOKEN_KEY,),
                    )
            await conn.commit()

        return await self.get_settings()

    async def recall(self, key: str) -> Any:
        """A value kept with `remember`, or None."""
        async with self._connect() as conn:
            cursor = await conn.execute(
                "SELECT value_json FROM app_settings WHERE key = ?", (f"kept:{key}",)
            )
            row = await cursor.fetchone()
            return json.loads(row["value_json"]) if row else None

    async def remember(self, key: str, value: Any) -> None:
        """Keep something that is slow to find out again."""
        async with self._connect() as conn:
            await conn.execute(
                """
                INSERT INTO app_settings (key, value_json)
                VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json
                """,
                (f"kept:{key}", json.dumps(value)),
            )
            await conn.commit()


db = Database()
