"""Fixtures for tests that chat through the app without touching the user's data or Keychain."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import keyring
import pytest

from collabchat_backend import main as main_mod
from collabchat_backend.config import settings
from collabchat_backend.db import db
from tests.fake_api import FakeApi


@pytest.fixture
def api() -> Iterator[FakeApi]:
    fake = FakeApi()
    yield fake
    fake.server.shutdown()


@pytest.fixture
def keychain(monkeypatch: pytest.MonkeyPatch) -> dict[tuple[str, str], str]:
    stored: dict[tuple[str, str], str] = {}

    def delete(service: str, user: str) -> None:
        if (service, user) not in stored:
            raise keyring.errors.PasswordDeleteError("not found")
        del stored[service, user]

    monkeypatch.setattr(keyring, "get_password", lambda s, u: stored.get((s, u)))
    monkeypatch.setattr(keyring, "set_password", lambda s, u, p: stored.update({(s, u): p}))
    monkeypatch.setattr(keyring, "delete_password", delete)
    return stored


@pytest.fixture
async def client(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, keychain: dict[tuple[str, str], str]
) -> Any:
    monkeypatch.setattr(db, "db_path", tmp_path / "test.sqlite3")
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    await db.init()
    transport = httpx.ASGITransport(app=main_mod.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
        yield c
