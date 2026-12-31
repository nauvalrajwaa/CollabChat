"""Mocked unit tests for ColabBridge permissions, usage, and non-terminal DriveFS mount."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest

from collabchat_backend import colab_bridge as cb_mod
from collabchat_backend.colab_bridge import ColabBridge
from collabchat_backend.gpu_catalog import GPU_CATALOG


class _FakeCreds:
    def __init__(self, token: str = "access-tok", valid: bool = True) -> None:
        self.token = token
        self.valid = valid
        self.expired = False
        self.refresh_token = "refresh-tok"
        self.scopes = list(cb_mod.PUBLIC_SCOPES)


async def test_verify_all_permissions_and_expiration_matrix(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    bridge = ColabBridge()

    fake_ssh_dir = tmp_path / ".ssh"
    fake_ssh_dir.mkdir()
    (fake_ssh_dir / "id_ed25519.pub").write_text("ssh-ed25519 AAAATEST user@host\n")

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(bridge, "_load_credentials_non_interactive", lambda: (_FakeCreds(), None))
    monkeypatch.setattr(
        bridge,
        "_fetch_consumption_sync",
        lambda _creds: cb_mod._AccountUsage(
            paid_compute_units_balance=634.59,
            consumption_rate_hourly=4.82,
            assignments_count=1,
        ),
    )

    def _mock_transport(request: httpx.Request) -> httpx.Response:
        assert "oauth2.googleapis.com/tokeninfo" in str(request.url)
        return httpx.Response(
            200,
            json={
                "email": "tester@example.com",
                "aud": "764086051850-abc.apps.googleusercontent.com",
                "expires_in": 3599,
                "scope": " ".join(cb_mod.PUBLIC_SCOPES),
            },
        )

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        cb_mod.httpx,
        "AsyncClient",
        lambda *args, **kwargs: real_async_client(
            transport=httpx.MockTransport(_mock_transport), **kwargs
        ),
    )

    report = await bridge.verify_all_permissions()
    assert report.email == "tester@example.com"
    assert report.oauth2.status == "ok"
    assert report.ssh_key.status == "ok"
    assert report.compute_units.status == "ok"
    assert "634.6" in report.compute_units.summary
    assert report.drive_access.status == "info"
    assert report.overall_status == "ready"
    assert len(report.expiration_matrix) == 5
    assert any("6 months" in item.lifetime for item in report.expiration_matrix)


async def test_get_usage_computes_hours_by_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    bridge = ColabBridge()
    monkeypatch.setattr(bridge, "_load_credentials_non_interactive", lambda: (_FakeCreds(), None))
    monkeypatch.setattr(
        bridge,
        "_fetch_consumption_sync",
        lambda _creds: cb_mod._AccountUsage(
            paid_compute_units_balance=100.0,
            consumption_rate_hourly=0.0,
            assignments_count=0,
            eligible_gpus=["T4", "L4"],
        ),
    )
    usage = await bridge.get_usage()
    assert usage.balance == 100.0
    assert usage.eligible_gpus == ["T4", "L4"]
    assert usage.estimated_hours_by_gpu["CPU"] == 1000.0
    assert usage.estimated_hours_by_gpu["T4"] == round(100.0 / GPU_CATALOG["T4"].est_cu_per_hour, 1)
    assert usage.estimated_hours_by_gpu["L4"] == round(100.0 / 4.82, 1)


def _install_fake_runtime(
    monkeypatch: pytest.MonkeyPatch,
    bridge: ColabBridge,
    prop_responses: list[tuple[int, dict]],
):
    fake_session = SimpleNamespace(
        name="s1",
        endpoint="ep-123",
        url="https://ep-123.colab.example",
        token="proxy-tok",
        kernel_id="k1",
        session_id="sid1",
    )
    # The real store is the user's own colab CLI session file.
    monkeypatch.setattr(cb_mod.colab_state, "_store", MagicMock(), raising=False)
    monkeypatch.setattr(cb_mod.colab_state, "_history", MagicMock(), raising=False)
    monkeypatch.setattr(bridge, "fresh_session", lambda _name: fake_session)
    monkeypatch.setattr(bridge, "_load_credentials_non_interactive", lambda: (_FakeCreds(), None))

    idx = {"i": 0}

    class _FakeAuthSession:
        def __init__(self, _creds) -> None:
            pass

        def request(self, _method: str, _url: str, **_kwargs):
            pos = min(idx["i"], len(prop_responses) - 1)
            idx["i"] += 1
            status_code, body = prop_responses[pos]
            return SimpleNamespace(status_code=status_code, text=")]}'\n" + json.dumps(body))

    sent_replies: list[dict] = []
    monkeypatch.setattr(cb_mod, "AuthorizedSession", _FakeAuthSession)
    monkeypatch.setattr(
        cb_mod,
        "_send_colab_reply",
        lambda _ws, _msg, msg_id: sent_replies.append({"msg_id": msg_id}),
    )

    class _FakeRuntime:
        def __init__(self, *_args, **_kwargs) -> None:
            self.colab_request_hook = None

        def execute_code(self, _code: str, **_kwargs):
            assert self.colab_request_hook is not None
            msg = {
                "header": {"msg_id": "hdr-1"},
                "metadata": {"colab_msg_id": "cm-1"},
                "content": {"request": {"authType": "dfs_ephemeral"}},
            }
            ws_stub = MagicMock()
            handled = self.colab_request_hook(msg, ws_stub)
            assert handled is True
            return [{"output_type": "stream", "name": "stdout", "text": "MOUNT_OK\n"}]

        def stop(self, **_kwargs) -> None:
            pass

    monkeypatch.setattr(cb_mod, "ColabRuntime", _FakeRuntime)
    return sent_replies


async def test_mount_drive_auto_propagate_zero_click(monkeypatch: pytest.MonkeyPatch) -> None:
    bridge = ColabBridge()
    replies = _install_fake_runtime(
        monkeypatch,
        bridge,
        [
            (200, {"token": "xsrf-tok"}),
            (200, {"success": True}),
            (200, {"success": True}),
        ],
    )
    res = await bridge.mount_drive("s1", path="/content/drive", timeout_sec=10)
    assert res.status == "mounted"
    assert len(replies) == 1
    assert bridge.is_any_drive_mounted() is True


async def test_mount_drive_consent_required_then_confirm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = ColabBridge()
    replies = _install_fake_runtime(
        monkeypatch,
        bridge,
        [
            (200, {"token": "xsrf-tok"}),
            (
                200,
                {
                    "success": False,
                    "unauthorized_redirect_uri": "https://accounts.google.com/o/oauth2/auth?x=1",
                },
            ),
            (200, {"success": True}),
        ],
    )

    res = await bridge.mount_drive("s1", path="/content/drive", timeout_sec=10)
    assert res.status == "consent_required"
    assert res.request_id is not None
    assert res.consent_url == "https://accounts.google.com/o/oauth2/auth?x=1"
    assert len(bridge.get_pending_drive_consents()) == 1

    prompt = await bridge.confirm_drive_consent(res.request_id)
    assert prompt.status == "completing"

    completed = await bridge.wait_for_mount_completion("s1", timeout_sec=5.0)
    assert completed is True
    assert len(replies) == 1
    assert bridge.get_pending_drive_consents() == []


def test_drive_approval_is_noticed_without_a_click() -> None:
    pending = cb_mod._PendingConsentState(prompt=None)  # type: ignore[arg-type]
    answers = iter([ConnectionError("offline"), {"success": False}, {"success": True}])

    def dry_run() -> SimpleNamespace:
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(status_code=200, text=json.dumps(answer), json=lambda: answer)

    assert cb_mod._wait_for_approval(pending, dry_run, 5.0, poll_sec=0.01) is True
    assert next(answers, None) is None


def test_drive_approval_times_out() -> None:
    pending = cb_mod._PendingConsentState(prompt=None)  # type: ignore[arg-type]
    never = SimpleNamespace(status_code=200, text="{}", json=lambda: {})
    assert cb_mod._wait_for_approval(pending, lambda: never, 0.05, poll_sec=0.01) is False
