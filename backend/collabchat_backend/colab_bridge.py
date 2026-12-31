"""In-process bridge to google-colab-cli v0.8.1 with non-terminal OAuth2 and DriveFS consent."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import shutil
import subprocess
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

from collabchat_backend.config import settings
from collabchat_backend.event_bus import event_bus, utc_now_iso
from collabchat_backend.gpu_catalog import GPU_CATALOG
from collabchat_backend.schemas import (
    AuthVerificationReport,
    ColabSessionInfo,
    DriveConsentPrompt,
    GpuTier,
    MountDriveResponse,
    OAuthStartResponse,
    PermissionCheckItem,
    SessionsListResponse,
    SshKeyGenerateResponse,
    TokenLifecycleInfo,
    UsageInfo,
)

logger = logging.getLogger(__name__)

_PROD_CLIENT_PREFIX = "764086051850-"
_TOKENINFO_URL = "https://oauth2.googleapis.com/tokeninfo"
_SSH_KEY_CANDIDATES = ("id_ed25519.pub", "id_ecdsa.pub")

try:
    from colab_cli.auth import (
        LEGACY_TOKEN_PATH,
        PUBLIC_SCOPES,
        REMOTE_REDIRECT_URI,
        _get_token_from_keyring,
        _save_token_to_keyring,
        clear_oauth_token,
    )
    from colab_cli.auto_update import get_app_version
    from colab_cli.client import (
        Accelerator,
        Client,
        ColabRequestError,
        PostAssignmentResponse,
        Prod,
        TooManyAssignmentsError,
    )
    from colab_cli.commands.automation import (
        _parse_propagation_response,
        _send_colab_reply,
        drive_propagation_failure_message,
    )
    from colab_cli.commands.session import resolve_runtime_options
    from colab_cli.common import state as colab_state
    from colab_cli.runtime import ColabRuntime
    from colab_cli.state import SessionState
    from colab_cli.utils import get_status_code
    from google.auth.transport.requests import AuthorizedSession, Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow

    _COLAB_CLI_IMPORT_ERROR: str | None = None
except Exception as exc:  # pragma: no cover - defensive fallback if colab_cli is unavailable
    _COLAB_CLI_IMPORT_ERROR = str(exc)
    PUBLIC_SCOPES = [
        "openid",
        "https://www.googleapis.com/auth/userinfo.profile",
        "https://www.googleapis.com/auth/userinfo.email",
        "https://www.googleapis.com/auth/cloud-platform",
        "https://www.googleapis.com/auth/colaboratory",
        "https://www.googleapis.com/auth/drive.file",
    ]
    REMOTE_REDIRECT_URI = "https://sdk.cloud.google.com/applicationdefaultauthcode.html"
    LEGACY_TOKEN_PATH = os.path.expanduser("~/.config/colab-cli/token.json")


class ColabBridgeError(RuntimeError):
    """Actionable error raised by ColabBridge operations."""


class GpuUnavailableError(ColabBridgeError):
    """Google could not provide this kind of VM right now, although the request was fine."""

    def __init__(self, gpu: GpuTier, status: int) -> None:
        self.gpu = gpu
        super().__init__(
            f"Google Colab could not provide a {gpu} VM right now (HTTP {status}). This usually "
            "means that all of them are in use, and it has nothing to do with the model. "
            "Try again later or choose another GPU."
        )


@dataclass
class _PendingConsentState:
    prompt: DriveConsentPrompt
    event: threading.Event = field(default_factory=threading.Event)
    cancelled: bool = False


def _wait_for_approval(
    pending: _PendingConsentState,
    dry_run: Callable[[], Any],
    timeout_sec: float,
    poll_sec: float = 4.0,
) -> bool:
    """Wait until the user approves Drive in the browser, says so, or cancels.

    `dry_run` asks Google whether the approval is there, so the user need not come back to say it.
    """
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if pending.event.wait(timeout=min(poll_sec, max(0.0, deadline - time.monotonic()))):
            return True
        try:
            if _parse_propagation_response(dry_run()).get("success"):
                return True
        except Exception as exc:
            logger.debug("Drive approval check failed: %s", exc)
    return False


def build_expiration_matrix() -> list[TokenLifecycleInfo]:
    """Return factual lifecycle details for every Colab & OAuth2 credential layer."""
    return [
        TokenLifecycleInfo(
            layer="Google sign-in (google-colab-cli)",
            token_type="Offline Refresh Token (Keychain)",
            lifetime="No fixed expiry; lapses after 6 months unused",
            auto_refresh=False,
            notes="Ends early if you revoke access, change your Google password, or a Workspace policy limits it. The 7-day limit for test apps does not apply: google-colab-cli uses a published Google client.",
            remediation="Sign in again if it is ever revoked.",
        ),
        TokenLifecycleInfo(
            layer="Google session token",
            token_type="Bearer (Google OAuth2)",
            lifetime="1 hour",
            auto_refresh=True,
            notes="Renewed automatically with the refresh token in your macOS Keychain.",
            remediation="Nothing to do.",
        ),
        TokenLifecycleInfo(
            layer="Connection to the VM",
            token_type="X-Colab-Runtime-Proxy-Token",
            lifetime="1 hour",
            auto_refresh=True,
            notes="Renewed 5 minutes before expiry. The tunnel reconnects by itself.",
            remediation="Use Reconnect if your network dropped.",
        ),
        TokenLifecycleInfo(
            layer="Google Drive on a VM",
            token_type="Colab -> Drive Credential Propagation",
            lifetime="As long as the VM lives",
            auto_refresh=False,
            notes="Google asks for your approval once for every new VM. CollabChat reuses a VM that already has access whenever it can.",
            remediation="Approve in the dialog when asked, with the same Google account.",
        ),
        TokenLifecycleInfo(
            layer="Colab VM",
            token_type="Runtime Assignment",
            lifetime="Up to about 12 hours (24 on Pro+), or about 90 minutes idle",
            auto_refresh=False,
            notes="Colab deletes the VM and its disk when the limit is reached.",
            remediation="Keep models on Drive; they load again on the next VM.",
        ),
    ]


class ColabBridge:
    """Thread-safe async orchestrator wrapping colab_cli v0.8.1."""

    def __init__(self) -> None:
        self._oauth_flows: dict[str, Any] = {}
        self._drive_mounted_by_endpoint: dict[str, bool] = {}
        self._drive_verified_at: str | None = None
        self._pending_consents: dict[str, _PendingConsentState] = {}
        self._background: set[asyncio.Task[None]] = set()
        self._last_known_email: str | None = None
        self._mount_tasks: dict[str, asyncio.Task[Any]] = {}
        self._mount_results: dict[str, bool] = {}

    @staticmethod
    def _ensure_cli_available() -> None:
        if _COLAB_CLI_IMPORT_ERROR is not None:
            raise ColabBridgeError(f"google-colab-cli failed to import: {_COLAB_CLI_IMPORT_ERROR}")

    @staticmethod
    def _load_oauth_client_config() -> dict[str, Any]:
        custom_path = Path("~/.colab-cli-oauth-config.json").expanduser()
        if custom_path.is_file():
            return json.loads(custom_path.read_text(encoding="utf-8"))
        config_res = resources.files("colab_cli").joinpath("oauth_config.json")
        if config_res.is_file():
            return json.loads(config_res.read_text(encoding="utf-8"))
        raise ColabBridgeError(
            "OAuth2 client config not found at ~/.colab-cli-oauth-config.json or colab_cli/oauth_config.json."
        )

    @staticmethod
    def _load_credentials_non_interactive() -> tuple[Any | None, str | None]:
        """Load OAuth2 credentials from OS keyring or legacy file without prompting."""
        if _COLAB_CLI_IMPORT_ERROR is not None:
            return None, _COLAB_CLI_IMPORT_ERROR

        creds = None
        try:
            token_json = _get_token_from_keyring()
            if token_json:
                creds = Credentials.from_authorized_user_info(json.loads(token_json))
        except Exception as exc:
            logger.warning("Failed reading OAuth token from OS keyring: %s", exc)

        if creds is None and os.path.exists(LEGACY_TOKEN_PATH):
            try:
                creds = Credentials.from_authorized_user_file(LEGACY_TOKEN_PATH)
            except Exception as exc:
                logger.warning("Failed reading legacy OAuth token: %s", exc)

        if creds is None:
            return None, None

        if not creds.valid:
            if creds.expired and creds.refresh_token:
                try:
                    creds.refresh(Request())
                    _save_token_to_keyring(creds.to_json())
                except Exception as exc:
                    return None, f"Token refresh failed: {exc}"
            else:
                return None, "Stored credentials are expired and lack a refresh token."

        return creds, None

    @staticmethod
    def _inspect_ssh_key() -> PermissionCheckItem:
        ssh_dir = Path("~/.ssh").expanduser()
        for filename in _SSH_KEY_CANDIDATES:
            candidate = ssh_dir / filename
            if candidate.is_file():
                content = candidate.read_text(encoding="utf-8").strip()
                if content:
                    key_type = content.split()[0] if content.split() else filename
                    return PermissionCheckItem(
                        id="ssh_key",
                        label="SSH key",
                        status="ok",
                        summary=f"Ready ({key_type})",
                        detail=str(candidate),
                        metadata={"pubkey_path": str(candidate), "key_type": key_type},
                    )

        rsa_candidate = ssh_dir / "id_rsa.pub"
        detail = "No Ed25519 or ECDSA key in ~/.ssh."
        if rsa_candidate.is_file():
            detail = (
                "Only an RSA key was found, and Colab rejects RSA. "
                "Create an Ed25519 key; your RSA key is left alone."
            )
        return PermissionCheckItem(
            id="ssh_key",
            label="SSH key",
            status="error",
            summary="No usable key yet",
            detail=detail,
            action_label="Create key",
            action_id="generate_ssh_key",
            metadata={"rsa_detected": rsa_candidate.is_file()},
        )

    @staticmethod
    def resolve_colab_cli_info() -> tuple[str | None, str | None]:
        binary = shutil.which(settings.colab_binary) or shutil.which("colab")
        if _COLAB_CLI_IMPORT_ERROR is not None:
            return binary, None
        try:
            ver = get_app_version()
        except Exception:
            ver = None
        return binary, ver

    def is_any_drive_mounted(self) -> bool:
        return any(self._drive_mounted_by_endpoint.values())

    async def verify_all_permissions(self) -> AuthVerificationReport:
        """Inspect CLI, OAuth2, SSH key, Compute Units, and Drive status non-interactively."""
        checked_at = utc_now_iso()
        binary, cli_version = self.resolve_colab_cli_info()

        if _COLAB_CLI_IMPORT_ERROR is not None:
            cli_item = PermissionCheckItem(
                id="colab_cli",
                label="google-colab-cli",
                status="error",
                summary="Could not be loaded",
                detail=_COLAB_CLI_IMPORT_ERROR,
            )
        elif binary or cli_version:
            cli_item = PermissionCheckItem(
                id="colab_cli",
                label="google-colab-cli",
                status="ok",
                summary=f"Version {cli_version or 'unknown'}",
                detail="Bundled with CollabChat.",
                metadata={"binary_path": binary, "version": cli_version},
            )
        else:
            cli_item = PermissionCheckItem(
                id="colab_cli",
                label="google-colab-cli",
                status="warn",
                summary="Version unknown",
                detail="Using the bundled copy.",
                metadata={"binary_path": None, "version": cli_version},
            )

        creds, creds_err = await asyncio.to_thread(self._load_credentials_non_interactive)

        email: str | None = None
        granted_scopes: list[str] = []
        missing_scopes: list[str] = list(PUBLIC_SCOPES)
        oauth_item: PermissionCheckItem

        if creds is None:
            oauth_item = PermissionCheckItem(
                id="oauth2",
                label="Google account",
                status="error",
                summary="Not signed in",
                detail=creds_err or "Sign in to use your Colab compute units.",
                action_label="Sign in with Google",
                action_id="oauth_login",
                metadata={"missing_scopes": list(PUBLIC_SCOPES)},
            )
        else:
            tokeninfo: dict[str, Any] = {}
            tokeninfo_error: str | None = None
            try:
                async with httpx.AsyncClient(timeout=10.0) as client:
                    resp = await client.get(_TOKENINFO_URL, params={"access_token": creds.token})
                    if resp.status_code == 200:
                        tokeninfo = resp.json()
                    else:
                        tokeninfo_error = f"HTTP {resp.status_code}"
            except Exception as exc:
                tokeninfo_error = str(exc)

            email = tokeninfo.get("email") or self._last_known_email
            if email:
                self._last_known_email = email
            scope_str = tokeninfo.get("scope", "")
            if scope_str:
                granted_scopes = scope_str.split()
            elif getattr(creds, "scopes", None):
                granted_scopes = list(creds.scopes)

            missing_scopes = [s for s in PUBLIC_SCOPES if s not in granted_scopes]
            audience = str(tokeninfo.get("aud") or tokeninfo.get("azp") or "")
            expires_in = tokeninfo.get("expires_in")
            is_prod_client = audience.startswith(_PROD_CLIENT_PREFIX)
            client_policy = (
                "Sign-in has no fixed expiry; it lapses after 6 months unused"
                if is_prod_client
                else "Custom OAuth client: sign-in lasts only 7 days if its Google Cloud app is in Testing"
            )

            if tokeninfo_error and not granted_scopes:
                oauth_item = PermissionCheckItem(
                    id="oauth2",
                    label="Google account",
                    status="warn",
                    summary="Signed in, but Google could not be reached to confirm",
                    detail=str(tokeninfo_error),
                    action_label="Sign in again",
                    action_id="oauth_login",
                    metadata={"email": email},
                )
            elif missing_scopes:
                oauth_item = PermissionCheckItem(
                    id="oauth2",
                    label="Google account",
                    status="warn",
                    summary=f"{email or 'Signed in'}: {len(missing_scopes)} permission(s) missing",
                    detail=f"Missing: {', '.join(missing_scopes)}. {client_policy}.",
                    action_label="Sign in again",
                    action_id="oauth_login",
                    metadata={
                        "email": email,
                        "audience": audience,
                        "expires_in": expires_in,
                        "scopes": granted_scopes,
                        "missing_scopes": missing_scopes,
                        "is_prod_client": is_prod_client,
                    },
                )
            else:
                oauth_item = PermissionCheckItem(
                    id="oauth2",
                    label="Google account",
                    status="ok",
                    summary=f"{email or 'Signed in'}",
                    detail=f"{client_policy}.",
                    metadata={
                        "email": email,
                        "audience": audience,
                        "expires_in": expires_in,
                        "scopes": granted_scopes,
                        "missing_scopes": [],
                        "is_prod_client": is_prod_client,
                    },
                )

        ssh_item = self._inspect_ssh_key()

        if creds is None or _COLAB_CLI_IMPORT_ERROR is not None:
            cu_item = PermissionCheckItem(
                id="compute_units",
                label="Compute units",
                status="error" if creds is None else "warn",
                summary="Unknown",
                detail="Sign in to see your balance.",
            )
        else:
            try:
                usage_info = await asyncio.to_thread(self._fetch_consumption_sync, creds)
                bal = float(usage_info.paid_compute_units_balance)
                rate = float(usage_info.consumption_rate_hourly)
                active_n = int(usage_info.assignments_count)
                cu_status = "ok" if bal > 5.0 else "warn"
                cu_item = PermissionCheckItem(
                    id="compute_units",
                    label="Compute units",
                    status=cu_status,
                    summary=f"{bal:.1f} units left",
                    detail=(
                        f"{active_n} VM(s) running, using {rate:.2f} units per hour."
                        if active_n
                        else "No VM is running, so none are being used."
                    ),
                    metadata={
                        "balance": bal,
                        "rate_hourly": rate,
                        "active_assignments": active_n,
                    },
                )
            except Exception as exc:
                cu_item = PermissionCheckItem(
                    id="compute_units",
                    label="Compute units",
                    status="warn",
                    summary="Could not read your balance",
                    detail=str(exc),
                )

        drive_scope_ok = "https://www.googleapis.com/auth/drive.file" in granted_scopes
        any_mounted = self.is_any_drive_mounted()
        if creds is None:
            drive_item = PermissionCheckItem(
                id="drive_access",
                label="Google Drive",
                status="error",
                summary="Waiting for sign-in",
                detail="Sign in first.",
            )
        elif not drive_scope_ok and granted_scopes:
            drive_item = PermissionCheckItem(
                id="drive_access",
                label="Google Drive",
                status="error",
                summary="Drive permission missing",
                detail="Sign in again and allow Google Drive.",
                action_label="Sign in again",
                action_id="oauth_login",
            )
        elif any_mounted:
            drive_item = PermissionCheckItem(
                id="drive_access",
                label="Google Drive",
                status="ok",
                summary="Connected to a running VM",
                detail="Models are saved in your own Drive.",
                metadata={"mounted": True, "last_verified_at": self._drive_verified_at},
            )
        else:
            drive_item = PermissionCheckItem(
                id="drive_access",
                label="Google Drive",
                status="info",
                summary="Connects when a VM starts",
                detail="Automatic once approved. If Google wants your approval, a dialog appears here.",
                metadata={"mounted": False, "last_verified_at": self._drive_verified_at},
            )

        statuses = [
            cli_item.status,
            oauth_item.status,
            ssh_item.status,
            cu_item.status,
            drive_item.status,
        ]
        if "error" in statuses:
            overall = "action_required"
        elif "warn" in statuses:
            overall = "attention"
        else:
            overall = "ready"

        return AuthVerificationReport(
            overall_status=overall,
            checked_at=checked_at,
            email=email,
            auth_provider="oauth2",
            colab_cli=cli_item,
            oauth2=oauth_item,
            ssh_key=ssh_item,
            compute_units=cu_item,
            drive_access=drive_item,
            expiration_matrix=build_expiration_matrix(),
        )

    @staticmethod
    def _fetch_consumption_sync(creds: Any) -> Any:
        client = Client(Prod(), AuthorizedSession(creds))
        return client.get_consumption_user_info()

    async def start_oauth_flow(self) -> OAuthStartResponse:
        """Start an in-app copy-paste Google OAuth2 InstalledAppFlow."""
        self._ensure_cli_available()
        client_config = self._load_oauth_client_config()
        flow = InstalledAppFlow.from_client_config(client_config, PUBLIC_SCOPES)
        flow.redirect_uri = REMOTE_REDIRECT_URI
        auth_url, _ = flow.authorization_url(prompt="consent", token_usage="remote")
        flow_id = uuid.uuid4().hex[:16]
        self._oauth_flows[flow_id] = flow
        return OAuthStartResponse(
            flow_id=flow_id,
            auth_url=auth_url,
            redirect_uri=REMOTE_REDIRECT_URI,
            scopes=list(PUBLIC_SCOPES),
        )

    async def complete_oauth_flow(self, flow_id: str, code: str) -> AuthVerificationReport:
        """Exchange the pasted authorization code for tokens and save to OS Keychain."""
        self._ensure_cli_available()
        flow = self._oauth_flows.pop(flow_id, None)
        if flow is None:
            raise ColabBridgeError(
                "OAuth2 flow_id is invalid or expired. Please start login again."
            )

        cleaned_code = code.strip()
        if not cleaned_code:
            raise ColabBridgeError("Authorization code cannot be empty.")

        def _exchange() -> None:
            flow.oauth2session.scope = None
            token = flow.fetch_token(code=cleaned_code)
            flow.oauth2session.scope = token.get("scope")
            _save_token_to_keyring(flow.credentials.to_json())
            colab_state._client = None

        await asyncio.to_thread(_exchange)
        return await self.verify_all_permissions()

    async def logout(self) -> dict[str, Any]:
        """Clear saved OAuth2 credentials from OS Keychain and legacy disk path."""
        self._ensure_cli_available()

        def _clear() -> bool:
            removed = clear_oauth_token()
            colab_state._client = None
            return removed

        removed = await asyncio.to_thread(_clear)
        self._last_known_email = None
        return {"ok": True, "cleared": removed}

    async def generate_ed25519_key(
        self, key_path: str | None = None, force: bool = False
    ) -> SshKeyGenerateResponse:
        """Generate an Ed25519 SSH keypair compatible with Colab SSH."""
        raw_path = (
            Path(key_path).expanduser() if key_path else Path("~/.ssh/id_ed25519").expanduser()
        )
        if raw_path.suffix == ".pub":
            priv_path = raw_path.with_suffix("")
            pub_path = raw_path
        else:
            priv_path = raw_path
            pub_path = Path(f"{raw_path}.pub")

        priv_path.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(priv_path.parent, 0o700)

        if (priv_path.exists() or pub_path.exists()) and not force:
            return SshKeyGenerateResponse(
                ok=True,
                pubkey_path=str(pub_path),
                key_type="ssh-ed25519",
                message="Existing SSH key already present (preserved).",
            )

        if force:
            for target in (priv_path, pub_path):
                if target.exists():
                    target.unlink()

        def _run_keygen() -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [
                    "ssh-keygen",
                    "-t",
                    "ed25519",
                    "-N",
                    "",
                    "-C",
                    "collabchat",
                    "-f",
                    str(priv_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

        try:
            await asyncio.to_thread(_run_keygen)
        except (subprocess.CalledProcessError, FileNotFoundError) as exc:
            raise ColabBridgeError(f"ssh-keygen failed: {exc}") from exc

        return SshKeyGenerateResponse(
            ok=True,
            pubkey_path=str(pub_path),
            key_type="ssh-ed25519",
            message=f"Generated Ed25519 SSH keypair at {pub_path}.",
        )

    async def get_usage(self) -> UsageInfo:
        """Fetch live Compute Units balance and calculate remaining hours per GPU tier."""
        fetched_at = utc_now_iso()
        if _COLAB_CLI_IMPORT_ERROR is not None:
            return UsageInfo(
                balance=0.0,
                rate_hourly=0.0,
                active_assignments=0,
                fetched_at=fetched_at,
                error=_COLAB_CLI_IMPORT_ERROR,
            )

        creds, err = await asyncio.to_thread(self._load_credentials_non_interactive)
        if creds is None:
            return UsageInfo(
                balance=0.0,
                rate_hourly=0.0,
                active_assignments=0,
                fetched_at=fetched_at,
                error=err or "Not signed in to Google OAuth2.",
            )

        try:
            info = await asyncio.to_thread(self._fetch_consumption_sync, creds)
        except Exception as exc:
            return UsageInfo(
                balance=0.0,
                rate_hourly=0.0,
                active_assignments=0,
                fetched_at=fetched_at,
                error=str(exc),
            )

        balance = float(info.paid_compute_units_balance)
        rate_hourly = float(info.consumption_rate_hourly)
        active_assignments = int(info.assignments_count)
        hours_by_gpu = {
            tier: round(balance / spec.est_cu_per_hour, 1)
            for tier, spec in GPU_CATALOG.items()
            if spec.est_cu_per_hour > 0
        }
        return UsageInfo(
            balance=balance,
            rate_hourly=rate_hourly,
            active_assignments=active_assignments,
            estimated_hours_by_gpu=hours_by_gpu,
            fetched_at=fetched_at,
        )

    def _to_session_info(self, s: SessionState) -> ColabSessionInfo:
        accel = "CPU" if s.accelerator == "NONE" else s.accelerator
        mounted = self._drive_mounted_by_endpoint.get(s.endpoint, False)
        expires_iso = s.token_expires_at.isoformat() if s.token_expires_at else None
        return ColabSessionInfo(
            name=s.name,
            endpoint=s.endpoint,
            accelerator=accel,
            variant=s.variant,
            machine_shape=s.machine_shape,
            status=f"BUSY ({s.running})" if s.running else "IDLE",
            drive_mounted=mounted,
            drive_mount_path=settings.drive_mount_path,
            is_orphan=False,
            token_expires_at=expires_iso,
        )

    async def list_sessions(self) -> SessionsListResponse:
        """Synchronize local colab_cli sessions with Colab server assignments."""
        if _COLAB_CLI_IMPORT_ERROR is not None:
            return SessionsListResponse(sessions=[])

        creds, _ = await asyncio.to_thread(self._load_credentials_non_interactive)
        if creds is None:
            # Return cached local sessions safely without triggering interactive login.
            local = colab_state.store.list()
            items = [self._to_session_info(s) for s in local.values()]
            return SessionsListResponse(
                sessions=items,
                active_session_name=items[0].name if items else None,
                drive_mounted=any(item.drive_mounted for item in items),
                drive_mount_path=settings.drive_mount_path,
            )

        def _sync() -> tuple[dict[str, SessionState], list[Any]]:
            colab_state._sessions = None
            colab_state._client = Client(
                Prod(),
                AuthorizedSession(creds),
                settings_store=colab_state.settings_store,
            )
            return colab_state.sync_sessions()

        try:
            local_sessions, assignments = await asyncio.to_thread(_sync)
        except Exception as exc:
            logger.warning("Failed syncing Colab sessions: %s", exc)
            local = colab_state.store.list()
            items = [self._to_session_info(s) for s in local.values()]
            return SessionsListResponse(
                sessions=items,
                active_session_name=items[0].name if items else None,
                drive_mounted=any(item.drive_mounted for item in items),
                drive_mount_path=settings.drive_mount_path,
            )

        items: list[ColabSessionInfo] = [self._to_session_info(s) for s in local_sessions.values()]
        known_endpoints = {s.endpoint for s in local_sessions.values()}
        for a in assignments:
            if a.endpoint in known_endpoints:
                continue
            accel = "CPU" if a.accelerator.value == "NONE" else a.accelerator.value
            expires_iso = a.runtime_proxy_info.expires_at().isoformat()
            items.append(
                ColabSessionInfo(
                    name=f"orphan-{a.endpoint[:8]}",
                    endpoint=a.endpoint,
                    accelerator=accel,
                    variant=a.variant.name,
                    machine_shape=a.machine_shape.name,
                    status="IDLE",
                    drive_mounted=self._drive_mounted_by_endpoint.get(a.endpoint, False),
                    drive_mount_path=settings.drive_mount_path,
                    is_orphan=True,
                    token_expires_at=expires_iso,
                )
            )

        return SessionsListResponse(
            sessions=items,
            active_session_name=items[0].name if items else None,
            drive_mounted=any(item.drive_mounted for item in items),
            drive_mount_path=settings.drive_mount_path,
        )

    async def create_session(
        self,
        name: str | None = None,
        gpu: GpuTier = "L4",
        high_mem: bool = False,
    ) -> ColabSessionInfo:
        """Allocate a new Colab VM session non-interactively."""
        self._ensure_cli_available()
        creds, err = await asyncio.to_thread(self._load_credentials_non_interactive)
        if creds is None:
            raise ColabBridgeError(err or "Google OAuth2 sign-in required before creating a VM.")

        session_name = (name or f"{settings.default_session_prefix}-{uuid.uuid4().hex[:6]}").strip()
        gpu_arg = None if gpu == "CPU" else gpu.lower()
        variant, accelerator, shape = resolve_runtime_options(gpu=gpu_arg, high_mem=high_mem)

        def _assign() -> SessionState:
            client = Client(
                Prod(),
                AuthorizedSession(creds),
                settings_store=colab_state.settings_store,
            )
            colab_state._client = client
            try:
                res = client.assign(
                    uuid.uuid4(),
                    variant=variant,
                    accelerator=accelerator,
                    shape=shape,
                )
            except TooManyAssignmentsError as exc:
                raise ColabBridgeError(
                    "Too many active Colab sessions or capacity limit reached. Stop an unused VM first."
                ) from exc
            except ColabRequestError as exc:
                status = get_status_code(exc)
                if status == 400 and accelerator != Accelerator.NONE:
                    raise ColabBridgeError(
                        f"Colab rejected accelerator '{accelerator.value}'. Check account tier/quota or pick T4/CPU."
                    ) from exc
                if status in (502, 503, 504):
                    # The Colab client has already tried four times within 70 seconds.
                    raise GpuUnavailableError(gpu, status) from exc
                raise ColabBridgeError(f"Colab allocation failed (HTTP {status}): {exc}") from exc

            if isinstance(res, PostAssignmentResponse):
                proxy = res.runtime_proxy_info
                endpoint = res.endpoint
            else:
                proxy = res.runtime_proxy_info
                endpoint = res.endpoint

            s = SessionState(
                name=session_name,
                token=proxy.token,
                url=proxy.url,
                endpoint=endpoint,
                token_expires_at=proxy.expires_at(),
                variant=variant.value,
                accelerator=accelerator.value,
                machine_shape=shape.name,
            )
            colab_state.store.add(s)
            self._drive_mounted_by_endpoint[endpoint] = False
            colab_state._sessions = None
            colab_state.history.log_event(
                session_name,
                "session_created",
                {
                    "endpoint": endpoint,
                    "variant": variant.value,
                    "accelerator": accelerator.value,
                    "machine_shape": s.machine_shape,
                },
            )
            return s

        created = await asyncio.to_thread(_assign)
        event_bus.add_log(
            "info",
            "colab",
            f"Provisioned Colab VM '{created.name}' ({gpu}, shape={created.machine_shape})",
        )
        return self._to_session_info(created)

    async def allocate_session(
        self, name: str | None = None, gpu: GpuTier = "L4", high_mem: bool = False
    ) -> ColabSessionInfo:
        """Create a VM; one that arrives after the caller was cancelled is stopped right away."""
        task = asyncio.create_task(self.create_session(name=name, gpu=gpu, high_mem=high_mem))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            cleanup = asyncio.create_task(self._stop_when_created(task))
            self._background.add(cleanup)
            cleanup.add_done_callback(self._background.discard)
            raise

    async def wait_background(self) -> None:
        """Wait until VMs that arrived too late have been stopped."""
        await asyncio.gather(*self._background, return_exceptions=True)

    async def _stop_when_created(self, task: asyncio.Task[ColabSessionInfo]) -> None:
        try:
            created = await task
            await self.stop_session(created.name)
        except GpuUnavailableError:
            pass  # No VM was made, so there is none to stop.
        except Exception as exc:
            event_bus.add_log("error", "colab", f"Cleanup after a cancelled start failed: {exc}")

    async def flush_drive(self, session_name: str, timeout_sec: float = 900.0) -> bool:
        """Upload everything DriveFS still holds on the VM disk, then unmount Drive.

        Files written to the mount are only on the VM until DriveFS has uploaded them, so
        deleting the VM earlier would lose them. Returns True when nothing is left to upload.
        """
        code = (
            "import os\n"
            f"p = {settings.drive_mount_path!r}\n"
            "if os.path.ismount(p):\n"
            "    from google.colab import drive\n"
            f"    drive.flush_and_unmount(timeout_ms={int(timeout_sec * 1000)})\n"
            "print('FLUSHED' if not os.path.ismount(p) else 'STILL_MOUNTED')\n"
        )
        try:
            stdout, stderr, ok = await self.execute_code(
                session_name, code, timeout=timeout_sec + 30.0
            )
        except Exception as exc:
            stdout, stderr, ok = "", str(exc), False
        flushed = ok and "FLUSHED" in stdout.split()
        s = colab_state.store.get(session_name)
        if flushed and s is not None:
            self._drive_mounted_by_endpoint.pop(s.endpoint, None)
        elif not flushed:
            event_bus.add_log(
                "warn", "drive", f"Drive upload on '{session_name}' not confirmed: {stderr[-300:]}"
            )
        return flushed

    async def stop_session(self, name: str, flush_timeout_sec: float = 120.0) -> bool:
        """Terminate a Colab VM by local name or endpoint, uploading pending Drive writes first."""
        self._ensure_cli_available()
        creds, err = await asyncio.to_thread(self._load_credentials_non_interactive)
        if creds is None:
            raise ColabBridgeError(err or "Google OAuth2 sign-in required.")

        await self.cancel_session_consents(name)
        session = colab_state.store.get(name)
        if session is not None and self._drive_mounted_by_endpoint.get(session.endpoint, True):
            # Unknown after an app restart, hence the default: the VM itself checks the mount.
            await self.flush_drive(name, timeout_sec=flush_timeout_sec)

        def _stop() -> bool:
            client = Client(
                Prod(),
                AuthorizedSession(creds),
                settings_store=colab_state.settings_store,
            )
            colab_state._client = client
            s = colab_state.store.get(name)
            if s is not None:
                with contextlib.suppress(Exception):
                    ColabRuntime(s.url, s.token, kernel_id=s.kernel_id).stop(shutdown_kernel=True)
                try:
                    client.unassign(s.endpoint)
                except ColabRequestError as exc:
                    if get_status_code(exc) != 404:
                        raise
                colab_state.store.remove(name)
                self._drive_mounted_by_endpoint.pop(s.endpoint, None)
                colab_state._sessions = None
                colab_state.history.log_event(
                    name, "session_terminated", {"reason": "user_requested"}
                )
                return True

            # Also support stopping orphan sessions by endpoint or orphan-<prefix>
            assignments = client.list_assignments()
            match = next(
                (
                    a
                    for a in assignments
                    if a.endpoint == name or f"orphan-{a.endpoint[:8]}" == name
                ),
                None,
            )
            if match is None:
                return False
            client.unassign(match.endpoint)
            self._drive_mounted_by_endpoint.pop(match.endpoint, None)
            for local_name, local_s in list(colab_state.store.list().items()):
                if local_s.endpoint == match.endpoint:
                    colab_state.store.remove(local_name)
            colab_state._sessions = None
            return True

        stopped = await asyncio.to_thread(_stop)
        if stopped:
            event_bus.add_log("info", "colab", f"Stopped Colab session '{name}'")
        return stopped

    async def stop_all_sessions(self) -> int:
        """Stop every active Colab session; one failure does not leave the others running."""
        resp = await self.list_sessions()
        targets = [s.endpoint if s.is_orphan else s.name for s in resp.sessions]
        results = await asyncio.gather(
            *(self.stop_session(target) for target in targets), return_exceptions=True
        )
        failed = [
            f"{t}: {r}" for t, r in zip(targets, results, strict=True) if isinstance(r, Exception)
        ]
        if failed:
            raise ColabBridgeError("Could not stop " + "; ".join(failed))
        return sum(1 for r in results if r)

    async def refresh_session_token(self, name: str) -> ColabSessionInfo | None:
        """Refresh a session's runtime-proxy token; None means the VM no longer exists."""
        self._ensure_cli_available()
        creds, err = await asyncio.to_thread(self._load_credentials_non_interactive)
        if creds is None:
            raise ColabBridgeError(err or "Google sign-in required.")

        def _refresh() -> SessionState | None:
            colab_state._client = Client(
                Prod(),
                AuthorizedSession(creds),
                settings_store=colab_state.settings_store,
            )
            s = colab_state.store.get(name)
            if s is None:
                return None
            assignments = colab_state._client.list_assignments()
            by_ep = {a.endpoint: a for a in assignments}
            if s.endpoint not in by_ep:
                colab_state.prune_session(name)
                return None
            info = by_ep[s.endpoint].runtime_proxy_info
            s.token = info.token
            s.url = info.url
            s.token_expires_at = info.expires_at()
            colab_state.store.add(s)
            return s

        updated = await asyncio.to_thread(_refresh)
        return self._to_session_info(updated) if updated else None

    async def get_session_colab_url(self, name: str) -> str:
        """Build the Colab web attach URL for an existing session."""
        self._ensure_cli_available()
        s = colab_state.store.get(name)
        endpoint = s.endpoint if s else None
        if endpoint is None:
            listed = await self.list_sessions()
            match = next((item for item in listed.sessions if item.name == name), None)
            if match is None:
                raise ColabBridgeError(f"Session '{name}' not found.")
            endpoint = match.endpoint

        host_clean = "https://colab.research.google.com"
        backend_path = f"/tun/m/{endpoint}"
        dbu_value = quote(backend_path, safe="")
        fragment_value = f"{host_clean}{backend_path}"
        return (
            f"{host_clean}/notebooks/empty.ipynb?dbu={dbu_value}#datalabBackendUrl={fragment_value}"
        )

    def fresh_session(self, session_name: str) -> SessionState:
        """Connection details of a VM with a valid token. Blocks, so call it from a thread."""
        creds, err = self._load_credentials_non_interactive()
        if creds is None:
            raise ColabBridgeError(err or "Google OAuth2 sign-in required.")
        colab_state._client = Client(
            Prod(),
            AuthorizedSession(creds),
            settings_store=colab_state.settings_store,
        )
        s = colab_state.get_session(session_name, ignore_missing_session=True)
        if s is None:
            raise ColabBridgeError(f"Colab session '{session_name}' not found or expired.")
        return s

    async def execute_code(
        self, session_name: str, code: str, timeout: float = 120.0
    ) -> tuple[str, str, bool]:
        """Execute Python code on the Colab VM kernel and return (stdout, stderr, ok)."""
        self._ensure_cli_available()

        def _exec() -> tuple[str, str, bool]:
            s = self.fresh_session(session_name)
            runtime = ColabRuntime(
                s.url,
                s.token,
                session_name=s.name,
                kernel_id=s.kernel_id,
                session_id=s.session_id,
                on_kernel_started=lambda kid: setattr(s, "kernel_id", kid),
                on_session_started=lambda sid: setattr(s, "session_id", sid),
            )
            stdout_parts: list[str] = []
            stderr_parts: list[str] = []
            ok = True
            try:
                outputs = runtime.execute_code(code, allow_stdin=False, timeout=timeout)
                colab_state.store.add(s)
                for out in outputs:
                    otype = out.get("output_type")
                    if otype == "stream":
                        text = out.get("text", "")
                        if out.get("name") == "stderr":
                            stderr_parts.append(text)
                        else:
                            stdout_parts.append(text)
                    elif "text" in out:
                        stdout_parts.append(out["text"])
                    elif otype == "error":
                        ok = False
                        tb = out.get("traceback", [])
                        if tb:
                            stderr_parts.append("".join(tb))
                        else:
                            stderr_parts.append(
                                f"{out.get('ename', 'Error')}: {out.get('evalue', '')}"
                            )
            except Exception as exc:
                ok = False
                stderr_parts.append(str(exc))
            finally:
                runtime.stop(shutdown_kernel=False)
            return "".join(stdout_parts), "".join(stderr_parts), ok

        return await asyncio.to_thread(_exec)

    async def mount_drive(
        self,
        session_name: str,
        path: str = "/content/drive",
        timeout_sec: int = 300,
        *,
        in_background: bool = False,
    ) -> MountDriveResponse:
        """Mount Google Drive non-interactively, bridging dfs_ephemeral consent to UI if required.

        A kernel is blocked while Google waits for the user. `in_background` uses one of its own,
        so that other work on the VM goes on meanwhile.
        """
        self._ensure_cli_available()
        loop = asyncio.get_running_loop()
        outcome_future: asyncio.Future[MountDriveResponse] = loop.create_future()

        def _set_outcome(resp: MountDriveResponse) -> None:
            if not outcome_future.done():
                outcome_future.set_result(resp)

        def _worker() -> None:
            try:
                s = self.fresh_session(session_name)
                creds, err = self._load_credentials_non_interactive()
                if creds is None:
                    raise ColabBridgeError(err or "Missing OAuth2 credentials.")
                auth_session = AuthorizedSession(creds)
            except Exception as exc:
                loop.call_soon_threadsafe(
                    _set_outcome,
                    MountDriveResponse(
                        status="error",
                        session_name=session_name,
                        mount_path=path,
                        message=str(exc),
                    ),
                )
                return

            if in_background:
                runtime = ColabRuntime(s.url, s.token, session_name=s.name)
            else:
                runtime = ColabRuntime(
                    s.url,
                    s.token,
                    session_name=s.name,
                    history=colab_state.history,
                    kernel_id=s.kernel_id,
                    session_id=s.session_id,
                    on_kernel_started=lambda kid: setattr(s, "kernel_id", kid),
                    on_session_started=lambda sid: setattr(s, "session_id", sid),
                )

            def drivefs_hook(deserialize_msg: dict[str, Any], wsclient: Any) -> bool:
                content = deserialize_msg.get("content", {})
                if content.get("request", {}).get("authType") != "dfs_ephemeral":
                    return False

                msg_id = deserialize_msg.get("metadata", {}).get("colab_msg_id")
                url = (
                    f"{colab_state.client.colab_domain}/tun/m/credentials-propagation/{s.endpoint}"
                )
                params = {
                    "authuser": "0",
                    "authtype": "dfs_ephemeral",
                    "version": "2",
                    "dryrun": "true",
                    "propagate": "true",
                    "record": "false",
                }

                resp = auth_session.request("GET", url, params=params)
                data = _parse_propagation_response(resp)
                token = data.get("token") if get_status_code(resp) == 200 else None
                if not token:
                    msg = drive_propagation_failure_message(get_status_code(resp), data)
                    event_bus.add_log("error", "drive", msg)
                    _send_colab_reply(wsclient, deserialize_msg, msg_id)
                    return True

                headers = {"x-goog-colab-token": token}
                resp = auth_session.request(
                    "POST",
                    url,
                    params=params,
                    headers=headers,
                    files={"file_id": (None, "empty.ipynb")},
                )
                data = _parse_propagation_response(resp)

                if not data.get("success"):
                    uri = data.get("unauthorized_redirect_uri")
                    if not uri:
                        msg = drive_propagation_failure_message(get_status_code(resp), data)
                        event_bus.add_log("error", "drive", msg)
                        _send_colab_reply(wsclient, deserialize_msg, msg_id)
                        return True

                    request_id = uuid.uuid4().hex[:12]
                    prompt = DriveConsentPrompt(
                        request_id=request_id,
                        session_name=s.name,
                        consent_url=uri,
                        expected_email=self._last_known_email,
                        mount_path=path,
                        created_at=utc_now_iso(),
                        optional=in_background,
                        status="waiting",
                        message="Approve Google Drive access in your browser.",
                    )
                    pending = _PendingConsentState(prompt=prompt)
                    self._pending_consents[request_id] = pending
                    event_bus.publish("drive_consent_required", prompt.model_dump())
                    event_bus.add_log(
                        "warn",
                        "drive",
                        f"Drive consent required for session '{s.name}' (request_id={request_id}).",
                    )

                    loop.call_soon_threadsafe(
                        _set_outcome,
                        MountDriveResponse(
                            status="consent_required",
                            session_name=s.name,
                            mount_path=path,
                            request_id=request_id,
                            consent_url=uri,
                            expected_email=self._last_known_email,
                            message="Interactive Google Drive consent required in browser.",
                        ),
                    )

                    signaled = _wait_for_approval(
                        pending,
                        lambda: auth_session.request(
                            "POST",
                            url,
                            params=params,
                            headers=headers,
                            files={"file_id": (None, "empty.ipynb")},
                        ),
                        float(timeout_sec),
                    )
                    if not signaled or pending.cancelled:
                        pending.prompt.status = "cancelled" if pending.cancelled else "failed"
                        pending.prompt.message = (
                            "Drive mount consent cancelled by user."
                            if pending.cancelled
                            else "Timed out waiting for Drive consent."
                        )
                        event_bus.publish("drive_consent_resolved", pending.prompt.model_dump())
                        self._pending_consents.pop(request_id, None)
                        _send_colab_reply(wsclient, deserialize_msg, msg_id)
                        return True

                    pending.prompt.status = "completing"
                    pending.prompt.message = "Propagating Drive credentials to VM..."

                params["dryrun"] = "false"
                resp = auth_session.request(
                    "POST",
                    url,
                    params=params,
                    headers=headers,
                    files={"file_id": (None, "empty.ipynb")},
                )
                status = get_status_code(resp)
                if status == 200:
                    event_bus.add_log(
                        "info", "drive", f"Drive credentials propagated to '{s.name}'."
                    )
                else:
                    msg = drive_propagation_failure_message(
                        status, _parse_propagation_response(resp)
                    )
                    event_bus.add_log("error", "drive", msg)

                _send_colab_reply(wsclient, deserialize_msg, msg_id)
                return True

            runtime.colab_request_hook = drivefs_hook
            mount_code = (
                "from google.colab import drive\n"
                f"drive.mount({path!r}, timeout_ms=600000)\n"
                "import os\n"
                f"print('MOUNT_OK' if os.path.isdir({path!r} + '/MyDrive') else 'MOUNT_MISSING')\n"
            )
            ok = True
            err_msg = ""
            try:
                outputs = runtime.execute_code(
                    mount_code,
                    allow_stdin=True,
                    stdin_hook=lambda _prompt: "",
                    timeout=float(timeout_sec),
                )
                if not in_background:
                    colab_state.store.add(s)
                combined_text = "".join(o.get("text", "") for o in outputs)
                errors = [o for o in outputs if o.get("output_type") == "error"]
                if errors or "MOUNT_MISSING" in combined_text:
                    ok = False
                    if errors:
                        err_msg = "".join(errors[0].get("traceback", [])) or str(
                            errors[0].get("evalue", "Drive mount error")
                        )
                    else:
                        err_msg = "Drive mounted directory MyDrive not found."
            except Exception as exc:
                ok = False
                err_msg = str(exc)
            finally:
                # Drive may depend on the kernel that connected it, so only a failed one can go.
                runtime.stop(shutdown_kernel=in_background and not ok)

            if ok:
                self._drive_mounted_by_endpoint[s.endpoint] = True
                self._drive_verified_at = utc_now_iso()
                event_bus.add_log(
                    "info", "drive", f"Google Drive mounted at '{path}' on '{s.name}'."
                )

            # Update any pending consent item belonging to this session
            for req_id, pending in list(self._pending_consents.items()):
                if pending.prompt.session_name == s.name:
                    pending.prompt.status = "mounted" if ok else "failed"
                    pending.prompt.message = (
                        "Google Drive mounted successfully."
                        if ok
                        else (err_msg or "Drive mount failed.")
                    )
                    event_bus.publish("drive_consent_resolved", pending.prompt.model_dump())
                    self._pending_consents.pop(req_id, None)

            self._mount_results[session_name] = ok
            loop.call_soon_threadsafe(
                _set_outcome,
                MountDriveResponse(
                    status="mounted" if ok else "error",
                    session_name=s.name,
                    mount_path=path,
                    message=(
                        f"Google Drive mounted at {path}."
                        if ok
                        else (err_msg or "Drive mount failed.")
                    ),
                ),
            )

        task = asyncio.create_task(asyncio.to_thread(_worker))
        self._mount_tasks[session_name] = task
        task.add_done_callback(lambda _t: self._mount_tasks.pop(session_name, None))
        return await outcome_future

    def get_pending_drive_consents(self) -> list[DriveConsentPrompt]:
        """Return currently waiting or completing Drive consent prompts."""
        return [item.prompt for item in self._pending_consents.values()]

    async def confirm_drive_consent(self, request_id: str) -> DriveConsentPrompt:
        """Signal the blocked DriveFS hook to proceed with dryrun=false propagation."""
        pending = self._pending_consents.get(request_id)
        if pending is None:
            raise ColabBridgeError(f"Drive consent request '{request_id}' not found or expired.")
        pending.prompt.status = "completing"
        pending.prompt.message = "Confirming consent and mounting Drive..."
        pending.event.set()
        return pending.prompt

    async def cancel_drive_consent(self, request_id: str) -> DriveConsentPrompt:
        """Cancel a pending Drive consent prompt and unblock the remote kernel cleanly."""
        pending = self._pending_consents.get(request_id)
        if pending is None:
            raise ColabBridgeError(f"Drive consent request '{request_id}' not found or expired.")
        pending.cancelled = True
        pending.prompt.status = "cancelled"
        pending.prompt.message = "Cancelled by user."
        pending.event.set()
        return pending.prompt

    async def cancel_session_consents(self, session_name: str) -> None:
        """Dismiss consent prompts of a session whose load or download was cancelled."""
        for request_id, pending in list(self._pending_consents.items()):
            if pending.prompt.session_name == session_name:
                await self.cancel_drive_consent(request_id)

    def is_mounting(self, session_name: str) -> bool:
        """Whether Drive is being connected, or waits for the user's approval."""
        return session_name in self._mount_tasks

    async def wait_for_mount_completion(
        self, session_name: str, timeout_sec: float = 300.0
    ) -> bool:
        """Wait for an active mount worker on `session_name` (used after consent_required)."""
        task = self._mount_tasks.get(session_name)
        if task is not None:
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=timeout_sec)
            except TimeoutError:
                return False
        if session_name in self._mount_results:
            return self._mount_results[session_name]
        listed = await self.list_sessions()
        match = next((s for s in listed.sessions if s.name == session_name), None)
        return bool(match and match.drive_mounted)


colab_bridge = ColabBridge()
