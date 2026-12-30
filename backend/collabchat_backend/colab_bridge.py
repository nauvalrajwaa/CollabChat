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
import uuid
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


@dataclass
class _PendingConsentState:
    prompt: DriveConsentPrompt
    event: threading.Event = field(default_factory=threading.Event)
    cancelled: bool = False


def build_expiration_matrix() -> list[TokenLifecycleInfo]:
    """Return factual lifecycle details for every Colab & OAuth2 credential layer."""
    return [
        TokenLifecycleInfo(
            layer="OAuth2 Access Token",
            token_type="Bearer (Google OAuth2)",
            lifetime="1 jam (3600 detik)",
            auto_refresh=True,
            notes="Di-refresh otomatis via OS Keychain refresh token sebelum kedaluwarsa.",
            remediation="Otomatis; tidak perlu tindakan kecuali refresh token dicabut.",
        ),
        TokenLifecycleInfo(
            layer="OAuth2 Refresh Token",
            token_type="Offline Refresh Token (Keychain)",
            lifetime="Jangka panjang / hingga 6 bulan idle di production client 764086051850-..., BUKAN 7 hari",
            auto_refresh=False,
            notes="Tetap aktif selama dipakai berkala, kecuali di-revoke, ganti password Google, atau kebijakan Google Workspace.",
            remediation="Klik 'Sign in with Google' di Auth Center untuk otorisasi ulang jika dicabut.",
        ),
        TokenLifecycleInfo(
            layer="Runtime Proxy Token",
            token_type="X-Colab-Runtime-Proxy-Token",
            lifetime="1 jam (3600 detik)",
            auto_refresh=True,
            notes="Auto-refresh via colab_cli v0.8.1 (5m margin) + SSH tunnel watchdog.",
            remediation="Otomatis; gunakan 'Reconnect Tunnel' jika koneksi jaringan lokal sempat terputus.",
        ),
        TokenLifecycleInfo(
            layer="Google Drive Mount (dfs_ephemeral)",
            token_type="Colab -> Drive Credential Propagation",
            lifetime="Per-VM lifetime (~12–24 jam / ~90 menit idle)",
            auto_refresh=True,
            notes="Persetujuan akun Colab->Drive bertahan jangka panjang sehingga dryrun=true auto-mount tanpa klik, atau modal 1-klik jika perlu re-consent.",
            remediation="Setujui modal 1-klik Drive Consent di UI dengan akun Google yang sama.",
        ),
        TokenLifecycleInfo(
            layer="Colab VM Session TTL",
            token_type="Runtime Assignment",
            lifetime="Hingga ~12 jam standard / ~24 jam Pro+, atau ~90 menit idle",
            auto_refresh=False,
            notes="VM otomatis dimatikan Colab saat melewati batas TTL atau idle; lindungi CU dengan Auto-Idle Shutdown.",
            remediation="Simpan model permanen di Google Drive & aktifkan Auto-Idle Shutdown.",
        ),
    ]


class ColabBridge:
    """Thread-safe async orchestrator wrapping colab_cli v0.8.1."""

    def __init__(self) -> None:
        self._oauth_flows: dict[str, Any] = {}
        self._drive_mounted_by_endpoint: dict[str, bool] = {}
        self._drive_verified_at: str | None = None
        self._pending_consents: dict[str, _PendingConsentState] = {}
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
                        label="SSH Key (Ed25519 / ECDSA)",
                        status="ok",
                        summary=f"Siap ({key_type})",
                        detail=f"Public key ditemukan di {candidate}",
                        metadata={"pubkey_path": str(candidate), "key_type": key_type},
                    )

        rsa_candidate = ssh_dir / "id_rsa.pub"
        detail = "Belum ada SSH public key Ed25519 atau ECDSA di ~/.ssh/."
        if rsa_candidate.is_file():
            detail = (
                "Hanya id_rsa.pub yang ditemukan, tetapi Google Colab menolak ssh-rsa! "
                "Buat kunci Ed25519 baru untuk tunnel SSH."
            )
        return PermissionCheckItem(
            id="ssh_key",
            label="SSH Key (Ed25519 / ECDSA)",
            status="error",
            summary="Kunci Ed25519/ECDSA belum tersedia",
            detail=detail,
            action_label="Generate Ed25519 SSH Key",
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
                summary="Library colab_cli gagal dimuat",
                detail=_COLAB_CLI_IMPORT_ERROR,
            )
        elif binary or cli_version:
            cli_item = PermissionCheckItem(
                id="colab_cli",
                label="google-colab-cli",
                status="ok",
                summary=f"Terpasang (v{cli_version or 'unknown'})",
                detail=f"Binary: {binary or 'python -m colab_cli.cli'}",
                metadata={"binary_path": binary, "version": cli_version},
            )
        else:
            cli_item = PermissionCheckItem(
                id="colab_cli",
                label="google-colab-cli",
                status="warn",
                summary="Binary 'colab' tidak ditemukan di PATH",
                detail="Menggunakan modul in-process colab_cli.",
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
                label="Google OAuth2 (Keychain)",
                status="error",
                summary="Belum login ke Google Colab",
                detail=creds_err or "Tidak ada token OAuth2 tersimpan di OS Keychain.",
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
                "Production Google Cloud SDK client (refresh token aktif jangka panjang / 6 bulan idle)"
                if is_prod_client
                else "Custom OAuth client (cek status Publishing vs Testing 7 hari)"
            )

            if tokeninfo_error and not granted_scopes:
                oauth_item = PermissionCheckItem(
                    id="oauth2",
                    label="Google OAuth2 (Keychain)",
                    status="warn",
                    summary="Token ada, verifikasi tokeninfo offline",
                    detail=f"Gagal memanggil tokeninfo: {tokeninfo_error}",
                    action_label="Re-authenticate",
                    action_id="oauth_login",
                    metadata={"email": email},
                )
            elif missing_scopes:
                oauth_item = PermissionCheckItem(
                    id="oauth2",
                    label="Google OAuth2 (Keychain)",
                    status="warn",
                    summary=f"Login sebagai {email or 'Google User'} (scope kurang {len(missing_scopes)})",
                    detail=f"Scope belum lengkap: {', '.join(missing_scopes)}. {client_policy}.",
                    action_label="Re-authorize Scopes",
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
                    label="Google OAuth2 (Keychain)",
                    status="ok",
                    summary=f"Terhubung sebagai {email or 'Google User'}",
                    detail=f"{client_policy}. Access token berlaku {expires_in or '?'}s.",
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
                label="Colab Compute Units",
                status="error" if creds is None else "warn",
                summary="Tidak dapat mengecek saldo Compute Units",
                detail="Login Google OAuth2 terlebih dahulu untuk melihat saldo CU.",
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
                    label="Colab Compute Units",
                    status=cu_status,
                    summary=f"{bal:.2f} CU tersedia ({active_n} VM aktif)",
                    detail=f"Laju pemakaian saat ini: {rate:.2f} CU/jam.",
                    metadata={
                        "balance": bal,
                        "rate_hourly": rate,
                        "active_assignments": active_n,
                    },
                )
            except Exception as exc:
                cu_item = PermissionCheckItem(
                    id="compute_units",
                    label="Colab Compute Units",
                    status="warn",
                    summary="Gagal membaca info Compute Units",
                    detail=str(exc),
                )

        drive_scope_ok = "https://www.googleapis.com/auth/drive.file" in granted_scopes
        any_mounted = self.is_any_drive_mounted()
        if creds is None:
            drive_item = PermissionCheckItem(
                id="drive_access",
                label="Google Drive Mount (dfs_ephemeral)",
                status="error",
                summary="Menunggu login OAuth2",
                detail="Login dibutuhkan sebelum mount Google Drive ke VM Colab.",
            )
        elif not drive_scope_ok and granted_scopes:
            drive_item = PermissionCheckItem(
                id="drive_access",
                label="Google Drive Mount (dfs_ephemeral)",
                status="error",
                summary="Scope drive.file belum disetujui",
                detail="Lakukan sign-in ulang dan setujui akses Google Drive.",
                action_label="Re-authorize Drive Scope",
                action_id="oauth_login",
            )
        elif any_mounted:
            drive_item = PermissionCheckItem(
                id="drive_access",
                label="Google Drive Mount (dfs_ephemeral)",
                status="ok",
                summary="Google Drive ter-mount di sesi aktif",
                detail=(
                    f"Terverifikasi pada {self._drive_verified_at or checked_at}. "
                    "Propagasi kredensial menggunakan dfs_ephemeral zero-click (dryrun=true)."
                ),
                metadata={"mounted": True, "last_verified_at": self._drive_verified_at},
            )
        else:
            drive_item = PermissionCheckItem(
                id="drive_access",
                label="Google Drive Mount (dfs_ephemeral)",
                status="warn",
                summary="Siap di-mount (belum ada sesi dengan Drive aktif)",
                detail=(
                    "Saat VM dibuat/dimuat, CollabChat memanggil dfs_ephemeral dryrun=true "
                    "(otomatis tanpa klik jika pernah disetujui, atau modal 1-klik UI consent jika perlu)."
                ),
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

    async def stop_session(self, name: str) -> bool:
        """Terminate a Colab VM session by local name or server endpoint."""
        self._ensure_cli_available()
        creds, err = await asyncio.to_thread(self._load_credentials_non_interactive)
        if creds is None:
            raise ColabBridgeError(err or "Google OAuth2 sign-in required.")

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
        """Stop every active Colab session."""
        resp = await self.list_sessions()
        count = 0
        for item in resp.sessions:
            target = item.endpoint if item.is_orphan else item.name
            if await self.stop_session(target):
                count += 1
        return count

    async def refresh_session_token(self, name: str) -> ColabSessionInfo | None:
        """Refresh a session's runtime-proxy token from Colab backend."""
        self._ensure_cli_available()
        creds, _ = await asyncio.to_thread(self._load_credentials_non_interactive)
        if creds is None:
            return None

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

    def _get_fresh_session_sync(self, session_name: str) -> SessionState:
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
            s = self._get_fresh_session_sync(session_name)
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
    ) -> MountDriveResponse:
        """Mount Google Drive non-interactively, bridging dfs_ephemeral consent to UI if required."""
        self._ensure_cli_available()
        loop = asyncio.get_running_loop()
        outcome_future: asyncio.Future[MountDriveResponse] = loop.create_future()

        def _set_outcome(resp: MountDriveResponse) -> None:
            if not outcome_future.done():
                outcome_future.set_result(resp)

        def _worker() -> None:
            try:
                s = self._get_fresh_session_sync(session_name)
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

            runtime = ColabRuntime(
                s.url,
                s.token,
                session_name=s.name,
                history=colab_state.history,
                kernel_id=s.kernel_id,
                session_id=s.session_id,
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
                        status="waiting",
                        message="Approve Google Drive access in browser, then click Confirm.",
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

                    signaled = pending.event.wait(timeout=float(timeout_sec))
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
                runtime.stop(shutdown_kernel=False)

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
