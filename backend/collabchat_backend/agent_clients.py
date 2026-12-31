"""Adds CollabChat to the settings of AI apps on this Mac, and removes it again."""

from __future__ import annotations

import json
import os
import shlex
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from collabchat_backend.config import Settings, settings
from collabchat_backend.schemas import AgentClient, AgentSetup

SERVER_NAME = "collabchat"


class AgentClientError(Exception):
    """The settings file of another app cannot be read or changed."""


@dataclass(frozen=True)
class _ClientApp:
    id: str
    name: str
    # Below the home folder. The file may be missing, its folder marks the app as installed.
    config: str


_APPS = (
    _ClientApp(
        "claude-desktop",
        "Claude Desktop",
        "Library/Application Support/Claude/claude_desktop_config.json",
    ),
    _ClientApp("antigravity", "Antigravity", ".gemini/config/mcp_config.json"),
)


def server_entry(agent: str | None = None) -> dict[str, Any]:
    """How an agent starts the bridge: this app's own Python, which reaches the running app."""
    env = {"PYTHONPATH": str(Path(__file__).resolve().parent.parent)}
    if settings.data_dir != Settings.model_fields["data_dir"].default:
        env["COLLABCHAT_DATA_DIR"] = str(settings.data_dir)
    return {
        "command": sys.executable,
        # -B: writing .pyc files would break the app's signature. -s and -P: agents start this
        # in any folder, whose files and the user's own packages must not be imported.
        "args": ["-B", "-s", "-P", "-m", "collabchat_backend.mcp_server"]
        + (["--agent", agent] if agent else []),
        "env": env,
    }


def _read(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise AgentClientError(f"Could not read {path}: {exc.strerror}") from exc
    if not text.strip():
        return {}
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise AgentClientError(f"{path} is not valid JSON, so it was left alone.") from exc
    if not isinstance(data, dict) or not isinstance(data.get("mcpServers", {}), dict):
        raise AgentClientError(f"{path} has an unexpected layout, so it was left alone.")
    return data


def _write(path: Path, data: dict[str, Any]) -> None:
    """Replace the file in one step, keeping its access rights: it may hold other servers' keys."""
    mode = path.stat().st_mode & 0o777 if path.exists() else 0o600
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            file.write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _app(client_id: str) -> _ClientApp:
    app = next((a for a in _APPS if a.id == client_id), None)
    if app is None:
        raise AgentClientError(f"'{client_id}' is not a known app.")
    return app


def _config_path(app: _ClientApp) -> Path:
    # A linked file is changed where it really is, so the link stays.
    return (Path.home() / app.config).resolve()


def _describe(app: _ClientApp) -> AgentClient:
    path = _config_path(app)
    state, problem = "not_connected", None
    try:
        entry = _read(path).get("mcpServers", {}).get(SERVER_NAME)
        if entry is not None:
            state = "connected" if entry == server_entry(app.name) else "outdated"
    except AgentClientError as exc:
        problem = str(exc)
    return AgentClient(
        id=app.id,
        name=app.name,
        installed=path.parent.is_dir(),
        state=state,
        config_path=str(path),
        problem=problem,
    )


def describe_setup() -> AgentSetup:
    """Which apps are connected, and how to connect any other one."""
    entry = server_entry()
    env = [part for key, value in entry["env"].items() for part in ("-e", f"{key}={value}")]
    command = [
        *("claude", "mcp", "add", "--scope", "user", SERVER_NAME, *env),
        *("--", entry["command"], *entry["args"]),
    ]
    return AgentSetup(
        clients=[_describe(app) for app in _APPS],
        config_json=json.dumps({"mcpServers": {SERVER_NAME: entry}}, indent=2),
        claude_code_command=shlex.join(command),
    )


def set_connected(client_id: str, connected: bool) -> AgentClient:
    """Add or remove CollabChat in one app's settings, leaving everything else as it is."""
    app = _app(client_id)
    path = _config_path(app)
    if not path.parent.is_dir():
        raise AgentClientError(f"{app.name} is not installed.")
    data = _read(path)
    servers = data.setdefault("mcpServers", {})
    if connected:
        servers[SERVER_NAME] = server_entry(app.name)
    else:
        servers.pop(SERVER_NAME, None)
    _write(path, data)
    return _describe(app)
