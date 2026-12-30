"""OpenSSH local port-forwarding manager and auto-reconnect watchdog."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import shlex
import shutil
import socket
import sys
from collections.abc import Callable

import httpx

from collabchat_backend.colab_bridge import colab_bridge
from collabchat_backend.config import settings
from collabchat_backend.event_bus import event_bus

logger = logging.getLogger(__name__)


def resolve_colab_proxy_command(session_name: str) -> str:
    """Resolve the OpenSSH ProxyCommand invoking `colab ssh --proxy-mode`."""
    colab_bin = shutil.which(settings.colab_binary) or shutil.which("colab")
    if colab_bin:
        return f"{shlex.quote(colab_bin)} ssh --proxy-mode -s {shlex.quote(session_name)}"
    return (
        f"{shlex.quote(sys.executable)} -m colab_cli.cli "
        f"ssh --proxy-mode -s {shlex.quote(session_name)}"
    )


def build_ssh_tunnel_args(
    session_name: str,
    local_port: int,
    remote_port: int,
) -> list[str]:
    """Build exact OpenSSH subprocess arguments for local port forwarding."""
    proxy_cmd = resolve_colab_proxy_command(session_name)
    return [
        "ssh",
        "-N",
        "-L",
        f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}",
        "-o",
        f"ProxyCommand={proxy_cmd}",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ServerAliveInterval=20",
        "-o",
        "ServerAliveCountMax=3",
        "-o",
        "LogLevel=ERROR",
        "root@colab-runtime",
    ]


def _can_connect_tcp(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


class SshTunnelManager:
    """Manages an OpenSSH local tunnel to a Colab VM with a reconnect watchdog."""

    def __init__(
        self,
        local_port: int = settings.tunnel_local_port,
        remote_port: int = settings.remote_engine_port,
        should_keep_alive: Callable[[], bool] | None = None,
        on_status_change: Callable[[bool], None] | None = None,
    ) -> None:
        self.local_port = local_port
        self.remote_port = remote_port
        self.session_name: str | None = None
        self._should_keep_alive = should_keep_alive or (lambda: False)
        self._on_status_change = on_status_change
        self._process: asyncio.subprocess.Process | None = None
        self._watchdog_task: asyncio.Task[None] | None = None
        self._stopping = False
        self.connected = False

    def _set_connected(self, value: bool) -> None:
        if self.connected != value:
            self.connected = value
            if self._on_status_change is not None:
                self._on_status_change(value)

    async def start(
        self,
        session_name: str,
        local_port: int | None = None,
        remote_port: int | None = None,
        wait_timeout: float = 15.0,
    ) -> bool:
        """Start the SSH tunnel subprocess and begin watchdog monitoring."""
        await self.stop()
        self._stopping = False
        self.session_name = session_name
        if local_port is not None:
            self.local_port = local_port
        if remote_port is not None:
            self.remote_port = remote_port

        ok = await self._spawn_tunnel(wait_timeout=wait_timeout)
        if ok:
            self._watchdog_task = asyncio.create_task(self._watchdog_loop())
        return ok

    async def _spawn_tunnel(self, wait_timeout: float = 15.0) -> bool:
        if not self.session_name:
            return False

        args = build_ssh_tunnel_args(self.session_name, self.local_port, self.remote_port)
        event_bus.add_log(
            "info",
            "tunnel",
            f"Opening SSH tunnel 127.0.0.1:{self.local_port} -> VM:{self.remote_port} ({self.session_name})",
        )
        try:
            proc = await asyncio.create_subprocess_exec(
                *args,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except Exception as exc:
            event_bus.add_log("error", "tunnel", f"Failed to launch ssh: {exc}")
            self._set_connected(False)
            return False

        self._process = proc
        deadline = asyncio.get_running_loop().time() + wait_timeout
        while asyncio.get_running_loop().time() < deadline:
            if proc.returncode is not None:
                stderr_bytes = b""
                if proc.stderr is not None:
                    with contextlib.suppress(Exception):
                        stderr_bytes = await proc.stderr.read()
                err_text = stderr_bytes.decode("utf-8", errors="replace").strip()
                event_bus.add_log(
                    "error",
                    "tunnel",
                    f"SSH tunnel exited early (code={proc.returncode}): {err_text or 'no details'}",
                )
                self._set_connected(False)
                return False

            if _can_connect_tcp("127.0.0.1", self.local_port):
                self._set_connected(True)
                event_bus.add_log(
                    "info",
                    "tunnel",
                    f"SSH tunnel connected on 127.0.0.1:{self.local_port}.",
                )
                return True

            await asyncio.sleep(0.4)

        # Process still alive even if remote server isn't listening yet
        if proc.returncode is None:
            self._set_connected(True)
            return True
        self._set_connected(False)
        return False

    async def probe_remote_health(self, timeout: float = 3.0) -> bool:
        """Check whether the forwarded inference server responds on /v1/models or /health."""
        base = f"http://127.0.0.1:{self.local_port}"
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                for path in ("/v1/models", "/health"):
                    try:
                        resp = await client.get(f"{base}{path}")
                        if resp.status_code == 200:
                            return True
                    except httpx.HTTPError:
                        continue
        except Exception:
            return False
        return False

    async def reconnect(self) -> bool:
        """Refresh Colab runtime token and restart the local SSH tunnel."""
        if not self.session_name:
            return False
        await self._terminate_process()
        await colab_bridge.refresh_session_token(self.session_name)
        ok = await self._spawn_tunnel(wait_timeout=15.0)
        if ok and (self._watchdog_task is None or self._watchdog_task.done()):
            self._watchdog_task = asyncio.create_task(self._watchdog_loop())
        return ok

    async def _watchdog_loop(self) -> None:
        while not self._stopping:
            proc = self._process
            if proc is None:
                await asyncio.sleep(2.0)
                continue

            await proc.wait()
            if self._stopping:
                break

            self._set_connected(False)
            if not self._should_keep_alive() or not self.session_name:
                break

            event_bus.add_log(
                "warn",
                "tunnel",
                "SSH tunnel dropped while engine is running. Refreshing token and reconnecting...",
            )

            reconnected = False
            for attempt in range(5):
                if self._stopping or not self._should_keep_alive():
                    break
                delay = 2**attempt
                await asyncio.sleep(delay)
                try:
                    await colab_bridge.refresh_session_token(self.session_name)
                except Exception as exc:
                    logger.warning("Token refresh during tunnel watchdog failed: %s", exc)
                if await self._spawn_tunnel(wait_timeout=15.0):
                    reconnected = True
                    break
                event_bus.add_log(
                    "warn",
                    "tunnel",
                    f"SSH tunnel reconnect attempt {attempt + 1}/5 failed.",
                )

            if not reconnected and not self._stopping:
                event_bus.add_log(
                    "error",
                    "tunnel",
                    "SSH tunnel watchdog exhausted 5 reconnect retries.",
                )
                break

    async def _terminate_process(self) -> None:
        proc = self._process
        self._process = None
        if proc is not None and proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except TimeoutError:
                proc.kill()
                with contextlib.suppress(Exception):
                    await proc.wait()
        self._set_connected(False)

    async def stop(self) -> None:
        """Stop watchdog and terminate SSH subprocess."""
        self._stopping = True
        if self._watchdog_task is not None:
            self._watchdog_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._watchdog_task
            self._watchdog_task = None
        await self._terminate_process()
