"""The MCP server that AI agents start: passes their requests on to the running CollabChat app.

It holds no credentials and does nothing on Colab by itself. The app checks every request and asks
the user where needed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Annotated, Any, Literal

import httpx
from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from collabchat_backend import __version__
from collabchat_backend.config import settings

# Some agents give up on a call after a minute, so longer work is handed over in pieces.
_WAIT_SEC = 45.0
_APP_START_SEC = 60.0
_MAX_TEXT = 20_000

_INSTRUCTIONS = """\
CollabChat gives you Google Colab GPUs that belong to the user. Prefer it over the `colab` command.

- Starting VMs, running code, copying files, connecting Drive and loading models may need the user's
  approval in the CollabChat window. Say what you are waiting for. Never work around a refusal.
- A call that takes long returns a call_id. Continue with wait_for_result until it has finished.
- VMs cost compute units while they run. Call get_status first, reuse a running VM, and stop a VM
  you started when the work is done.
- Each run_code call is a new process in /content. Variables do not survive, files do, until the VM
  stops. Put results that must last in Google Drive or copy them to the Mac.
- To run an open model, call find_models, then plan_model, then load_model, then ask_model.
"""

_READ_ONLY = ToolAnnotations(read_only_hint=True)
_CHANGES = ToolAnnotations(read_only_hint=False, destructive_hint=False)
_DESTRUCTIVE = ToolAnnotations(read_only_hint=False, destructive_hint=True)

Reason = Annotated[str, Field(description="One sentence for the user: why you need this.")]
Vm = Annotated[
    str | None, Field(description="VM name from get_status. Leave out when only one is running.")
]
Gpu = Literal["T4", "L4", "G4", "A100", "H100"]


def _app_bundle() -> Path | None:
    """The .app this Python belongs to; None when running from source."""
    return next((p for p in Path(sys.executable).parents if p.suffix == ".app"), None)


class AppConnection:
    """Finds the running app, starting it if needed, and calls its local API."""

    def __init__(self, agent: str | None = None) -> None:
        self.agent = agent
        self._url: str | None = None
        # Questions to the loaded model that are still being answered.
        self._answers: dict[str, asyncio.Task[str]] = {}

    async def _alive(self) -> bool:
        try:
            info = json.loads(settings.address_file.read_text(encoding="utf-8"))
            url = str(info["url"])
            async with httpx.AsyncClient(timeout=3.0) as client:
                health = (await client.get(f"{url}/api/health")).json()
        except (OSError, ValueError, KeyError, httpx.HTTPError):
            return False
        # After a crash the file may name a port that something else has taken since.
        if health.get("status") != "ok" or "colab_cli_version" not in health:
            return False
        self._url = url
        return True

    async def _connect(self) -> str:
        if await self._alive() and self._url:
            return self._url
        bundle = _app_bundle()
        if bundle is None:
            raise ToolError("CollabChat is not running. Ask the user to open it.")
        await asyncio.to_thread(subprocess.run, ["/usr/bin/open", "-g", str(bundle)], check=False)
        for _ in range(int(_APP_START_SEC)):
            await asyncio.sleep(1.0)
            if await self._alive() and self._url:
                return self._url
        raise ToolError("CollabChat did not start. Ask the user to open it.")

    async def request(
        self, method: str, path: str, *, body: Any = None, params: Any = None, timeout: float = 60.0
    ) -> Any:
        url = await self._connect()
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.request(method, f"{url}{path}", json=body, params=params)
        except httpx.HTTPError as exc:
            raise ToolError(f"CollabChat did not answer: {exc!r}") from exc
        try:
            data = resp.json()
        except ValueError:
            data = {}
        if resp.is_error:
            detail = data.get("detail") or data.get("error") or f"HTTP {resp.status_code}"
            if isinstance(detail, dict):
                detail = detail.get("message", detail)
            raise ToolError(str(detail))
        return data

    async def act(self, ctx: Context, reason: str | None, action: dict[str, Any]) -> str:
        """Send a request that may need approval, and wait for it as long as an agent can."""
        call = await self.request(
            "POST",
            "/api/agents/calls",
            body={"agent": self.agent or client_name(ctx), "reason": reason, "action": action},
        )
        return await self.follow(call["id"])

    async def ask(self, body: dict[str, Any]) -> str:
        """Put a question to the loaded model, and wait for the answer as long as possible."""
        call_id = f"ask-{uuid.uuid4().hex[:8]}"
        self._answers[call_id] = asyncio.create_task(self._answer(body))
        return await self.follow(call_id)

    async def _answer(self, body: dict[str, Any]) -> str:
        reply = await self.request("POST", "/v1/chat/completions", body=body, timeout=1800.0)
        choice = reply["choices"][0]
        message = choice["message"]
        answer = message.get("content") or ""
        if choice.get("finish_reason") == "length":
            answer += "\n\n[Cut off at max_tokens, which includes the model's thinking.]"
        elif not answer.strip():
            # Some models answer without ever closing their thinking.
            answer = message.get("reasoning_content") or "[The model returned an empty reply.]"
        return answer

    async def follow(self, call_id: str) -> str:
        if task := self._answers.get(call_id):
            await asyncio.wait({task}, timeout=_WAIT_SEC)
            if not task.done():
                return f'Still answering. Call wait_for_result with call_id "{call_id}".'
            del self._answers[call_id]
            return task.result()
        call = await self.request(
            "GET",
            f"/api/agents/calls/{call_id}",
            params={"wait": _WAIT_SEC},
            timeout=_WAIT_SEC + 15,
        )
        return describe_call(call)


def client_name(ctx: Context) -> str:
    """What the connected agent calls itself."""
    params = ctx.session.client_params
    name = params.client_info.name if params else ""
    return (name or "An agent")[:60]


def shorten(text: str) -> str:
    """Keep the start and, mostly, the end of long output."""
    if len(text) <= _MAX_TEXT:
        return text
    head, tail = _MAX_TEXT // 5, _MAX_TEXT * 4 // 5
    return f"{text[:head]}\n[{len(text) - head - tail:,} characters left out]\n{text[-tail:]}"


def describe_call(call: dict[str, Any]) -> str:
    """What the agent should know about a request. Raises ToolError when it did not work out."""
    status, output = call["status"], shorten(call["output"]).strip()
    result = call.get("result") or ""
    follow_up = f'Call wait_for_result with call_id "{call["id"]}" to continue.'
    if status == "waiting_approval":
        return f"Waiting for the user to approve this in the CollabChat window. {follow_up}"
    if status == "running":
        return "\n\n".join(part for part in (f"Still running. {follow_up}", output) if part)
    text = "\n\n".join(part for part in (result, output) if part)
    if status != "done":
        raise ToolError(text)
    return text


def create_server(app: AppConnection) -> MCPServer:
    """All tools, bound to one connection."""
    mcp = MCPServer(
        "CollabChat", instructions=_INSTRUCTIONS, version=__version__, log_level="WARNING"
    )

    @mcp.tool(title="Colab status", annotations=_READ_ONLY)
    async def get_status() -> dict[str, Any]:
        """Show running VMs, compute units left, the loaded model, and models saved in Drive."""
        usage, listed, engine, drive = await asyncio.gather(
            app.request("GET", "/api/colab/usage"),
            app.request("GET", "/api/colab/sessions"),
            app.request("GET", "/api/engine/status"),
            app.request("GET", "/api/drive/models"),
        )
        server = await app.request("GET", "/api/server/status")
        ready = engine["state"] == "running"
        return {
            "compute_units_left": usage.get("balance"),
            "compute_units_per_hour_now": usage.get("rate_hourly"),
            "vms": [
                {
                    "name": s["name"],
                    "gpu": s["accelerator"],
                    "drive_connected": s["drive_mounted"],
                    # A notebook the user opened elsewhere, which these tools cannot use.
                    "usable": not s["is_orphan"],
                }
                for s in listed["sessions"]
            ],
            "model": {
                "state": engine["state"],
                "name": engine["model_name"],
                "gpu": engine["gpu"],
                "context_length": engine["context_length"] if ready else None,
                "openai_api": server["base_url"] if ready and server["running"] else None,
                "error": engine["error_message"],
            },
            "models_in_drive": [
                {
                    "drive_model_id": m["id"],
                    "name": m["name"],
                    "quantization": m["quantization"],
                    "size_gb": round(m["size_bytes"] / 1e9, 1),
                }
                for m in drive["models"]
            ],
        }

    @mcp.tool(title="Start a Colab VM", annotations=_CHANGES)
    async def start_vm(
        ctx: Context,
        reason: Reason,
        gpu: Annotated[
            Literal["CPU", "T4", "L4", "G4", "A100", "H100"],
            Field(description="Memory: T4 15 GB, L4 22 GB, A100 40 GB, H100 80 GB, G4 95 GB."),
        ] = "T4",
        high_ram: Annotated[bool, Field(description="More system memory. T4, A100, CPU.")] = False,
    ) -> str:
        """Start a VM. It costs compute units until it stops: T4 about 1.3, L4 5, A100 12 an hour."""
        return await app.act(ctx, reason, {"kind": "start_vm", "gpu": gpu, "high_ram": high_ram})

    @mcp.tool(title="Stop a Colab VM", annotations=_DESTRUCTIVE)
    async def stop_vm(ctx: Context, reason: Reason, vm: Vm = None) -> str:
        """Stop a VM. Files on its disk are lost; pending Google Drive uploads finish first."""
        return await app.act(ctx, reason, {"kind": "stop_vm", "vm": vm})

    @mcp.tool(title="Run code on Colab", annotations=_DESTRUCTIVE)
    async def run_code(
        ctx: Context,
        code: Annotated[str, Field(description="A complete script. Print what you need to see.")],
        reason: Reason,
        language: Annotated[
            Literal["python", "bash"], Field(description="Use bash for terminal commands.")
        ] = "python",
        vm: Vm = None,
        timeout_minutes: Annotated[float, Field(gt=0, le=720)] = 60,
    ) -> str:
        """Run Python or a shell script on a VM and return its output and exit code.

        Runs as root in /content with internet access. PyTorch and other common packages are
        installed; add more with `pip install -q`. A non-zero exit code is reported, not raised.
        Programs started with `&` keep running after the script ends.
        """
        action = {"kind": "run_code", "code": code, "language": language, "vm": vm}
        return await app.act(ctx, reason, {**action, "timeout_minutes": timeout_minutes})

    @mcp.tool(title="Copy a file to or from Colab", annotations=_DESTRUCTIVE)
    async def copy_file(
        ctx: Context,
        direction: Annotated[
            Literal["to_vm", "from_vm"], Field(description="to_vm sends, from_vm fetches.")
        ],
        local_path: Annotated[str, Field(description="Full path on the user's Mac.")],
        vm_path: Annotated[str, Field(description="Path in /content on the VM.")],
        reason: Reason,
        vm: Vm = None,
        overwrite: Annotated[bool, Field(description="Replace an existing file here.")] = False,
    ) -> str:
        """Copy one file of up to 200 MB between the user's Mac and a VM."""
        action = {"kind": "copy_file", "direction": direction, "vm": vm, "overwrite": overwrite}
        return await app.act(ctx, reason, {**action, "local_path": local_path, "vm_path": vm_path})

    @mcp.tool(title="Connect Google Drive", annotations=_CHANGES)
    async def connect_drive(ctx: Context, reason: Reason, vm: Vm = None) -> str:
        """Make the user's Drive available at /content/drive/MyDrive.

        Google also asks the user in the browser, once for every new VM.
        """
        return await app.act(ctx, reason, {"kind": "connect_drive", "vm": vm})

    @mcp.tool(title="Find open models", annotations=_READ_ONLY)
    async def find_models(
        query: Annotated[str, Field(description="Part of a name, such as qwen3 or gemma.")] = "",
        limit: Annotated[int, Field(ge=1, le=30)] = 10,
    ) -> list[dict[str, Any]]:
        """Search Hugging Face for chat models that can run on Colab. Empty query: trending ones."""
        found = await app.request("GET", "/api/hub/search", params={"q": query, "limit": limit})
        return [
            {
                "repo_id": m["repo_id"],
                "parameters_billion": m["params_b"],
                "model_max_context": m["context_length"],
                "supports_tool_calls": m["supports_tools"],
                "accepts_images": m["supports_vision"],
                "downloads": m["downloads"],
                **({"note": m["image_note"]} if m["image_note"] else {}),
            }
            for m in found
        ]

    @mcp.tool(title="Plan a model", annotations=_READ_ONLY)
    async def plan_model(
        repo_id: Annotated[str, Field(description="For example unsloth/Qwen3-8B-GGUF.")],
    ) -> dict[str, Any]:
        """Show the longest context and speed of a model on each GPU, and recommended setups."""
        return await app.request("GET", "/api/plan/summary", params={"repo_id": repo_id})

    @mcp.tool(title="Load a model", annotations=_CHANGES)
    async def load_model(
        ctx: Context,
        reason: Reason,
        repo_id: Annotated[str | None, Field(description="A Hugging Face repository.")] = None,
        drive_model_id: Annotated[
            str | None, Field(description="Or a model in Drive, from get_status.")
        ] = None,
        purpose: Annotated[
            Literal["chat", "agents", "documents"],
            Field(description="Decides the recommended setup: 16K, 64K or 128K context."),
        ] = "agents",
        filename: Annotated[str | None, Field(description="A version from plan_model.")] = None,
        gpu: Gpu | None = None,
        context_length: Annotated[int | None, Field(ge=2048)] = None,
    ) -> str:
        """Run an open model on a Colab GPU, starting a VM if needed. Takes 2 to 10 minutes.

        Leave out filename, gpu and context_length to use the recommended setup. This replaces the
        model that is loaded now.
        """
        action = {"kind": "load_model", "repo_id": repo_id, "drive_model_id": drive_model_id}
        choice = {"filename": filename, "gpu": gpu, "context_length": context_length}
        return await app.act(ctx, reason, {**action, **choice, "purpose": purpose})

    @mcp.tool(title="Ask the loaded model", annotations=_READ_ONLY)
    async def ask_model(
        prompt: str,
        system: str | None = None,
        max_tokens: Annotated[int, Field(ge=1, le=32768)] = 4096,
    ) -> str:
        """Send one question to the model running on Colab and return its answer."""
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        return await app.ask({"messages": messages, "max_tokens": max_tokens})

    @mcp.tool(title="Wait for a result", annotations=_READ_ONLY)
    async def wait_for_result(call_id: str) -> str:
        """Continue waiting for a call that needed approval or was still running."""
        return await app.follow(call_id)

    @mcp.tool(title="Cancel a call", annotations=_CHANGES)
    async def cancel_call(call_id: str) -> str:
        """Withdraw a request, or stop the program it is running."""
        call = await app.request("POST", f"/api/agents/calls/{call_id}/cancel")
        return f"The call is now: {call['status']}."

    return mcp


def main() -> None:
    """Serve over stdin and stdout until the agent closes them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", help="name shown to the user when asking for approval")
    create_server(AppConnection(parser.parse_args().agent)).run()


if __name__ == "__main__":
    main()
