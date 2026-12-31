"""Agents: nothing happens without approval, and the MCP server reports what did."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from mcp.client import Client

from collabchat_backend import agent_actions, agent_clients, agents, mcp_server
from collabchat_backend.agents import Action, AgentDesk
from collabchat_backend.db import db
from collabchat_backend.main import app
from collabchat_backend.schemas import AgentCall, ColabSessionInfo, UpdateAppSettingsRequest


@pytest.fixture(autouse=True)
async def own_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(db, "db_path", tmp_path / "data" / "t.sqlite3")
    await db.init()


@pytest.fixture
async def desk() -> AsyncIterator[AgentDesk]:
    fresh = AgentDesk()
    yield fresh
    await fresh.cancel_all()


def _action(done: list[str], permission: str = "run_code") -> Action:
    async def run(_call: AgentCall) -> str:
        done.append(permission)
        return "ok"

    return Action(permission, "Do it", run)  # type: ignore[arg-type]


# --- Approval ----------------------------------------------------------


async def test_nothing_runs_before_the_user_allows_it(desk: AgentDesk) -> None:
    done: list[str] = []
    call = await desk.submit("Claude", _action(done), "because")
    assert (await desk.wait(call.id, 0.05)).status == "waiting_approval"
    assert done == []
    desk.decide(call.id, "allow_once")
    assert (await desk.wait(call.id, 1)).status == "done"
    # Allowing once covers this request only.
    again = await desk.submit("Claude", _action(done))
    assert again.status == "waiting_approval"
    assert done == ["run_code"]


async def test_refusing_and_not_answering_both_mean_no(
    desk: AgentDesk, monkeypatch: pytest.MonkeyPatch
) -> None:
    done: list[str] = []
    refused = await desk.submit("Claude", _action(done))
    desk.decide(refused.id, "deny")
    assert (await desk.wait(refused.id, 1)).status == "denied"
    with pytest.raises(agents.AgentError, match="no longer waiting"):
        desk.decide(refused.id, "allow_once")

    monkeypatch.setattr(agents, "_APPROVAL_TIMEOUT_SEC", 0.01)
    ignored = await desk.submit("Claude", _action(done))
    assert (await desk.wait(ignored.id, 1)).status == "denied"
    assert done == []


async def test_session_grant_is_limited_to_one_agent_and_one_permission(desk: AgentDesk) -> None:
    done: list[str] = []
    first = await desk.submit("Claude", _action(done))
    second = await desk.submit("Claude", _action(done))
    stranger = await desk.submit("Other", _action(done))
    desk.decide(first.id, "allow_session")
    # The same question that was already waiting is answered too.
    assert (await desk.wait(second.id, 1)).status == "done"
    assert (await desk.submit("Claude", _action(done))).status == "running"
    assert (await desk.submit("Claude", _action(done, "stop_vm"))).status == "waiting_approval"
    assert stranger.status == "waiting_approval"


async def test_permission_can_be_given_for_good_in_the_settings(desk: AgentDesk) -> None:
    await db.update_settings(UpdateAppSettingsRequest(agent_permissions={"run_code": "allow"}))
    done: list[str] = []
    allowed = await desk.submit("Claude", _action(done))
    assert (await desk.wait(allowed.id, 1)).status == "done"
    assert (await desk.submit("Claude", _action(done, "stop_vm"))).status == "waiting_approval"


async def test_cancelling_stops_waiting_and_running_requests(desk: AgentDesk) -> None:
    done: list[str] = []
    waiting = await desk.submit("Claude", _action(done))
    assert (await desk.cancel(waiting.id)).status == "cancelled"

    async def forever(_call: AgentCall) -> str:
        await asyncio.sleep(60)
        return "never"

    running = await desk.submit("Claude", Action("run_code", "Loop", forever))
    desk.decide(running.id, "allow_once")
    await asyncio.sleep(0.01)
    assert (await desk.cancel(running.id)).status == "cancelled"
    assert done == []


# --- Requests ----------------------------------------------------------


def _vm(name: str = "collabchat-1", **more: Any) -> ColabSessionInfo:
    fields = {"endpoint": name, "accelerator": "T4", "variant": "GPU", "machine_shape": "STANDARD"}
    return ColabSessionInfo(name=name, status="IDLE", **(fields | more))


@pytest.fixture
def vms(monkeypatch: pytest.MonkeyPatch) -> list[ColabSessionInfo]:
    running = [_vm()]

    async def list_sessions() -> SimpleNamespace:
        return SimpleNamespace(sessions=running, model_dump=dict)

    monkeypatch.setattr(agent_actions.colab_bridge, "list_sessions", list_sessions)
    return running


async def _submit(**action: Any) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        return await client.post("/api/agents/calls", json={"agent": "Claude", "action": action})


async def test_user_sees_the_code_and_that_it_can_reach_drive(
    vms: list[ColabSessionInfo],
) -> None:
    vms[0] = _vm(drive_mounted=True)
    call = (await _submit(kind="run_code", code="print(1)")).json()
    assert call["status"] == "waiting_approval"
    assert call["detail"] == "print(1)"
    assert "Google Drive" in json.dumps(call["facts"])
    await agents.agent_desk.cancel(call["id"])


async def test_vm_must_be_clear(vms: list[ColabSessionInfo]) -> None:
    vms.append(_vm("collabchat-2"))
    assert "Name the VM" in (await _submit(kind="stop_vm")).json()["detail"]
    vms[:] = [_vm(is_orphan=True)]
    assert "No VM is running" in (await _submit(kind="stop_vm")).json()["detail"]


async def test_file_copies_are_checked_before_the_user_is_asked(
    vms: list[ColabSessionInfo], tmp_path: Path
) -> None:
    (tmp_path / ".ssh").mkdir()
    (tmp_path / ".ssh" / "key").write_text("secret")
    (tmp_path / "link").symlink_to(tmp_path / ".ssh" / "key")
    (tmp_path / "data.csv").write_text("a,b")
    base = {"kind": "copy_file", "direction": "to_vm", "vm_path": "data.csv"}

    async def problem(**change: str) -> str:
        return (await _submit(**(base | change))).json()["detail"]

    assert "Hidden" in await problem(local_path=str(tmp_path / ".ssh" / "key"))
    assert "Hidden" in await problem(local_path=str(tmp_path / "link"))
    assert "full path" in await problem(local_path="data.csv")
    here = str(tmp_path / "data.csv")
    assert "/content" in await problem(local_path=here, vm_path="../etc/passwd")
    assert "exists already" in await problem(local_path=here, direction="from_vm")

    call = (await _submit(**base, local_path=here)).json()
    assert call["status"] == "waiting_approval"
    assert "/content/data.csv" in json.dumps(call["facts"])
    await agents.agent_desk.cancel(call["id"])


# --- Connecting apps ---------------------------------------------------


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(agent_clients.Path, "home", lambda: tmp_path)
    return tmp_path


def test_connecting_keeps_the_rest_of_another_apps_settings(home: Path) -> None:
    real = home / ".gemini" / "config" / "mcp_config.json"
    real.parent.mkdir(parents=True)
    before = {"mcpServers": {"exa": {"env": {"KEY": "x"}}}, "über": [1]}
    real.write_text(json.dumps(before))
    real.chmod(0o600)

    assert agent_clients.set_connected("antigravity", True).state == "connected"
    after = json.loads(real.read_text())
    entry = after["mcpServers"].pop("collabchat")
    assert after == before
    assert entry["args"][-2:] == ["--agent", "Antigravity"]
    assert real.stat().st_mode & 0o777 == 0o600

    assert agent_clients.set_connected("antigravity", False).state == "not_connected"
    assert json.loads(real.read_text()) == before
    assert [p.name for p in real.parent.iterdir()] == [real.name]


def test_unreadable_settings_are_left_alone(home: Path) -> None:
    config = home / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
    config.parent.mkdir(parents=True)
    config.write_text("{ not json")
    with pytest.raises(agent_clients.AgentClientError, match="left alone"):
        agent_clients.set_connected("claude-desktop", True)
    assert config.read_text() == "{ not json"
    apps = {c.id: c for c in agent_clients.describe_setup().clients}
    assert apps["claude-desktop"].problem and not apps["antigravity"].installed


# --- MCP server --------------------------------------------------------


class LocalApp(mcp_server.AppConnection):
    """Reaches the app in this process instead of over the network."""

    async def request(
        self, method: str, path: str, *, body: Any = None, params: Any = None, timeout: float = 60.0
    ) -> Any:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            resp = await client.request(method, path, json=body, params=params)
        if resp.is_error:
            raise mcp_server.ToolError(str(resp.json().get("detail")))
        return resp.json()


async def test_agent_waits_for_approval_and_then_gets_the_output(
    vms: list[ColabSessionInfo], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run_user_code(_vm: str, code: str, _language: str, on_output: Any, **_: Any) -> int:
        on_output(f"ran {code}\n")
        return 3

    monkeypatch.setattr(agent_actions, "run_user_code", run_user_code)
    monkeypatch.setattr(mcp_server, "_WAIT_SEC", 0.05)
    async with Client(mcp_server.create_server(LocalApp("Claude Desktop"))) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
        assert tools["get_status"].annotations.read_only_hint
        assert tools["run_code"].annotations.destructive_hint

        asked = await client.call_tool("run_code", {"code": "x", "reason": "to test"})
        assert not asked.is_error and "Waiting for the user" in asked.content[0].text
        call = agents.agent_desk.list_calls()[0]
        assert (call.agent, call.reason) == ("Claude Desktop", "to test")
        agents.agent_desk.decide(call.id, "allow_once")
        result = await client.call_tool("wait_for_result", {"call_id": call.id})
        assert result.content[0].text == "Exit code 3.\n\nran x"

        await client.call_tool("run_code", {"code": "y", "reason": "again"})
        call = agents.agent_desk.list_calls()[0]
        agents.agent_desk.decide(call.id, "deny")
        refused = await client.call_tool("wait_for_result", {"call_id": call.id})
        assert refused.is_error and "did not allow" in refused.content[0].text


async def test_agent_gets_an_answer_that_stayed_in_the_thinking() -> None:
    class Engine(LocalApp):
        async def request(self, *_: Any, **__: Any) -> Any:
            message = {"content": "", "reasoning_content": "A tiger."}
            return {"choices": [{"message": message, "finish_reason": "stop"}]}

    assert await Engine("Claude Desktop").ask({"messages": []}) == "A tiger."


def test_long_output_keeps_its_end() -> None:
    text = mcp_server.shorten("start" + "x" * 50_000 + "the error")
    assert text.startswith("start") and text.endswith("the error") and len(text) < 21_000
