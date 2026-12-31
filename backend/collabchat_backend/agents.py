"""Lets AI agents use Colab through this app, asking the user before anything that matters."""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from collabchat_backend.db import db
from collabchat_backend.event_bus import event_bus, utc_now_iso
from collabchat_backend.schemas import AgentCall, AgentDecision, AgentFact, AgentPermission

logger = logging.getLogger(__name__)

_APPROVAL_TIMEOUT_SEC = 600.0
_KEEP_CALLS = 60
_MAX_OUTPUT_CHARS = 200_000
_OPEN = ("waiting_approval", "running")


class AgentError(Exception):
    """A request that cannot be carried out; the message is meant for the agent."""


@dataclass(frozen=True)
class Action:
    """Something an agent asked for, checked and described, but not done yet."""

    permission: AgentPermission
    title: str
    # Does the work and returns a result for the agent.
    run: Callable[[AgentCall], Awaitable[str]]
    facts: list[AgentFact] = field(default_factory=list)
    # Code or text the user should read before allowing it.
    detail: str | None = None


class AgentDesk:
    """Holds agents' requests until the user decides, then runs them."""

    def __init__(self) -> None:
        self._calls: OrderedDict[str, AgentCall] = OrderedDict()
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._decisions: dict[str, asyncio.Future[AgentDecision]] = {}
        # What the user allowed until the app quits.
        self._granted: set[tuple[str, AgentPermission]] = set()

    def list_calls(self) -> list[AgentCall]:
        """Newest first."""
        return list(reversed(self._calls.values()))

    def get(self, call_id: str) -> AgentCall:
        call = self._calls.get(call_id)
        if call is None:
            raise AgentError(f"There is no request '{call_id}'. CollabChat may have restarted.")
        return call

    async def submit(self, agent: str, action: Action, reason: str | None = None) -> AgentCall:
        """Register a request and start it, or put it before the user first."""
        call = AgentCall(
            id=uuid.uuid4().hex[:10],
            agent=agent,
            permission=action.permission,
            title=action.title,
            reason=reason,
            facts=action.facts,
            detail=action.detail,
            status="running",
            created_at=utc_now_iso(),
        )
        app_settings = await db.get_settings()
        always = app_settings.agent_permissions.get(action.permission) == "allow"
        if not always and (agent, action.permission) not in self._granted:
            call.status = "waiting_approval"
            self._decisions[call.id] = asyncio.get_running_loop().create_future()
        self._calls[call.id] = call
        self._forget_old()
        self._publish(call)
        self._tasks[call.id] = asyncio.create_task(self._carry_out(call, action))
        return call

    async def wait(self, call_id: str, timeout_sec: float) -> AgentCall:
        """Return the request once it has finished, or as it is when the time is up."""
        call = self.get(call_id)
        if task := self._tasks.get(call_id):
            await asyncio.wait({task}, timeout=timeout_sec)
        return call

    def decide(self, call_id: str, decision: AgentDecision) -> AgentCall:
        """Apply the user's answer to a waiting request."""
        call = self.get(call_id)
        future = self._decisions.get(call_id)
        if future is None or future.done():
            raise AgentError("This request is no longer waiting for an answer.")
        future.set_result(decision)
        if decision == "allow_session":
            self._granted.add((call.agent, call.permission))
            # The same question may already be waiting a second time.
            for other_id, other in self._decisions.items():
                waiting = self._calls[other_id]
                same = (waiting.agent, waiting.permission) == (call.agent, call.permission)
                if same and not other.done():
                    other.set_result("allow_once")
        return call

    async def cancel(self, call_id: str) -> AgentCall:
        """Stop a request, whether it waits or runs."""
        call = self.get(call_id)
        task = self._tasks.get(call_id)
        if task is not None and not task.done():
            task.cancel()
            await asyncio.wait({task})
            if call.status in _OPEN:
                # The task never got its first turn, so it could not record this itself.
                self._tasks.pop(call_id, None)
                self._decisions.pop(call_id, None)
                self._finish(call, "cancelled", "Cancelled.")
        return call

    async def cancel_all(self) -> None:
        await asyncio.gather(*(self.cancel(call_id) for call_id in list(self._tasks)))

    def add_output(self, call: AgentCall, text: str) -> None:
        """Append program output, dropping the middle of very long output."""
        call.output += text
        if len(call.output) > _MAX_OUTPUT_CHARS:
            half = _MAX_OUTPUT_CHARS // 2
            call.output = f"{call.output[:half]}\n[...]\n{call.output[-half + 100 :]}"
        self._publish(call)

    async def _carry_out(self, call: AgentCall, action: Action) -> None:
        try:
            if call.status == "waiting_approval" and not await self._approved(call):
                return
            self._finish(call, "done", await action.run(call))
        except asyncio.CancelledError:
            # Not raised again: only `cancel` cancels this task, and it wants the end state.
            self._finish(call, "cancelled", "Cancelled.")
        except Exception as exc:
            logger.warning("Request of %s failed: %s", call.agent, exc)
            self._finish(call, "failed", str(exc) or type(exc).__name__)
        finally:
            self._tasks.pop(call.id, None)

    async def _approved(self, call: AgentCall) -> bool:
        try:
            decision = await asyncio.wait_for(self._decisions[call.id], _APPROVAL_TIMEOUT_SEC)
        except TimeoutError:
            self._finish(call, "denied", "The user did not answer in time.")
            return False
        finally:
            self._decisions.pop(call.id, None)
        if decision == "deny":
            self._finish(call, "denied", "The user did not allow this.")
            return False
        call.status = "running"
        self._publish(call)
        return True

    def _finish(self, call: AgentCall, status: str, result: str) -> None:
        call.status = status  # type: ignore[assignment]
        call.result = result
        call.finished_at = utc_now_iso()
        level = "warn" if status == "failed" else "info"
        event_bus.add_log(level, "agent", f"{call.agent}: {call.title} ({status})")
        self._publish(call)

    def _forget_old(self) -> None:
        for call_id, call in list(self._calls.items()):
            if len(self._calls) <= _KEEP_CALLS:
                return
            if call.status not in _OPEN:
                del self._calls[call_id]

    @staticmethod
    def _publish(call: AgentCall) -> None:
        # The window shows only the end of the output; the agent fetches all of it.
        event_bus.publish(
            "agent_call", call.model_copy(update={"output": call.output[-4000:]}).model_dump()
        )


agent_desk = AgentDesk()
