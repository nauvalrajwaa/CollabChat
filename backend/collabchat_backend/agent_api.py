"""Routes for agents' requests, the user's answers, and connecting agents to the app."""

from __future__ import annotations

import httpx
from fastapi import APIRouter, HTTPException, Query

from collabchat_backend.agent_actions import prepare
from collabchat_backend.agent_clients import AgentClientError, describe_setup, set_connected
from collabchat_backend.agents import AgentError, agent_desk
from collabchat_backend.schemas import (
    AgentAnswer,
    AgentCall,
    AgentClient,
    AgentRequest,
    AgentSetup,
)

router = APIRouter(prefix="/api/agents")


@router.get("/calls", response_model=list[AgentCall])
async def list_calls() -> list[AgentCall]:
    return agent_desk.list_calls()


@router.post("/calls", response_model=AgentCall)
async def submit_call(req: AgentRequest) -> AgentCall:
    try:
        action = await prepare(req)
    except AgentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        raise HTTPException(status_code=400, detail=f"Hugging Face answered {status}.") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail="Hugging Face did not answer.") from exc
    return await agent_desk.submit(req.agent, action, req.reason)


@router.get("/calls/{call_id}", response_model=AgentCall)
async def get_call(call_id: str, wait: float = Query(default=0, ge=0, le=300)) -> AgentCall:
    try:
        return await agent_desk.wait(call_id, wait)
    except AgentError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/calls/{call_id}/decision", response_model=AgentCall)
async def decide_call(call_id: str, req: AgentAnswer) -> AgentCall:
    try:
        return agent_desk.decide(call_id, req.decision)
    except AgentError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/calls/{call_id}/cancel", response_model=AgentCall)
async def cancel_call(call_id: str) -> AgentCall:
    try:
        return await agent_desk.cancel(call_id)
    except AgentError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/setup", response_model=AgentSetup)
async def setup() -> AgentSetup:
    return describe_setup()


@router.put("/clients/{client_id}", response_model=AgentClient)
async def connect_client(client_id: str) -> AgentClient:
    return _change_client(client_id, connected=True)


@router.delete("/clients/{client_id}", response_model=AgentClient)
async def disconnect_client(client_id: str) -> AgentClient:
    return _change_client(client_id, connected=False)


def _change_client(client_id: str, *, connected: bool) -> AgentClient:
    try:
        return set_connected(client_id, connected)
    except AgentClientError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
