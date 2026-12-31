"""Asks Google for a Colab VM.

There are two ways to ask. The one of the colab command line tool needs no setup, but Google's
web server cuts it off after 30 seconds (HTTP 503), and an L4 or better often takes longer. The
VM may then still start, unnoticed and paid. So this module asks once and looks for a late VM,
instead of asking again.

The official Colab API answers with an operation to wait for, so it has no such limit. It needs a
Google Cloud project of the user with that API turned on.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any

import requests
from colab_cli.client import (
    XSSI_PREFIX,
    Accelerator,
    Assignment,
    Client,
    ColabRequestError,
    RuntimeProxyInfo,
    Shape,
    Variant,
)
from colab_cli.utils import get_status_code

from collabchat_backend.errors import ColabBridgeError, GpuUnavailableError
from collabchat_backend.schemas import GpuTier

logger = logging.getLogger(__name__)

API_URL = "https://colaboratory.googleapis.com/v1beta"
# These are the ones that often take longer than 30 seconds.
OFFICIAL_API_GPUS: frozenset[GpuTier] = frozenset({"L4", "G4", "A100", "H100"})

_LATE_VM_SEC = 60.0
_LATE_VM_POLL_SEC = 5.0
# The desktop app gives the backend 180 seconds to quit, and a cancelled request ends within that.
_API_WAIT_SEC = 120.0
_TOO_MANY = "Too many active Colab sessions or capacity limit reached. Stop an unused VM first."


@dataclass(frozen=True)
class NewVm:
    """A VM that Google has just handed out."""

    endpoint: str
    proxy: RuntimeProxyInfo
    shape: Shape


def request_vm(client: Client, gpu: GpuTier, shape: Shape, project: str) -> NewVm:
    """Get a VM, through the official API if `project` is set and the GPU needs it. Blocks."""
    if project and gpu in OFFICIAL_API_GPUS:
        return _OfficialApi(client, project).create(gpu, shape)
    return _request_like_the_cli(client, gpu, shape)


def eligible_gpus(client: Client, project: str) -> list[str]:
    """The GPUs this account may use according to the official API. Starts nothing."""
    specs = _OfficialApi(client, project).specs()
    return sorted({s["accelerator"] for s in specs if s["variant"] == "VARIANT_GPU"})


# --- The way of the colab command line tool ---------------------------------


def _request_like_the_cli(client: Client, gpu: GpuTier, shape: Shape) -> NewVm:
    variant = Variant.DEFAULT if gpu == "CPU" else Variant.GPU
    accelerator = Accelerator.NONE if gpu == "CPU" else Accelerator(gpu)
    notebook = uuid.uuid4()
    spec = (variant, accelerator, shape)
    known = {a.endpoint for a in client.list_assignments()}
    try:
        ticket = client._get_assignment(notebook, *spec)
        if isinstance(ticket, Assignment):
            return NewVm(ticket.endpoint, ticket.runtime_proxy_info, shape)
    except ColabRequestError as exc:
        raise _explain(exc, gpu) from exc

    try:
        made = client._post_assignment(notebook, ticket.token, *spec)
        return NewVm(made.endpoint, made.runtime_proxy_info, shape)
    except ColabRequestError as exc:
        if get_status_code(exc) not in (502, 503, 504) or _is_refusal(exc):
            raise _explain(exc, gpu) from exc
        cause: Exception = exc
    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
        cause = exc

    late = _wait_for_late_vm(client, notebook, spec, known)
    if late is not None:
        return late
    raise GpuUnavailableError(gpu, _cut_off_message(gpu)) from cause


def _wait_for_late_vm(
    client: Client,
    notebook: uuid.UUID,
    spec: tuple[Variant, Accelerator, Shape],
    known: set[str],
) -> NewVm | None:
    """Look whether the VM arrives after Google's web server gave up on the request."""
    deadline = time.monotonic() + _LATE_VM_SEC
    while time.monotonic() < deadline:
        time.sleep(_LATE_VM_POLL_SEC)
        try:
            ticket = client._get_assignment(notebook, *spec)
            if isinstance(ticket, Assignment):
                return NewVm(ticket.endpoint, ticket.runtime_proxy_info, spec[2])
            # The list can show the VM earlier than the request itself does.
            for a in client.list_assignments():
                if a.endpoint not in known and a.accelerator == spec[1]:
                    return NewVm(a.endpoint, a.runtime_proxy_info, a.machine_shape)
        except (ColabRequestError, requests.exceptions.RequestException) as exc:
            logger.warning("Could not check for a late VM: %r", exc)
    return None


def _a(gpu: GpuTier) -> str:
    """The GPU with its article, as in "an L4"."""
    return f"{'an' if gpu in ('L4', 'A100', 'H100') else 'a'} {gpu}"


def _is_refusal(exc: ColabRequestError) -> bool:
    """Whether Google refused the account, which it also reports as HTTP 503, but as JSON."""
    try:
        body = json.loads((exc.response_body or "").removeprefix(XSSI_PREFIX))
    except ValueError:
        return False
    return isinstance(body, dict) and body.get("outcome") == 5


def _explain(exc: ColabRequestError, gpu: GpuTier) -> ColabBridgeError:
    status = get_status_code(exc)
    if _is_refusal(exc):
        return ColabBridgeError(
            "Google refused to give this account a VM. Open https://colab.research.google.com in "
            "your browser to see why, and do not keep trying."
        )
    if status == 412:
        return ColabBridgeError(_TOO_MANY)
    if status == 400 and gpu != "CPU":
        return ColabBridgeError(f"Your Colab plan does not include {_a(gpu)}. Pick another GPU.")
    if status in (502, 503, 504):
        return GpuUnavailableError(gpu, _cut_off_message(gpu))
    return ColabBridgeError(f"Colab allocation failed (HTTP {status}): {exc}")


def _cut_off_message(gpu: GpuTier) -> str:
    message = (
        f"Google did not hand out {_a(gpu)} VM in time. None has started, and it has nothing to "
        "do with the model."
    )
    if gpu in OFFICIAL_API_GPUS:
        message += (
            " This way of asking is cut off after 30 seconds, and a better GPU often takes "
            "longer. The official Colab API waits, once you have set it up in Settings."
        )
    return message


# --- The official API --------------------------------------------------------


class _ApiError(Exception):
    def __init__(self, status: int, error: dict[str, Any]) -> None:
        self.status = status
        self.reasons = {
            d["reason"] for d in error.get("details") or [] if isinstance(d.get("reason"), str)
        }
        self.message = str(error.get("message") or f"HTTP {status}")
        super().__init__(self.message)


class _OfficialApi:
    def __init__(self, client: Client, project: str) -> None:
        self._client = client
        self._project = project

    def _call(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        response = self._client.session.request(
            method,
            f"{API_URL}/{path}",
            headers={"X-Goog-User-Project": self._project},
            timeout=60,
            **kwargs,
        )
        try:
            body = response.json()
        except ValueError:
            body = {}
        if not response.ok:
            raise _ApiError(response.status_code, body.get("error") or {})
        return body

    def specs(self) -> list[dict[str, str]]:
        """The kinds of VM this account may use."""
        try:
            listed = self._call("GET", "runtimespecs").get("runtimeSpecs", [])
        except _ApiError as exc:
            raise self._explain(exc) from exc
        return [s["key"] for s in listed if s.get("eligible")]

    def create(self, gpu: GpuTier, shape: Shape) -> NewVm:
        wanted = "SHAPE_HIGHMEM" if shape == Shape.HIGH_RAM else "SHAPE_STANDARD"
        offers = [s for s in self.specs() if s["accelerator"] == gpu]
        if not offers:
            raise ColabBridgeError(f"Your Colab plan does not include {_a(gpu)}. Pick another GPU.")
        # Some GPUs come in one shape only.
        spec = next((s for s in offers if s["shape"] == wanted), offers[0])
        runtime_id = f"collabchat-{uuid.uuid4().hex[:12]}"
        try:
            return self._create(runtime_id, gpu, spec)
        except BaseException as exc:
            # The VM may exist by now, and would cost units without anybody knowing.
            self._delete(runtime_id)
            if isinstance(exc, _ApiError):
                raise self._explain(exc, gpu) from exc
            raise

    def _create(self, runtime_id: str, gpu: GpuTier, spec: dict[str, str]) -> NewVm:
        operation = self._call(
            "POST",
            "runtimes",
            params={"runtimeId": runtime_id, "requestId": str(uuid.uuid4())},
            json={"runtimeSpec": spec},
        )
        deadline = time.monotonic() + _API_WAIT_SEC
        while not operation.get("done"):
            if time.monotonic() > deadline:
                raise GpuUnavailableError(gpu, _none_free_message(gpu))
            asked = time.monotonic()
            operation = self._call("GET", f"{operation['name']}:wait", params={"timeout": "30s"})
            if not operation.get("done") and time.monotonic() - asked < 5:
                time.sleep(5)
        if operation.get("error"):
            raise _ApiError(200, operation["error"])

        # Everything else in the app names a VM by its endpoint, which only the other list has.
        url = self._call("GET", f"runtimes/{runtime_id}")["connectionInfo"]["url"].rstrip("/")
        for attempt in range(6):
            if attempt:
                time.sleep(3)
            for a in self._client.list_assignments():
                if a.runtime_proxy_info.url.rstrip("/") == url:
                    return NewVm(a.endpoint, a.runtime_proxy_info, a.machine_shape)
        raise ColabBridgeError("The VM started, but Colab does not list it. It was stopped again.")

    def _delete(self, runtime_id: str) -> None:
        try:
            self._call("DELETE", f"runtimes/{runtime_id}", params={"allowMissing": "true"})
        except (_ApiError, requests.exceptions.RequestException) as exc:
            logger.error("Could not make sure that no VM is left behind: %r", exc)

    def _explain(self, exc: _ApiError, gpu: GpuTier | None = None) -> ColabBridgeError:
        if gpu and exc.reasons & {"NO_RUNTIMES"}:
            return GpuUnavailableError(gpu, _none_free_message(gpu))
        if "TOO_MANY_ACTIVE_RUNTIMES" in exc.reasons:
            return ColabBridgeError(_TOO_MANY)
        if "SERVICE_DISABLED" in exc.reasons:
            return ColabBridgeError(
                f"The Colab API is off in the Google Cloud project '{self._project}'. Turn it on "
                "there, wait a few minutes, and try again."
            )
        if "ACCESS_TOKEN_SCOPE_INSUFFICIENT" in exc.reasons:
            return ColabBridgeError(
                "Your sign-in does not cover the Colab API. Sign in again in Settings and allow "
                "every permission."
            )
        if "USER_PROJECT_DENIED" in exc.reasons or exc.status in (403, 404):
            return ColabBridgeError(
                f"Your Google account cannot use the Google Cloud project '{self._project}'. "
                "Check that Settings has its ID, which can differ from its name. "
                f"Google said: {exc.message}"
            )
        return ColabBridgeError(f"The Colab API answered: {exc.message}")


def _none_free_message(gpu: GpuTier) -> str:
    return (
        f"Google has no {gpu} free right now. None has started, and it has nothing to do with "
        "the model. Try again later or choose another GPU."
    )
