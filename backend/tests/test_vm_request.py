"""Asking Google for a VM: one request, no unnoticed VM, and the official API."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from colab_cli.client import Accelerator, Assignment, ColabRequestError, RuntimeProxyInfo, Shape

from collabchat_backend import vm_request
from collabchat_backend.errors import ColabBridgeError, GpuUnavailableError
from collabchat_backend.vm_request import eligible_gpus, request_vm

PROJECT = "my-project-1"


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Time that passes only while the code sleeps."""
    now = SimpleNamespace(t=0.0)
    fake = SimpleNamespace(
        monotonic=lambda: now.t, sleep=lambda sec: setattr(now, "t", now.t + sec)
    )
    monkeypatch.setattr(vm_request, "time", fake)
    return now


def _proxy(name: str) -> RuntimeProxyInfo:
    return RuntimeProxyInfo(token="t", tokenExpiresInSeconds=3600, url=f"https://{name}.example/")


def _listed(name: str, gpu: str = "A100") -> SimpleNamespace:
    return SimpleNamespace(
        endpoint=name,
        accelerator=Accelerator(gpu),
        machine_shape=Shape.STANDARD,
        runtime_proxy_info=_proxy(name),
    )


def _failure(status: int, body: str = "<html>") -> ColabRequestError:
    return ColabRequestError("failed", None, SimpleNamespace(status_code=status), body)


class TunnelClient:
    """Stands in for colab_cli's client. `late` appears once the request has failed."""

    def __init__(self, error: Exception | None, late: str = "", others: int = 0) -> None:
        self.error, self.late = error, late
        self.posts = 0
        self.shapes: list[Shape] = []
        self.vms = [_listed(f"old-{i}") for i in range(others)]

    def _get_assignment(self, _nb: Any, _variant: Any, _acc: Any, shape: Shape) -> Any:
        self.shapes.append(shape)
        if self.posts and self.late == "request":
            return Assignment(endpoint="late", runtimeProxyInfo=_proxy("late"))
        return SimpleNamespace(token="xsrf")

    def _post_assignment(self, *_: Any) -> Any:
        self.posts += 1
        if self.error:
            raise self.error
        return SimpleNamespace(endpoint="new", runtime_proxy_info=_proxy("new"))

    def list_assignments(self) -> list[Any]:
        if self.posts and self.late in ("A100", "T4"):
            return [*self.vms, _listed("late", self.late)]
        return self.vms


def test_vm_is_requested_once() -> None:
    client = TunnelClient(None)
    assert request_vm(client, "T4", Shape.STANDARD, PROJECT).endpoint == "new"
    assert client.posts == 1


@pytest.mark.parametrize("late", ["request", "A100"])
@pytest.mark.parametrize("status", [502, 503, 504])
def test_vm_that_arrives_after_the_cut_off_is_used(status: int, late: str) -> None:
    client = TunnelClient(_failure(status), late=late, others=1)
    assert request_vm(client, "A100", Shape.STANDARD, "").endpoint == "late"
    assert client.posts == 1


@pytest.mark.parametrize("late", ["", "T4"])
def test_a_vm_of_another_kind_or_from_before_is_left_alone(
    late: str, clock: SimpleNamespace
) -> None:
    client = TunnelClient(_failure(503), late=late, others=1)
    with pytest.raises(GpuUnavailableError, match="official Colab API") as caught:
        request_vm(client, "A100", Shape.STANDARD, "")
    assert caught.value.gpu == "A100"
    assert client.posts == 1
    assert clock.t >= 60


@pytest.mark.parametrize(
    ("error", "text"),
    [
        (_failure(503, ")]}'\n" + '{"outcome": 5}'), "do not keep trying"),
        (_failure(412), "Stop an unused VM"),
        (_failure(400), "plan does not include"),
    ],
)
def test_a_refusal_is_not_taken_for_a_full_house(
    error: Exception, text: str, clock: SimpleNamespace
) -> None:
    with pytest.raises(ColabBridgeError, match=text) as caught:
        request_vm(TunnelClient(error), "A100", Shape.STANDARD, "")
    assert not isinstance(caught.value, GpuUnavailableError)
    assert clock.t == 0


# --- The official API --------------------------------------------------------


def _reply(status: int, body: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(ok=status < 400, status_code=status, json=lambda: body)


def _error(reason: str, code: int = 9) -> dict[str, Any]:
    return {"code": code, "message": "no", "details": [{"@type": "x"}, {"reason": reason}]}


def _spec(gpu: str, shape: str = "SHAPE_STANDARD", eligible: bool = True) -> dict[str, Any]:
    key = {"variant": "VARIANT_GPU", "accelerator": gpu, "shape": shape}
    return {"key": key, "eligible": eligible}


class ApiClient:
    """Answers like colaboratory.googleapis.com, with an operation that needs two waits."""

    def __init__(self, result: dict[str, Any], specs_reply: Any = None, listed: bool = True):
        self.session = self
        self.result = result
        self.specs_reply = specs_reply or _reply(
            200,
            {
                "runtimeSpecs": [
                    _spec("A100"),
                    _spec("A100", "SHAPE_HIGHMEM"),
                    _spec("L4", "SHAPE_HIGHMEM"),
                    _spec("H100", eligible=False),
                ]
            },
        )
        self.listed = listed
        self.calls: list[str] = []
        self.waits = 0
        self.body: dict[str, Any] = {}

    def request(self, method: str, url: str, headers: dict[str, str], **kwargs: Any) -> Any:
        assert headers == {"X-Goog-User-Project": PROJECT}
        path = url.removeprefix(vm_request.API_URL + "/")
        self.calls.append(f"{method} {path.split('/')[0]}")
        if path == "runtimespecs":
            return self.specs_reply
        if method == "POST":
            self.body = kwargs["json"]
            return _reply(200, {"name": "operations/1"})
        if path.endswith(":wait"):
            self.waits += 1
            done = {"name": "operations/1", "done": True, **self.result}
            return _reply(200, done if self.waits > 1 else {"name": "operations/1"})
        if method == "GET":
            return _reply(200, {"connectionInfo": {"url": "https://vm.example"}})
        return _reply(200, {})

    def list_assignments(self) -> list[Any]:
        return [_listed("vm")] if self.listed else [_listed("other")]


def test_official_api_waits_for_the_vm() -> None:
    client = ApiClient({"response": {}})
    assert request_vm(client, "A100", Shape.STANDARD, PROJECT).endpoint == "vm"
    assert client.waits == 2
    assert client.body["runtimeSpec"]["shape"] == "SHAPE_STANDARD"
    assert not any(c.startswith("DELETE") for c in client.calls)


@pytest.mark.parametrize(("gpu", "asked"), [("A100", Shape.HIGH_RAM), ("L4", Shape.STANDARD)])
def test_official_api_asks_for_a_shape_that_exists(gpu: Any, asked: Shape) -> None:
    client = ApiClient({"response": {}})
    request_vm(client, gpu, asked, PROJECT)
    assert client.body["runtimeSpec"]["shape"] == "SHAPE_HIGHMEM"


@pytest.mark.parametrize(
    ("reason", "kind", "text"),
    [
        ("NO_RUNTIMES", GpuUnavailableError, "no A100 free"),
        ("TOO_MANY_ACTIVE_RUNTIMES", ColabBridgeError, "Stop an unused VM"),
    ],
)
def test_official_api_failure_leaves_no_vm(reason: str, kind: type, text: str) -> None:
    client = ApiClient({"error": _error(reason)})
    with pytest.raises(kind, match=text):
        request_vm(client, "A100", Shape.STANDARD, PROJECT)
    assert client.calls[-1] == "DELETE runtimes"
    assert client.calls.count("POST runtimes") == 1


def test_official_api_gives_up_in_time_to_quit(clock: SimpleNamespace) -> None:
    client = ApiClient({})
    client.waits = -10_000
    with pytest.raises(GpuUnavailableError):
        request_vm(client, "A100", Shape.STANDARD, PROJECT)
    assert clock.t < 150
    assert client.calls[-1] == "DELETE runtimes"


def test_official_api_vm_that_cannot_be_found_is_stopped() -> None:
    client = ApiClient({"response": {}}, listed=False)
    with pytest.raises(ColabBridgeError, match="stopped again"):
        request_vm(client, "A100", Shape.STANDARD, PROJECT)
    assert client.calls[-1] == "DELETE runtimes"


def test_official_api_starts_nothing_outside_the_plan() -> None:
    client = ApiClient({})
    with pytest.raises(ColabBridgeError, match="does not include an H100"):
        request_vm(client, "H100", Shape.STANDARD, PROJECT)
    assert client.calls == ["GET runtimespecs"]
    assert eligible_gpus(client, PROJECT) == ["A100", "L4"]


@pytest.mark.parametrize(
    ("reason", "text"),
    [
        ("SERVICE_DISABLED", "is off in the Google Cloud project 'my-project-1'"),
        ("USER_PROJECT_DENIED", "cannot use the Google Cloud project"),
        ("ACCESS_TOKEN_SCOPE_INSUFFICIENT", "Sign in again"),
    ],
)
def test_project_problems_are_explained(reason: str, text: str) -> None:
    client = ApiClient({}, specs_reply=_reply(403, {"error": _error(reason)}))
    with pytest.raises(ColabBridgeError, match=text):
        eligible_gpus(client, PROJECT)
