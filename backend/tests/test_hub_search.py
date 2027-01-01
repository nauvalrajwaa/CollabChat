"""The Discover categories, and how models that create images are told from those that chat."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from collabchat_backend import hf_hub as hub_module
from collabchat_backend.hf_hub import hf_hub

THINKS = "{% if enable_thinking %}<think>{% endif %}{{ tools }}"


def listing(repo_id: str, pipeline: str | None = None, template: str | None = None) -> dict:
    """One model as Hugging Face lists it; without a template it is not a language model."""
    gguf = {"context_length": 32768, "chat_template": template} if template else {}
    return {"id": repo_id, "pipeline_tag": pipeline, "tags": ["gguf"], "gguf": gguf}


MODELS = [
    listing("unsloth/FLUX.2-klein-9B-GGUF", "image-to-image"),
    listing("leejet/Z-Image-Turbo-GGUF", "text-to-image"),
    listing("unsloth/flux-3-image-klein-pup-GGUF", "image-text-to-text", THINKS),
    listing("unsloth/Qwen3.5-9B-GGUF", "image-text-to-text", THINKS),
    listing("unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF", "text-generation", "{{ tools }}"),
    listing("unsloth/Qwen3-4B-Instruct-2507-GGUF", None, "{{ tools }}{{ '<think>' }}"),
    listing("unsloth/DeepSeek-R1-Distill-Qwen-7B-GGUF", None, "{{ messages }}"),
    listing("someone/image-encoder-GGUF", "text-generation", "{{ messages }}"),
    listing("someone/speech-GGUF", "text-to-speech"),
]


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> list[httpx.QueryParams]:
    """Answers every search with MODELS, and keeps what was asked."""
    requests: list[httpx.QueryParams] = []

    def reply(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.params)
        return httpx.Response(200, json=MODELS)

    async def no_headers() -> dict[str, str]:
        return {}

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        hub_module.httpx,
        "AsyncClient",
        lambda **kw: real_client(transport=httpx.MockTransport(reply), **kw),
    )
    monkeypatch.setattr(hf_hub, "auth_headers", no_headers)
    return requests


async def names(**search: Any) -> list[str]:
    return [m.name.removesuffix("-GGUF") for m in await hf_hub.search_models(**search)]


@pytest.mark.parametrize(
    ("category", "expected"),
    [
        ("tools", ["Qwen3.5-9B", "Qwen3-Coder-30B-A3B-Instruct", "Qwen3-4B-Instruct-2507"]),
        ("reasoning", ["Qwen3.5-9B", "DeepSeek-R1-Distill-Qwen-7B"]),
        ("coding", ["Qwen3-Coder-30B-A3B-Instruct"]),
    ],
)
async def test_category_holds_only_models_that_can_do_it(
    asked: list[httpx.QueryParams], category: str, expected: list[str]
) -> None:
    assert await names(filter_tag=category, image_models=True) == expected
    assert asked[0]["author"] == "unsloth"
    assert asked[0].get("search") == ("coder" if category == "coding" else None)
    await names(q="qwen", filter_tag=category)
    assert asked[1]["search"] == "qwen" and "author" not in asked[1]


async def test_search_by_name_shows_image_models_and_says_what_they_are(
    asked: list[httpx.QueryParams],
) -> None:
    found = {m.name: m for m in await hf_hub.search_models(q="klein", image_models=True)}
    assert found["FLUX.2-klein-9B-GGUF"].creates_images
    assert found["Z-Image-Turbo-GGUF"].creates_images
    helper = found["flux-3-image-klein-pup-GGUF"]
    assert helper.image_note and not helper.creates_images
    reader = found["Qwen3.5-9B-GGUF"]
    assert reader.supports_vision and not reader.creates_images and not reader.image_note
    assert "speech-GGUF" not in found


async def test_image_models_stay_out_unless_asked_for(asked: list[httpx.QueryParams]) -> None:
    # Agents look for a model to load, and the start page is for chat models.
    for search in ({"q": "klein"}, {"image_models": True}):
        assert not {"FLUX.2-klein-9B", "Z-Image-Turbo"} & set(await names(**search))
