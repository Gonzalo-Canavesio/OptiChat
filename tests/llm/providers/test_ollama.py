import json

import httpx
import pytest

from optichat.llm.providers.base import ProviderModel
from optichat.llm.providers.litellm_map import (
    litellm_accepts_pdf,
    litellm_supports_reasoning,
)
from optichat.llm.providers.ollama import Ollama

TAGS_URL = "http://localhost:11434/api/tags"
SHOW_URL = "http://localhost:11434/api/show"

# LiteLLM maps Ollama models with their "ollama_chat/" prefix.
MODEL_COST = {
    "ollama_chat/llama-known:latest": {
        "litellm_provider": "ollama_chat",
        "mode": "chat",
        "supports_function_calling": True,
        "supports_pdf_input": True,
    },
    "ollama_chat/llama-thinks:latest": {
        "litellm_provider": "ollama_chat",
        "mode": "chat",
        "supports_function_calling": True,
        "supports_reasoning": True,
    },
    "ollama_chat/llama-no-tools:latest": {
        "litellm_provider": "ollama_chat",
        "mode": "chat",
        "supports_function_calling": False,
    },
}

pytestmark = pytest.mark.usefixtures("known_models")


class FakeOllama:
    """An Ollama server with the models in `show`: /api/tags lists them in that
    order and /api/show answers each with its entry. It keeps the requests it
    received in `requests`."""

    def __init__(self, show: dict[str, dict]) -> None:
        self.show = show
        self.requests: list[httpx.Request] = []
        self.client = httpx.Client(transport=httpx.MockTransport(self._handle))

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.method == "GET" and request.url.path == "/api/tags":
            models = [{"name": name} for name in self.show]
            return httpx.Response(200, json={"models": models})
        if request.method == "POST" and request.url.path == "/api/show":
            return httpx.Response(200, json=self.show[shown_model(request)])
        return httpx.Response(404)


def shown_model(request: httpx.Request) -> str:
    return json.loads(request.content)["model"]


def list_models(show: dict[str, dict]) -> tuple[list[ProviderModel], FakeOllama]:
    server = FakeOllama(show)
    with server.client:
        return Ollama().list_models(server.client, None), server


def test_ollama_is_named_and_needs_no_api_key():
    assert Ollama.name == "Ollama (Local)"
    assert Ollama.api_key_required is False


def test_listing_gets_the_local_tags_then_shows_each_model_without_auth():
    _, server = list_models(
        {
            "qwen3:8b": {"capabilities": ["completion"]},
            "gemma3:4b": {"capabilities": ["completion"]},
        }
    )

    assert [(r.method, str(r.url)) for r in server.requests] == [
        ("GET", TAGS_URL),
        ("POST", SHOW_URL),
        ("POST", SHOW_URL),
    ]
    assert [shown_model(r) for r in server.requests[1:]] == ["qwen3:8b", "gemma3:4b"]
    assert all("authorization" not in r.headers for r in server.requests)


def test_listing_ignores_an_api_key_it_is_given():
    server = FakeOllama({"qwen3:8b": {"capabilities": ["completion"]}})

    with server.client:
        models = Ollama().list_models(server.client, "unused-key")

    assert models == [ProviderModel("ollama_chat/qwen3:8b", False, ())]
    assert all("authorization" not in r.headers for r in server.requests)


def test_a_server_without_models_lists_none():
    models, server = list_models({})

    assert models == []
    assert [str(r.url) for r in server.requests] == [TAGS_URL]


def test_listed_models_keep_the_server_order_and_get_the_ollama_chat_prefix():
    models, _ = list_models(
        {
            "qwen3:8b": {"capabilities": ["completion", "tools"]},
            "gemma3:4b": {"capabilities": ["completion", "vision"]},
            "nomic-embed-text:latest": {"capabilities": ["embedding"]},
        }
    )

    assert models == [
        ProviderModel("ollama_chat/qwen3:8b", True, ()),
        ProviderModel("ollama_chat/gemma3:4b", False, ()),
        ProviderModel("ollama_chat/nomic-embed-text:latest", False, ()),
    ]


def test_reported_capabilities_win_over_the_litellm_model_map():
    models, _ = list_models(
        {
            "llama-known:latest": {"capabilities": ["completion"]},
            "llama-no-tools:latest": {"capabilities": ["completion", "tools"]},
        }
    )

    assert models == [
        ProviderModel("ollama_chat/llama-known:latest", False, ()),
        ProviderModel("ollama_chat/llama-no-tools:latest", True, ()),
    ]


def test_an_empty_capability_list_still_wins_over_the_litellm_model_map():
    models, _ = list_models({"llama-known:latest": {"capabilities": []}})

    assert models == [ProviderModel("ollama_chat/llama-known:latest", False, ())]


@pytest.mark.parametrize(
    "show", [{}, {"capabilities": None}, {"capabilities": "tools"}]
)
def test_a_model_without_a_capability_list_takes_its_tools_from_litellm(show):
    models, _ = list_models(
        {
            "llama-known:latest": show,
            "llama-no-tools:latest": show,
            "brand-new:latest": show,
        }
    )

    # Without capabilities Ollama can't say whether a model thinks: no efforts.
    assert models == [
        ProviderModel("ollama_chat/llama-known:latest", True, ()),
        ProviderModel("ollama_chat/llama-no-tools:latest", False, ()),
        ProviderModel("ollama_chat/brand-new:latest", False, ()),
    ]


@pytest.mark.parametrize(
    "show", [{}, {"capabilities": None}, {"capabilities": "thinking"}]
)
def test_a_model_without_a_capability_list_takes_no_efforts_from_litellm(show):
    assert litellm_supports_reasoning("ollama_chat/llama-thinks:latest")

    models, _ = list_models({"llama-thinks:latest": show})

    assert models == [ProviderModel("ollama_chat/llama-thinks:latest", True, ())]


def test_a_gpt_oss_model_that_thinks_is_offered_low_medium_and_high():
    models, _ = list_models(
        {"gpt-oss:20b": {"capabilities": ["completion", "tools", "thinking"]}}
    )

    assert models == [
        ProviderModel("ollama_chat/gpt-oss:20b", True, ("low", "medium", "high"))
    ]


def test_any_other_model_that_thinks_is_offered_none_and_high():
    models, _ = list_models(
        {
            "qwen3:8b": {"capabilities": ["completion", "tools", "thinking"]},
            "deepseek-r1:8b": {"capabilities": ["completion", "thinking"]},
        }
    )

    assert models == [
        ProviderModel("ollama_chat/qwen3:8b", True, ("none", "high")),
        ProviderModel("ollama_chat/deepseek-r1:8b", False, ("none", "high")),
    ]


def test_a_gpt_oss_model_that_does_not_report_thinking_is_offered_no_effort():
    models, _ = list_models({"gpt-oss:20b": {"capabilities": ["completion", "tools"]}})

    assert models == [ProviderModel("ollama_chat/gpt-oss:20b", True, ())]


def test_only_a_name_starting_with_gpt_oss_gets_the_gpt_oss_efforts():
    models, _ = list_models(
        {"my-gpt-oss:20b": {"capabilities": ["completion", "thinking"]}}
    )

    assert models == [
        ProviderModel("ollama_chat/my-gpt-oss:20b", False, ("none", "high"))
    ]


def test_ollama_never_accepts_pdf_even_when_litellm_says_the_model_does():
    assert litellm_accepts_pdf("ollama_chat/llama-known:latest")

    assert Ollama().accepts_pdf("ollama_chat/llama-known:latest") is False
