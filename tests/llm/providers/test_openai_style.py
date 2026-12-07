import pytest

from optichat.llm.providers.base import ProviderModel
from optichat.llm.providers.openai_style import (
    bearer_auth_headers,
    list_openai_style_models,
)
from tests.llm.providers.helpers import listing

URL = "https://api.example.com/v1/models"

MODEL_COST = {
    "gpt-tools": {
        "litellm_provider": "openai",
        "mode": "chat",
        "supports_function_calling": True,
    },
    "gpt-reasoner": {
        "litellm_provider": "openai",
        "mode": "chat",
        "supports_function_calling": True,
        "supports_reasoning": True,
        "reasoning_effort_levels": ["low", "high"],
    },
    "text-embedding": {"litellm_provider": "openai", "mode": "embedding"},
    "deepseek/deepseek-chat": {
        "litellm_provider": "deepseek",
        "mode": "chat",
        "supports_function_calling": True,
    },
}

pytestmark = pytest.mark.usefixtures("known_models")


def test_bearer_auth_headers_send_the_key_as_a_bearer_token():
    assert bearer_auth_headers("sk-123") == {"Authorization": "Bearer sk-123"}


@pytest.mark.parametrize("api_key", [None, ""])
def test_listing_without_an_api_key_fails_before_any_request(server, api_key):
    server.response = listing("gpt-tools")

    with pytest.raises(ValueError, match="Acme needs an API key to list its models."):
        list_openai_style_models(
            server.client, "Acme", URL, api_key, bearer_auth_headers
        )

    assert server.requests == []


def test_listing_gets_the_url_with_the_provider_auth_headers(server):
    server.response = listing()
    seen_keys = []

    def auth_headers(api_key):
        seen_keys.append(api_key)
        return {"x-api-key": api_key}

    list_openai_style_models(server.client, "Acme", URL, "sk-123", auth_headers)

    assert seen_keys == ["sk-123"]
    assert len(server.requests) == 1
    assert server.requests[0].method == "GET"
    assert str(server.requests[0].url) == URL
    assert server.requests[0].headers["x-api-key"] == "sk-123"


def test_every_listed_model_is_returned_in_order_with_its_litellm_capabilities(
    server,
):
    server.response = listing(
        "gpt-reasoner", "text-embedding", "brand-new", "gpt-tools"
    )

    models = list_openai_style_models(
        server.client, "Acme", URL, "sk-123", bearer_auth_headers
    )

    assert models == [
        ProviderModel("gpt-reasoner", True, ("low", "high")),
        ProviderModel("text-embedding", False, ()),
        ProviderModel("brand-new", False, ()),
        ProviderModel("gpt-tools", True, ()),
    ]


def test_an_empty_listing_returns_no_models(server):
    server.response = listing()

    models = list_openai_style_models(
        server.client, "Acme", URL, "sk-123", bearer_auth_headers
    )

    assert models == []


def test_the_litellm_prefix_is_added_to_each_id_and_used_for_the_lookup(server):
    server.response = listing("deepseek-chat", "deepseek-unknown")

    models = list_openai_style_models(
        server.client,
        "DeepSeek",
        URL,
        "sk-123",
        bearer_auth_headers,
        litellm_prefix="deepseek/",
    )

    assert models == [
        ProviderModel("deepseek/deepseek-chat", True, ()),
        ProviderModel("deepseek/deepseek-unknown", False, ()),
    ]
