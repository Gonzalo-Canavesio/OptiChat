import pytest

from optichat.llm.providers.anthropic import Anthropic
from optichat.llm.providers.base import ProviderModel
from tests.llm.providers.helpers import listing

URL = "https://api.anthropic.com/v1/models?limit=1000"

# LiteLLM maps Anthropic models under their bare names, without "anthropic/".
MODEL_COST = {
    "claude-tools": {
        "litellm_provider": "anthropic",
        "mode": "chat",
        "supports_function_calling": True,
        "supports_pdf_input": True,
    },
    "claude-reasoner": {
        "litellm_provider": "anthropic",
        "mode": "chat",
        "supports_function_calling": True,
        "supports_reasoning": True,
        "reasoning_effort_levels": ["low", "high"],
    },
    "claude-no-pdf": {
        "litellm_provider": "anthropic",
        "mode": "chat",
        "supports_function_calling": True,
        "supports_pdf_input": False,
    },
    "claude-elsewhere": {
        "litellm_provider": "bedrock",
        "mode": "chat",
        "supports_function_calling": True,
        "supports_pdf_input": True,
    },
}

pytestmark = pytest.mark.usefixtures("known_models")


def test_listing_gets_the_models_endpoint_with_anthropic_auth_headers(server):
    server.response = listing(kind_field="type")

    Anthropic().list_models(server.client, "sk-ant-123")

    assert len(server.requests) == 1
    request = server.requests[0]
    assert request.method == "GET"
    assert str(request.url) == URL
    assert request.headers["x-api-key"] == "sk-ant-123"
    assert request.headers["anthropic-version"] == "2023-06-01"
    assert "authorization" not in request.headers


def test_listed_models_are_prefixed_and_carry_their_litellm_capabilities(server):
    server.response = listing(
        "claude-reasoner",
        "claude-tools",
        "claude-elsewhere",
        "claude-brand-new",
        kind_field="type",
    )

    models = Anthropic().list_models(server.client, "sk-ant-123")

    assert models == [
        ProviderModel("anthropic/claude-reasoner", True, ("low", "high")),
        ProviderModel("anthropic/claude-tools", True, ()),
        ProviderModel("anthropic/claude-elsewhere", False, ()),
        ProviderModel("anthropic/claude-brand-new", False, ()),
    ]


@pytest.mark.parametrize(
    ("model", "accepts"),
    [
        ("anthropic/claude-tools", True),
        ("anthropic/claude-no-pdf", False),
    ],
)
def test_accepts_pdf_follows_the_litellm_model_map(model, accepts):
    assert Anthropic().accepts_pdf(model) is accepts
