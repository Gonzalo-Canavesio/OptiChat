import pytest

from optichat.llm.providers.base import ProviderModel
from optichat.llm.providers.deepseek import DeepSeek
from tests.llm.providers.helpers import listing

URL = "https://api.deepseek.com/models"

# LiteLLM maps DeepSeek models with their "deepseek/" prefix.
MODEL_COST = {
    "deepseek/deepseek-chat": {
        "litellm_provider": "deepseek",
        "mode": "chat",
        "supports_function_calling": True,
        "supports_pdf_input": False,
    },
    "deepseek/deepseek-reasoner": {
        "litellm_provider": "deepseek",
        "mode": "chat",
        "supports_function_calling": True,
        "supports_reasoning": True,
        "reasoning_effort_levels": ["low", "high"],
    },
    "deepseek/deepseek-reads-pdf": {
        "litellm_provider": "deepseek",
        "mode": "chat",
        "supports_function_calling": True,
        "supports_pdf_input": True,
    },
}

pytestmark = pytest.mark.usefixtures("known_models")


def test_listing_gets_the_models_endpoint_with_a_bearer_token(server):
    server.response = listing()

    DeepSeek().list_models(server.client, "sk-ds-123")

    assert len(server.requests) == 1
    request = server.requests[0]
    assert request.method == "GET"
    assert str(request.url) == URL
    assert request.headers["authorization"] == "Bearer sk-ds-123"


def test_listed_models_are_prefixed_and_carry_their_litellm_capabilities(server):
    server.response = listing("deepseek-reasoner", "deepseek-chat", "deepseek-new")

    models = DeepSeek().list_models(server.client, "sk-ds-123")

    assert models == [
        ProviderModel("deepseek/deepseek-reasoner", True, ("low", "high")),
        ProviderModel("deepseek/deepseek-chat", True, ()),
        ProviderModel("deepseek/deepseek-new", False, ()),
    ]


@pytest.mark.parametrize(
    ("model", "accepts"),
    [
        ("deepseek/deepseek-reads-pdf", True),
        ("deepseek/deepseek-chat", False),
    ],
)
def test_accepts_pdf_follows_the_litellm_model_map(model, accepts):
    assert DeepSeek().accepts_pdf(model) is accepts
