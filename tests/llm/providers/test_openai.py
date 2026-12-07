import pytest

from optichat.llm.providers.base import ProviderModel
from optichat.llm.providers.openai import OpenAI
from tests.llm.providers.helpers import listing

URL = "https://api.openai.com/v1/models"

# LiteLLM maps OpenAI models under their bare names, without "openai/".
MODEL_COST = {
    "gpt-tools": {
        "litellm_provider": "openai",
        "mode": "chat",
        "supports_function_calling": True,
        "supports_pdf_input": True,
    },
    "gpt-reasoner": {
        "litellm_provider": "openai",
        "mode": "responses",
        "supports_function_calling": True,
        "supports_reasoning": True,
        "reasoning_effort_levels": ["low", "high"],
    },
    "gpt-no-pdf": {
        "litellm_provider": "openai",
        "mode": "chat",
        "supports_function_calling": True,
        "supports_pdf_input": False,
    },
    "gpt-elsewhere": {
        "litellm_provider": "azure",
        "mode": "chat",
        "supports_function_calling": True,
        "supports_pdf_input": True,
        "supports_reasoning": True,
    },
}

pytestmark = pytest.mark.usefixtures("known_models")


def test_listing_gets_the_models_endpoint_with_a_bearer_token(server):
    server.response = listing()

    OpenAI().list_models(server.client, "sk-oa-123")

    assert len(server.requests) == 1
    request = server.requests[0]
    assert request.method == "GET"
    assert str(request.url) == URL
    assert request.headers["authorization"] == "Bearer sk-oa-123"


def test_listed_models_keep_their_bare_ids_and_litellm_capabilities(server):
    server.response = listing("gpt-reasoner", "gpt-tools", "gpt-brand-new")

    models = OpenAI().list_models(server.client, "sk-oa-123")

    assert models == [
        ProviderModel("gpt-reasoner", True, ("low", "high")),
        ProviderModel("gpt-tools", True, ()),
        ProviderModel("gpt-brand-new", False, ()),
    ]


def test_a_listed_model_mapped_under_another_provider_has_no_capabilities(server):
    server.response = listing("gpt-elsewhere")

    models = OpenAI().list_models(server.client, "sk-oa-123")

    assert models == [ProviderModel("gpt-elsewhere", False, ())]


@pytest.mark.parametrize(
    ("model", "accepts"),
    [
        ("gpt-tools", True),
        ("gpt-no-pdf", False),
        ("gpt-brand-new", False),
        ("gpt-elsewhere", False),
    ],
)
def test_accepts_pdf_follows_the_litellm_model_map(model, accepts):
    assert OpenAI().accepts_pdf(model) is accepts


def test_a_model_that_does_not_reason_runs_on_the_responses_api_alone():
    assert OpenAI().litellm_params("gpt-tools", None) == {
        "model": "openai/responses/gpt-tools"
    }


def test_an_unknown_model_without_an_effort_is_not_asked_for_a_summary():
    assert OpenAI().litellm_params("gpt-brand-new", None) == {
        "model": "openai/responses/gpt-brand-new"
    }


def test_a_model_mapped_under_another_provider_is_not_asked_for_a_summary():
    assert OpenAI().litellm_params("gpt-elsewhere", None) == {
        "model": "openai/responses/gpt-elsewhere"
    }


def test_a_reasoning_model_without_an_effort_is_asked_only_for_a_summary():
    assert OpenAI().litellm_params("gpt-reasoner", None) == {
        "model": "openai/responses/gpt-reasoner",
        "reasoning_effort": {"summary": "auto"},
    }


@pytest.mark.parametrize("effort", ["none", "low", "high", "max"])
def test_a_reasoning_model_with_an_effort_is_asked_for_it_and_a_summary(effort):
    assert OpenAI().litellm_params("gpt-reasoner", effort) == {
        "model": "openai/responses/gpt-reasoner",
        "reasoning_effort": {"effort": effort, "summary": "auto"},
    }


def test_an_effort_set_on_a_model_litellm_does_not_know_reasons_is_still_sent():
    assert OpenAI().litellm_params("gpt-tools", "medium") == {
        "model": "openai/responses/gpt-tools",
        "reasoning_effort": {"effort": "medium", "summary": "auto"},
    }
