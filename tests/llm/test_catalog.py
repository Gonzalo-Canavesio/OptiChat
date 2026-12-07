from collections.abc import Iterator

import pytest

from optichat.llm import catalog
from optichat.llm.catalog import accepts_pdf, fetch_agent_models, reasoning_efforts
from optichat.llm.models import LLMCredential
from optichat.llm.providers.base import (
    APIKeyRejectedError,
    ProviderModel,
    ProviderUnavailableError,
)

OPENAI = LLMCredential(label="Work", provider="OpenAI", api_key="sk-1")
OLLAMA = LLMCredential(label="Local", provider="Ollama (Local)", api_key=None)


class FakeFetch:
    """Stands in for `fetch_provider_models`: returns `models`, or raises `error`
    when set, and keeps the (provider, api_key) of every call in `calls`."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []
        self.models: list[ProviderModel] = []
        self.error: Exception | None = None

    def __call__(self, provider: str, api_key: str | None) -> list[ProviderModel]:
        self.calls.append((provider, api_key))
        if self.error is not None:
            raise self.error
        return self.models


@pytest.fixture(autouse=True)
def clear_model_cache() -> Iterator[None]:
    catalog._cached_models.cache_clear()
    yield
    catalog._cached_models.cache_clear()


@pytest.fixture
def fetch(monkeypatch) -> FakeFetch:
    fake = FakeFetch()
    monkeypatch.setattr(catalog, "fetch_provider_models", fake)
    return fake


class FakeProvider:
    """Accepts PDF files only for the models in `pdf_models`, and keeps the models
    it was asked about in `asked`."""

    def __init__(self, pdf_models: set[str]) -> None:
        self.pdf_models = pdf_models
        self.asked: list[str] = []

    def accepts_pdf(self, model: str) -> bool:
        self.asked.append(model)
        return model in self.pdf_models


def test_agent_models_are_fetched_with_the_credential_provider_and_key(fetch):
    fetch.models = [ProviderModel("gpt-x", supports_tools=True)]

    assert fetch_agent_models(OPENAI) == ["gpt-x"]
    assert fetch.calls == [("OpenAI", "sk-1")]


def test_agent_models_are_fetched_without_a_key_for_keyless_credentials(fetch):
    fetch.models = [ProviderModel("ollama_chat/qwen3:8b", supports_tools=True)]

    assert fetch_agent_models(OLLAMA) == ["ollama_chat/qwen3:8b"]
    assert fetch.calls == [("Ollama (Local)", None)]


def test_only_models_that_accept_tools_are_listed_in_provider_order(fetch):
    fetch.models = [
        ProviderModel("a-tools", supports_tools=True),
        ProviderModel("b-no-tools", supports_tools=False),
        ProviderModel("c-tools", supports_tools=True),
        ProviderModel("d-no-tools", supports_tools=False),
    ]

    assert fetch_agent_models(OPENAI) == ["a-tools", "c-tools"]


def test_no_agent_models_when_none_accept_tools(fetch):
    fetch.models = [ProviderModel("m", supports_tools=False)]

    assert fetch_agent_models(OPENAI) == []


def test_repeated_calls_with_the_same_provider_and_key_reuse_the_list(fetch):
    fetch.models = [ProviderModel("m", supports_tools=True)]

    fetch_agent_models(OPENAI)
    fetch_agent_models(OPENAI.model_copy(update={"label": "Other label"}))

    assert fetch.calls == [("OpenAI", "sk-1")]


def test_a_different_key_fetches_its_own_list(fetch):
    fetch.models = [ProviderModel("m", supports_tools=True)]

    fetch_agent_models(OPENAI)
    fetch_agent_models(OPENAI.model_copy(update={"api_key": "sk-2"}))

    assert fetch.calls == [("OpenAI", "sk-1"), ("OpenAI", "sk-2")]


def test_a_different_provider_with_the_same_key_fetches_its_own_list(fetch):
    fetch.models = [ProviderModel("m", supports_tools=True)]

    fetch_agent_models(OPENAI)
    fetch_agent_models(OPENAI.model_copy(update={"provider": "Anthropic"}))

    assert fetch.calls == [("OpenAI", "sk-1"), ("Anthropic", "sk-1")]


@pytest.mark.parametrize(
    "error",
    [APIKeyRejectedError("rejected"), ProviderUnavailableError("unreachable")],
)
def test_an_unverifiable_credential_raises(fetch, error):
    fetch.error = error

    with pytest.raises(type(error), match=str(error)):
        fetch_agent_models(OPENAI)


def test_a_failed_fetch_is_retried_and_its_success_cached(fetch):
    fetch.error = ProviderUnavailableError("unreachable")
    with pytest.raises(ProviderUnavailableError):
        fetch_agent_models(OPENAI)

    fetch.error = None
    fetch.models = [ProviderModel("m", supports_tools=True)]

    assert fetch_agent_models(OPENAI) == ["m"]
    assert fetch_agent_models(OPENAI) == ["m"]
    assert len(fetch.calls) == 2


def test_reasoning_efforts_come_from_the_listed_model(fetch):
    fetch.models = [
        ProviderModel("plain", supports_tools=True),
        ProviderModel(
            "reasoner", supports_tools=True, reasoning_efforts=("low", "high")
        ),
    ]

    assert reasoning_efforts(OPENAI, "reasoner") == ("low", "high")
    assert fetch.calls == [("OpenAI", "sk-1")]


def test_a_listed_model_without_efforts_has_none(fetch):
    fetch.models = [ProviderModel("plain", supports_tools=True)]

    assert reasoning_efforts(OPENAI, "plain") == ()


def test_reasoning_efforts_include_models_that_do_not_accept_tools(fetch):
    fetch.models = [
        ProviderModel("no-tools", supports_tools=False, reasoning_efforts=("medium",))
    ]

    assert reasoning_efforts(OPENAI, "no-tools") == ("medium",)


def test_a_model_not_listed_has_no_reasoning_efforts(fetch):
    fetch.models = [
        ProviderModel("other", supports_tools=True, reasoning_efforts=("low",))
    ]

    assert reasoning_efforts(OPENAI, "missing") == ()


@pytest.mark.parametrize(
    "error",
    [APIKeyRejectedError("rejected"), ProviderUnavailableError("unreachable")],
)
def test_an_unverifiable_credential_has_no_reasoning_efforts(fetch, error):
    fetch.error = error

    assert reasoning_efforts(OPENAI, "reasoner") == ()


def test_reasoning_efforts_let_errors_other_than_verification_ones_through(fetch):
    fetch.error = ValueError("Unknown LLM provider 'Nope'.")

    with pytest.raises(ValueError, match="Unknown LLM provider 'Nope'."):
        reasoning_efforts(OPENAI, "reasoner")


def test_reasoning_efforts_reuse_the_list_fetched_for_the_agent_models(fetch):
    fetch.models = [
        ProviderModel("reasoner", supports_tools=True, reasoning_efforts=("high",))
    ]

    fetch_agent_models(OPENAI)

    assert reasoning_efforts(OPENAI, "reasoner") == ("high",)
    assert fetch.calls == [("OpenAI", "sk-1")]


@pytest.mark.parametrize(("model", "expected"), [("pdf-model", True), ("text", False)])
def test_accepts_pdf_asks_the_credential_provider_about_the_model(
    monkeypatch, model, expected
):
    provider = FakeProvider(pdf_models={"pdf-model"})
    asked_names = []

    def get_provider(name: str) -> FakeProvider:
        asked_names.append(name)
        return provider

    monkeypatch.setattr(catalog, "get_provider", get_provider)

    assert accepts_pdf(OPENAI, model) is expected
    assert asked_names == ["OpenAI"]
    assert provider.asked == [model]


def test_accepts_pdf_does_not_fetch_the_model_list(monkeypatch, fetch):
    monkeypatch.setattr(catalog, "get_provider", lambda name: FakeProvider(set()))

    accepts_pdf(OPENAI, "m")

    assert fetch.calls == []
