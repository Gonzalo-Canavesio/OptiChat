import pytest

from optichat.llm.providers.anthropic import Anthropic
from optichat.llm.providers.base import Provider
from optichat.llm.providers.deepseek import DeepSeek
from optichat.llm.providers.openai import OpenAI
from tests.llm.providers.helpers import listing

API_KEY_PROVIDERS = [
    pytest.param(provider_class, name, id=name)
    for provider_class, name in [
        (OpenAI, "OpenAI"),
        (Anthropic, "Anthropic"),
        (DeepSeek, "DeepSeek"),
    ]
]

pytestmark = pytest.mark.parametrize(("provider_class", "name"), API_KEY_PROVIDERS)


def test_the_provider_is_named_and_requires_an_api_key(
    provider_class: type[Provider], name: str
):
    assert provider_class.name == name
    assert provider_class.api_key_required is True


def test_listing_without_an_api_key_fails_before_any_request(
    server, provider_class: type[Provider], name: str
):
    server.response = listing("some-model")

    with pytest.raises(
        ValueError, match=f"{name} needs an API key to list its models."
    ):
        provider_class().list_models(server.client, None)

    assert server.requests == []
