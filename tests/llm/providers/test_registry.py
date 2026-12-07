import json

import httpx
import pytest

from optichat.llm.providers import registry
from optichat.llm.providers.base import (
    APIKeyRejectedError,
    Provider,
    ProviderModel,
    ProviderUnavailableError,
    ProviderVerificationError,
)
from optichat.llm.providers.registry import (
    PROVIDERS,
    VERIFICATION_TIMEOUT_SECONDS,
    fetch_provider_models,
    get_available_provider_names,
    get_provider,
)

MODELS_URL = "https://fake.test/models"


class FakeProvider(Provider):
    """Lists the models found under "data" at MODELS_URL, or raises `error`.

    It never checks the response status itself, so any 4xx/5xx error comes from
    the registry.
    """

    name = "Fake"
    api_key_required = False

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.seen_clients: list[httpx.Client] = []
        self.seen_keys: list[str | None] = []

    def list_models(
        self, http: httpx.Client, api_key: str | None
    ) -> list[ProviderModel]:
        self.seen_clients.append(http)
        self.seen_keys.append(api_key)
        if self.error is not None:
            raise self.error
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        response = http.get(MODELS_URL, headers=headers)
        return [
            ProviderModel(item["id"], item["tools"]) for item in response.json()["data"]
        ]

    def accepts_pdf(self, model: str) -> bool:
        return False


@pytest.fixture
def fake(monkeypatch) -> FakeProvider:
    provider = FakeProvider()
    monkeypatch.setattr(registry, "PROVIDERS", [provider])
    return provider


def answering(response: httpx.Response) -> httpx.MockTransport:
    return httpx.MockTransport(lambda request: response)


def no_models() -> httpx.Response:
    return httpx.Response(200, json={"data": []})


def assert_unavailable(error: ProviderUnavailableError, status_code: int) -> None:
    """The provider could not tell whether the key works: it is not rejected."""
    assert not isinstance(error, APIKeyRejectedError)
    assert str(error) == (
        f"Fake answered with status {status_code}. Please try again later."
    )


def failing_with(error: Exception) -> httpx.MockTransport:
    def handle(request: httpx.Request) -> httpx.Response:
        raise error

    return httpx.MockTransport(handle)


def test_available_provider_names_follow_the_registry_order():
    assert get_available_provider_names() == [
        "OpenAI",
        "Anthropic",
        "DeepSeek",
        "Ollama (Local)",
    ]


def test_every_registered_entry_is_a_provider_instance():
    assert all(isinstance(provider, Provider) for provider in PROVIDERS)


def test_available_provider_names_reflect_a_changed_registry(fake):
    assert get_available_provider_names() == ["Fake"]


@pytest.mark.parametrize("provider", PROVIDERS, ids=lambda p: p.name)
def test_get_provider_returns_the_registered_instance(provider):
    assert get_provider(provider.name) is provider


def test_get_provider_rejects_an_unknown_name():
    with pytest.raises(ValueError, match=r"^Unknown LLM provider 'Nope'\.$"):
        get_provider("Nope")


def test_get_provider_matches_names_exactly():
    with pytest.raises(ValueError, match="Unknown LLM provider 'openai'."):
        get_provider("openai")


def test_fetch_returns_the_models_sorted_by_id(fake):
    body = {"data": [{"id": "b", "tools": True}, {"id": "a", "tools": False}]}

    models = fetch_provider_models(
        "Fake", "k", transport=answering(httpx.Response(200, json=body))
    )

    assert models == [ProviderModel("a", False), ProviderModel("b", True)]


def test_fetch_returns_an_empty_list_when_there_are_no_models(fake):
    models = fetch_provider_models("Fake", None, transport=answering(no_models()))

    assert models == []


def test_fetch_hands_the_key_to_the_provider_and_sends_through_the_transport(fake):
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return no_models()

    fetch_provider_models("Fake", "secret", transport=httpx.MockTransport(handle))

    assert fake.seen_keys == ["secret"]
    assert [str(request.url) for request in requests] == [MODELS_URL]
    assert requests[0].headers["Authorization"] == "Bearer secret"


def test_fetch_uses_the_verification_timeout(fake):
    fetch_provider_models("Fake", None, transport=answering(no_models()))

    assert fake.seen_clients[0].timeout == httpx.Timeout(VERIFICATION_TIMEOUT_SECONDS)


def test_fetch_closes_the_http_client(fake):
    fetch_provider_models("Fake", None, transport=answering(no_models()))

    assert fake.seen_clients[0].is_closed


def test_fetch_rejects_an_unknown_provider_before_any_request():
    def handle(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request should be sent")

    with pytest.raises(ValueError, match="Unknown LLM provider 'Nope'."):
        fetch_provider_models("Nope", "k", transport=httpx.MockTransport(handle))


@pytest.mark.parametrize("status_code", [401, 403])
def test_a_refused_key_is_reported_as_rejected(fake, status_code):
    with pytest.raises(
        APIKeyRejectedError, match=r"^Fake rejected the API key\.$"
    ) as excinfo:
        fetch_provider_models(
            "Fake", "k", transport=answering(httpx.Response(status_code))
        )

    assert isinstance(excinfo.value.__cause__, httpx.HTTPStatusError)


@pytest.mark.parametrize("api_key", [None, ""])
@pytest.mark.parametrize("status_code", [401, 403])
def test_a_refusal_without_a_key_means_unavailable(fake, api_key, status_code):
    with pytest.raises(ProviderUnavailableError) as excinfo:
        fetch_provider_models(
            "Fake", api_key, transport=answering(httpx.Response(status_code))
        )

    assert_unavailable(excinfo.value, status_code)


@pytest.mark.parametrize("status_code", [400, 404, 429, 500, 503])
def test_other_bad_statuses_mean_unavailable(fake, status_code):
    with pytest.raises(ProviderUnavailableError) as excinfo:
        fetch_provider_models(
            "Fake", "k", transport=answering(httpx.Response(status_code))
        )

    assert_unavailable(excinfo.value, status_code)
    assert isinstance(excinfo.value.__cause__, httpx.HTTPStatusError)


@pytest.mark.parametrize("status_code", [301, 302, 307, 308])
def test_a_redirect_is_not_followed_and_means_unavailable(fake, status_code):
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            status_code, headers={"Location": "https://elsewhere.test/models"}
        )

    with pytest.raises(ProviderUnavailableError) as excinfo:
        fetch_provider_models("Fake", "k", transport=httpx.MockTransport(handle))

    assert_unavailable(excinfo.value, status_code)
    assert [str(request.url) for request in requests] == [MODELS_URL]


@pytest.mark.parametrize(
    "error",
    [
        httpx.ConnectError("refused"),
        httpx.ReadTimeout("slow"),
        httpx.RemoteProtocolError("broken"),
    ],
    ids=type,
)
def test_network_errors_mean_the_provider_could_not_be_reached(fake, error):
    with pytest.raises(
        ProviderUnavailableError, match=r"^Could not reach Fake\.$"
    ) as excinfo:
        fetch_provider_models("Fake", "k", transport=failing_with(error))

    assert excinfo.value.__cause__ is error


SECRET = "sk-secret-123"


@pytest.mark.parametrize("status_code", [401, 500])
def test_status_error_messages_never_leak_the_api_key(fake, status_code):
    response = httpx.Response(status_code, text=f"bad key {SECRET}")

    with pytest.raises(ProviderVerificationError) as excinfo:
        fetch_provider_models("Fake", SECRET, transport=answering(response))

    assert SECRET not in str(excinfo.value)


def test_network_error_messages_never_leak_the_api_key(fake):
    error = httpx.ConnectError(f"failed for {SECRET}")

    with pytest.raises(ProviderUnavailableError) as excinfo:
        fetch_provider_models("Fake", SECRET, transport=failing_with(error))

    assert SECRET not in str(excinfo.value)


def test_a_body_that_is_not_json_means_unavailable(fake):
    with pytest.raises(
        ProviderUnavailableError, match=r"^Fake returned an unexpected answer\.$"
    ) as excinfo:
        fetch_provider_models(
            "Fake", "k", transport=answering(httpx.Response(200, text="<html>"))
        )

    assert isinstance(excinfo.value.__cause__, json.JSONDecodeError)


@pytest.mark.parametrize(
    "error",
    [
        KeyError("data"),
        TypeError("bad type"),
        AttributeError("bad attribute"),
    ],
    ids=type,
)
def test_parsing_errors_raised_by_a_provider_mean_unavailable(monkeypatch, error):
    monkeypatch.setattr(registry, "PROVIDERS", [FakeProvider(error)])

    with pytest.raises(
        ProviderUnavailableError, match="Fake returned an unexpected answer."
    ) as excinfo:
        fetch_provider_models("Fake", "k", transport=failing_with(AssertionError()))

    assert excinfo.value.__cause__ is error


def test_other_provider_errors_are_not_hidden(monkeypatch):
    error = RuntimeError("bug in the provider")
    monkeypatch.setattr(registry, "PROVIDERS", [FakeProvider(error)])

    with pytest.raises(RuntimeError, match="bug in the provider"):
        fetch_provider_models("Fake", "k", transport=failing_with(AssertionError()))
