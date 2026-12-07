import dataclasses

import httpx
import pytest

from optichat.llm.providers.base import (
    APIKeyRejectedError,
    Provider,
    ProviderModel,
    ProviderUnavailableError,
    ProviderVerificationError,
)


class _Minimal(Provider):
    name = "Minimal"
    api_key_required = False

    def list_models(
        self, http: httpx.Client, api_key: str | None
    ) -> list[ProviderModel]:
        return []

    def accepts_pdf(self, model: str) -> bool:
        return False


@pytest.mark.parametrize("error", [APIKeyRejectedError, ProviderUnavailableError])
def test_verification_errors_share_a_base_class(error):
    assert issubclass(error, ProviderVerificationError)


def test_a_provider_model_supports_no_reasoning_efforts_by_default():
    model = ProviderModel(id="m", supports_tools=True)

    assert model.reasoning_efforts == ()


def test_a_provider_model_is_immutable():
    model = ProviderModel(id="m", supports_tools=True)

    with pytest.raises(dataclasses.FrozenInstanceError):
        model.id = "other"  # type: ignore[misc]


@pytest.mark.parametrize("missing", ["list_models", "accepts_pdf"])
def test_a_provider_must_implement_every_abstract_method(missing):
    methods = {
        name: getattr(_Minimal, name)
        for name in ("list_models", "accepts_pdf")
        if name != missing
    }
    incomplete = type("Incomplete", (Provider,), methods)

    with pytest.raises(TypeError, match=missing):
        incomplete()


def test_litellm_params_pass_only_the_model_without_an_effort():
    assert _Minimal().litellm_params("minimal/m", None) == {"model": "minimal/m"}


@pytest.mark.parametrize(
    "effort", ["none", "minimal", "low", "medium", "high", "xhigh", "max"]
)
def test_litellm_params_pass_the_effort_through_unchanged(effort):
    assert _Minimal().litellm_params("minimal/m", effort) == {
        "model": "minimal/m",
        "reasoning_effort": effort,
    }
