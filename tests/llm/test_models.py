from typing import Any

import pytest
from pydantic import ValidationError

from optichat.llm.models import AgentConfig, LLMCredential, ProfileConfig
from tests.llm.helpers import AGENT_FIELDS, make_agent, make_profile

LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def test_a_credential_label_defaults_to_none():
    credential = LLMCredential(provider="OpenAI", api_key="sk-1")

    assert credential.label is None


def test_a_credential_accepts_no_api_key_for_providers_that_need_none():
    credential = LLMCredential(label="Local", provider="Ollama", api_key=None)

    assert credential.api_key is None


@pytest.mark.parametrize("missing", ["provider", "api_key"])
def test_a_credential_requires_its_provider_and_api_key(missing: str):
    fields = {"label": "Mine", "provider": "OpenAI", "api_key": "sk-1"}
    del fields[missing]

    with pytest.raises(ValidationError, match=missing):
        LLMCredential(**fields)


def test_a_credential_rejects_no_provider():
    with pytest.raises(ValidationError, match="provider"):
        LLMCredential(label="Mine", provider=None, api_key="sk-1")  # pyright: ignore[reportArgumentType]


def test_an_agent_max_tokens_and_reasoning_effort_default_to_none():
    agent = make_agent()

    assert agent.max_tokens is None
    assert agent.reasoning_effort is None


@pytest.mark.parametrize("missing", ["credential_label", "llm_model"])
def test_an_agent_requires_its_credential_label_and_llm_model(missing: str):
    fields: dict[str, Any] = {"credential_label": "Mine", "llm_model": "m"}
    del fields[missing]

    with pytest.raises(ValidationError, match=missing):
        AgentConfig(**fields)


def test_an_agent_accepts_a_max_tokens_of_one():
    assert make_agent(max_tokens=1).max_tokens == 1


@pytest.mark.parametrize("max_tokens", [0, -1])
def test_an_agent_rejects_a_max_tokens_below_one(max_tokens: int):
    with pytest.raises(ValidationError, match="max_tokens"):
        make_agent(max_tokens=max_tokens)


@pytest.mark.parametrize("effort", [*LEVELS, None])
def test_an_agent_accepts_every_reasoning_effort_level_or_none(effort: str | None):
    assert make_agent(reasoning_effort=effort).reasoning_effort == effort


def test_an_agent_rejects_an_unknown_reasoning_effort():
    with pytest.raises(ValidationError, match="reasoning_effort"):
        make_agent(reasoning_effort="extreme")


def test_an_agent_with_a_credential_and_a_model_is_enabled():
    assert make_agent().enabled is True


@pytest.mark.parametrize(
    "overrides",
    [
        {"credential_label": None},
        {"credential_label": ""},
        {"llm_model": None},
        {"llm_model": ""},
        {"credential_label": None, "llm_model": None},
    ],
)
def test_an_agent_without_a_credential_or_a_model_is_disabled(
    overrides: dict[str, Any],
):
    assert make_agent(**overrides).enabled is False


@pytest.mark.parametrize("missing", ["label", *AGENT_FIELDS])
def test_a_profile_requires_its_label_and_every_agent(missing: str):
    fields: dict[str, Any] = {
        "label": "Profile",
        **{k: make_agent() for k in AGENT_FIELDS},
    }
    del fields[missing]

    with pytest.raises(ValidationError, match=missing):
        ProfileConfig(**fields)


def test_a_profile_rejects_no_label():
    with pytest.raises(ValidationError, match="label"):
        make_profile(label=None)


def test_a_profile_with_every_agent_enabled_is_enabled():
    assert make_profile().enabled is True


@pytest.mark.parametrize("disabled", AGENT_FIELDS)
def test_a_profile_with_any_agent_disabled_is_disabled(disabled: str):
    profile = make_profile(**{disabled: make_agent(llm_model=None)})

    assert profile.enabled is False
