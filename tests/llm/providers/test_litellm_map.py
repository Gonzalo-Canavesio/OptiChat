import pytest

from optichat.llm.providers import litellm_map
from optichat.llm.providers.litellm_map import (
    litellm_accepts_pdf,
    litellm_model_info,
    litellm_reasoning_efforts,
    litellm_supports_reasoning,
    litellm_supports_tools,
)

MODEL_COST = {
    "gpt-chat": {
        "litellm_provider": "openai",
        "mode": "chat",
        "supports_function_calling": True,
    },
    "gpt-responses": {
        "litellm_provider": "openai",
        "mode": "responses",
        "supports_function_calling": True,
    },
    "gpt-no-tools": {
        "litellm_provider": "openai",
        "mode": "chat",
        "supports_function_calling": False,
    },
    "gpt-tools-unset": {"litellm_provider": "openai", "mode": "chat"},
    "text-embedding": {
        "litellm_provider": "openai",
        "mode": "embedding",
        "supports_function_calling": True,
    },
    "whisper": {"litellm_provider": "openai", "mode": "audio_transcription"},
    # Mapped without the provider prefix our ids carry.
    "claude-x": {
        "litellm_provider": "anthropic",
        "mode": "chat",
        "supports_function_calling": True,
        "supports_pdf_input": True,
    },
    # Mapped with the provider prefix.
    "deepseek/deepseek-chat": {
        "litellm_provider": "deepseek",
        "mode": "chat",
        "supports_function_calling": True,
        "supports_pdf_input": False,
    },
    # Both spellings mapped: the prefixed one must win.
    "mistral/twin": {
        "litellm_provider": "mistral",
        "mode": "chat",
        "supports_function_calling": True,
    },
    "twin": {
        "litellm_provider": "mistral",
        "mode": "embedding",
        "supports_function_calling": False,
    },
    # Reasoning models.
    "gpt-levels": {
        "litellm_provider": "openai",
        "mode": "responses",
        "supports_reasoning": True,
        "reasoning_effort_levels": ["high", "minimal", "low", "medium"],
    },
    "gpt-thinks": {
        "litellm_provider": "openai",
        "mode": "chat",
        "supports_reasoning": True,
    },
    # Says nothing about reasoning, but its per-level flags show it reasons.
    "gpt-flags-only": {
        "litellm_provider": "openai",
        "mode": "chat",
        "supports_minimal_reasoning_effort": False,
    },
    "gpt-refuses-reasoning": {
        "litellm_provider": "openai",
        "mode": "chat",
        "supports_reasoning": False,
        "reasoning_effort_levels": ["low", "high"],
    },
    "gpt-no-levels": {
        "litellm_provider": "openai",
        "mode": "chat",
        "supports_reasoning": True,
        "reasoning_effort_levels": [],
    },
    "claude-thinks": {
        "litellm_provider": "anthropic",
        "mode": "chat",
        "supports_reasoning": True,
    },
    "deepseek/deepseek-reasoner": {
        "litellm_provider": "deepseek",
        "mode": "chat",
        "supports_reasoning": True,
        "reasoning_effort_levels": ["max", "none", "xhigh"],
    },
    # The prefixed entry only says it reasons; its levels live on the bare twin.
    "acme/reasoner-twin": {
        "litellm_provider": "acme",
        "mode": "chat",
        "supports_reasoning": True,
    },
    "reasoner-twin": {
        "litellm_provider": "openai",
        "mode": "chat",
        "supports_reasoning": True,
        "reasoning_effort_levels": ["high", "low"],
    },
}


pytestmark = pytest.mark.usefixtures("known_models")


def test_an_id_mapped_as_is_returns_its_entry():
    assert litellm_model_info("gpt-chat") is MODEL_COST["gpt-chat"]


def test_a_prefixed_id_matches_its_prefixed_entry():
    assert (
        litellm_model_info("deepseek/deepseek-chat")
        is MODEL_COST["deepseek/deepseek-chat"]
    )


def test_a_prefixed_id_falls_back_to_the_bare_entry_of_its_provider():
    assert litellm_model_info("anthropic/claude-x") is MODEL_COST["claude-x"]


def test_the_prefixed_entry_wins_over_the_bare_one():
    assert litellm_model_info("mistral/twin") is MODEL_COST["mistral/twin"]


def test_a_bare_entry_of_another_provider_does_not_match():
    assert litellm_model_info("deepseek/gpt-chat") == {}


@pytest.mark.parametrize(
    "model",
    ["brand-new-model", "anthropic/brand-new-model", "anthropic/", "/claude-x", ""],
)
def test_models_unknown_to_litellm_have_no_info(model):
    assert litellm_model_info(model) == {}


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("gpt-chat", True),
        ("gpt-responses", True),
        ("anthropic/claude-x", True),
        ("deepseek/deepseek-chat", True),
        ("mistral/twin", True),
        ("gpt-no-tools", False),
        ("gpt-tools-unset", False),
        ("text-embedding", False),
        ("whisper", False),
        ("deepseek/gpt-chat", False),
        ("brand-new-model", False),
    ],
)
def test_only_chat_models_that_accept_tools_support_them(model, expected):
    assert litellm_supports_tools(model) is expected


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("gpt-levels", True),
        ("gpt-thinks", True),
        ("anthropic/claude-thinks", True),
        ("deepseek/deepseek-reasoner", True),
        ("gpt-flags-only", True),
        ("gpt-no-levels", True),
        ("gpt-refuses-reasoning", False),
        ("gpt-chat", False),
        ("brand-new-model", False),
    ],
)
def test_reasoning_support_comes_from_litellm(model, expected):
    assert litellm_supports_reasoning(model) is expected


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("gpt-levels", ("minimal", "low", "medium", "high")),
        ("deepseek/deepseek-reasoner", ("none", "xhigh", "max")),
        ("acme/reasoner-twin", ("low", "high")),
        ("gpt-flags-only", ("none", "low", "medium", "high")),
        ("gpt-thinks", ("low", "medium", "high")),
        ("anthropic/claude-thinks", ("low", "medium", "high")),
        ("gpt-no-levels", ()),
        ("gpt-refuses-reasoning", ()),
        ("gpt-chat", ()),
        ("brand-new-model", ()),
    ],
    ids=[
        "declared levels",
        "declared levels on a prefixed entry",
        "prefixed entry, levels on its bare twin",
        "per-level flags, reasoning unstated",
        "reasons, levels unknown",
        "bare entry, levels unknown",
        "declares no level",
        "explicitly does not reason",
        "does not say it reasons",
        "unknown to litellm",
    ],
)
def test_reasoning_efforts_come_from_litellm(model, expected):
    assert litellm_reasoning_efforts(model) == expected


def test_reasoning_efforts_litellm_knows_but_we_do_not_are_dropped(monkeypatch):
    # LiteLLM's levels match ours today, so fake one it might add tomorrow.
    monkeypatch.setattr(
        litellm_map,
        "resolve_supported_reasoning_efforts",
        lambda info, deployment_is_mapped: ("high", "turbo", "low"),
    )

    assert litellm_reasoning_efforts("gpt-levels") == ("low", "high")


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("anthropic/claude-x", True),
        ("deepseek/deepseek-chat", False),
        ("gpt-chat", False),
        ("deepseek/claude-x", False),
        ("brand-new-model", False),
    ],
)
def test_pdf_support_comes_from_litellm(model, expected):
    assert litellm_accepts_pdf(model) is expected
