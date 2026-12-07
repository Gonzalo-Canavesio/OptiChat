from typing import get_args

from litellm import litellm
from litellm.router_utils.reasoning_effort_capability import (
    resolve_supported_reasoning_efforts,
)

from optichat.llm.models import ReasoningEffort

_AGENT_MODES = ("chat", "responses")
_REASONING_EFFORTS: tuple[ReasoningEffort, ...] = get_args(ReasoningEffort)
_DEFAULT_REASONING_EFFORTS: tuple[ReasoningEffort, ...] = ("low", "medium", "high")


def _lookup(model: str) -> tuple[str, dict]:
    """The key `model` is mapped under in LiteLLM's model map and its entry.

    Some providers (e.g. Anthropic) are mapped without the `provider/` prefix our
    ids carry, so the bare name is tried too as long as its provider matches.
    The entry is {} when `model` isn't there.
    """
    if model in litellm.model_cost:
        return model, litellm.model_cost[model]
    provider, _, bare_model = model.partition("/")
    info = litellm.model_cost.get(bare_model, {}) if bare_model else {}
    return bare_model, info if info.get("litellm_provider") == provider else {}


def litellm_model_info(model: str) -> dict:
    """Look `model` up in LiteLLM's model map, or return {} if it isn't there."""
    return _lookup(model)[1]


def litellm_supports_tools(model: str) -> bool:
    """Whether LiteLLM knows `model` as a chat model that accepts tools."""
    info = litellm_model_info(model)
    return info.get("mode") in _AGENT_MODES and bool(
        info.get("supports_function_calling")
    )


def litellm_supports_reasoning(model: str) -> bool:
    """Whether LiteLLM knows `model` as one that reasons before answering."""
    return bool(litellm_model_info(model).get("supports_reasoning")) or bool(
        litellm_reasoning_efforts(model)
    )


def litellm_reasoning_efforts(model: str) -> tuple[ReasoningEffort, ...]:
    """The reasoning efforts LiteLLM knows `model` accepts, in our order.

    Only levels in `ReasoningEffort` are kept, ordered as it declares them.
    Empty when the model doesn't reason or LiteLLM doesn't know it.
    Low, medium and high when LiteLLM knows it reasons but not with which levels.
    """
    key, info = _lookup(model)
    if not info:
        return ()
    # LiteLLM reads the levels a prefixed entry leaves to its bare twin only when
    # the entry carries its own key, which the raw model map entries don't.
    efforts = resolve_supported_reasoning_efforts(
        {**info, "key": key}, deployment_is_mapped=True
    )
    if efforts is None:
        return _DEFAULT_REASONING_EFFORTS
    return tuple(effort for effort in _REASONING_EFFORTS if effort in efforts)


def litellm_accepts_pdf(model: str) -> bool:
    """Whether LiteLLM knows `model` accepts PDF files as input."""
    return bool(litellm_model_info(model).get("supports_pdf_input"))
