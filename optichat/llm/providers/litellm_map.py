from typing import get_args

from litellm import litellm
from litellm.router_utils.reasoning_effort_capability import (
    resolve_supported_reasoning_efforts,
)

from optichat.llm.models import ReasoningEffort

_AGENT_MODES = ("chat", "responses")
_REASONING_EFFORTS: tuple[ReasoningEffort, ...] = get_args(ReasoningEffort)
_DEFALUT_REASONING_EFFORTS: tuple[ReasoningEffort, ...] = ("low", "medium", "high")


def litellm_model_info(model: str) -> dict:
    """Look `model` up in LiteLLM's model map, or return {} if it isn't there.

    Some providers (e.g. Anthropic) are mapped without the `provider/` prefix our
    ids carry, so the bare name is tried too as long as its provider matches.
    """
    if model in litellm.model_cost:
        return litellm.model_cost[model]
    provider, _, bare_model = model.partition("/")
    info = litellm.model_cost.get(bare_model, {}) if bare_model else {}
    return info if info.get("litellm_provider") == provider else {}


def litellm_supports_tools(model: str) -> bool:
    """Whether LiteLLM knows `model` as a chat model that accepts tools."""
    info = litellm_model_info(model)
    return info.get("mode") in _AGENT_MODES and bool(
        info.get("supports_function_calling")
    )


def litellm_supports_reasoning(model: str) -> bool:
    """Whether LiteLLM knows `model` as one that reasons before answering."""
    return bool(litellm_model_info(model).get("supports_reasoning"))


def litellm_reasoning_efforts(model: str) -> tuple[ReasoningEffort, ...]:
    """The reasoning efforts LiteLLM knows `model` accepts, in LiteLLM's order.

    Empty when the model doesn't reason or LiteLLM doesn't know it; low, medium
    and high when LiteLLM knows it reasons but not with which levels.
    """
    info = litellm_model_info(model)
    if not info:
        return ()
    efforts = resolve_supported_reasoning_efforts(info, deployment_is_mapped=True)
    if efforts is None:
        return _DEFALUT_REASONING_EFFORTS
    return tuple(effort for effort in _REASONING_EFFORTS if effort in efforts)


def litellm_accepts_pdf(model: str) -> bool:
    """Whether LiteLLM knows `model` accepts PDF files as input."""
    return bool(litellm_model_info(model).get("supports_pdf_input"))
