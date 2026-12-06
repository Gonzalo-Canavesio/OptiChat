from typing import Any

from google.adk.models.lite_llm import LiteLlm

from optichat.llm.credentials import get_llm_credential_by_label
from optichat.llm.models import AgentConfig
from optichat.llm.providers.registry import get_provider


def get_litellm_params(agent_config: AgentConfig) -> dict[str, Any]:
    """Resolve an agent's credential/model settings into LiteLLM completion kwargs."""
    model = agent_config.llm_model
    if not agent_config.enabled or model is None:
        raise ValueError("The agent has no connection and model configured.")

    credential = get_llm_credential_by_label(agent_config.credential_label)
    if credential is None:
        raise ValueError(
            f"The connection '{agent_config.credential_label}' is not configured."
        )

    params: dict[str, Any] = {"model": model}
    if credential.api_key:
        params["api_key"] = credential.api_key
    if agent_config.max_tokens is not None:
        params["max_tokens"] = agent_config.max_tokens
    params.update(
        get_provider(credential.provider).litellm_params(
            model, agent_config.reasoning_effort
        )
    )
    return params


def build_adk_model(agent_config: AgentConfig) -> LiteLlm:
    return LiteLlm(**get_litellm_params(agent_config))
