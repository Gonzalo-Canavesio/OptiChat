from dataclasses import replace
from typing import Any

import httpx

from optichat.llm.models import ReasoningEffort
from optichat.llm.providers.base import Provider, ProviderModel
from optichat.llm.providers.litellm_map import (
    litellm_accepts_pdf,
    litellm_supports_reasoning,
)
from optichat.llm.providers.openai_style import (
    bearer_auth_headers,
    list_openai_style_models,
)

_LITELLM_PREFIX = "openai/"


class OpenAI(Provider):
    name = "OpenAI"
    api_key_required = True

    def list_models(
        self, http: httpx.Client, api_key: str | None
    ) -> list[ProviderModel]:
        models = list_openai_style_models(
            http,
            self.name,
            "https://api.openai.com/v1/models",
            api_key,
            bearer_auth_headers,
            litellm_prefix=_LITELLM_PREFIX,
        )
        return [
            replace(model, id=model.id.removeprefix(_LITELLM_PREFIX))
            for model in models
        ]

    def accepts_pdf(self, model: str) -> bool:
        return litellm_accepts_pdf(_LITELLM_PREFIX + model)

    def litellm_params(
        self, model: str, reasoning_effort: ReasoningEffort | None
    ) -> dict[str, Any]:
        """Run `model` on the Responses API, asking reasoning models for a summary.

        Chat Completions never returns OpenAI's reasoning, so OpenAI models go
        through LiteLLM's Responses API bridge, which returns a summary of it as
        reasoning_content (a thought for ADK). The summary is asked for when an
        effort is set, even "none", or when the model reasons anyway with its
        default one.
        """
        params: dict[str, Any] = {"model": f"openai/responses/{model}"}
        reasoning: dict[str, str] = {}
        if reasoning_effort is not None:
            reasoning["effort"] = reasoning_effort
        if reasoning or litellm_supports_reasoning(_LITELLM_PREFIX + model):
            params["reasoning_effort"] = reasoning | {"summary": "auto"}
        return params
