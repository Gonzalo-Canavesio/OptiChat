from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar

import httpx

from optichat.llm.models import ReasoningEffort


class ProviderVerificationError(Exception):
    """The provider's access could not be verified; the message is user-facing."""


class APIKeyRejectedError(ProviderVerificationError):
    pass


class ProviderUnavailableError(ProviderVerificationError):
    pass


@dataclass(frozen=True)
class ProviderModel:
    id: str
    supports_tools: bool
    reasoning_efforts: tuple[ReasoningEffort, ...] = ()


class Provider(ABC):
    """An LLM provider OptiChat can list models from and run the agents on.

    To add one, subclass it, set `name` and `api_key_required`, implement its
    abstract methods, and list an instance in registry.PROVIDERS. HTTP errors,
    bad statuses and unexpected answers are turned into user-facing errors for you.
    Override `litellm_params` when the provider needs its own LiteLLM kwargs.
    """

    name: ClassVar[str]
    api_key_required: ClassVar[bool]

    @abstractmethod
    def list_models(
        self, http: httpx.Client, api_key: str | None
    ) -> list[ProviderModel]:
        """List all the models the key (if any) gives access to.

        Set `supports_tools` and `reasoning_efforts` on each one; choosing which
        ones the agents can use is up to the caller.
        """

    @abstractmethod
    def accepts_pdf(self, model: str) -> bool:
        """Whether the model with this LiteLLM id accepts PDF files as input."""

    def litellm_params(
        self, model: str, reasoning_effort: ReasoningEffort | None
    ) -> dict[str, Any]:
        """The LiteLLM kwargs that run `model`.

        LiteLLM maps the effort for most providers.
        """
        params: dict[str, Any] = {"model": model}
        if reasoning_effort is not None:
            params["reasoning_effort"] = reasoning_effort
        return params
