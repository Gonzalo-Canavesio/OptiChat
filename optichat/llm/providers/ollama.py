import httpx

from optichat.llm.models import ReasoningEffort
from optichat.llm.providers.base import Provider, ProviderModel
from optichat.llm.providers.litellm_map import litellm_supports_tools

_BASE_URL = "http://localhost:11434"
_PREFIX = "ollama_chat/"


class Ollama(Provider):
    name = "Ollama (Local)"
    api_key_required = False

    def list_models(
        self, http: httpx.Client, api_key: str | None
    ) -> list[ProviderModel]:
        """List the models pulled into the local Ollama server; it needs no key."""
        payload = http.get(f"{_BASE_URL}/api/tags").json()
        names = [model["name"] for model in payload["models"]]
        return [self._describe(http, name) for name in names]

    def accepts_pdf(self, model: str) -> bool:
        """Never: Ollama's API takes images, not PDF files."""
        return False

    def _describe(self, http: httpx.Client, name: str) -> ProviderModel:
        """Ask Ollama what model `name` can do."""
        payload = http.post(f"{_BASE_URL}/api/show", json={"model": name}).json()
        capabilities = payload.get("capabilities")
        if not isinstance(capabilities, list):
            return ProviderModel(_PREFIX + name, litellm_supports_tools(_PREFIX + name))
        return ProviderModel(
            _PREFIX + name,
            "tools" in capabilities,
            _reasoning_efforts(name, capabilities),
        )


def _reasoning_efforts(
    name: str, capabilities: list[str]
) -> tuple[ReasoningEffort, ...]:
    """The efforts Ollama model `name` with these capabilities can be asked for.

    Only models that report "thinking" can. LiteLLM passes gpt-oss models the
    effort itself as Ollama's `think` level; any other model only thinks or
    doesn't (low, medium and high turn `think` on, anything else off), so it's
    offered "none" to not think and "high" to think.
    """
    if "thinking" not in capabilities:
        return ()
    if name.startswith("gpt-oss"):
        return ("low", "medium", "high")
    return ("none", "high")
