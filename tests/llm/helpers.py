from typing import Any

from optichat.llm.models import AgentConfig, ProfileConfig

AGENT_FIELDS = tuple(
    name
    for name, field in ProfileConfig.model_fields.items()
    if field.annotation is AgentConfig
)
# An empty tuple would silently turn the tests that loop over it into no-ops.
assert AGENT_FIELDS, "ProfileConfig has no AgentConfig fields"


def make_agent(
    credential_label: str | None = "Mine",
    llm_model: str | None = "gpt-4o",
    **fields: Any,
) -> AgentConfig:
    return AgentConfig(credential_label=credential_label, llm_model=llm_model, **fields)


def make_profile(label: str | None = "Profile", **agents: Any) -> ProfileConfig:
    """A profile whose agents default to `make_agent()`.

    Override an agent by its field name, e.g. `root_agent=...`. A string stands
    for an agent using the credential with that label.
    """
    unknown = agents.keys() - set(AGENT_FIELDS)
    if unknown:
        raise TypeError(f"ProfileConfig has no agent field {sorted(unknown)}")
    fields = {name: make_agent() for name in AGENT_FIELDS}
    for name, agent in agents.items():
        fields[name] = make_agent(agent) if isinstance(agent, str) else agent
    return ProfileConfig(label=label, **fields)  # pyright: ignore[reportArgumentType]
