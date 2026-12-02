from typing import Literal

from pydantic import BaseModel, Field

ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]


class LLMCredential(BaseModel):
    label: str | None = Field(
        None, description="A user-friendly label for the credential."
    )
    provider: str = Field(
        ..., description="The name of the LLM provider (e.g., OpenAI, Anthropic)."
    )
    api_key: str | None = Field(
        ..., description="The API key, for the providers that need one."
    )


class AgentConfig(BaseModel):
    credential_label: str | None = Field(
        ..., description="The label of the credential the agent uses."
    )
    llm_model: str | None = Field(
        ..., description="The LLM model associated with the agent."
    )
    max_tokens: int | None = Field(
        default=None,
        description="Optional maximum token limit for the agent's LLM model.",
        ge=1,
    )
    reasoning_effort: ReasoningEffort | None = Field(
        default=None,
        description=(
            "Optional reasoning effort the agent's LLM model is asked for. "
            "If not specified, the model will use its default reasoning effort."
        ),
    )

    @property
    def enabled(self) -> bool:
        return bool(self.credential_label and self.llm_model)


class ProfileConfig(BaseModel):
    label: str = Field(..., description="A user-friendly label for the profile.")
    root_agent: AgentConfig = Field(
        ..., description="Configuration for the Root Agent."
    )
    expert_agent: AgentConfig = Field(
        ..., description="Configuration for the Expert Agent."
    )
    illustrator_agent: AgentConfig = Field(
        ..., description="Configuration for the Illustrator Agent."
    )
    generator_agent: AgentConfig = Field(
        ..., description="Configuration for the Generator Agent."
    )

    @property
    def enabled(self) -> bool:
        return (
            self.root_agent.enabled
            and self.expert_agent.enabled
            and self.illustrator_agent.enabled
            and self.generator_agent.enabled
        )
