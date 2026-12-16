from collections.abc import Mapping
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field


class ChatState(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    chat_name: str = Field(min_length=1)
    base_version: str = Field(min_length=1)
    """The version the chat's model was saved as when the chat was created
    (modeling.lifecycle.loading.base_version)."""

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> Self:
        """Read it from a session's state, without the keys ADK scopes with a
        prefix (app:, user:, temp:), which are not part of it."""
        return cls.model_validate({k: v for k, v in state.items() if ":" not in k})

    def to_state(self) -> dict[str, Any]:
        """The JSON form ADK stores, as it does not persist anything else."""
        return self.model_dump(mode="json")
