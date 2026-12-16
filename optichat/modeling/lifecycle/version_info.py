from pydantic import AwareDatetime, BaseModel, ConfigDict

from optichat.modeling.core.termination import TerminationCondition
from optichat.modeling.execution.changes import CodeChange


class VersionInfo(BaseModel):
    """What is known about one saved version of a model, kept in its version.json."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    """The version's name, which is also the name of its directory."""
    parent: str | None
    """The version it was created from; None for the base version, saved when the
    model file was loaded."""
    created_at: AwareDatetime
    """When it was created, with its time zone."""
    status: TerminationCondition
    """How solving it ended."""
    objective_value: float | None
    """The value of its objective; None if solving found no solution."""
    change: CodeChange | None = None
    """The change, applied to its parent, that created it; None for the base
    version."""
