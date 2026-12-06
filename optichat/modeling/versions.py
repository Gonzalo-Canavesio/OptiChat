from pydantic import AwareDatetime, BaseModel, ConfigDict

from optichat.modeling.changes import ModelChange
from optichat.modeling.termination import TerminationCondition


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
    changes: tuple[ModelChange, ...] = ()
    """The changes, applied in order to its parent, that created it; () for the base
    version. A version.json written before changes were recorded has none; one
    with a typed change (saved before T10 of odd/tasks/modeler-repl-variants.md)
    is not valid."""
