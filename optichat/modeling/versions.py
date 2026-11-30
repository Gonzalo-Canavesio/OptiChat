from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from optichat.modeling.changes import ModelChange
from optichat.modeling.structure import Index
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
    version. A version.json written before changes were recorded has none."""


class RelaxedLimit(BaseModel):
    """How far one limit of a relaxed constraint instance gives way in a
    version's solution (see changes.RelaxChange)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    constraint: str
    index: Index = ()
    """The instance, in the labels the structure uses; () for a scalar one."""
    side: Literal["lower", "upper"]
    """Which limit gives way: its lower bound (the instance falls short of it)
    or its upper bound (the instance exceeds it), as the structure's bounds of
    the instance are written."""
    amount: float = Field(gt=0)


class Relaxation(BaseModel):
    """What the relaxed constraints of a version (RelaxChange, in it or in a
    version it comes from) did in its solution, kept in its relaxation.json,
    since their slacks are not part of its structure."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    objective_value: float | None
    """The objective's value with the penalty, as solved; None without a
    solution."""
    objective_without_penalty: float | None
    """The objective's value without the penalty the relaxed limits cost; None
    without a solution."""
    limits: tuple[RelaxedLimit, ...] = ()
    """Every relaxed limit that gives way (a slack above 0), grouped by
    constraint, in the order the constraints were first relaxed."""


RELAXATION_FILE = "relaxation.json"
"""The file, in a saved version's directory, that holds its Relaxation, when
it has relaxed constraints."""


def save_relaxation(version_dir: Path, relaxation: Relaxation) -> None:
    """Write `relaxation` into <version_dir>/relaxation.json. Each language's
    `save` calls it for a model with relaxed constraints: only the language
    can read their slacks (persistence.load_relaxation reads it back)."""
    (Path(version_dir) / RELAXATION_FILE).write_text(
        relaxation.model_dump_json(), encoding="utf-8"
    )
