"""Applying model changes (optichat/modeling/changes.py), code changes, to an
AMPL model (T4 of odd/tasks/ampl-language.md, S5)."""

from collections.abc import Sequence
from typing import Any, cast

from amplpy import AMPL

from optichat.modeling.changes import ModelChange, run_code
from optichat.modeling.structure import Index

AUXILIARY_PREFIX = "_optichat_"
"""The start of the names of the components OptiChat adds to an AMPL model
(e.g. the elastic model's slacks, ampl/diagnosis.py), which the structure
leaves out (ampl/structure.py): they are OptiChat's, not the model's."""


def apply_changes(model: AMPL, changes: Sequence[ModelChange]) -> AMPL:
    """Apply `changes` to `model`, in order (see ModelingLanguage.apply_changes),
    and return the model to use from then on: `model`, changed in place, unless
    a code change bound another AMPL object to `model`.

    A code change runs with `model`, the AMPL object, as its only global (it
    changes the model with `model.eval(...)`; changes.run_code); the saved
    snapshot keeps what it did, so a version restores from its snapshot without
    applying its changes again.

    A constraint, or one instance, dropped with AMPL's `drop` (by the model or
    by the code of an earlier version) stays in the saved snapshot. A later
    data change (`let`, a redeclared variable) makes AMPL take a dropped
    instance back, so every instance already dropped before this call is
    dropped again after all the changes.
    """
    drops = _dropped(model)
    for change in changes:
        model = run_code(model, change, AMPL, "AMPL object")
    # By name, after the changes: the code may have replaced the amplpy objects
    # of the dropped instances
    for name, index in drops:
        _constraint(model, name, index).drop()
    return model


def _key(index: Index) -> object:
    """The amplpy key of the entry at `index`: the label for a one-dimensional
    index, the tuple otherwise."""
    return index[0] if len(index) == 1 else tuple(index)


def _names(entities) -> set[str]:
    return {name for name, _ in entities if not name.startswith(AUXILIARY_PREFIX)}


def _constraint(model: AMPL, name: str, index: Index | None):
    """The amplpy constraint `name`, or its instance at `index`, checked to be
    one it has."""
    if name not in _names(model.get_constraints()):
        raise ValueError(f"The model has no constraint named '{name}'.")
    constraint = model.get_constraint(name)
    if not index:
        return constraint
    instances = {
        key if isinstance(key, tuple) else (key,) for key, _ in constraint.instances()
    }
    if len(index) != constraint.indexarity() or tuple(index) not in instances:
        raise ValueError(f"The constraint '{name}' has no instance at {index}.")
    # amplpy's stubs type the key as a tuple, though a label is accepted too
    return constraint[cast(Any, _key(index))]


def _dropped(model: AMPL) -> list[tuple[str, Index | None]]:
    """The model's own constraints, and the instances, that are dropped now:
    (name, index), the index None for a scalar constraint. Each constraint's
    statuses come in one read (`name.astatus`), as the structure reads them,
    not one per instance.

    Reading a suffix makes AMPL generate the problem, and its presolve raises
    on a model it finds infeasible ("constraint ... cannot hold"), which an
    infeasible version to change (e.g. to relax) is: so presolve is off for the
    read, and set back after."""
    dropped: list[tuple[str, Index | None]] = []
    presolve = model.get_option("presolve")
    model.option["presolve"] = 0
    try:
        for name, constraint in model.get_constraints():
            if name.startswith(AUXILIARY_PREFIX):
                continue
            arity = constraint.indexarity()
            for row in model.get_data(f"{name}.astatus").to_list():
                row = row if isinstance(row, tuple) else (row,)
                if row[arity] != "drop":
                    continue
                index = cast(Index, tuple(row[:arity])) if arity else None
                dropped.append((name, index))
    finally:
        model.option["presolve"] = presolve if presolve is not None else 10
    return dropped
