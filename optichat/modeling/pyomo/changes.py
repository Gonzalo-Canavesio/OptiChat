"""Applying typed model changes (optichat/modeling/changes.py) to a Pyomo model."""

from collections.abc import Hashable, Sequence
from typing import Any, cast

import pyomo.environ as pyo
from pyomo.core.base.constraint import ConstraintData
from pyomo.core.base.var import VarData

from optichat.modeling.changes import (
    BoundChange,
    DeactivateChange,
    FixChange,
    ModelChange,
    ParameterChange,
    UnfixChange,
)
from optichat.modeling.structure import Index


def apply_changes(model: pyo.ConcreteModel, changes: Sequence[ModelChange]) -> None:
    """Apply `changes` to `model` in place, in order (see
    ModelingLanguage.apply_changes).

    Pyomo keeps a fixed variable's bounds, so unfixing it gives back the bounds
    it had before it was fixed, however it was fixed. A deactivated constraint or
    instance stays in the model, inactive, so the solver and the structure leave
    it out.
    """
    for change in changes:
        match change:
            case ParameterChange():
                _set_parameter(model, change)
            case BoundChange():
                variable = _variable(model, change.variable, change.index)
                if change.side == "lower":
                    variable.setlb(change.value)
                else:
                    variable.setub(change.value)
            case FixChange():
                variable = _variable(model, change.variable, change.index)
                # Pyomo's stubs type the value as its NOTSET default
                variable.fix(cast(Any, change.value))
            case UnfixChange():
                _variable(model, change.variable, change.index).unfix()
            case DeactivateChange():
                _deactivate(model, change)


def _key(index: Index) -> Hashable:
    """The Pyomo key of the entry at `index`: None for a scalar component, the
    label for a one-dimensional index, the tuple otherwise."""
    if not index:
        return None
    return index[0] if len(index) == 1 else tuple(index)


def _component(model: pyo.ConcreteModel, name: str, kind: type) -> object:
    component = model.find_component(name)
    if not isinstance(component, kind):
        raise ValueError(f"The model has no {kind.__name__} named '{name}'.")
    return component


def _set_parameter(model: pyo.ConcreteModel, change: ParameterChange) -> None:
    parameter = _component(model, change.parameter, pyo.Param)
    assert isinstance(parameter, pyo.Param)
    if not parameter.mutable:
        raise ValueError(f"The parameter '{change.parameter}' is immutable.")
    key = _key(change.index)
    # The index set, not the parameter: a sparse entry without a value is set too
    if key not in parameter.index_set():
        raise ValueError(
            f"The parameter '{change.parameter}' has no entry at {change.index}."
        )
    parameter[key] = change.value


def _deactivate(model: pyo.ConcreteModel, change: DeactivateChange) -> None:
    constraint = _component(model, change.constraint, pyo.Constraint)
    assert isinstance(constraint, pyo.Constraint)
    if not change.index:
        constraint.deactivate()
        return
    key = _key(change.index)
    if key not in constraint:
        raise ValueError(
            f"The constraint '{change.constraint}' has no instance at {change.index}."
        )
    cast(ConstraintData, constraint[key]).deactivate()


def _variable(model: pyo.ConcreteModel, name: str, index: Index) -> VarData:
    variable = _component(model, name, pyo.Var)
    assert isinstance(variable, pyo.Var)
    key = _key(index)
    if key not in variable:
        raise ValueError(f"The variable '{name}' has no instance at {index}.")
    return cast(VarData, variable[key])
