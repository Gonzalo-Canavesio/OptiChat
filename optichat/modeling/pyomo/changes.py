"""Applying typed model changes (optichat/modeling/changes.py) to a Pyomo model."""

import itertools
from collections.abc import Hashable, Iterable, Sequence
from typing import Any, cast

import pyomo.environ as pyo
from pyomo.core.base.constraint import ConstraintData
from pyomo.core.base.var import VarData

from optichat.modeling.changes import (
    Binding,
    BoundChange,
    DeactivateChange,
    FixChange,
    LinearConstraintChange,
    ModelChange,
    ParameterChange,
    Ref,
    Term,
    UnfixChange,
)
from optichat.modeling.structure import Index, Label


def apply_changes(model: pyo.ConcreteModel, changes: Sequence[ModelChange]) -> None:
    """Apply `changes` to `model` in place, in order (see
    ModelingLanguage.apply_changes).

    Pyomo keeps a fixed variable's bounds, so unfixing it gives back the bounds
    it had before it was fixed, however it was fixed. A deactivated constraint or
    instance stays in the model, inactive, so the solver and the structure leave
    it out. A linear constraint is added as a Constraint indexed by its
    `for_each` sets (scalar without them), like the model's own.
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
            case LinearConstraintChange():
                _add_linear_constraint(model, change)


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


def _add_linear_constraint(
    model: pyo.ConcreteModel, change: LinearConstraintChange
) -> None:
    """Add `change` to `model` as the Constraint `change.name`, indexed by the
    `for_each` sets in order.

    Every instance's expression is built now, into a dict the constraint is
    initialized from: no rule closes over the model, so the model still pickles
    and restores (cloudpickle) with it, and a later change applies on top."""
    if model.find_component(change.name) is not None:
        raise ValueError(f"The model already has a component named '{change.name}'.")
    sets = [_set(model, binding) for binding in change.for_each]
    names = [binding.name for binding in change.for_each]
    # Pyomo's stubs type a Set's members as None
    members_of = [cast(Iterable[Label], component) for component in sets]
    expressions = {}
    for members in itertools.product(*members_of):
        scope = dict(zip(names, members))
        body = sum(_term_expression(model, term, scope) for term in change.terms)
        match change.sense:
            case "<=":
                expression = body <= change.rhs
            case ">=":
                expression = body >= change.rhs
            case _:
                expression = body == change.rhs
        expressions[_key(members)] = expression
    if not sets:
        constraint = pyo.Constraint(expr=expressions[None])
    else:
        constraint = pyo.Constraint(*sets, rule=expressions)
    model.add_component(change.name, constraint)


def _set(model: pyo.ConcreteModel, binding: Binding) -> pyo.Set:
    component = model.find_component(binding.set)
    if not isinstance(component, pyo.Set):
        raise ValueError(f"The model has no Set named '{binding.set}'.")
    return component


def _term_expression(
    model: pyo.ConcreteModel, term: Term, scope: dict[str, Label]
) -> Any:
    """`term` with the bindings in `scope` taking their labels: its coefficient
    times its variable instance, or times their sum over its `sum_over` sets."""
    names = [binding.name for binding in term.sum_over]
    sets = [cast(Iterable[Label], _set(model, b)) for b in term.sum_over]
    instances = []
    for members in itertools.product(*sets):
        labels = {**scope, **dict(zip(names, members))}
        index = tuple(
            labels[label.ref] if isinstance(label, Ref) else label
            for label in term.index
        )
        instances.append(_variable(model, term.variable, index))
    return term.coefficient * sum(instances)


def _variable(model: pyo.ConcreteModel, name: str, index: Index) -> VarData:
    variable = _component(model, name, pyo.Var)
    assert isinstance(variable, pyo.Var)
    key = _key(index)
    if key not in variable:
        raise ValueError(f"The variable '{name}' has no instance at {index}.")
    return cast(VarData, variable[key])
