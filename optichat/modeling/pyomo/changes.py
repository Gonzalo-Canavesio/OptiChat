"""Applying typed model changes (optichat/modeling/changes.py) to a Pyomo model."""

import itertools
from collections.abc import Hashable, Iterable, Sequence
from typing import Any, Literal, cast

import pyomo.environ as pyo
from pyomo.core.base.block import ScalarBlock
from pyomo.core.base.constraint import ConstraintData
from pyomo.core.base.var import VarData

from optichat.modeling.changes import (
    Binding,
    BoundChange,
    CodeChange,
    DeactivateChange,
    FixChange,
    LinearConstraintChange,
    ModelChange,
    ParameterChange,
    Ref,
    RelaxChange,
    Term,
    UnfixChange,
    run_code,
)
from optichat.modeling.pyomo.diagnosis import _sides, relaxed_body
from optichat.modeling.pyomo.structure import AUXILIARY_PREFIX, _index, _objective_data
from optichat.modeling.structure import Index, Label
from optichat.modeling.termination import TerminationCondition, has_solution
from optichat.modeling.versions import Relaxation, RelaxedLimit

RELAXATION_BLOCK = f"{AUXILIARY_PREFIX}relax"
"""The name of the block a RelaxChange adds to the model, which holds, for each
relaxed constraint (numbered n in the order they were first relaxed), the
slacks `lower<n>` and `upper<n>` and the penalties `penalty<n>`, indexed as the
constraint and documented with its name, and the Expression `penalty` the
objective pays. Its name starts with the auxiliary prefix, so the structure
leaves all of it out."""

_TERMINATION = "termination"
"""The attribute of the relaxation block holding how the last solve of the model
ended (set by Pyomo.solve), so `relaxation` knows whether its slacks hold a
solution: Pyomo keeps the values of an earlier solve when one finds none."""

_NONZERO = 1e-9
"""The smallest slack reported as a limit that gives way."""


def apply_changes(
    model: pyo.ConcreteModel, changes: Sequence[ModelChange]
) -> pyo.ConcreteModel:
    """Apply `changes` to `model`, in order (see ModelingLanguage.apply_changes),
    and return the model to use from then on: `model`, changed in place, unless
    a code change bound another model to `model`.

    Pyomo keeps a fixed variable's bounds, so unfixing it gives back the bounds
    it had before it was fixed, however it was fixed. A deactivated constraint or
    instance stays in the model, inactive, so the solver and the structure leave
    it out. A linear constraint is added as a Constraint indexed by its
    `for_each` sets (scalar without them), like the model's own.

    A code change runs with `model` and `pyo` (pyomo.environ) as its globals
    (changes.run_code); pickling the model keeps what it did.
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
            case RelaxChange():
                _relax(model, change)
            case CodeChange():
                model = run_code(
                    model, change, pyo.ConcreteModel, "Pyomo ConcreteModel", pyo=pyo
                )
    return model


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


def _relax(model: pyo.ConcreteModel, change: RelaxChange) -> None:
    """Relax the constraint (or instance) `change` names (see apply_changes)."""
    constraint = _component(model, change.constraint, pyo.Constraint)
    assert isinstance(constraint, pyo.Constraint)
    if change.index:
        keys = [_key(change.index)]
        if keys[0] not in constraint:
            raise ValueError(
                f"The constraint '{change.constraint}' has no instance at "
                f"{change.index}."
            )
    else:
        keys = list(constraint.keys())
    block = _relaxation_block(model)
    lower, upper, penalty = _relaxed(block, constraint)
    for key in keys:
        data = cast(ConstraintData, constraint[key])
        sides = _sides(data)
        if not data.active or not sides:
            continue
        penalty[key] = change.penalty
        for side in sides:
            slack = lower[key] if side == "lower" else upper[key]
            slack.setub(None)
    terms = []
    for slacks_lower, slacks_upper, penalties in _entries(block):
        for key in penalties:
            weight = float(cast(float, pyo.value(penalties[key])))
            if weight > 0:
                terms.append(weight * (slacks_lower[key] + slacks_upper[key]))
    block.penalty.set_value(sum(terms))


def _relaxation_block(model: pyo.ConcreteModel) -> Any:
    """The model's relaxation block (RELAXATION_BLOCK), added the first time,
    when the objective starts paying its penalty."""
    block = model.component(RELAXATION_BLOCK)
    if block is not None:
        return block
    objective = _objective_data(model)
    block = ScalarBlock(concrete=True)
    model.add_component(RELAXATION_BLOCK, block)
    block.penalty = pyo.Expression(expr=0)
    expression: Any = objective.expr
    if objective.sense == pyo.minimize:
        objective.set_value(expression + block.penalty)
    else:
        objective.set_value(expression - block.penalty)
    return block


def _entries(block: Any) -> list[tuple[Any, Any, Any]]:
    """(lower slacks, upper slacks, penalties) of each relaxed constraint of
    the relaxation block, in the order they were first relaxed."""
    entries = []
    number = 1
    while block.component(f"penalty{number}") is not None:
        entries.append(
            (
                block.component(f"lower{number}"),
                block.component(f"upper{number}"),
                block.component(f"penalty{number}"),
            )
        )
        number += 1
    return entries


def _relaxed(block: Any, constraint: pyo.Constraint) -> tuple[Any, Any, Any]:
    """The slacks and penalties of `constraint` in the relaxation block: added
    the first time it is relaxed, every active instance with a bound then
    rewritten with them (relaxed_body)."""
    name = constraint.name
    entries = _entries(block)
    for entry in entries:
        if entry[2].doc == name:
            return entry
    number = len(entries) + 1
    keys = list(constraint.keys())
    indexed = constraint.is_indexed()

    def var() -> pyo.Var:
        if indexed:
            return pyo.Var(keys, within=pyo.NonNegativeReals, bounds=(0, 0), doc=name)
        return pyo.Var(within=pyo.NonNegativeReals, bounds=(0, 0), doc=name)

    block.add_component(f"lower{number}", var())
    block.add_component(f"upper{number}", var())
    if indexed:
        penalty = pyo.Param(keys, mutable=True, initialize=0.0, doc=name)
    else:
        penalty = pyo.Param(mutable=True, initialize=0.0, doc=name)
    block.add_component(f"penalty{number}", penalty)
    lower, upper, penalty = _entries(block)[-1]
    for key in keys:
        data = cast(ConstraintData, constraint[key])
        sides = _sides(data)
        if not data.active or not sides:
            continue
        body = relaxed_body(
            data,
            lower[key] if "lower" in sides else None,
            upper[key] if "upper" in sides else None,
        )
        if data.equality:
            data.set_value(body == data.upper)
        elif len(sides) == 2:
            data.set_value(pyo.inequality(data.lower, body, data.upper))
        elif sides == ("lower",):
            data.set_value(body >= data.lower)
        else:
            data.set_value(body <= data.upper)
    return lower, upper, penalty


def record_termination(
    model: pyo.ConcreteModel, termination_condition: TerminationCondition
) -> None:
    """Remember how the model's last solve ended, if it has relaxed constraints
    (see _TERMINATION)."""
    block = model.component(RELAXATION_BLOCK)
    if block is not None:
        setattr(block, _TERMINATION, termination_condition)


def relaxation(model: pyo.ConcreteModel) -> Relaxation | None:
    """What the model's relaxed constraints did in its last solve; None if it
    has none."""
    block = model.component(RELAXATION_BLOCK)
    if block is None:
        return None
    termination = getattr(block, _TERMINATION, None)
    if termination is None or not has_solution(termination):
        return Relaxation(objective_value=None, objective_without_penalty=None)
    objective = float(cast(float, pyo.value(_objective_data(model))))
    paid = float(cast(float, pyo.value(block.penalty)))
    sign = 1 if _objective_data(model).sense == pyo.minimize else -1
    limits = []
    model_constraints = {}
    for lower, upper, penalties in _entries(block):
        name = penalties.doc
        constraint = model_constraints.setdefault(name, model.find_component(name))
        for key in penalties:
            sides: tuple[tuple[Literal["lower", "upper"], Any], ...] = (
                ("lower", lower),
                ("upper", upper),
            )
            for side, slacks in sides:
                amount = slacks[key].value
                if amount is not None and amount > _NONZERO:
                    limits.append(
                        RelaxedLimit(
                            constraint=name,
                            index=_index(constraint, key),
                            side=side,
                            amount=float(amount),
                        )
                    )
    return Relaxation(
        objective_value=float(objective),
        objective_without_penalty=float(objective - sign * paid),
        limits=tuple(limits),
    )
