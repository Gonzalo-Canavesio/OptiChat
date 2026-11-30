"""Applying typed model changes (optichat/modeling/changes.py) to a GAMSPy model."""

from collections.abc import Sequence
from functools import reduce
from types import EllipsisType

import gamspy as gp

from optichat.modeling.changes import (
    Binding,
    BoundChange,
    CodeChange,
    DeactivateChange,
    FixChange,
    InvalidChangeError,
    LinearConstraintChange,
    ModelChange,
    ParameterChange,
    Ref,
    RelaxChange,
    Term,
    UnfixChange,
    run_code,
)
from optichat.modeling.diagnosis import ViolationSide
from optichat.modeling.gamspy.diagnosis import (
    _instances,
    _unique_prefix,
    assign_equation,
    definition_conditions,
    equation_definition,
    equation_positions,
    equation_relation,
    relaxed_relation,
    relaxed_sides,
    sum_over_positions,
)
from optichat.modeling.gamspy.extractor import HELPER_PREFIX
from optichat.modeling.gamspy.solver import to_termination_condition
from optichat.modeling.queries import _entry_text
from optichat.modeling.structure import Index
from optichat.modeling.termination import has_solution
from optichat.modeling.versions import Relaxation, RelaxedLimit

_BOUNDS_BEFORE_FIX = "_optichat_bounds_before_fix"
"""The attribute of a gp.Model holding, for each variable instance a FixChange
fixed in it, keyed by (variable name, labels), its (lower, upper) bounds just
before: GAMS has no unfix, so UnfixChange puts them back."""

_ATTRIBUTES = "_optichat_"
"""The start of the names of the attributes OptiChat keeps on a gp.Model (as
_BOUNDS_BEFORE_FIX), which a rebuilt model carries over."""

_ALIAS = f"{HELPER_PREFIX}alias"
"""The start of the name of an alias a LinearConstraintChange adds when one of
its bindings ranges over a set an earlier binding of the same constraint
already indexes: `optichat_alias<n>`, the first free number."""

_OFF = f"{HELPER_PREFIX}off_"
"""The start of the name of the set, one per equation, of the instances of that
equation a DeactivateChange left out: `optichat_off_<equation>`."""

_RELAX = f"{HELPER_PREFIX}relax"
"""The start of the names of the symbols a RelaxChange adds for the n-th
equation relaxed in the model: the positive slacks `optichat_relax<n>_l` and
`optichat_relax<n>_u` and the penalties `optichat_relax<n>_p`, over the
equation's domain (numbered, not named after the equation: GAMS names have at
most 63 characters)."""

_RELAXED = "_optichat_relaxed"
"""The attribute of a gp.Model holding the number (see _RELAX) of each equation
a RelaxChange relaxed in it, by name, in the order they were first relaxed. A
restore replays the changes, so it rebuilds it in the same order."""

_NONZERO = 1e-9
"""The smallest slack reported as a limit that gives way."""

_SIDES: tuple[tuple[ViolationSide, str], ...] = (("lower", "l"), ("upper", "u"))
"""Each side of a relaxed equation and the last letter of its slack's name."""


def apply_changes(model: gp.Model, changes: Sequence[ModelChange]) -> gp.Model:
    """Apply `changes` to `model`, in order (see ModelingLanguage.apply_changes),
    with GAMS assignments run in its container: a parameter entry (added if the
    parameter lists no value there, i.e. 0) and the .lo, .up and .fx of a
    variable instance (a bound removed with None becomes -inf or +inf). Return
    the model to use from then on: `model`, unless a change rebuilt it.

    Deactivating a whole equation rebuilds the gp.Model without it, under the
    same name and with the same OptiChat attributes: assigning
    `model.equations` alone leaves the solver still using the removed equation.
    Deactivating one instance adds it to the set `optichat_off_<equation>` and,
    the first time, defines the equation again only where its instance is not in
    that set: a sameAs condition instead makes GAMS abort while computing the
    rates, which then come back None without any error.

    GAMS keeps no fixed flag: fixing sets both bounds to the value. Unfixing an
    instance a FixChange fixed in this same model object (in this call or an
    earlier one) gives back the bounds it had just before; one the model's own
    code fixed gets the default bounds of its variable's type (e.g. 0..+inf for
    a positive variable, -inf..+inf for a free one, 0..1 for a binary one), as
    what it had before is not known.

    A linear constraint is a new equation over its `for_each` sets, its sums
    over their `sum_over` sets (gp.Sum), and the model is rebuilt with it, as
    for a deactivation.

    The first time an equation is relaxed, it is defined again, under its own
    name and conditions, with a positive slack per relaxable side (added to its
    left side for the lower limit, subtracted for the upper one), and the
    model is rebuilt with the penalty, the sum over its written domain of each
    instance's penalty times its slacks, added to its objective when it
    minimizes and subtracted when it maximizes (a variable objective becomes
    `z + penalty`: z keeps its meaning and bounds, which defining z again with
    the penalty would break). Its slacks' upper bounds are 0, set over the
    written domain (on a domain like (J, J), `...` reaches only the diagonal),
    but where a relaxation gives the instance a penalty. See _RELAX.

    A code change runs with `model` and `gp` (gamspy) as its globals
    (changes.run_code). Adding or removing an equation, or changing the
    objective, needs a new gp.Model bound to `model` (assigning
    `model.equations` alone is not solved), under the same name: GAMSPy's
    restore runs the model file again and looks the model up by that name, then
    runs the code again. The new model gets the OptiChat attributes of `model`
    it lacks.
    """
    container = model.container
    for position, change in enumerate(changes, start=1):
        match change:
            case DeactivateChange() if not change.index:
                model = _without_equation(model, change.constraint)
            case DeactivateChange():
                _without_instance(model, change.constraint, change.index or ())
            case LinearConstraintChange():
                model = _with_linear_constraint(model, change)
            case RelaxChange():
                model = _relaxed(model, change, position)
            case CodeChange():
                model = _after_code(model, change)
            case ParameterChange():
                parameter = _symbol(container, change.parameter, gp.Parameter)
                labels = _labels(change.index)
                if not _in_domain(parameter, labels):
                    raise ValueError(
                        f"The parameter '{change.parameter}' has no entry at "
                        f"{change.index}."
                    )
                parameter[_at(labels)] = change.value
            case BoundChange():
                variable, labels = _instance(container, change.variable, change.index)
                if change.side == "lower":
                    lower = change.value
                    if lower is None:
                        lower = gp.SpecialValues.NEGINF
                    variable.lo[_at(labels)] = lower
                else:
                    upper = change.value
                    if upper is None:
                        upper = gp.SpecialValues.POSINF
                    variable.up[_at(labels)] = upper
            case FixChange():
                variable, labels = _instance(container, change.variable, change.index)
                saved = _saved_bounds(model)
                saved[(variable.name, labels)] = _bounds(variable, labels)
                variable.fx[_at(labels)] = change.value
            case UnfixChange():
                variable, labels = _instance(container, change.variable, change.index)
                bounds = _saved_bounds(model).pop((variable.name, labels), None)
                if bounds is None:
                    # GAMSPy's own defaults of the type (GAMSPy has no public API)
                    defaults = variable._default_records
                    bounds = defaults["lower"], defaults["upper"]
                variable.lo[_at(labels)] = bounds[0]
                variable.up[_at(labels)] = bounds[1]
    return model


def _after_code(model: gp.Model, change: CodeChange) -> gp.Model:
    """The model `change`'s code leaves in `model` (see apply_changes)."""
    result = run_code(model, change, gp.Model, "GAMSPy Model", gp=gp)
    if result is model:
        return model
    if result.name != model.name:
        raise ValueError(
            f"the code rebuilt the model under the name '{result.name}'; keep its "
            f"name '{model.name}' (gp.Model(model.container, model.name, ...))."
        )
    for attribute, value in vars(model).items():
        if attribute.startswith(_ATTRIBUTES) and not hasattr(result, attribute):
            setattr(result, attribute, value)
    return result


def _equation(model: gp.Model, name: str) -> gp.Equation:
    """The equation `name` of `model`."""
    for equation in model.equations:
        if equation.name == name and name not in model._autogen_symbols:
            return equation
    raise ValueError(f"The model has no constraint named '{name}'.")


def _without_equation(model: gp.Model, name: str) -> gp.Model:
    """`model` rebuilt without the equation `name` (see _rebuilt)."""
    _equation(model, name)  # raises if the model has no such equation
    return _rebuilt(model, [e for e in model.equations if e.name != name])


def _rebuilt(
    model: gp.Model,
    equations: list[gp.Equation],
    objective: gp.Variable | gp.Expression | None = None,
) -> gp.Model:
    """`model` rebuilt with `equations`, and `objective` instead of its own if
    given. The equations GAMSPy generated for it (an objective given as an
    expression) are left out: the new model generates its own.

    The rebuilt model carries the container, name, description, problem, sense,
    objective, limited variables and the OptiChat attributes. It deliberately
    does not carry `matches` nor `external_module`: MCP and external-module
    models are not supported."""
    autogen = set(model._autogen_symbols)
    rebuilt = gp.Model(
        model.container,
        name=model.name,
        description=model.description,
        equations=[e for e in equations if e.name not in autogen],
        problem=model.problem,
        sense=model.sense,
        objective=model._objective if objective is None else objective,
        limited_variables=model._limited_variables,
    )
    for attribute, value in vars(model).items():
        if attribute.startswith(_ATTRIBUTES):
            setattr(rebuilt, attribute, value)
    return rebuilt


def _with_linear_constraint(
    model: gp.Model, change: LinearConstraintChange
) -> gp.Model:
    """`model` rebuilt with `change` as a new equation, declared over the
    `for_each` sets in order and defined with each binding as a GAMS index: its
    set, or an alias of it (`optichat_alias<n>`) when an earlier binding of the
    constraint already indexes that set."""
    container = model.container
    if change.name in container.data:
        raise ValueError(f"The model already has a symbol named '{change.name}'.")
    indexes = _Indexes(container)
    domain = [_set(container, binding) for binding in change.for_each]
    scope = {binding.name: indexes.of(binding) for binding in change.for_each}
    first, *others = change.terms
    body = _term_expression(container, first, scope, indexes)
    if first.coefficient < 0:
        body = -body
    for term in others:
        part = _term_expression(container, term, scope, indexes)
        body = body - part if term.coefficient < 0 else body + part
    match change.sense:
        case "<=":
            relation = body <= change.rhs
        case ">=":
            relation = body >= change.rhs
        case _:
            relation = body == change.rhs
    equation = gp.Equation(container, change.name, domain=domain or None)
    positions = [scope[binding.name] for binding in change.for_each]
    assign_equation(equation, positions, None, relation)
    return _rebuilt(model, [*model.equations, equation])


def _set(container: gp.Container, binding: Binding) -> gp.Set | gp.Alias:
    symbol = container.data.get(binding.set)
    if not isinstance(symbol, gp.Set | gp.Alias):
        raise ValueError(f"The model has no set named '{binding.set}'.")
    return symbol


class _Indexes:
    """The GAMS index of each binding of one constraint: its set the first time
    the set indexes it, an alias of it after."""

    def __init__(self, container: gp.Container) -> None:
        self.container = container
        self.used: set[str] = set()

    def of(self, binding: Binding) -> gp.Set | gp.Alias:
        symbol = _set(self.container, binding)
        root = symbol.alias_with if isinstance(symbol, gp.Alias) else symbol
        if symbol.name not in self.used:
            self.used.add(symbol.name)
            return symbol
        number = 1
        while f"{_ALIAS}{number}" in self.container.data:
            number += 1
        return gp.Alias(self.container, f"{_ALIAS}{number}", alias_with=root)


def _term_expression(
    container: gp.Container,
    term: Term,
    scope: dict[str, gp.Set | gp.Alias],
    indexes: _Indexes,
):
    """`term` without the sign of its coefficient (the caller adds or subtracts
    it) as a GAMSPy expression, with the bindings in `scope` (and its own
    `sum_over` ones) as GAMS indexes and its literal labels as GAMS labels."""
    variable = _symbol(container, term.variable, gp.Variable)
    sums = {binding.name: indexes.of(binding) for binding in term.sum_over}
    names = {**scope, **sums}
    index = [
        names[label.ref] if isinstance(label, Ref) else str(label)
        for label in term.index
    ]
    if len(index) != variable.dimension:
        raise ValueError(
            f"The variable '{term.variable}' has {variable.dimension} positions, "
            f"not {len(index)}."
        )
    instance = variable[*index] if index else variable
    if sums:
        instance = gp.Sum(list(sums.values()), instance)
    size = abs(term.coefficient)
    return instance if size == 1 else size * instance


def _without_instance(model: gp.Model, name: str, index: Index) -> None:
    """Leave the instance of the equation `name` at `index` out of `model`."""
    equation = _equation(model, name)
    labels = _labels(index)
    if not _in_domain(equation, labels):
        raise ValueError(f"The constraint '{name}' has no instance at {index}.")
    _drop_record(equation, labels)
    container = model.container
    off = container.data.get(f"{_OFF}{name}")
    if isinstance(off, gp.Set):
        off[labels] = True
        return
    off = gp.Set(
        container,
        f"{_OFF}{name}",
        domain=equation.domain,
        records=[labels],
        description=f"Instances of {name} left out by OptiChat",
    )
    positions = equation_positions(equation)
    conditions = [
        *definition_conditions(equation_definition(equation)),
        ~off[*positions],
    ]
    assign_equation(
        equation,
        positions,
        reduce(lambda a, b: a & b, conditions),
        equation_relation(equation),
    )


def _labels(index: Index) -> tuple[str, ...]:
    """The GAMS labels of `index` (GAMS labels are texts)."""
    return tuple(str(label) for label in index)


def _at(labels: tuple[str, ...]) -> tuple[str, ...] | EllipsisType:
    """The subscript of the entry at `labels`: `...` for a scalar symbol."""
    return labels if labels else ...


def _symbol[S: gp.Parameter | gp.Variable](
    container: gp.Container, name: str, kind: type[S]
) -> S:
    symbol = container.data.get(name)
    if not isinstance(symbol, kind):
        raise ValueError(f"The model has no {kind.__name__.lower()} named '{name}'.")
    return symbol


def _drop_record(equation: gp.Equation, labels: tuple[str, ...]) -> None:
    """Remove the record of the equation's instance at `labels`, if it has one:
    a solve does not remove the records of instances it no longer generates."""
    records = equation.records
    if records is None or records.empty:
        return
    mask = None
    for position, label in enumerate(labels):
        matches = records.iloc[:, position].astype(str) == label
        mask = matches if mask is None else mask & matches
    if mask is not None and mask.any():
        equation.setRecords(records[~mask].reset_index(drop=True))


def _in_domain(
    symbol: gp.Parameter | gp.Variable | gp.Equation, labels: tuple[str, ...]
) -> bool:
    """Whether `labels` is an index of `symbol`'s domain: each label a member of
    the set at its position (any label for the universe "*")."""
    if len(labels) != symbol.dimension:
        return False
    for domain, label in zip(symbol.domain, labels):
        if not isinstance(domain, gp.Set | gp.Alias):
            continue  # the universe "*" or a relaxed domain: any label
        records = domain.records
        if records is None or label not in set(records.iloc[:, 0].astype(str)):
            return False
    return True


def _instance(
    container: gp.Container, name: str, index: Index
) -> tuple[gp.Variable, tuple[str, ...]]:
    """The variable named `name` and the labels of its instance at `index`,
    checked to be one it has: one with a record, or, as a model not solved yet
    (e.g. a GAMSPy restore runs its file again) has no records, one in its
    domain."""
    variable = _symbol(container, name, gp.Variable)
    labels = _labels(index)
    if len(labels) != variable.dimension or (
        labels and _row(variable, labels) is None and not _in_domain(variable, labels)
    ):
        raise ValueError(f"The variable '{name}' has no instance at {index}.")
    return variable, labels


def _row(variable: gp.Variable, labels: tuple[str, ...]) -> dict | None:
    """The record of the variable's instance at `labels`, None if it has none."""
    records = variable.records
    if records is None or records.empty:
        return None
    mask = None
    for position, label in enumerate(labels):
        matches = records.iloc[:, position].astype(str) == label
        mask = matches if mask is None else mask & matches
    rows = records if mask is None else records[mask]
    return None if rows.empty else rows.iloc[0].to_dict()


def _bounds(variable: gp.Variable, labels: tuple[str, ...]) -> tuple[float, float]:
    """The instance's (lower, upper) bounds now: those of its type's defaults if
    it has no record yet."""
    row = _row(variable, labels)
    if row is None:
        row = variable._default_records
    return float(row["lower"]), float(row["upper"])


def _saved_bounds(model: gp.Model) -> dict[tuple[str, tuple[str, ...]], tuple]:
    saved = getattr(model, _BOUNDS_BEFORE_FIX, None)
    if saved is None:
        saved = {}
        setattr(model, _BOUNDS_BEFORE_FIX, saved)
    return saved


def _relaxed(model: gp.Model, change: RelaxChange, position: int) -> gp.Model:
    """`model` with the equation (or instance) `change`, the `position`-th
    change, names relaxed (see apply_changes); rebuilt the first time that
    equation is relaxed.

    An instance must be one GAMS generates: its written domain where its $
    conditions hold (as the elastic model computes them). A model that stopped
    infeasible lists no instances, so validate_changes could only check the
    labels against the index sets; an instance a condition leaves out raises
    InvalidChangeError, as validate_changes does for a listed constraint."""
    equation = _equation(model, change.constraint)
    labels = _labels(change.index or ())
    if labels and not _in_domain(equation, labels):
        raise ValueError(
            f"The constraint '{change.constraint}' has no instance at {change.index}."
        )
    if labels and labels not in _generated(model.container, equation):
        raise InvalidChangeError(
            position,
            _entry_text(change.constraint, change.index or ()),
            f"the constraint '{change.constraint}' has no instance at "
            f"{tuple(change.index or ())}: its condition leaves it out. Give an "
            "instance the constraint has, or omit the index to relax every "
            "instance.",
        )
    relaxed: dict[str, int] = getattr(model, _RELAXED, None) or {}
    number = relaxed.get(equation.name)
    if number is None:
        number = len(relaxed) + 1
        model = _with_slacks(model, equation, number)
        relaxed = {**relaxed, equation.name: number}
        setattr(model, _RELAXED, relaxed)
    container = model.container
    positions = equation_positions(equation)
    penalty = _symbol(container, f"{_RELAX}{number}_p", gp.Parameter)
    slacks = [
        symbol
        for side in "lu"
        if isinstance(
            symbol := container.data.get(f"{_RELAX}{number}_{side}"), gp.Variable
        )
    ]
    at = labels or (tuple(positions) if positions else ...)
    penalty[at] = change.penalty
    for slack in slacks:
        slack.up[at] = gp.SpecialValues.POSINF
    return model


def _with_slacks(model: gp.Model, equation: gp.Equation, number: int) -> gp.Model:
    """`model` rebuilt with `equation` defined again with its slacks (the
    `number`-th relaxed) and its objective paying their penalty; every slack
    bounded to 0 until a relaxation gives its instance a penalty."""
    if model.sense not in (gp.Sense.MIN, gp.Sense.MAX):
        raise ValueError(
            f"The GAMSPy model '{model.name}' has no objective to pay the penalty of "
            "a relaxed constraint."
        )
    container = model.container
    relation = equation_relation(equation)
    sides = relaxed_sides(relation)
    if not sides:
        raise ValueError(
            f"The constraint '{equation.name}' ({relation.operator}) has no limit to "
            "relax."
        )
    positions = equation_positions(equation)
    domain = equation.domain
    slacks = {}
    for side in sides:
        slack = gp.Variable(
            container,
            f"{_RELAX}{number}_{side[0]}",
            type="positive",
            domain=domain,
            description=f"How far the {side} limit of {equation.name} gives way",
        )
        slack.up[tuple(positions) if positions else ...] = 0
        slacks[side] = slack[*positions] if positions else slack
    penalty = gp.Parameter(
        container,
        f"{_RELAX}{number}_p",
        domain=domain,
        description=f"Penalty per unit a limit of {equation.name} gives way",
    )
    conditions = definition_conditions(equation_definition(equation))
    assign_equation(
        equation,
        positions,
        reduce(lambda a, b: a & b, conditions) if conditions else None,
        relaxed_relation(relation, slacks.get("lower"), slacks.get("upper")),
    )
    at = penalty[*positions] if positions else penalty
    total = reduce(lambda a, b: a + b, slacks.values())
    paid = sum_over_positions(positions, at * total)
    own = model._objective
    objective = own + paid if model.sense == gp.Sense.MIN else own - paid
    return _rebuilt(model, list(model.equations), objective)


def relaxation(model: gp.Model) -> Relaxation | None:
    """What the model's relaxed equations did in its last solve; None if it
    has none."""
    relaxed: dict[str, int] | None = getattr(model, _RELAXED, None)
    if not relaxed:
        return None
    termination = to_termination_condition(model.status, model.solve_status)
    if not has_solution(termination):
        return Relaxation(objective_value=None, objective_without_penalty=None)
    container = model.container
    limits = []
    paid = 0.0
    for name, number in relaxed.items():
        penalty = _symbol(container, f"{_RELAX}{number}_p", gp.Parameter)
        penalties = _levels(penalty, "value")
        for side, letter in _SIDES:
            slack = container.data.get(f"{_RELAX}{number}_{letter}")
            if not isinstance(slack, gp.Variable):
                continue
            for labels, amount in _levels(slack, "level").items():
                paid += penalties.get(labels, 0.0) * amount
                if amount > _NONZERO:
                    limits.append(
                        RelaxedLimit(
                            constraint=name, index=labels, side=side, amount=amount
                        )
                    )
    objective = float(model.objective_value)
    sign = 1 if model.sense == gp.Sense.MIN else -1
    return Relaxation(
        objective_value=objective,
        objective_without_penalty=objective - sign * paid,
        limits=tuple(limits),
    )


def _levels(
    symbol: gp.Variable | gp.Parameter, column: str
) -> dict[tuple[str, ...], float]:
    """`column` of each record of `symbol`, by its labels (() for a scalar)."""
    records = symbol.records
    if records is None or records.empty:
        return {}
    dimension = symbol.dimension
    return {
        tuple(str(label) for label in row[:dimension]): float(value)
        for row, value in zip(
            records.itertuples(index=False, name=None), records[column], strict=True
        )
    }


def _generated(
    container: gp.Container, equation: gp.Equation
) -> tuple[Index | None, ...]:
    """The instances of `equation` GAMS generates (labels as text), computed
    into a helper set of OptiChat's own."""
    positions = equation_positions(equation)
    conditions = definition_conditions(equation_definition(equation))
    condition = reduce(lambda a, b: a & b, conditions) if conditions else None
    name = _unique_prefix(container, f"{HELPER_PREFIX}instances")
    return _instances(container, name, equation, positions, condition)
