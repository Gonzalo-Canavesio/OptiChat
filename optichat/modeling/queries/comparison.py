from collections.abc import Sequence
from typing import Any, Literal

from optichat.modeling.core.structure import (
    Constraint,
    Index,
    Label,
    ModelStructure,
    Parameter,
    Variable,
    VariableValue,
)
from optichat.modeling.core.termination import TerminationCondition, has_solution
from optichat.modeling.queries.common import (
    MAX_ENTRIES,
    QueryError,
    _check_page,
    _index_key,
    _Indexed,
    _instance,
    _numeric,
    _paginate,
    _Result,
)

VALUE_TOLERANCE = 1e-6
"""Smallest change of a variable's value, relative to the size of the value (at
least 1), that a comparison of two versions reports as a change."""


class ListPage[T](_Result):
    """One page of a list of a result that holds several lists, all paged by
    the same offset."""

    items: tuple[T, ...]
    total: int
    """Items in the whole list."""
    offset: int
    next_offset: int | None
    """Offset of the next page; None if this is the last one."""


class ObjectiveComparison(_Result):
    """The objective of two versions and how it changes from `a` to `b`."""

    sense: Literal["minimize", "maximize"]
    """The sense of `b`'s objective."""
    a_status: TerminationCondition
    b_status: TerminationCondition
    a_value: float | None
    """None if solving `a` found no solution."""
    b_value: float | None
    change: float | None
    """`b_value - a_value`; None unless both have a value."""
    relative_change: float | None
    """`change / |a_value|`; None without `change` or when `a_value` is 0."""


class ParameterDifference(_Result):
    """A parameter entry whose value differs between two versions, or that only
    one of them stores with a value the other does not give it."""

    parameter: str
    index: Index
    a_value: Label | tuple[Label, ...] | None
    """Its value in `a`: the stored one, or else `a`'s unlisted parameter value
    (None: no value)."""
    b_value: Label | tuple[Label, ...] | None
    a_stored: bool
    """Whether `a` stores the entry."""
    b_stored: bool


class VariableState(_Result):
    """The bounds and fixing of one variable instance in one version."""

    lower: float | None
    upper: float | None
    fixed: bool
    fixed_value: float | None
    """Its value when it is fixed; None when it is not fixed, or when the
    version has no solution (its structure then stores no values)."""


class VariableDifference(_Result):
    """A variable instance whose bounds or fixing differ between two
    versions."""

    variable: str
    index: Index
    a: VariableState | None
    """In `a`; None if `a` has no such instance."""
    b: VariableState | None


class ValueChange(_Result):
    """A variable instance whose solution value changed between two versions
    by more than `VALUE_TOLERANCE`."""

    variable: str
    index: Index
    a_value: float
    b_value: float
    change: float
    """`b_value - a_value`."""


class BindingChange(_Result):
    """A constraint instance active (binding) in one version and not in the
    other, by the read tools' notion of active (`ConstraintInstance.active`)."""

    constraint: str
    index: Index
    a_slack: float | None
    b_slack: float | None


class ConstraintPresence(_Result):
    """A constraint, or one instance of it, that only one of two versions has
    (e.g. deactivated in the other)."""

    constraint: str
    index: Index | None
    """The instance; None for the whole constraint."""
    in_a: bool
    in_b: bool


class VersionComparison(_Result):
    """What differs between two versions of a model, from `a` to `b`: the
    objective, the data (parameter entries, variable bounds and fixings) and,
    when both have a solution, the solution (variable values, binding
    constraint instances). Every list is paged by the same offset."""

    kind: Literal["version_comparison"] = "version_comparison"
    a: str
    """The name of the first version."""
    b: str
    """The name of the second version."""
    objective: ObjectiveComparison
    solutions_compared: bool
    """Whether both versions have a solution, so their values and binding
    constraints were compared; when False, those lists are empty."""
    parameters: ListPage[ParameterDifference]
    """In `a`'s order, then the entries only `b` stores."""
    variable_data: ListPage[VariableDifference]
    """In `a`'s order, then the instances only `b` has."""
    constraint_presence: ListPage[ConstraintPresence]
    """The constraints only one version has, and the instances only one has of
    a constraint both have (when both list its instances); in `a`'s order, then
    those only `b` has."""
    values: ListPage[ValueChange]
    """The largest absolute change first."""
    became_binding: ListPage[BindingChange]
    """Active in `b`, not in `a`; in `a`'s order."""
    stopped_binding: ListPage[BindingChange]
    """Active in `a`, not in `b`; in `a`'s order."""


def compare_versions(
    a: ModelStructure,
    b: ModelStructure,
    *,
    a_name: str,
    b_name: str,
    offset: int = 0,
    limit: int = MAX_ENTRIES,
) -> VersionComparison | QueryError:
    """What differs from the version `a` (named `a_name`) to `b`, each list
    `limit` items from `offset`: the objective; the parameter entries and the
    variable bounds and fixings that differ; the constraints, and instances,
    only one version has (e.g. deactivated in the other); and, when both have
    a solution, the variable values that changed by more than
    `VALUE_TOLERANCE` (the largest change first) and the constraint instances
    that became or stopped being active (binding). Components are matched by
    name and entries by index, so a component only one version has is compared
    entry by entry against nothing."""
    if error := _check_page(offset, limit):
        return error
    a_value = a.solution.objective_value
    b_value = b.solution.objective_value
    change = None if a_value is None or b_value is None else b_value - a_value
    objective = ObjectiveComparison(
        sense=b.objective.sense,
        a_status=a.solution.status,
        b_status=b.solution.status,
        a_value=a_value,
        b_value=b_value,
        change=change,
        relative_change=None
        if change is None or a_value == 0 or a_value is None
        else change / abs(a_value),
    )
    solved = has_solution(a.solution.status) and has_solution(b.solution.status)
    values: list[ValueChange] = []
    became: list[BindingChange] = []
    stopped: list[BindingChange] = []
    if solved:
        values = _value_changes(a, b)
        became, stopped = _binding_changes(a, b)

    def page[T](items: list[T]) -> ListPage[T]:
        shown, paging = _paginate(items, offset, limit)
        return ListPage[T](
            items=tuple(shown),
            total=paging["total"],
            offset=offset,
            next_offset=paging["next_offset"],
        )

    return VersionComparison(
        a=a_name,
        b=b_name,
        objective=objective,
        solutions_compared=solved,
        parameters=page(_parameter_differences(a, b)),
        variable_data=page(_variable_differences(a, b)),
        constraint_presence=page(_constraint_presence(a, b)),
        values=page(values),
        became_binding=page(became),
        stopped_binding=page(stopped),
    )


def _matched[T: _Indexed](
    a: Sequence[T], b: Sequence[T]
) -> list[tuple[Index, T | None, T | None]]:
    """The entries of `a` and `b` paired by index (labels as `_index_key` reads
    them), in `a`'s order, then those only `b` has."""
    in_b = {_index_key(entry.index): entry for entry in b}
    pairs: list[tuple[Index, T | None, T | None]] = []
    for entry in a:
        pairs.append((entry.index, entry, in_b.pop(_index_key(entry.index), None)))
    pairs += [(entry.index, None, entry) for entry in in_b.values()]
    return pairs


def _by_name[T: Parameter | Variable | Constraint](
    a: Sequence[T], b: Sequence[T]
) -> list[tuple[str, Sequence[Any], Sequence[Any]]]:
    """The components of `a` and `b` paired by name, with their entries, in
    `a`'s order, then those only `b` has (no entries on the missing side)."""
    in_b = {component.name: component for component in b}
    pairs: list[tuple[str, Sequence[Any], Sequence[Any]]] = []
    for component in a:
        other = in_b.pop(component.name, None)
        pairs.append(
            (component.name, component.values, () if other is None else other.values)
        )
    pairs += [(c.name, (), c.values) for c in in_b.values()]
    return pairs


def _parameter_differences(
    a: ModelStructure, b: ModelStructure
) -> list[ParameterDifference]:
    differences = []
    for name, a_values, b_values in _by_name(a.parameters, b.parameters):
        for index, in_a, in_b in _matched(a_values, b_values):
            a_value = a.unlisted_parameter_value if in_a is None else in_a.value
            b_value = b.unlisted_parameter_value if in_b is None else in_b.value
            if a_value != b_value:
                differences.append(
                    ParameterDifference(
                        parameter=name,
                        index=index,
                        a_value=a_value,
                        b_value=b_value,
                        a_stored=in_a is not None,
                        b_stored=in_b is not None,
                    )
                )
    return differences


def _variable_state(value: VariableValue | None) -> VariableState | None:
    if value is None:
        return None
    return VariableState(
        lower=value.lower,
        upper=value.upper,
        fixed=value.fixed,
        fixed_value=value.value if value.fixed else None,
    )


def _variable_differences(
    a: ModelStructure, b: ModelStructure
) -> list[VariableDifference]:
    differences = []
    for name, a_values, b_values in _by_name(a.variables, b.variables):
        for index, in_a, in_b in _matched(a_values, b_values):
            a_state, b_state = _variable_state(in_a), _variable_state(in_b)
            if a_state != b_state:
                differences.append(
                    VariableDifference(variable=name, index=index, a=a_state, b=b_state)
                )
    return differences


def _constraint_presence(
    a: ModelStructure, b: ModelStructure
) -> list[ConstraintPresence]:
    """The constraints only one version has and, of a constraint both have and
    both list instances of, the instances only one has."""
    presence = []
    b_constraints = {constraint.name: constraint for constraint in b.constraints}
    for constraint in a.constraints:
        other = b_constraints.pop(constraint.name, None)
        if other is None:
            presence.append(
                ConstraintPresence(
                    constraint=constraint.name, index=None, in_a=True, in_b=False
                )
            )
            continue
        if not constraint.values or not other.values:
            continue  # a version that lists none tells nothing about them
        for index, a_value, b_value in _matched(constraint.values, other.values):
            if a_value is None or b_value is None:
                presence.append(
                    ConstraintPresence(
                        constraint=constraint.name,
                        index=index,
                        in_a=a_value is not None,
                        in_b=b_value is not None,
                    )
                )
    presence += [
        ConstraintPresence(constraint=name, index=None, in_a=False, in_b=True)
        for name in b_constraints
    ]
    return presence


def _value_changes(a: ModelStructure, b: ModelStructure) -> list[ValueChange]:
    """The variable instances both versions have whose value changed by more
    than `VALUE_TOLERANCE`, the largest absolute change first."""
    changes = []
    for name, a_values, b_values in _by_name(a.variables, b.variables):
        for index, in_a, in_b in _matched(a_values, b_values):
            if in_a is None or in_b is None:
                continue
            before, after = _numeric(in_a.value), _numeric(in_b.value)
            if before is None or after is None:
                continue
            size = max(1.0, abs(before), abs(after))
            if abs(after - before) > VALUE_TOLERANCE * size:
                changes.append(
                    ValueChange(
                        variable=name,
                        index=index,
                        a_value=before,
                        b_value=after,
                        change=after - before,
                    )
                )
    changes.sort(key=lambda change: abs(change.change), reverse=True)
    return changes


def _binding_changes(
    a: ModelStructure, b: ModelStructure
) -> tuple[list[BindingChange], list[BindingChange]]:
    """The constraint instances both versions have that are active only in
    `b` (became binding) and only in `a` (stopped being binding)."""
    became: list[BindingChange] = []
    stopped: list[BindingChange] = []
    for name, a_values, b_values in _by_name(a.constraints, b.constraints):
        for index, in_a, in_b in _matched(a_values, b_values):
            if in_a is None or in_b is None:
                continue
            before, after = _instance(in_a, False), _instance(in_b, False)
            if before.active == after.active:
                continue
            change = BindingChange(
                constraint=name,
                index=index,
                a_slack=before.slack,
                b_slack=after.slack,
            )
            (became if after.active else stopped).append(change)
    return became, stopped
