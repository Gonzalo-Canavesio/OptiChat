import difflib
import math
import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, get_args

from pydantic import BaseModel, ConfigDict

from optichat.modeling.structure import (
    Constraint,
    ConstraintValue,
    ExpressionForm,
    ExpressionValue,
    Index,
    IndexedSet,
    Label,
    ModelSet,
    ModelStructure,
    NamedExpression,
    Objective,
    Parameter,
    ParameterRate,
    ParameterValue,
    SetAlias,
    SetMembers,
    SlackRate,
    Variable,
    VariableValue,
)
from optichat.modeling.termination import (
    TerminationCondition,
    has_solution,
    stopped_by_limit,
)

MAX_ENTRIES = 50
"""Most entries (components, values, members) one query returns."""
_MAX_SIMILAR = 5
_DOC_LENGTH = 160
MAX_TEXT = 2000
"""Most characters of an expression or a rule's source one query returns: a
modeling language may expand an objective into every one of its terms."""

ComponentKind = Literal[
    "set",
    "indexed_set",
    "alias",
    "parameter",
    "variable",
    "constraint",
    "expression",
    "objective",
]
COMPONENT_KINDS: tuple[ComponentKind, ...] = get_args(ComponentKind)

NoDualsReason = Literal["mip", "not_lp", "no_solution", "stopped_by_limit"]
"""Why a structure shows no duals or reduced costs: a MIP, where they do not
apply; a model that is neither an LP nor a MIP; a model without a solution; or
a solve cut short by a limit, whose solution has none."""

ACTIVE_TOLERANCE = 1e-6
"""Largest slack, relative to the size of the bound (at least 1), at which a
constraint instance still counts as active (holding at one of its bounds)."""

VALUE_TOLERANCE = 1e-6
"""Smallest change of a variable's value, relative to the size of the value (at
least 1), that a comparison of two versions reports as a change."""

IndexFilter = Sequence[Label | None]
"""One label per index position, None for any label at that position."""

SortKey = Literal["value", "reduced_cost", "body", "slack", "dual"]
"""A numeric column of a component's entries that they can be sorted by."""
SORT_KEYS: dict[ComponentKind, tuple[SortKey, ...]] = {
    "parameter": ("value",),
    "variable": ("value", "reduced_cost"),
    "expression": ("value",),
    "constraint": ("body", "slack", "dual"),
}
"""The columns each kind of component can be sorted by; the other kinds cannot be
sorted."""

SortOrder = Literal["ascending", "descending", "largest_magnitude"]
"""Smallest first, largest first, or largest absolute value first."""
SORT_ORDERS: tuple[SortOrder, ...] = get_args(SortOrder)

ChangeMode = Literal["absolute", "plus_minus", "plus", "minus", "times"]
"""How a scenario change gives the range of an entry's new value: "absolute"
[low, high]; "plus_minus" [value - amount, value + amount]; "plus" [value,
value + amount]; "minus" [value - amount, value]; "times" [value x low, value x
high] (a factor, e.g. 0.9 to 1.1 for +-10%)."""
CHANGE_MODES: tuple[ChangeMode, ...] = get_args(ChangeMode)
_MODE_NUMBERS: dict[ChangeMode, tuple[str, ...]] = {
    "absolute": ("low", "high"),
    "plus_minus": ("amount",),
    "plus": ("amount",),
    "minus": ("amount",),
    "times": ("low", "high"),
}
"""The numbers each mode takes, in order."""

Distribution = Literal["uniform", "normal"]
"""How a scenario draws an entry's new value in its range: uniformly, or from a
normal centered in the range with a standard deviation of a sixth of it, clipped
to the range."""
DISTRIBUTIONS: tuple[Distribution, ...] = get_args(Distribution)

DEFAULT_SCENARIOS = 40
"""Scenarios a scenario check draws when not told how many."""
MAX_SCENARIOS = 1000
"""Most scenarios one scenario check draws."""
DEFAULT_SEED = 1
"""The seed of a scenario check's random draws when not given one, so the same
check always draws the same scenarios."""
MAX_CHANGED_ENTRIES = 200
"""Most parameter entries one scenario check changes."""

_AnyComponent = (
    ModelSet
    | IndexedSet
    | SetAlias
    | Parameter
    | Variable
    | Constraint
    | NamedExpression
    | Objective
)


class _Result(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class QueryError(_Result):
    """What was wrong with a query, so an agent can correct it."""

    kind: Literal["error"] = "error"
    message: str
    similar_names: tuple[str, ...] = ()
    """Names of components close to an unknown name, the closest first."""


class SortApplied(_Result):
    """How the matching entries were sorted, before paging."""

    by: SortKey
    order: SortOrder
    without_value: int
    """Matching entries without that value (none, not a number, or not shown),
    placed last in their original order."""


class _Page(_Result):
    total: int
    """Entries matching the query, in all its pages."""
    offset: int
    """Position, among them, of the first entry returned."""
    truncated: bool
    """Whether entries matching the query were left out of this page."""
    next_offset: int | None
    """Offset of the next page; None if this is the last one."""
    hint: str = ""
    """When an index filter matched nothing, where its labels do appear (e.g. at
    another position), so the filter can be corrected; empty otherwise."""
    sort: SortApplied | None = None
    """How the matching entries were sorted; None if they keep the structure's
    order."""


class ComponentSummary(_Result):
    name: str
    kind: ComponentKind
    index_sets: tuple[str, ...]
    """Sets it is indexed by; () if it is scalar or it has no index (a set, an
    alias, the objective)."""
    size: int | None
    """Its entries: members of a set, values of a parameter, variable or named
    expression, instances of a constraint; None when unknown or infinite."""
    doc: str
    """The start of its documentation in the model; empty if it has none."""


class ComponentList(_Page):
    kind: Literal["component_list"] = "component_list"
    components: tuple[ComponentSummary, ...]


class ValueSummary(_Result):
    """Numbers over every entry matching the query, not only the page returned."""

    numeric: int
    """Entries whose value is a number."""
    nonzero: int
    """Entries whose value is a nonzero number."""
    without_value: int
    """Entries with no value (no solution, or a value that is not stored)."""
    minimum: float | None
    maximum: float | None


class SetValues(_Page):
    kind: Literal["set"] = "set"
    name: str
    doc: str
    domain: tuple[str, ...]
    infinite: bool
    """Whether its members cannot be listed; `members` is then empty."""
    members: tuple[Index, ...]


class IndexedSetValues(_Page):
    kind: Literal["indexed_set"] = "indexed_set"
    name: str
    doc: str
    index_sets: tuple[str, ...]
    members: tuple[SetMembers, ...]
    """Its members at each index matching the query."""


class AliasInfo(_Result):
    kind: Literal["alias"] = "alias"
    name: str
    doc: str
    alias_of: str
    """The set it is another name for, which holds its members."""


class ParameterValues(_Page):
    kind: Literal["parameter"] = "parameter"
    name: str
    doc: str
    index_sets: tuple[str, ...]
    mutable: bool
    values: tuple[ParameterValue, ...]
    """Its stored values. An index not stored is not listed here: its value is
    `unlisted_value`."""
    unlisted_value: float | None
    """The value of an index of the parameter that is not stored (the structure's
    `unlisted_parameter_value`): e.g. 0.0, or None if such an index has no
    value."""
    unlisted_index: Index | None = None
    """When the index filter names one index, a label at every position, that is
    valid (each label is stored at its position) but is not stored itself: that
    index, which has `unlisted_value`. None otherwise."""
    summary: ValueSummary


class VariableValues(_Page):
    kind: Literal["variable"] = "variable"
    name: str
    doc: str
    index_sets: tuple[str, ...]
    value_domains: tuple[str, ...] | None
    values: tuple[VariableValue, ...]
    """Its values; their reduced costs are None when the result shows none."""
    summary: ValueSummary
    """Over the solution values."""
    reduced_costs: ValueSummary | None
    """Over the reduced costs of every matching value; None when the result shows
    no reduced costs."""
    no_duals_reason: NoDualsReason | None
    """Why the values show no reduced costs; None when they show them."""


class ConstraintInstance(_Result):
    """One instance of a constraint at the solution."""

    index: Index
    body: float | None
    """The value of its body (the side with the variables); None without a
    solution. Only the slack means the same in every modeling language."""
    lower: float | None
    """Its lower bound, as the language normalizes it; None if it has none."""
    upper: float | None
    """Its upper bound, as `lower`; None if it has none."""
    slack: float | None
    """How far the body is from its nearest bound: the smaller of `body - lower`
    and `upper - body` (negative if a bound is violated); None without a
    solution or without bounds."""
    active: bool
    """Whether the body is at one of its bounds (the slack is within
    `ACTIVE_TOLERANCE`)."""
    dual: float | None
    """How much the objective changes per unit increase of the bound that holds
    it; None when the result shows no duals (see `ConstraintValues.duals`)."""


class ConstraintSummary(_Result):
    """Numbers over every instance matching the query, not only the page
    returned."""

    active: int
    """Instances at one of their bounds."""
    nonzero_duals: int
    """Instances with a nonzero dual; 0 when the result shows no duals."""
    minimum_dual: float | None
    maximum_dual: float | None


class ConstraintValues(_Page):
    """A constraint's definition and its instances at the solution."""

    kind: Literal["constraint"] = "constraint"
    name: str
    doc: str
    index_sets: tuple[str, ...]
    expression: str
    expression_form: ExpressionForm
    """How to read `expression` if the constraint is indexed (the structure's
    `expression_form`)."""
    size: int | None
    senses: tuple[str, ...] | None
    sets: tuple[str, ...] | None
    parameters: tuple[str, ...]
    variables: tuple[str, ...]
    expressions: tuple[str, ...]
    rule_source: str
    instances: tuple[ConstraintInstance, ...]
    summary: ConstraintSummary
    duals: bool
    """Whether the instances show their duals: an LP with a solution the solver
    finished with (not one it was stopped by a limit with)."""
    no_duals_reason: NoDualsReason | None
    """Why the instances show no duals; None when they show them."""


class ExpressionValues(_Page):
    kind: Literal["expression"] = "expression"
    name: str
    doc: str
    index_sets: tuple[str, ...]
    expression: str
    expression_form: ExpressionForm
    """How to read `expression` if the named expression is indexed (the
    structure's `expression_form`)."""
    size: int | None
    parameters: tuple[str, ...]
    variables: tuple[str, ...]
    expressions: tuple[str, ...]
    rule_source: str
    values: tuple[ExpressionValue, ...]
    summary: ValueSummary


class ObjectiveInfo(_Result):
    kind: Literal["objective"] = "objective"
    name: str
    doc: str
    sense: Literal["minimize", "maximize"]
    expression: str
    parameters: tuple[str, ...]
    variables: tuple[str, ...]
    expressions: tuple[str, ...]
    value: float | None
    """Its value in the solution; None if solving found no solution."""
    status: TerminationCondition
    infeasible: bool
    has_duals: bool
    """Whether the solution has the duals of the constraints and the reduced costs
    of the variables (the structure's `has_duals`)."""
    no_duals_reason: NoDualsReason | None
    """Why it has none; None when it has them."""


ComponentValues = (
    SetValues
    | IndexedSetValues
    | AliasInfo
    | ParameterValues
    | VariableValues
    | ConstraintValues
    | ExpressionValues
    | ObjectiveInfo
)


class InstanceRef(_Result):
    """One constraint instance."""

    constraint: str
    index: Index


class ParameterUse(_Result):
    """One constraint instance whose slacks change with a parameter entry, at the
    solution, with the variables kept at their solution values."""

    constraint: str
    index: Index
    lower_slack: float | None
    """`body - lower` now; None without a lower bound."""
    upper_slack: float | None
    """`upper - body` now; None without an upper bound."""
    lower_rate: float | None
    """Change of the lower slack per unit increase of the entry; None without a
    lower bound."""
    upper_rate: float | None
    """Change of the upper slack per unit increase of the entry; None without an
    upper bound."""
    linear: bool
    """Whether the slacks are linear in the entry, so the limits are exact."""
    rise_limit: float | None
    """How much the entry can rise before a slack of this instance reaches 0;
    None if a rise never makes it reach 0."""
    fall_limit: float | None
    """How much the entry can fall before a slack reaches 0; None if a fall never
    makes it reach 0."""
    dual: float | None
    """The instance's dual; None when the result shows no duals."""
    objective_rate: float | None
    """What this instance adds to the objective's exact rate (`dual` times the
    rate of the slack whose bound holds the instance, with the sign of a bound
    increase); None when the result shows no duals or the instance has none."""


class Headroom(_Result):
    """How much an entry can move in one direction, alone, before the current
    solution violates a constraint instance."""

    limit: float | None
    """The smallest limit over every instance; None if none limits it
    (unlimited)."""
    limiting: tuple[InstanceRef, ...]
    """The instances with that smallest limit, at most `MAX_ENTRIES`."""
    limiting_total: int
    """How many instances have that smallest limit."""


class ParameterEffects(_Page):
    """How the slacks of the constraints and the objective change with one
    parameter entry, read from the rates stored at the solution."""

    kind: Literal["parameter_effects"] = "parameter_effects"
    name: str
    doc: str
    index_sets: tuple[str, ...]
    index: Index
    """The entry; () for a scalar parameter."""
    value: Label | tuple[Label, ...] | None
    """Its current value."""
    mutable: bool
    """Whether it can change in the built model; when False, nothing below
    applies and the rest of the result is empty."""
    rates_available: bool
    """Whether the model has a solution, so rates were computed."""
    uses: tuple[ParameterUse, ...]
    """The page of instances whose slacks change with the entry, the tightest
    limit (rise or fall) first."""
    not_computed: int
    """Constraint instances whose rates could not be computed, so the entry may
    appear in them too."""
    rise: Headroom | None
    """How much it can rise; None when rates are not available."""
    fall: Headroom | None
    """How much it can fall; None when rates are not available."""
    headroom_linear: bool
    """Whether every slack is linear in the entry, so the limits are exact (else
    they hold only approximately, for small changes)."""
    objective_computed: bool
    """Whether the objective's rates were computed."""
    objective_direct_rate: float | None
    """How the objective's expression changes per unit increase of the entry,
    with the variables kept at their values; None if the entry is not in it."""
    objective_direct_linear: bool
    objective_rate: float | None
    """The exact rate of the objective per unit increase of the entry, through
    the duals (LP only, small changes): the direct rate plus every instance's
    `objective_rate`; None when it is not available."""
    objective_rate_linear: bool
    """Whether every rate in `objective_rate` is linear in the entry."""
    missing_duals: int
    """Instances where the entry appears whose dual the solver did not report;
    the objective rate is not given when there are any."""
    no_duals_reason: NoDualsReason | None
    """Why the objective's exact rate is not given; None when the model has
    duals."""
    appears: bool
    """Whether the entry has a stored (nonzero) rate in some constraint instance
    or in the objective (as far as rates were computed)."""
    used_by: tuple[str, ...] = ()
    """Names of the constraints whose expression uses the parameter
    (`Constraint.parameters`), in the model's order. Only nonzero rates are
    stored, so an entry of a parameter used here without a stored rate has a
    rate of 0 at the current solution."""
    in_objective: bool = False
    """Whether the objective's expression uses the parameter
    (`Objective.parameters`)."""


@dataclass(frozen=True)
class ParameterChange:
    """How some entries of a parameter change in a scenario check."""

    parameter: str
    index: IndexFilter | None
    """One label per position, None for any label (each entry selected changes
    independently); None or () for a scalar parameter."""
    mode: str
    """One of `CHANGE_MODES`."""
    numbers: Sequence[float]
    """The numbers of `mode` (see `ChangeMode`)."""


class ChangeApplied(_Result):
    """A change of a scenario check, with the entries it selected."""

    parameter: str
    index: tuple[Label | None, ...]
    """As asked, None for any label; () for a scalar parameter."""
    mode: ChangeMode
    numbers: tuple[float, ...]
    entries: int
    """Entries it selected, each drawn independently in every scenario."""


class EntryRef(_Result):
    """One parameter entry."""

    parameter: str
    index: Index


class ViolatedInstance(_Result):
    """A constraint instance the current solution violates in some scenarios."""

    constraint: str
    index: Index
    scenarios: int
    """Scenarios in which it is violated."""
    worst: float
    """The largest amount by which the solution passes one of its bounds, over
    those scenarios."""
    bounds: Literal["lower", "upper", "both"]
    """Which of its bounds the solution passes; "both" when it passes the lower
    one in some scenarios and the upper one in others."""
    equality: bool
    """Whether it is an equality (equal bounds), which any change of its slack
    violates."""


class ScenarioCheck(_Page):
    """Whether the current solution, the variables kept at their values, still
    satisfies the constraints in random scenarios of several parameter entries
    changing at once, from the slack rates stored at the solution, without
    re-solving. The page is of `violations`."""

    kind: Literal["scenario_check"] = "scenario_check"
    changes: tuple[ChangeApplied, ...]
    entries: int
    """Entries changed, over every change."""
    scenarios: int
    seed: int
    distribution: Distribution
    available: bool
    """Whether the model has a solution, so its rates were computed; when False,
    nothing below applies."""
    checked_instances: int
    """Constraint instances whose slacks depend on some changed entry: the only
    ones a scenario can change."""
    feasible: int
    """Scenarios in which the current solution violates no instance."""
    violations: tuple[ViolatedInstance, ...]
    """The page of instances violated in some scenario, the most often violated
    first (then the worst violation)."""
    violated_equalities: int
    """Violated instances, over every page, that are equalities."""
    not_computed: int
    """Instances of constraints that use a changed parameter whose rates could
    not be computed, so the scenarios do not check them."""
    linear: bool
    """Whether every rate involved is linear in its entry."""
    shared_instances: int
    """Checked instances whose slacks depend on more than one changed entry: the
    check adds up their effects, exact unless two of those entries multiply each
    other there, which the stored rates cannot tell."""
    zero_rate: tuple[EntryRef, ...]
    """Changed entries of parameters some constraint uses, without a stored rate:
    their rate is 0 at the current solution, so they move no slack. At most
    `MAX_ENTRIES`."""
    zero_rate_total: int
    nowhere: tuple[EntryRef, ...]
    """Changed entries of parameters no constraint uses: they move no slack. At
    most `MAX_ENTRIES`."""
    nowhere_total: int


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


def list_components(
    structure: ModelStructure,
    kind: ComponentKind | None = None,
    pattern: str | None = None,
    offset: int = 0,
    limit: int = MAX_ENTRIES,
) -> ComponentList | QueryError:
    """The model's components, without their values: those of
    `kind` (every kind if None) whose name or documentation contains `pattern`
    (ignoring case; every
    name if None or empty), `limit` of them starting at `offset`."""
    if kind is not None and kind not in COMPONENT_KINDS:
        return QueryError(
            message=f"Unknown kind '{kind}'. Kinds: {', '.join(COMPONENT_KINDS)}."
        )
    if error := _check_page(offset, limit):
        return error
    needle = (pattern or "").casefold()
    matching = [
        _summary(component_kind, component)
        for component_kind, component in _components(structure)
        if (kind is None or component_kind == kind)
        and (needle in component.name.casefold() or needle in component.doc.casefold())
    ]
    page, paging = _paginate(matching, offset, limit)
    return ComponentList(
        components=tuple(page),
        **paging,
    )


def get_component(
    structure: ModelStructure,
    name: str,
    index: IndexFilter | None = None,
    offset: int = 0,
    limit: int = MAX_ENTRIES,
    sort_by: SortKey | None = None,
    order: SortOrder = "ascending",
) -> ComponentValues | QueryError:
    """The component named exactly `name`, with its entries at the indexes matching
    `index` (all of them if None), `limit` of them starting at `offset`. For a set,
    `index` filters its members, one label per position of a member.

    With `sort_by` (one of the component's `SORT_KEYS`), the matching entries are
    sorted by that column in `order` before paging; entries without that value go
    last, in their original order. The summaries do not depend on the order."""
    if error := _check_page(offset, limit):
        return error
    if order not in SORT_ORDERS:
        return QueryError(
            message=f"Unknown order '{order}'. Orders: {', '.join(SORT_ORDERS)}."
        )
    if sort_by is None and order != "ascending":
        return QueryError(
            message=f"The order '{order}' needs a column to sort by (sort_by)."
        )
    found: dict[str, tuple[ComponentKind, _AnyComponent]] = {
        component.name: (k, component) for k, component in _components(structure)
    }
    if name not in found:
        return QueryError(
            message=f"No component is named '{name}'.",
            similar_names=_similar(name, list(found)),
        )
    component_kind, component = found[name]
    sort = None
    if sort_by is not None:
        sort = _sort(component_kind, name, sort_by, order)
        if isinstance(sort, QueryError):
            return sort
    match component:
        case ModelSet():
            return _set_values(component, index, offset, limit)
        case IndexedSet():
            return _indexed_entries(structure, component, index, offset, limit)
        case SetAlias():
            return AliasInfo(name=name, doc=component.doc, alias_of=component.alias_of)
        case Parameter() | Variable() | NamedExpression():
            return _indexed_entries(structure, component, index, offset, limit, sort)
        case Constraint():
            return _constraint_values(structure, component, index, offset, limit, sort)
        case Objective():
            return ObjectiveInfo(
                name=name,
                doc=component.doc,
                sense=component.sense,
                expression=_cut(component.expression),
                parameters=component.parameters,
                variables=component.variables,
                expressions=component.expressions,
                value=structure.solution.objective_value,
                status=structure.solution.status,
                infeasible=structure.solution.is_infeasible,
                has_duals=structure.has_duals,
                no_duals_reason=no_duals_reason(structure),
            )
    raise AssertionError(f"Unhandled component kind {component_kind}")


def get_parameter_effects(
    structure: ModelStructure,
    name: str,
    index: Sequence[Label] | None = None,
    offset: int = 0,
    limit: int = MAX_ENTRIES,
) -> ParameterEffects | QueryError:
    """How the parameter entry `name`[`index`] (`index` one label per position,
    None or () for a scalar parameter) affects the current solution: the
    constraint instances whose slacks change with it, `limit` of them from
    `offset`, the tightest first; how much it can rise or fall before one of
    them is violated (S4); and the objective's exact rate (S9, an LP with
    duals). Only reads the rates stored in `structure`."""
    if error := _check_page(offset, limit):
        return error
    parameter = _parameter_named(structure, name)
    if isinstance(parameter, QueryError):
        return parameter
    entry = _parameter_entry(structure, parameter, tuple(index or ()))
    if isinstance(entry, QueryError):
        return entry
    entry_index, value = entry
    common: dict[str, Any] = {
        "name": name,
        "doc": parameter.doc,
        "index_sets": parameter.index_sets,
        "index": entry_index,
        "value": value,
        "mutable": parameter.mutable,
        "used_by": tuple(c.name for c in structure.constraints if name in c.parameters),
        "in_objective": name in structure.objective.parameters,
    }
    rates_available = parameter.mutable and has_solution(structure.solution.status)
    if not rates_available:
        _, paging = _paginate([], offset, limit)
        return ParameterEffects(
            **common,
            rates_available=False,
            uses=(),
            not_computed=0,
            rise=None,
            fall=None,
            headroom_linear=True,
            objective_computed=False,
            objective_direct_rate=None,
            objective_direct_linear=True,
            objective_rate=None,
            objective_rate_linear=True,
            missing_duals=0,
            no_duals_reason=no_duals_reason(structure),
            appears=False,
            **paging,
        )
    reason = no_duals_reason(structure)
    uses: list[ParameterUse] = []
    not_computed = 0
    for constraint in structure.constraints:
        for instance in constraint.values:
            if instance.rates is None:
                not_computed += 1
                continue
            rate = next(
                (r for r in instance.rates if _is_entry(r, name, entry_index)), None
            )
            if rate is not None:
                uses.append(_use(constraint.name, instance, rate, reason is None))
    objective_rates = structure.objective.rates
    direct = None
    if objective_rates is not None:
        direct = next(
            (r for r in objective_rates if _is_entry(r, name, entry_index)), None
        )
    missing_duals = sum(1 for use in uses if reason is None and use.dual is None)
    objective_rate = None
    objective_rate_linear = True
    if reason is None and objective_rates is not None and not missing_duals:
        objective_rate = (direct.rate if direct else 0.0) + sum(
            use.objective_rate or 0.0 for use in uses
        )
        objective_rate_linear = (direct is None or direct.linear) and all(
            use.linear for use in uses if use.objective_rate
        )
    ordered = sorted(uses, key=_tightest)
    page, paging = _paginate(ordered, offset, limit)
    return ParameterEffects(
        **common,
        rates_available=True,
        uses=tuple(page),
        not_computed=not_computed,
        rise=_headroom(uses, lambda use: use.rise_limit),
        fall=_headroom(uses, lambda use: use.fall_limit),
        headroom_linear=all(use.linear for use in uses),
        objective_computed=objective_rates is not None,
        objective_direct_rate=None if direct is None else direct.rate,
        objective_direct_linear=direct is None or direct.linear,
        objective_rate=objective_rate,
        objective_rate_linear=objective_rate_linear,
        missing_duals=missing_duals,
        no_duals_reason=reason,
        appears=bool(uses) or direct is not None,
        **paging,
    )


def _parameter_named(structure: ModelStructure, name: str) -> Parameter | QueryError:
    """The parameter named `name`, or an error with similar names."""
    parameters = {p.name: p for p in structure.parameters}
    if name not in parameters:
        kinds = {c.name: k for k, c in _components(structure)}
        message = f"No parameter is named '{name}'."
        if name in kinds:
            noun = kinds[name].replace("_", " ")
            message = f"'{name}' is not a parameter; its kind is {noun}."
        return QueryError(
            message=message,
            similar_names=_similar(name, list(parameters)),
        )
    return parameters[name]


def check_scenarios(
    structure: ModelStructure,
    changes: Sequence[ParameterChange],
    scenarios: int = DEFAULT_SCENARIOS,
    seed: int = DEFAULT_SEED,
    distribution: str = "uniform",
    offset: int = 0,
    limit: int = MAX_ENTRIES,
) -> ScenarioCheck | QueryError:
    """Draws `scenarios` random scenarios of `changes` (each entry selected drawn
    independently in its range, by `distribution`, with `seed`) and checks the
    current solution against each one, without re-solving (S5): per constraint
    instance whose stored rates involve a changed entry, new slack = slack +
    sum(rate x change), violated below -`ACTIVE_TOLERANCE` x max(1, |bound|).
    Only reads the rates stored in `structure`; `limit` violated instances from
    `offset`."""
    if error := _check_page(offset, limit):
        return error
    if isinstance(scenarios, bool) or not isinstance(scenarios, int):
        return QueryError(message=f"scenarios must be an integer, not {scenarios!r}.")
    if not 1 <= scenarios <= MAX_SCENARIOS:
        return QueryError(
            message=(
                f"The number of scenarios must be between 1 and {MAX_SCENARIOS}, "
                f"not {scenarios}."
            )
        )
    if isinstance(seed, bool) or not isinstance(seed, int):
        return QueryError(message=f"seed must be an integer, not {seed!r}.")
    if distribution not in DISTRIBUTIONS:
        return QueryError(
            message=(
                f"Unknown distribution '{distribution}'. Distributions: "
                f"{', '.join(DISTRIBUTIONS)}."
            )
        )
    if not changes:
        return QueryError(message="Give at least one change.")
    applied: list[ChangeApplied] = []
    entries: list[_Changed] = []
    seen: dict[tuple[str, tuple], int] = {}
    for number, change in enumerate(changes, start=1):
        selected = _change_entries(structure, change, number)
        if isinstance(selected, QueryError):
            return selected
        mode, numbers, chosen = selected
        for entry in chosen:
            key = (change.parameter, _index_key(entry.index))
            if key in seen:
                return QueryError(
                    message=(
                        f"The entry {_entry_text(change.parameter, entry.index)} is "
                        f"selected by changes {seen[key]} and {number}: give each "
                        "entry in one change only."
                    )
                )
            seen[key] = number
        if len(seen) > MAX_CHANGED_ENTRIES:
            return QueryError(
                message=(
                    f"The changes select more than {MAX_CHANGED_ENTRIES} entries "
                    f"(change {number} brings them to {len(seen)}): at most "
                    f"{MAX_CHANGED_ENTRIES} entries can change at once. Narrow "
                    "the index (fewer '*')."
                )
            )
        entries += chosen
        applied.append(
            ChangeApplied(
                parameter=change.parameter,
                index=tuple(change.index or ()),
                mode=mode,
                numbers=numbers,
                entries=len(chosen),
            )
        )
    common: dict[str, Any] = {
        "changes": tuple(applied),
        "entries": len(entries),
        "scenarios": scenarios,
        "seed": seed,
        "distribution": distribution,
    }
    if not has_solution(structure.solution.status):
        _, paging = _paginate([], offset, limit)
        return ScenarioCheck(
            **common,
            available=False,
            checked_instances=0,
            feasible=0,
            violations=(),
            violated_equalities=0,
            not_computed=0,
            linear=True,
            shared_instances=0,
            zero_rate=(),
            zero_rate_total=0,
            nowhere=(),
            nowhere_total=0,
            **paging,
        )
    position = {
        (entry.parameter, _index_key(entry.index)): k for k, entry in enumerate(entries)
    }
    changed_parameters = {entry.parameter for entry in entries}
    checked: list[_Checked] = []
    has_rate = [False] * len(entries)
    not_computed = 0
    for constraint in structure.constraints:
        uses_changed = not changed_parameters.isdisjoint(constraint.parameters)
        for instance in constraint.values:
            if instance.rates is None or instance.body is None:
                not_computed += uses_changed
                continue
            terms = []
            for rate in instance.rates:
                k = position.get((rate.parameter, _index_key(rate.index)))
                if k is not None:
                    terms.append((k, rate))
                    has_rate[k] = True
            if terms:
                checked.append(_Checked(constraint.name, instance, tuple(terms)))
    rng = random.Random(seed)
    feasible = 0
    counts = [0] * len(checked)
    worst = [0.0] * len(checked)
    sides: list[set[str]] = [set() for _ in checked]
    for _ in range(scenarios):
        deltas = [entry.draw(rng, distribution) for entry in entries]
        ok = True
        for c, item in enumerate(checked):
            passed = item.violations(deltas)
            if passed:
                ok = False
                counts[c] += 1
                for side, amount in passed:
                    sides[c].add(side)
                    worst[c] = max(worst[c], amount)
        feasible += ok
    violated = [
        ViolatedInstance(
            constraint=item.constraint,
            index=item.value.index,
            scenarios=counts[c],
            worst=worst[c],
            bounds="both"
            if len(sides[c]) == 2
            else ("lower" if "lower" in sides[c] else "upper"),
            equality=item.value.lower is not None
            and item.value.lower == item.value.upper,
        )
        for c, item in enumerate(checked)
        if counts[c]
    ]
    violated.sort(key=lambda v: (-v.scenarios, -v.worst))
    page, paging = _paginate(violated, offset, limit)
    used = {name for c in structure.constraints for name in c.parameters}
    zero_rate = [
        EntryRef(parameter=e.parameter, index=e.index)
        for k, e in enumerate(entries)
        if not has_rate[k] and e.parameter in used
    ]
    nowhere = [
        EntryRef(parameter=e.parameter, index=e.index)
        for k, e in enumerate(entries)
        if not has_rate[k] and e.parameter not in used
    ]
    return ScenarioCheck(
        **common,
        available=True,
        checked_instances=len(checked),
        feasible=feasible,
        violations=tuple(page),
        violated_equalities=sum(1 for v in violated if v.equality),
        not_computed=not_computed,
        linear=all(rate.linear for item in checked for _, rate in item.terms),
        shared_instances=sum(1 for item in checked if len(item.terms) > 1),
        zero_rate=tuple(zero_rate[:MAX_ENTRIES]),
        zero_rate_total=len(zero_rate),
        nowhere=tuple(nowhere[:MAX_ENTRIES]),
        nowhere_total=len(nowhere),
        **paging,
    )


@dataclass(frozen=True)
class _Changed:
    """An entry a scenario check changes, with the range of its new value."""

    parameter: str
    index: Index
    value: float
    low: float
    high: float

    def draw(self, rng: random.Random, distribution: Distribution) -> float:
        """A random change of the entry: its new value, drawn in its range, minus
        its value."""
        if distribution == "normal" and self.high > self.low:
            middle = (self.low + self.high) / 2
            drawn = rng.gauss(middle, (self.high - self.low) / 6)
            new = min(max(drawn, self.low), self.high)
        else:
            new = rng.uniform(self.low, self.high)
        return new - self.value


@dataclass(frozen=True)
class _Checked:
    """A constraint instance whose slacks depend on changed entries."""

    constraint: str
    value: ConstraintValue
    terms: tuple[tuple[int, SlackRate], ...]
    """The position of each changed entry it depends on, with its rate."""

    def violations(self, deltas: Sequence[float]) -> list[tuple[str, float]]:
        """The bounds the solution passes when the entries change by `deltas`
        (one per changed entry), with the amount passed."""
        value = self.value
        body = value.body or 0.0
        passed = []
        for side, bound, slack in (
            ("lower", value.lower, None if value.lower is None else body - value.lower),
            ("upper", value.upper, None if value.upper is None else value.upper - body),
        ):
            if bound is None or slack is None:
                continue
            moved = slack
            for k, rate in self.terms:
                r = rate.lower if side == "lower" else rate.upper
                if r is not None:
                    moved += r * deltas[k]
            if moved < -ACTIVE_TOLERANCE * max(1.0, abs(bound)):
                passed.append((side, -moved))
        return passed


def _change_entries(
    structure: ModelStructure, change: ParameterChange, number: int
) -> tuple[ChangeMode, tuple[float, ...], list[_Changed]] | QueryError:
    """The mode, the numbers and the entries the change `number` selects, with
    their ranges, or what is wrong with it."""
    where = f"Change {number}"
    parameter = _parameter_named(structure, change.parameter)
    if isinstance(parameter, QueryError):
        return parameter.model_copy(update={"message": f"{where}: {parameter.message}"})
    if not parameter.mutable:
        return QueryError(
            message=(
                f"{where}: the parameter '{parameter.name}' is immutable: it is "
                "replaced by its value when the model is built, so it cannot change "
                "in the model and scenarios do not apply to it."
            )
        )
    if change.mode not in CHANGE_MODES:
        return QueryError(
            message=(
                f"{where}: unknown mode '{change.mode}'. Modes: "
                f"{', '.join(CHANGE_MODES)}."
            )
        )
    mode: ChangeMode = change.mode  # type: ignore[assignment]  # checked above
    names = _MODE_NUMBERS[mode]
    numbers = tuple(change.numbers)
    if len(numbers) != len(names) or not all(
        isinstance(n, int | float) and not isinstance(n, bool) and math.isfinite(n)
        for n in numbers
    ):
        return QueryError(
            message=(
                f"{where}: the mode '{mode}' takes {len(names)} finite "
                f"number{'s' if len(names) > 1 else ''} ({', '.join(names)}), not "
                f"{list(numbers)!r}."
            )
        )
    numbers = tuple(float(n) for n in numbers)
    if len(numbers) == 2 and numbers[0] > numbers[1]:
        return QueryError(
            message=(
                f"{where}: low ({numbers[0]!r}) is greater than high ({numbers[1]!r})."
            )
        )
    if len(numbers) == 1 and numbers[0] < 0:
        return QueryError(
            message=(
                f"{where}: the amount must be 0 or more, not {numbers[0]!r} (the "
                "mode gives the direction)."
            )
        )
    selected = _selected_entries(structure, parameter, change.index, where)
    if isinstance(selected, QueryError):
        return selected
    if not selected:
        return QueryError(message=f"{where}: the index selects no entry.")
    if len(selected) > MAX_CHANGED_ENTRIES:
        return QueryError(
            message=(
                f"{where}: the index selects {len(selected):,} entries of "
                f"'{parameter.name}'; at most {MAX_CHANGED_ENTRIES} entries can "
                "change at once. Narrow the index (fewer '*')."
            )
        )
    chosen = []
    for index, value in selected:
        if isinstance(value, bool) or not isinstance(value, int | float):
            return QueryError(
                message=(
                    f"{where}: the entry {_entry_text(parameter.name, index)} has "
                    f"no numeric value ({value!r}), so it cannot change."
                )
            )
        low, high = _range(mode, numbers, float(value))
        chosen.append(_Changed(parameter.name, index, float(value), low, high))
    return mode, numbers, chosen


def _range(
    mode: ChangeMode, numbers: tuple[float, ...], value: float
) -> tuple[float, float]:
    """The range of an entry's new value."""
    match mode:
        case "absolute":
            return numbers[0], numbers[1]
        case "plus_minus":
            return value - numbers[0], value + numbers[0]
        case "plus":
            return value, value + numbers[0]
        case "minus":
            return value - numbers[0], value
        case "times":
            low, high = value * numbers[0], value * numbers[1]
            return min(low, high), max(low, high)


def _selected_entries(
    structure: ModelStructure,
    parameter: Parameter,
    index: IndexFilter | None,
    where: str,
) -> list[tuple[Index, Label | tuple[Label, ...] | None]] | QueryError:
    """The entries of `parameter` that `index` selects with their values, in a
    canonical order (by label, numbers as numbers), so the same model in another
    language draws them alike. With '*', also the entries the structure does not
    store but have `unlisted_parameter_value` (GAMS stores no zeros), when the
    parameter's index sets give its domain."""
    labels = tuple(index or ())
    if not labels and parameter.index_sets:
        over = ", ".join(parameter.index_sets)
        return QueryError(
            message=(
                f"{where}: the parameter '{parameter.name}' is indexed (over "
                f"{over}): give one label per position, '*' for any label (every "
                "position '*' for every entry)."
            )
        )
    if not any(label is None for label in labels):
        full = tuple(label for label in labels if label is not None)
        entry = _parameter_entry(structure, parameter, full)
        if isinstance(entry, QueryError):
            return entry.model_copy(update={"message": f"{where}: {entry.message}"})
        return [entry]
    arity = len(parameter.values[0].index) if parameter.values else None
    if arity is not None and len(labels) != arity:
        sets = parameter.index_sets
        over = f" (over {', '.join(sets)})" if sets else ""
        return QueryError(
            message=(
                f"{where}: the index has {len(labels)} positions, but the entries "
                f"of '{parameter.name}' have {arity}{over}: give one label per "
                "position, '*' for any label."
            )
        )
    stored = _select(parameter.values, lambda v: v.index, labels, parameter.index_sets)
    if isinstance(stored, QueryError):
        return stored
    found: dict[tuple, tuple[Index, Label | tuple[Label, ...] | None]] = {
        _index_key(v.index): (v.index, v.value) for v in stored
    }
    domain = _domain(structure, parameter, labels)
    if domain is not None and structure.unlisted_parameter_value is not None:
        size = math.prod(len(members) for members in domain)
        if size > MAX_CHANGED_ENTRIES:
            return QueryError(
                message=(
                    f"{where}: the index selects {size:,} entries of "
                    f"'{parameter.name}'; at most {MAX_CHANGED_ENTRIES} entries "
                    "can change at once. Narrow the index (fewer '*')."
                )
            )
        stored_keys = set(found)
        for combination in _product(domain):
            key = _index_key(combination)
            if key not in stored_keys:
                found[key] = (combination, structure.unlisted_parameter_value)
    if not found and parameter.values:
        hint = _no_match_hint(
            parameter.values, lambda v: v.index, labels, parameter.index_sets
        )
        return QueryError(message=f"{where}: the index selects no entry. {hint}")
    return [found[key] for key in sorted(found)]


def _domain(
    structure: ModelStructure, parameter: Parameter, labels: tuple[Label | None, ...]
) -> list[list[Label]] | None:
    """The labels each position of `labels` selects in the parameter's domain,
    from the members of its index sets (one-dimensional sets, one per position);
    None if they do not give it."""
    if len(parameter.index_sets) != len(labels):
        return None
    sets = {s.name: s for s in structure.sets}
    aliases = {a.name: a.alias_of for a in structure.aliases}
    domain: list[list[Label]] = []
    for set_name, wanted in zip(parameter.index_sets, labels):
        model_set = sets.get(aliases.get(set_name, set_name))
        if model_set is None or model_set.members is None:
            return None
        if any(len(member) != 1 for member in model_set.members):
            return None
        members = [member[0] for member in model_set.members]
        if wanted is not None:
            members = [m for m in members if _same_label(m, wanted)]
        domain.append(members)
    return domain


def _product(domain: list[list[Label]]) -> list[Index]:
    combinations: list[Index] = [()]
    for members in domain:
        combinations = [c + (m,) for c in combinations for m in members]
    return combinations


def _index_key(index: Index) -> tuple:
    """`index` as a key that is the same for the same labels written as numbers
    or as texts (1, 1.0 and "1"), and that sorts."""
    return tuple(_label_key(label) for label in index)


def _label_key(label: Label) -> tuple[int, float, str]:
    try:
        number = float(label)
    except (TypeError, ValueError):
        return (1, 0.0, str(label))
    if math.isnan(number):
        return (1, 0.0, str(label))
    return (0, number, "")


def _entry_text(name: str, index: Index) -> str:
    if not index:
        return name
    return f"{name}[{', '.join(map(str, index))}]"


def _parameter_entry(
    structure: ModelStructure, parameter: Parameter, index: Index
) -> tuple[Index, Label | tuple[Label, ...] | None] | QueryError:
    """The stored index and the value of `parameter`'s entry at `index`, or why
    there is no such entry."""
    noun = f"The parameter '{parameter.name}'"
    arity = len(parameter.values[0].index) if parameter.values else None
    if not parameter.index_sets and arity in (0, None):
        if index:
            return QueryError(message=f"{noun} is scalar: omit the index.")
        scalar = parameter.values[0] if parameter.values else None
        return (), None if scalar is None else scalar.value
    if not index:
        over = ", ".join(parameter.index_sets)
        return QueryError(
            message=(
                f"{noun} is indexed (over {over}): give the index of one entry, "
                "one label per position."
            )
        )
    if any(label is None or label == "*" for label in index):
        return QueryError(
            message=(
                "This query reads one entry: give one label at every position, "
                "without '*'."
            )
        )
    if arity is not None and len(index) != arity:
        sets = parameter.index_sets
        over = f" (over {', '.join(sets)})" if sets else ""
        return QueryError(
            message=(
                f"The index has {len(index)} positions, but the entries of "
                f"'{parameter.name}' have {arity}{over}: give one label per "
                "position."
            )
        )
    found = _find(parameter.values, parameter.index_sets, index, 0, 1, unlisted=True)
    if isinstance(found, QueryError):
        return found
    if found.selected:
        stored = found.selected[0]
        return stored.index, stored.value
    if found.unlisted_index is not None:
        if structure.unlisted_parameter_value is None:
            return QueryError(
                message=(
                    f"{noun} has no entry at {found.unlisted_index}: that index "
                    "has no value, so the model does not use it."
                )
            )
        return found.unlisted_index, structure.unlisted_parameter_value
    hint = found.paging.get("hint") or ""
    return QueryError(message=f"{noun} has no entry at {tuple(index)}. {hint}".strip())


def _is_entry(rate: SlackRate | ParameterRate, name: str, index: Index) -> bool:
    return (
        rate.parameter == name
        and len(rate.index) == len(index)
        and all(_same_label(a, b) for a, b in zip(rate.index, index))
    )


def _is_active(slack: float, bound: float) -> bool:
    return abs(slack) <= ACTIVE_TOLERANCE * max(1.0, abs(bound))


def _use(
    constraint: str, value: ConstraintValue, rate: SlackRate, with_dual: bool
) -> ParameterUse:
    """The instance `value` with the limits `rate` puts on the entry and what it
    adds to the objective's rate (`with_dual`)."""
    body = value.body
    lower_slack = None if value.lower is None or body is None else body - value.lower
    upper_slack = None if value.upper is None or body is None else value.upper - body
    rises: list[float] = []
    falls: list[float] = []
    lower_active = upper_active = False
    for slack, bound, r in (
        (lower_slack, value.lower, rate.lower),
        (upper_slack, value.upper, rate.upper),
    ):
        if slack is None or bound is None or r is None or r == 0:
            continue
        room = 0.0 if _is_active(slack, bound) else max(slack, 0.0)
        (rises if r < 0 else falls).append(room / abs(r))
    if upper_slack is not None and value.upper is not None:
        upper_active = _is_active(upper_slack, value.upper)
    if lower_slack is not None and value.lower is not None:
        lower_active = _is_active(lower_slack, value.lower)
    dual = value.dual if with_dual else None
    objective_rate = None
    if dual is not None:
        if upper_active:
            objective_rate = dual * (rate.upper or 0.0)
        elif lower_active:
            objective_rate = -dual * (rate.lower or 0.0)
        else:
            objective_rate = 0.0
    return ParameterUse(
        constraint=constraint,
        index=value.index,
        lower_slack=lower_slack,
        upper_slack=upper_slack,
        lower_rate=rate.lower,
        upper_rate=rate.upper,
        linear=rate.linear,
        rise_limit=min(rises, default=None),
        fall_limit=min(falls, default=None),
        dual=dual,
        objective_rate=objective_rate,
    )


def _tightest(use: ParameterUse) -> float:
    limits = [x for x in (use.rise_limit, use.fall_limit) if x is not None]
    return min(limits, default=math.inf)


def _headroom(
    uses: Sequence[ParameterUse], limit_of: Callable[[ParameterUse], float | None]
) -> Headroom:
    """The smallest limit of `uses` in one direction and the instances with
    it."""
    limits = [(limit, use) for use in uses if (limit := limit_of(use)) is not None]
    if not limits:
        return Headroom(limit=None, limiting=(), limiting_total=0)
    smallest = min(limit for limit, _ in limits)
    limiting = [
        InstanceRef(constraint=use.constraint, index=use.index)
        for limit, use in limits
        if limit == smallest
    ]
    return Headroom(
        limit=smallest,
        limiting=tuple(limiting[:MAX_ENTRIES]),
        limiting_total=len(limiting),
    )


@dataclass(frozen=True)
class _Sort:
    by: SortKey
    order: SortOrder


def _sort(
    kind: ComponentKind, name: str, sort_by: SortKey, order: SortOrder
) -> _Sort | QueryError:
    """The sort asked for, or why the component cannot be sorted that way."""
    keys = SORT_KEYS.get(kind)
    noun = kind.replace("_", " ")
    if keys is None:
        sortable = ", ".join(
            "named expressions" if k == "expression" else f"{k}s" for k in SORT_KEYS
        )
        return QueryError(
            message=(
                f"'{name}' is {'an' if noun[0] in 'aeiou' else 'a'} {noun}: its "
                "entries cannot be sorted. Only the "
                f"entries of {sortable} can be sorted; omit sort_by."
            )
        )
    if sort_by not in keys:
        return QueryError(
            message=(
                f"The {noun} '{name}' cannot be sorted by '{sort_by}'. Sort it by: "
                f"{', '.join(keys)}."
            )
        )
    return _Sort(sort_by, order)


def _sorted[T](
    entries: list[T], sort: _Sort, *, hidden: bool = False
) -> tuple[list[T], SortApplied]:
    """`entries` sorted by `sort` (stably), those without a numeric value last in
    their original order; with `hidden`, no entry shows the value (e.g. reduced
    costs of a structure without them), so none has it."""
    with_value: list[tuple[float, T]] = []
    without: list[T] = []
    for entry in entries:
        number = None if hidden else _numeric(getattr(entry, sort.by))
        if number is None:
            without.append(entry)
        else:
            with_value.append((number, entry))
    if sort.order == "largest_magnitude":
        with_value.sort(key=lambda pair: abs(pair[0]), reverse=True)
    else:
        with_value.sort(key=lambda pair: pair[0], reverse=sort.order == "descending")
    applied = SortApplied(by=sort.by, order=sort.order, without_value=len(without))
    return [entry for _, entry in with_value] + without, applied


def _numeric(value: object) -> float | None:
    """`value` as a number to sort by; None if it is not a number (or is NaN)."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return None if math.isnan(value) else float(value)


def _components(
    structure: ModelStructure,
) -> list[tuple[ComponentKind, _AnyComponent]]:
    """Every component with its kind, in the structure's order."""
    groups: list[tuple[ComponentKind, Sequence[_AnyComponent]]] = [
        ("set", structure.sets),
        ("indexed_set", structure.indexed_sets),
        ("alias", structure.aliases),
        ("parameter", structure.parameters),
        ("variable", structure.variables),
        ("constraint", structure.constraints),
        ("expression", structure.expressions),
        ("objective", (structure.objective,)),
    ]
    return [(kind, component) for kind, group in groups for component in group]


def _summary(kind: ComponentKind, component: _AnyComponent) -> ComponentSummary:
    match component:
        case ModelSet():
            size = None if component.members is None else len(component.members)
        case IndexedSet():
            size = len(component.members)
        case Parameter() | Variable():
            size = len(component.values)
        case Constraint():
            size = component.size
        case NamedExpression():
            size = (
                component.size if component.size is not None else len(component.values)
            )
        case Objective():
            size = 1
        case SetAlias():
            size = None
    return ComponentSummary(
        name=component.name,
        kind=kind,
        index_sets=getattr(component, "index_sets", ()),
        size=size,
        doc=_short(component.doc),
    )


def _set_values(
    component: ModelSet, index: IndexFilter | None, offset: int, limit: int
) -> SetValues | QueryError:
    members = component.members or ()
    selected = _select(members, lambda member: member, index, component.domain)
    if isinstance(selected, QueryError):
        return selected
    page, paging = _paginate(selected, offset, limit)
    if index is not None and members and not selected:
        paging["hint"] = _no_match_hint(
            members, lambda member: member, index, component.domain
        )
    return SetValues(
        name=component.name,
        doc=component.doc,
        domain=component.domain,
        infinite=component.members is None,
        members=tuple(page),
        **paging,
    )


class _Indexed(Protocol):
    """An entry at one index: a value, or the members of an indexed set there."""

    @property
    def index(self) -> Index: ...


@dataclass(frozen=True)
class _Found[T]:
    """The entries an index filter selects and the page of them returned."""

    selected: list[T]
    page: list[T]
    paging: dict[str, Any]
    unlisted_index: Index | None = None


def _find[T: _Indexed](
    entries: Sequence[T],
    index_sets: tuple[str, ...],
    index: IndexFilter | None,
    offset: int,
    limit: int,
    *,
    unlisted: bool = False,
    sort: _Sort | None = None,
    hidden: bool = False,
) -> _Found[T] | QueryError:
    """The entries matching `index`, sorted by `sort` (see `_sorted`, with
    `hidden`) if given, and the page of them from `offset`. When the filter
    matches nothing, the hint says where its labels appear; with `unlisted`, a
    valid index that is not stored is reported instead (see `_unlisted_index`)."""
    selected = _select(entries, lambda entry: entry.index, index, index_sets)
    if isinstance(selected, QueryError):
        return selected
    applied = None
    if sort is not None:
        selected, applied = _sorted(selected, sort, hidden=hidden)
    page, paging = _paginate(selected, offset, limit)
    paging["sort"] = applied
    unlisted_index = None
    if index is not None and entries and not selected:
        if unlisted:
            unlisted_index = _unlisted_index([entry.index for entry in entries], index)
        if unlisted_index is None:
            paging["hint"] = _no_match_hint(
                entries, lambda entry: entry.index, index, index_sets
            )
    return _Found(selected, page, paging, unlisted_index)


def _indexed_entries(
    structure: ModelStructure,
    component: IndexedSet | Parameter | Variable | NamedExpression,
    index: IndexFilter | None,
    offset: int,
    limit: int,
    sort: _Sort | None = None,
) -> ComponentValues | QueryError:
    # Each case finds its own entries, so they keep their exact type
    common = {
        "name": component.name,
        "doc": component.doc,
        "index_sets": component.index_sets,
    }
    sets = component.index_sets
    match component:
        case IndexedSet():
            found = _find(component.members, sets, index, offset, limit)
            if isinstance(found, QueryError):
                return found
            return IndexedSetValues(members=tuple(found.page), **common, **found.paging)
        case Parameter():
            found = _find(
                component.values, sets, index, offset, limit, unlisted=True, sort=sort
            )
            if isinstance(found, QueryError):
                return found
            return ParameterValues(
                mutable=component.mutable,
                values=tuple(found.page),
                unlisted_value=structure.unlisted_parameter_value,
                unlisted_index=found.unlisted_index,
                summary=_value_summary(entry.value for entry in found.selected),
                **common,
                **found.paging,
            )
        case Variable():
            reason = no_duals_reason(structure)
            found = _find(
                component.values,
                sets,
                index,
                offset,
                limit,
                sort=sort,
                hidden=reason is not None
                and sort is not None
                and sort.by == "reduced_cost",
            )
            if isinstance(found, QueryError):
                return found
            values = tuple(
                entry
                if reason is None
                else entry.model_copy(update={"reduced_cost": None})
                for entry in found.page
            )
            return VariableValues(
                value_domains=component.value_domains,
                values=values,
                summary=_value_summary(entry.value for entry in found.selected),
                reduced_costs=None
                if reason is not None
                else _value_summary(entry.reduced_cost for entry in found.selected),
                no_duals_reason=reason,
                **common,
                **found.paging,
            )
        case NamedExpression():
            found = _find(component.values, sets, index, offset, limit, sort=sort)
            if isinstance(found, QueryError):
                return found
            return ExpressionValues(
                expression=_cut(component.expression),
                expression_form=structure.expression_form,
                size=component.size,
                parameters=component.parameters,
                variables=component.variables,
                expressions=component.expressions,
                rule_source=_cut(component.rule_source),
                values=tuple(found.page),
                summary=_value_summary(entry.value for entry in found.selected),
                **common,
                **found.paging,
            )


def no_duals_reason(structure: ModelStructure) -> NoDualsReason | None:
    """Why `structure` has no duals and reduced costs; None if it has them."""
    if structure.problem_type == "MIP":
        return "mip"
    if structure.problem_type != "LP":
        return "not_lp"
    if not has_solution(structure.solution.status):
        return "no_solution"
    if stopped_by_limit(structure.solution.status):
        return "stopped_by_limit"
    return None


def _constraint_values(
    structure: ModelStructure,
    component: Constraint,
    index: IndexFilter | None,
    offset: int,
    limit: int,
    sort: _Sort | None = None,
) -> ConstraintValues | QueryError:
    reason = no_duals_reason(structure)
    found = _find(component.values, component.index_sets, index, offset, limit)
    if isinstance(found, QueryError):
        return found
    selected = [_instance(v, reason is None) for v in found.selected]
    paging = found.paging
    if sort is not None:
        # Sorted as instances, so a dual not shown counts as no value
        selected, paging["sort"] = _sorted(selected, sort)
    page = selected[offset : offset + limit]
    duals = [i.dual for i in selected if i.dual is not None and not math.isnan(i.dual)]
    return ConstraintValues(
        name=component.name,
        doc=component.doc,
        index_sets=component.index_sets,
        expression=_cut(component.expression),
        expression_form=structure.expression_form,
        size=component.size,
        senses=component.senses,
        sets=component.sets,
        parameters=component.parameters,
        variables=component.variables,
        expressions=component.expressions,
        rule_source=_cut(component.rule_source),
        instances=tuple(page),
        summary=ConstraintSummary(
            active=sum(1 for i in selected if i.active),
            nonzero_duals=sum(1 for d in duals if d != 0),
            minimum_dual=min(duals, default=None),
            maximum_dual=max(duals, default=None),
        ),
        duals=reason is None,
        no_duals_reason=reason,
        **paging,
    )


def _instance(value: ConstraintValue, with_dual: bool) -> ConstraintInstance:
    """`value` with its slack and whether it is active; its dual only
    `with_dual`."""
    slack = None
    if value.body is not None:
        slacks = [
            gap
            for gap in (
                None if value.lower is None else value.body - value.lower,
                None if value.upper is None else value.upper - value.body,
            )
            if gap is not None
        ]
        slack = min(slacks, default=None)
    active = False
    if slack is not None:
        bounds = [abs(b) for b in (value.lower, value.upper) if b is not None]
        active = abs(slack) <= ACTIVE_TOLERANCE * max(1.0, *bounds)
    return ConstraintInstance(
        index=value.index,
        body=value.body,
        lower=value.lower,
        upper=value.upper,
        slack=slack,
        active=active,
        dual=value.dual if with_dual else None,
    )


def _select[T](
    entries: Sequence[T],
    index_of: Callable[[T], Index],
    index: IndexFilter | None,
    positions: tuple[str, ...],
) -> list[T] | QueryError:
    """The entries whose index matches `index`; a `QueryError` if `index` has a
    different number of positions than the entries' indexes."""
    if index is None:
        return list(entries)
    if not entries:
        return []
    arity = len(index_of(entries[0]))
    if len(index) != arity:
        where = f" (over {', '.join(positions)})" if positions else ""
        return QueryError(
            message=(
                f"The index filter has {len(index)} positions, but this component's "
                f"indexes have {arity}{where}. Give one label per position, or "
                "null for any label."
            )
        )
    return [
        entry
        for entry in entries
        if len(index_of(entry)) == arity
        and all(
            wanted is None or _same_label(label, wanted)
            for label, wanted in zip(index_of(entry), index)
        )
    ]


def _no_match_hint[T](
    entries: Sequence[T],
    index_of: Callable[[T], Index],
    index: IndexFilter,
    positions: tuple[str, ...],
) -> str:
    """Where the labels of a filter that matched nothing appear in the entries'
    indexes: at other positions, or nowhere."""
    arity = len(index)
    indexes = [i for i in map(index_of, entries) if len(i) == arity]

    def position(k: int) -> str:
        named = f" ({positions[k]})" if len(positions) == arity else ""
        return f"position {k + 1}{named}"

    notes = []
    for k, wanted in enumerate(index):
        if wanted is None:
            continue
        found = [
            p for p in range(arity) if any(_same_label(i[p], wanted) for i in indexes)
        ]
        if k in found:
            continue
        where = ", ".join(position(p) for p in found) if found else "no position"
        notes.append(
            f"'{wanted}' is not a label at {position(k)}; it appears at {where}."
        )
    if not notes:
        return "Each label appears at its position, but no entry has them together."
    return "No entry matches the filter. " + " ".join(notes)


def _unlisted_index(indexes: Sequence[Index], index: IndexFilter) -> Index | None:
    """The index `index` names, as the stored labels at each position, when it
    has a label at every position and each one is stored at its position, though
    no stored index has them together (a valid index that is not stored); None
    otherwise."""
    arity = len(index)
    indexes = [i for i in indexes if len(i) == arity]
    labels: list[Label] = []
    for k, wanted in enumerate(index):
        if wanted is None:
            return None
        stored = next((i[k] for i in indexes if _same_label(i[k], wanted)), None)
        if stored is None:
            return None
        labels.append(stored)
    return tuple(labels)


def _same_label(label: Label, wanted: Label) -> bool:
    """Whether `wanted` names `label`, also when one is a number and the other its
    text (an agent may write 1 for the label "1", or "1" for 1.0)."""
    if label == wanted or str(label) == str(wanted):
        return True
    try:
        return float(label) == float(wanted)
    except (TypeError, ValueError):
        return False


def _value_summary(values: Iterable[object]) -> ValueSummary:
    numbers: list[float] = []
    without_value = 0
    for value in values:
        if value is None:
            without_value += 1
        elif isinstance(value, int | float) and not isinstance(value, bool):
            if not math.isnan(value):
                numbers.append(float(value))
    return ValueSummary(
        numeric=len(numbers),
        nonzero=sum(1 for number in numbers if number != 0),
        without_value=without_value,
        minimum=min(numbers, default=None),
        maximum=max(numbers, default=None),
    )


def _check_page(offset: int, limit: int) -> QueryError | None:
    if offset < 0:
        return QueryError(message=f"The offset must be 0 or more, not {offset}.")
    if not 1 <= limit <= MAX_ENTRIES:
        return QueryError(
            message=f"The limit must be between 1 and {MAX_ENTRIES}, not {limit}."
        )
    return None


def _paginate[T](entries: list[T], offset: int, limit: int) -> tuple[list[T], dict]:
    page = entries[offset : offset + limit]
    end = offset + len(page)
    truncated = offset > 0 or end < len(entries)
    return page, {
        "total": len(entries),
        "offset": offset,
        "truncated": truncated,
        "next_offset": end if end < len(entries) else None,
    }


def _similar(name: str, names: list[str]) -> tuple[str, ...]:
    """Names close to `name`: those equal ignoring case, then those containing it
    or contained in it, then the closest by spelling."""
    folded = name.casefold()
    by_fold = {candidate.casefold(): candidate for candidate in names}
    similar = [candidate for candidate in names if candidate.casefold() == folded]
    similar += [
        candidate
        for candidate in names
        if folded and (folded in candidate.casefold() or candidate.casefold() in folded)
    ]
    similar += [
        by_fold[match]
        for match in difflib.get_close_matches(folded, list(by_fold), n=_MAX_SIMILAR)
    ]
    return tuple(dict.fromkeys(similar))[:_MAX_SIMILAR]


def _cut(text: str) -> str:
    """`text`, cut at `MAX_TEXT` characters with a mark saying how many were cut."""
    if len(text) <= MAX_TEXT:
        return text
    return f"{text[:MAX_TEXT]} … [cut: {len(text) - MAX_TEXT} more characters]"


def _short(doc: str) -> str:
    line = doc.strip().splitlines()[0] if doc.strip() else ""
    return line if len(line) <= _DOC_LENGTH else line[: _DOC_LENGTH - 1] + "…"
