import math
from collections.abc import Iterable
from typing import Literal, get_args

from optichat.modeling.core.structure import (
    Constraint,
    ExpressionForm,
    ExpressionValue,
    Index,
    IndexedSet,
    ModelSet,
    ModelStructure,
    NamedExpression,
    Objective,
    Parameter,
    ParameterValue,
    SetAlias,
    SetMembers,
    Variable,
    VariableValue,
)
from optichat.modeling.core.termination import TerminationCondition
from optichat.modeling.queries.common import (
    MAX_ENTRIES,
    ComponentKind,
    ConstraintInstance,
    IndexFilter,
    NoDualsReason,
    QueryError,
    SortKey,
    SortOrder,
    _AnyComponent,
    _check_page,
    _components,
    _find,
    _instance,
    _no_match_hint,
    _Page,
    _paginate,
    _Result,
    _select,
    _similar,
    _Sort,
    _sorted,
    no_duals_reason,
)

_DOC_LENGTH = 160
MAX_TEXT = 2000
"""Most characters of an expression or a rule's source one query returns: a
modeling language may expand an objective into every one of its terms."""
COMPONENT_KINDS: tuple[ComponentKind, ...] = get_args(ComponentKind)
SORT_KEYS: dict[ComponentKind, tuple[SortKey, ...]] = {
    "parameter": ("value",),
    "variable": ("value", "reduced_cost"),
    "expression": ("value",),
    "constraint": ("body", "slack", "dual"),
}
"""The columns each kind of component can be sorted by; the other kinds cannot be
sorted."""
SORT_ORDERS: tuple[SortOrder, ...] = get_args(SortOrder)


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


def _cut(text: str) -> str:
    """`text`, cut at `MAX_TEXT` characters with a mark saying how many were cut."""
    if len(text) <= MAX_TEXT:
        return text
    return f"{text[:MAX_TEXT]} … [cut: {len(text) - MAX_TEXT} more characters]"


def _short(doc: str) -> str:
    line = doc.strip().splitlines()[0] if doc.strip() else ""
    return line if len(line) <= _DOC_LENGTH else line[: _DOC_LENGTH - 1] + "…"
