import difflib
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, get_args

from pydantic import BaseModel, ConfigDict

from optichat.modeling.structure import (
    Constraint,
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
    ParameterValue,
    SetAlias,
    SetMembers,
    Variable,
    VariableValue,
)
from optichat.modeling.termination import TerminationCondition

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

IndexFilter = Sequence[Label | None]
"""One label per index position, None for any label at that position."""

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


class SolutionSummary(_Result):
    status: TerminationCondition
    infeasible: bool
    problem_type: Literal["LP", "MIP", "other"]
    objective_name: str
    objective_sense: Literal["minimize", "maximize"]
    objective_value: float | None
    """None if solving found no solution."""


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
    solution: SolutionSummary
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
    summary: ValueSummary
    """Over the solution values."""


class ConstraintInfo(_Result):
    """A constraint's definition; the structure stores no values for it."""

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


ComponentValues = (
    SetValues
    | IndexedSetValues
    | AliasInfo
    | ParameterValues
    | VariableValues
    | ConstraintInfo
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
    """The solution and the model's components, without their values: those of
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
        solution=_solution_summary(structure),
        components=tuple(page),
        **paging,
    )


def get_component(
    structure: ModelStructure,
    name: str,
    index: IndexFilter | None = None,
    offset: int = 0,
    limit: int = MAX_ENTRIES,
) -> ComponentValues | QueryError:
    """The component named exactly `name`, with its entries at the indexes matching
    `index` (all of them if None), `limit` of them starting at `offset`. For a set,
    `index` filters its members, one label per position of a member."""
    if error := _check_page(offset, limit):
        return error
    found = {component.name: (k, component) for k, component in _components(structure)}
    if name not in found:
        return QueryError(
            message=f"No component is named '{name}'.",
            similar_names=_similar(name, list(found)),
        )
    component_kind, component = found[name]
    match component:
        case ModelSet():
            return _set_values(component, index, offset, limit)
        case IndexedSet():
            return _indexed_entries(structure, component, index, offset, limit)
        case SetAlias():
            return AliasInfo(name=name, doc=component.doc, alias_of=component.alias_of)
        case Parameter() | Variable() | NamedExpression():
            return _indexed_entries(structure, component, index, offset, limit)
        case Constraint():
            return ConstraintInfo(
                name=name,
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
            )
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
            )
    raise AssertionError(f"Unhandled component kind {component_kind}")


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


def _solution_summary(structure: ModelStructure) -> SolutionSummary:
    solution = structure.solution
    return SolutionSummary(
        status=solution.status,
        infeasible=solution.is_infeasible,
        problem_type=structure.problem_type,
        objective_name=structure.objective.name,
        objective_sense=structure.objective.sense,
        objective_value=solution.objective_value,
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
) -> _Found[T] | QueryError:
    """The entries matching `index` and the page of them from `offset`. When the
    filter matches nothing, the hint says where its labels appear; with
    `unlisted`, a valid index that is not stored is reported instead (see
    `_unlisted_index`)."""
    selected = _select(entries, lambda entry: entry.index, index, index_sets)
    if isinstance(selected, QueryError):
        return selected
    page, paging = _paginate(selected, offset, limit)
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
            found = _find(component.values, sets, index, offset, limit, unlisted=True)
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
            found = _find(component.values, sets, index, offset, limit)
            if isinstance(found, QueryError):
                return found
            return VariableValues(
                value_domains=component.value_domains,
                values=tuple(found.page),
                summary=_value_summary(entry.value for entry in found.selected),
                **common,
                **found.paging,
            )
        case NamedExpression():
            found = _find(component.values, sets, index, offset, limit)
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
