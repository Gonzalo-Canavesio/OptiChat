import difflib
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict

from optichat.modeling.core.structure import (
    Constraint,
    ConstraintValue,
    Index,
    IndexedSet,
    Label,
    ModelSet,
    ModelStructure,
    NamedExpression,
    Objective,
    Parameter,
    SetAlias,
    Variable,
)
from optichat.modeling.core.termination import has_solution, stopped_by_limit

MAX_ENTRIES = 50
"""Most entries (components, values, members) one query returns."""
_MAX_SIMILAR = 5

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

NoDualsReason = Literal["mip", "not_lp", "no_solution", "stopped_by_limit"]
"""Why a structure shows no duals or reduced costs: a MIP, where they do not
apply; a model that is neither an LP nor a MIP; a model without a solution; or
a solve cut short by a limit, whose solution has none."""

ACTIVE_TOLERANCE = 1e-6
"""Largest slack, relative to the size of the bound (at least 1), at which a
constraint instance still counts as active (holding at one of its bounds)."""

IndexFilter = Sequence[Label | None]
"""One label per index position, None for any label at that position."""

SortKey = Literal["value", "reduced_cost", "body", "slack", "dual"]
"""A numeric column of a component's entries that they can be sorted by."""

SortOrder = Literal["ascending", "descending", "largest_magnitude"]
"""Smallest first, largest first, or largest absolute value first."""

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


@dataclass(frozen=True)
class _Sort:
    by: SortKey
    order: SortOrder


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
