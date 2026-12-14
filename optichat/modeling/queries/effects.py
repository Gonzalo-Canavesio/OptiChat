import math
from collections.abc import Callable, Sequence
from typing import Any, Literal

from optichat.modeling.core.structure import (
    ConstraintValue,
    Index,
    Label,
    ModelStructure,
    ParameterRate,
    SlackRate,
)
from optichat.modeling.core.termination import has_solution
from optichat.modeling.queries.common import (
    ACTIVE_TOLERANCE,
    MAX_ENTRIES,
    NoDualsReason,
    QueryError,
    _check_page,
    _Page,
    _paginate,
    _parameter_entry,
    _parameter_named,
    _Result,
    _same_label,
    no_duals_reason,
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
