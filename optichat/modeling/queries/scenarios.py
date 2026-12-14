import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, get_args

from optichat.modeling.core.structure import (
    ConstraintValue,
    Index,
    Label,
    ModelStructure,
    Parameter,
    SlackRate,
)
from optichat.modeling.core.termination import has_solution
from optichat.modeling.queries.common import (
    ACTIVE_TOLERANCE,
    MAX_ENTRIES,
    IndexFilter,
    QueryError,
    _check_page,
    _index_key,
    _no_match_hint,
    _Page,
    _paginate,
    _parameter_entry,
    _parameter_named,
    _Result,
    _same_label,
    _select,
)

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


def _entry_text(name: str, index: Index) -> str:
    if not index:
        return name
    return f"{name}[{', '.join(map(str, index))}]"
