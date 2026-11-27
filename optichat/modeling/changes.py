"""Typed changes to a model version, the same for every modeling language, and
their validation against the version's structure (odd/tasks/what-if-versions.md,
T2: S3). Applying them to a real model is each language's job."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

# The read tools' own helpers, so a change names an entry exactly as the read
# tools match it (e.g. the label 1 written as "1").
from optichat.modeling.queries import (
    QueryError,
    _components,
    _domain,
    _entry_text,
    _find,
    _index_key,
    _parameter_entry,
    _parameter_named,
    _product,
    _similar,
)
from optichat.modeling.structure import Index, ModelStructure, Parameter, VariableValue


class _Change(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ParameterChange(_Change):
    """Set one entry of a parameter."""

    kind: Literal["parameter"] = "parameter"
    parameter: str
    """Name of the parameter (a mutable one)."""
    index: Index = ()
    """The entry, one label per position; () for a scalar parameter."""
    value: float
    """Its new value."""


class BoundChange(_Change):
    """Set, or remove, one bound of one variable instance."""

    kind: Literal["bound"] = "bound"
    variable: str
    index: Index = ()
    """The instance, one label per position; () for a scalar variable."""
    side: Literal["lower", "upper"]
    value: float | None
    """The new bound; None removes it."""


class FixChange(_Change):
    """Fix one variable instance at a value, so the solver cannot change it."""

    kind: Literal["fix"] = "fix"
    variable: str
    index: Index = ()
    """As `BoundChange.index`."""
    value: float


class UnfixChange(_Change):
    """Free a fixed variable instance."""

    kind: Literal["unfix"] = "unfix"
    variable: str
    index: Index = ()
    """As `BoundChange.index`."""


class DeactivateChange(_Change):
    """Remove a constraint, or one instance of it, from the model: afterwards it
    is absent from the model's structure, in every language."""

    kind: Literal["deactivate"] = "deactivate"
    constraint: str
    """Name of the constraint."""
    index: Index | None = None
    """The instance, one label per position; None for every instance (the whole
    constraint, also a scalar one)."""


ModelChange = Annotated[
    ParameterChange | BoundChange | FixChange | UnfixChange | DeactivateChange,
    Field(discriminator="kind"),
]
"""One typed change to a model, told apart by its `kind`."""


class InvalidChangeError(ValueError):  # the name the design chose
    """Why a list of changes cannot apply to a model. Its message is for the user:
    it names the change (its position, from 1, and its entry) and why."""

    def __init__(self, position: int | None, entry: str | None, reason: str) -> None:
        self.position = position
        self.entry = entry
        self.reason = reason
        where = "" if position is None else f"Change {position} ({entry}): "
        super().__init__(where + reason)


_INTEGER_DOMAINS = frozenset(
    {
        # GAMS variable types
        "binary",
        "integer",
        "semiint",
        # Pyomo domains
        "boolean",
        "integers",
        "nonnegativeintegers",
        "positiveintegers",
        "nonpositiveintegers",
        "negativeintegers",
    }
)
"""Domains, casefolded, whose values are integers."""


@dataclass
class _Instance:
    """A variable instance as the changes so far leave it."""

    lower: float | None
    upper: float | None
    fixed: bool
    integer: bool
    domains: tuple[str, ...] = ()
    rules: tuple["_BoundRule", ...] = ()
    """The bounds its domains cannot solve with (_UNSOLVABLE_BOUNDS)."""


def validate_changes(
    structure: ModelStructure, changes: Sequence[ModelChange]
) -> tuple[ModelChange, ...]:
    """Check that `changes` can apply, in order, to the model whose structure is
    `structure`: each change against the model as the earlier ones leave it (e.g.
    raising an upper bound, then fixing above the old one). Raise InvalidChangeError
    for the first change that cannot, including a bound or fix the variable's
    domain cannot solve with (_UNSOLVABLE_BOUNDS, e.g. a GAMS binary's upper bound
    2); a variable with several domains follows only the rules all of them have.

    A deactivation names a constraint of the structure, and one of its instances
    or none (every instance): each constraint or instance at most once, never
    the whole constraint and one of its instances, and never every instance one
    by one (the whole constraint is one change); and, when the objective is one
    variable alone, never the last constraint that uses that variable.

    Return them with each index written in the structure's own labels (e.g. the
    label 1 given as "1" becomes 1), which ModelingLanguage.apply_changes needs;
    a deactivation of a scalar constraint with the index () gets None.
    """
    if not changes:
        raise InvalidChangeError(None, None, "Give at least one change.")
    instances: dict[tuple[str, tuple], _Instance] = {}
    changed: dict[tuple, int] = {}
    removed: dict[str, _Removed] = {}
    validated: list[ModelChange] = []
    for position, change in enumerate(changes, start=1):
        if isinstance(change, DeactivateChange):
            entry = _entry_text(change.constraint, change.index or ())
            invalid = _Invalid(position, entry)
            validated.append(_deactivation(structure, change, removed, invalid))
            continue
        if isinstance(change, ParameterChange):
            name = change.parameter
        else:
            name = change.variable
        invalid = _Invalid(position, _entry_text(name, change.index))
        value = getattr(change, "value", None)
        if value is not None and not math.isfinite(value):
            raise invalid(f"the value must be a finite number, not {value!r}.")
        if isinstance(change, ParameterChange):
            stored = _parameter_index(structure, change, invalid)
            _record(
                changed, ("parameter", name, _index_key(stored)), "this entry", invalid
            )
            validated.append(change.model_copy(update={"index": stored}))
            continue
        variable_value = _variable_instance(structure, change, invalid)
        instance_key = (name, _index_key(variable_value.index))
        if isinstance(change, BoundChange):
            key = ("bound", *instance_key, change.side)
            _record(changed, key, f"its {change.side} bound", invalid)
        else:
            _record(changed, ("fix", *instance_key), "whether it is fixed", invalid)
        instance = instances.get(instance_key)
        if instance is None:
            instance = instances[instance_key] = _instance(
                structure, change.variable, variable_value
            )
        match change:
            case BoundChange():
                _check_bound(instance, change, invalid)
            case FixChange():
                _check_fix(instance, change, invalid)
            case UnfixChange():
                if not instance.fixed:
                    raise invalid("it is not fixed, so it cannot be unfixed.")
                instance.fixed = False
        validated.append(change.model_copy(update={"index": variable_value.index}))
    return tuple(validated)


_DOMAIN_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    # Pyomo: a Var's bound in force is the tighter of its own and its domain's,
    # so a looser one set with setlb/setub has no effect
    "NonNegativeReals": (0, None),
    "PositiveReals": (0, None),
    "NonPositiveReals": (None, 0),
    "NegativeReals": (None, 0),
    "NonNegativeIntegers": (0, None),
    "PositiveIntegers": (1, None),
    "NonPositiveIntegers": (None, 0),
    "NegativeIntegers": (None, -1),
    "Binary": (0, 1),
    "Boolean": (0, 1),
    "UnitInterval": (0, 1),
    "PercentFraction": (0, 1),
}
"""The (lower, upper) bounds a domain keeps in force whatever bound is set,
keyed by the domain's name exactly as `Variable.value_domains` has it; None where
it keeps none. Only domains that override a bound (probe with HiGHS, 2026-11-22):
GAMS's types ("positive", "binary", ...) only give the default bounds, so GAMS
uses the bound set (or stops the solve with a matrix error, which
validate_changes rejects first: _UNSOLVABLE_BOUNDS) and no GAMS type is here."""


@dataclass(frozen=True)
class _BoundRule:
    """A bound a domain cannot solve with: the solve fails instead of overriding
    it."""

    sides: frozenset[str]
    """The bounds ("lower", "upper") it applies to."""
    allows: Callable[[float | None], bool]
    """Whether a bound (None: no bound) can be set."""
    reason: str
    """Why not, for the user; {domain} is the domain's name."""


_ZERO_OR_ONE = _BoundRule(
    frozenset({"lower", "upper"}),
    lambda bound: bound in (0, 1),
    "the bounds of {domain} variables must be 0 or 1",
)
_INTEGER_BOUNDS = _BoundRule(
    frozenset({"lower", "upper"}),
    lambda bound: bound is None or bound.is_integer(),
    "the bounds of {domain} variables must be integers",
)
_NONNEGATIVE_LOWER = _BoundRule(
    frozenset({"lower"}),
    lambda bound: bound is not None and bound >= 0,
    "the lower bound of {domain} variables must be ≥ 0",
)

_UNSOLVABLE_BOUNDS: dict[str, tuple[_BoundRule, ...]] = {
    # GAMS types: the solve stops with "Matrix error" (GamspyException, return
    # code 3) instead of overriding these bounds
    "binary": (_ZERO_OR_ONE,),
    "integer": (_INTEGER_BOUNDS,),
    "semicont": (_NONNEGATIVE_LOWER,),
    "semiint": (_NONNEGATIVE_LOWER, _INTEGER_BOUNDS),
}
"""The bounds a domain cannot solve with, keyed by the domain's name exactly as
`Variable.value_domains` has it; validate_changes rejects them (S9). Probe with
HiGHS, 2026-11-22: GAMS binary with a bound other than 0 or 1 (None and
fractional included), integer and semiint with a fractional bound, semicont and
semiint with a negative or no lower bound, and a fix at such a value. GAMS free,
positive and negative and every Pyomo domain take any bound (Pyomo overrides
some, see _DOMAIN_BOUNDS), so none of them is here, and no domain is in both
tables: a rejected change never warns."""


def _domain_rules(domains: Sequence[str]) -> tuple[_BoundRule, ...]:
    """The rules of _UNSOLVABLE_BOUNDS a variable with `domains` must follow:
    those every one of its domains has, as the structure does not say which
    instance has which domain."""
    if not domains:
        return ()
    rules = _UNSOLVABLE_BOUNDS.get(domains[0], ())
    others = [_UNSOLVABLE_BOUNDS.get(d, ()) for d in domains[1:]]
    return tuple(r for r in rules if all(r in o for o in others))


def _domain_name(domains: Sequence[str], rule: _BoundRule) -> str:
    """The names, joined, of `domains` that have `rule`."""
    return "/".join(d for d in domains if rule in _UNSOLVABLE_BOUNDS.get(d, ()))


def change_warnings(
    structure: ModelStructure, changes: Sequence[ModelChange]
) -> tuple[str, ...]:
    """Warnings, for the user, about `changes` (as validate_changes returns them)
    that apply but do not have the effect they ask for: a bound the variable's
    domain overrides, e.g. removing the lower bound of a NonNegativeReals variable
    leaves it at 0. Each names the change as InvalidChangeError does.

    A variable whose instances have different domains gives no warning, as the
    structure does not say which instance has which.
    """
    variables = {v.name: v for v in structure.variables}
    warnings: list[str] = []
    for position, change in enumerate(changes, start=1):
        if not isinstance(change, BoundChange):
            continue
        variable = variables.get(change.variable)
        domains = (variable.value_domains if variable else None) or ()
        if len(domains) != 1 or domains[0] not in _DOMAIN_BOUNDS:
            continue
        domain = domains[0]
        lower, upper = _DOMAIN_BOUNDS[domain]
        new = change.value
        if change.side == "lower":
            kept, sign = lower, "≥"
            overridden = kept is not None and (new is None or new < kept)
        else:
            kept, sign = upper, "≤"
            overridden = kept is not None and (new is None or new > kept)
        if not overridden:
            continue
        asked = "removed" if new is None else f"{new:g}"
        entry = _entry_text(change.variable, change.index)
        warnings.append(
            f"Change {position} ({entry}): its {change.side} bound stays {kept:g}, "
            f"not {asked}, because its domain {domain} keeps it {sign} {kept:g}."
        )
    return tuple(warnings)


@dataclass(frozen=True)
class _Invalid:
    """Makes the InvalidChangeError of one change of the list."""

    position: int
    entry: str

    def __call__(self, reason: str) -> InvalidChangeError:
        return InvalidChangeError(self.position, self.entry, reason)


def _record(
    changed: dict[tuple, int], key: tuple, what: str, invalid: _Invalid
) -> None:
    """Record that the change `invalid` names changes `key`; an error if an
    earlier change already did."""
    if key in changed:
        raise invalid(
            f"change {changed[key]} already changes {what}; give one change per entry."
        )
    changed[key] = invalid.position


def _parameter_index(
    structure: ModelStructure, change: ParameterChange, invalid: _Invalid
) -> Index:
    """The stored index of the entry `change` sets, checked to be one the model
    can change."""
    parameter = _parameter_named(structure, change.parameter)
    if isinstance(parameter, QueryError):
        raise invalid(_message(parameter))
    if not parameter.mutable:
        raise invalid(
            f"the parameter '{parameter.name}' is immutable: it was replaced by its "
            "value when the model was built, so it cannot change without editing "
            "the model."
        )
    entry = _parameter_entry(structure, parameter, change.index)
    if isinstance(entry, QueryError):
        unlisted = _unlisted_entry(structure, parameter, change.index)
        if unlisted is None:
            raise invalid(_message(entry))
        return unlisted
    stored, value = entry
    if isinstance(value, bool | str | tuple):
        raise invalid(
            f"the entry has no numeric value ({value!r}), so it cannot be set to a "
            "number."
        )
    return stored


def _unlisted_entry(
    structure: ModelStructure, parameter: Parameter, index: Index
) -> Index | None:
    """`index` as the members of the parameter's index sets, when it is one of
    their combinations though the parameter lists no value there (a sparse
    parameter, or one with a default); None otherwise."""
    if not index or len(index) != len(parameter.index_sets):
        return None
    domain = _domain(structure, parameter, index)
    if domain is None:
        return None
    combinations = _product(domain)
    return combinations[0] if combinations else None


@dataclass
class _Removed:
    """What the changes so far deactivate of one constraint."""

    whole: int | None = None
    """The change that deactivates every instance, if one does."""
    instances: dict[tuple, tuple[int, Index]] = field(default_factory=dict)
    """The change, and the instance, of each instance deactivated, by its key."""


def _deactivation(
    structure: ModelStructure,
    change: DeactivateChange,
    removed: dict[str, _Removed],
    invalid: _Invalid,
) -> DeactivateChange:
    """`change` checked against the structure as the earlier changes of the list
    leave it (`removed`, which it updates), with its instance in the structure's
    own labels."""
    name, index = change.constraint, change.index
    constraints = {c.name: c for c in structure.constraints}
    if name not in constraints:
        kinds = {c.name: k for k, c in _components(structure)}
        if name in kinds:
            noun = kinds[name].replace("_", " ")
            raise invalid(f"'{name}' is not a constraint; its kind is {noun}.")
        raise invalid(
            _message(
                QueryError(
                    message=f"No constraint is named '{name}'.",
                    similar_names=_similar(name, list(constraints)),
                )
            )
        )
    constraint = constraints[name]
    noun = f"the constraint '{name}'"
    arity = len(constraint.values[0].index) if constraint.values else None
    if arity is None:
        arity = len(constraint.index_sets)
    if arity == 0 and index:
        raise invalid(f"{noun} is scalar: omit the index.")
    if arity == 0 or index is None:
        index = None
    elif not index:
        over = ", ".join(constraint.index_sets)
        raise invalid(
            f"{noun} is indexed (over {over}): give the index of one instance, one "
            "label per position, or omit the index to deactivate every instance."
        )
    elif any(label == "*" for label in index):
        raise invalid(
            "the index names one instance: give one label at every position, "
            "without '*', or omit the index to deactivate every instance."
        )
    state = removed.setdefault(name, _Removed())
    if index is None:
        if state.whole is not None:
            raise invalid(
                f"change {state.whole} already deactivates it; give one change per "
                "entry."
            )
        if state.instances:
            earlier, instance = next(iter(state.instances.values()))
            raise invalid(
                f"change {earlier} already deactivates one of its instances, "
                f"{_entry_text(name, instance)}: deactivate every instance with "
                "this change alone."
            )
        _check_objective_used(structure, name, removed, invalid)
        state.whole = invalid.position
        return change.model_copy(update={"index": None})
    if not constraint.values:
        raise invalid(
            f"{noun} lists no instances (e.g. the solve stopped before generating "
            "them), so one of them cannot be deactivated: omit the index to "
            "deactivate every instance."
        )
    if len(index) != arity:
        raise invalid(
            f"the index has {len(index)} positions, but the instances of '{name}' "
            f"have {arity}: give one label per position."
        )
    found = _find(constraint.values, constraint.index_sets, index, 0, 1)
    if isinstance(found, QueryError):
        raise invalid(_message(found))
    if not found.selected:
        hint = found.paging.get("hint") or ""
        raise invalid(f"{noun} has no instance at {tuple(index)}. {hint}".strip())
    if len(found.selected) > 1:
        matched = ", ".join(repr(value.index) for value in found.selected)
        raise invalid(
            f"the index {tuple(index)} matches {len(found.selected)} instances of "
            f"'{name}' ({matched}), not one."
        )
    stored = found.selected[0].index
    key = _index_key(stored)
    if state.whole is not None:
        raise invalid(
            f"change {state.whole} already deactivates every instance of '{name}'."
        )
    if key in state.instances:
        earlier, _ = state.instances[key]
        raise invalid(
            f"change {earlier} already deactivates it; give one change per entry."
        )
    if len(state.instances) + 1 >= len(constraint.values):
        raise invalid(
            f"it is the last instance of '{name}' left: deactivate the whole "
            "constraint instead, with one change that omits the index."
        )
    state.instances[key] = (invalid.position, stored)
    return change.model_copy(update={"index": stored})


def _check_objective_used(
    structure: ModelStructure,
    name: str,
    removed: dict[str, _Removed],
    invalid: _Invalid,
) -> None:
    """When the objective is one variable alone, an error if no constraint
    would use it once the constraint `name` and those the earlier changes
    remove whole are gone: nothing would tie the objective to the model (GAMS
    stops the solve, Pyomo and AMPL report a meaningless optimum)."""
    objective = structure.objective
    if len(objective.variables) != 1:
        return
    variable = objective.variables[0]
    if objective.expression.strip() != variable:
        return
    for constraint in structure.constraints:
        state = removed.get(constraint.name)
        gone = constraint.name == name or (
            state is not None and state.whole is not None
        )
        if not gone and variable in constraint.variables:
            return
    raise invalid(
        f"the objective is the variable '{variable}', and without this constraint "
        "no constraint uses it, so the objective would no longer measure anything."
    )


def _variable_instance(
    structure: ModelStructure,
    change: BoundChange | FixChange | UnfixChange,
    invalid: _Invalid,
) -> VariableValue:
    """The instance `change` names, matched as the read tools match it."""
    name, index = change.variable, change.index
    variables = {v.name: v for v in structure.variables}
    if name not in variables:
        kinds = {c.name: k for k, c in _components(structure)}
        if name in kinds:
            noun = kinds[name].replace("_", " ")
            raise invalid(f"'{name}' is not a variable; its kind is {noun}.")
        raise invalid(
            _message(
                QueryError(
                    message=f"No variable is named '{name}'.",
                    similar_names=_similar(name, list(variables)),
                )
            )
        )
    variable = variables[name]
    noun = f"the variable '{name}'"
    arity = len(variable.values[0].index) if variable.values else None
    if arity is None:
        arity = len(variable.index_sets)
    if arity == 0 and index:
        raise invalid(f"{noun} is scalar: omit the index.")
    if arity and not index:
        over = ", ".join(variable.index_sets)
        raise invalid(
            f"{noun} is indexed (over {over}): give the index of one instance, one "
            "label per position."
        )
    if len(index) != arity:
        raise invalid(
            f"the index has {len(index)} positions, but the instances of '{name}' "
            f"have {arity}: give one label per position."
        )
    found = _find(variable.values, variable.index_sets, index, 0, 1)
    if isinstance(found, QueryError):
        raise invalid(_message(found))
    if not found.selected:
        hint = found.paging.get("hint") or ""
        raise invalid(f"{noun} has no instance at {tuple(index)}. {hint}".strip())
    return found.selected[0]


def _instance(structure: ModelStructure, name: str, value: VariableValue) -> _Instance:
    """The variable instance `value` as the structure has it."""
    variable = next(v for v in structure.variables if v.name == name)
    domains = variable.value_domains or ()
    integer = bool(domains) and all(d.casefold() in _INTEGER_DOMAINS for d in domains)
    return _Instance(
        value.lower,
        value.upper,
        value.fixed,
        integer,
        tuple(domains),
        _domain_rules(domains),
    )


def _check_bound(instance: _Instance, change: BoundChange, invalid: _Invalid) -> None:
    if instance.fixed:
        raise invalid(
            "it is fixed, so its bounds cannot change: unfix it first, in an earlier "
            "change of this list."
        )
    for rule in instance.rules:
        if change.side in rule.sides and not rule.allows(change.value):
            asked = "removed" if change.value is None else f"{change.value:g}"
            raise invalid(
                f"its {change.side} bound cannot be {asked}: "
                + _unsolvable(instance, rule)
            )
    lower = change.value if change.side == "lower" else instance.lower
    upper = change.value if change.side == "upper" else instance.upper
    if lower is not None and upper is not None and lower > upper:
        raise invalid(
            f"its lower bound ({lower:g}) would be above its upper bound ({upper:g})."
        )
    instance.lower, instance.upper = lower, upper


def _check_fix(instance: _Instance, change: FixChange, invalid: _Invalid) -> None:
    value = change.value
    if (instance.lower is not None and value < instance.lower) or (
        instance.upper is not None and value > instance.upper
    ):
        low = "-inf" if instance.lower is None else f"{instance.lower:g}"
        high = "inf" if instance.upper is None else f"{instance.upper:g}"
        raise invalid(
            f"{value:g} is outside its bounds [{low}, {high}]: change the bound "
            "first, in an earlier change of this list."
        )
    if instance.integer and not value.is_integer():
        raise invalid(f"it takes integer values, so it cannot be fixed at {value:g}.")
    for rule in instance.rules:
        # A fix sets both bounds to the value
        if not rule.allows(value):
            raise invalid(
                f"it cannot be fixed at {value:g}: " + _unsolvable(instance, rule)
            )
    instance.fixed = True


def _unsolvable(instance: _Instance, rule: _BoundRule) -> str:
    """The end of the message of a change `rule` rejects."""
    domain = _domain_name(instance.domains, rule)
    return (
        rule.reason.format(domain=domain) + ", or the solver stops with a matrix error."
    )


def _message(error: QueryError) -> str:
    """The message of a read tool's error, with its similar names."""
    if not error.similar_names:
        return error.message
    return f"{error.message} Similar names: {', '.join(error.similar_names)}."
