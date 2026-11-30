"""Typed changes to a model version, the same for every modeling language, and
their validation against the version's structure (odd/tasks/what-if-versions.md,
T2: S3). Applying them to a real model is each language's job."""

import math
import os
import re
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
    _same_label,
    _similar,
)
from optichat.modeling.structure import (
    Constraint,
    Index,
    Label,
    ModelStructure,
    Parameter,
    Variable,
    VariableValue,
)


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


class Binding(_Change):
    """One quantifier, "for each `name` in `set`" (or "sum over")."""

    name: str
    """The bound name, which a `Ref` in an index takes, e.g. "t"."""
    set: str
    """A one-dimensional set (or set alias) of the model."""


class Ref(_Change):
    """An index position that takes the members of a binding in scope."""

    ref: str
    """The binding's name."""


class Term(_Change):
    """`coefficient` times one variable instance, or times its sum over sets."""

    coefficient: float
    variable: str
    index: tuple[Label | Ref, ...] = ()
    """One literal label or `Ref` per position; () for a scalar variable."""
    sum_over: tuple[Binding, ...] = ()
    """Bindings the term is summed over, e.g. "sum over a in AIRCRAFT"."""


class LinearConstraintChange(_Change):
    """Add a new linear constraint over existing variables, one instance per
    combination of the `for_each` bindings' members (one alone without them):
    `sum of terms <sense> rhs`."""

    kind: Literal["linear_constraint"] = "linear_constraint"
    name: str
    """The new constraint's name, which no component of the model has."""
    for_each: tuple[Binding, ...] = ()
    terms: tuple[Term, ...] = Field(min_length=1)
    sense: Literal["<=", ">=", "=="]
    rhs: float


class RelaxChange(_Change):
    """Let a constraint, or one instance of it, give way at a penalty: each of
    its limits gets a nonnegative slack, and the objective pays `penalty` per
    unit of slack, so solving finds the cheapest way the limit gives way (e.g.
    the minimum change that makes an infeasible model feasible)."""

    kind: Literal["relax"] = "relax"
    constraint: str
    """Name of the constraint."""
    index: Index | None = None
    """The instance, one label per position; None for every instance (the whole
    constraint, also a scalar one)."""
    penalty: float = 1000.0
    """What the objective pays per unit a limit gives way, above 0; added to a
    minimized objective, subtracted from a maximized one."""


class CodeChange(_Change):
    """A change no other kind expresses (a new set, parameter or variable, a
    nonlinear formula, a rewritten rule), as Python written for the model's
    language. It runs only in the child process that creates the version, with
    `model` bound to the restored model (and the language's module, e.g. `pyo`
    for Pyomo, `gp` for GAMSPy); the model the code leaves in `model` is solved.
    It must be the only change of its list, and deterministic: GAMSPy runs it
    again whenever it restores the version. The chat shows only its
    `description`, never its `code`."""

    kind: Literal["code"] = "code"
    description: str
    """One line, what the code changes, in the user's words."""
    code: str
    """The Python code, at most MAX_CODE_CHARACTERS characters."""


ModelChange = Annotated[
    ParameterChange
    | BoundChange
    | FixChange
    | UnfixChange
    | DeactivateChange
    | LinearConstraintChange
    | RelaxChange
    | CodeChange,
    Field(discriminator="kind"),
]
"""One typed change to a model, told apart by its `kind`."""


MAX_CODE_CHARACTERS = 20_000
"""The longest code a CodeChange may have."""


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

    A relaxation names a constraint of the structure that the solver enforces,
    and one of its instances or none (every instance), with a finite penalty
    above 0: each constraint or instance at most once, never the whole
    constraint and one of its instances, never one an earlier change of the
    list deactivates or adds. When the constraint lists no instances (GAMS
    after an infeasible stop), the index is checked against the members of its
    index sets.

    A linear constraint has a name of its own (see `_linear_constraint`), its
    bindings range over one-dimensional sets of the model, each ref names a
    binding in scope over the position's set (or a subset or alias of it), and
    each variable instance it expands to exists.

    A code change is the only change of its list, with a description and code
    that are not blank, code of at most MAX_CODE_CHARACTERS characters that
    compiles as Python (see `_code_change`: nothing of it runs here).

    Return them with each index written in the structure's own labels (e.g. the
    label 1 given as "1" becomes 1), which ModelingLanguage.apply_changes needs;
    a deactivation of a scalar constraint with the index () gets None.
    """
    if not changes:
        raise InvalidChangeError(None, None, "Give at least one change.")
    codes = [p for p, c in enumerate(changes, start=1) if isinstance(c, CodeChange)]
    if codes and len(changes) > 1:
        raise _Invalid(codes[0], "code")(
            "a code change must be the only change of its call: make the other "
            "changes in another call, or write them in the code."
        )
    instances: dict[tuple[str, tuple], _Instance] = {}
    changed: dict[tuple, int] = {}
    removed: dict[str, _Removed] = {}
    relaxed: dict[str, _Removed] = {}
    # The change adding each new constraint, and its name, by casefolded name
    added: dict[str, tuple[int, str]] = {}
    validated: list[ModelChange] = []
    for position, change in enumerate(changes, start=1):
        if isinstance(change, CodeChange):
            validated.append(_code_change(change, _Invalid(position, "code")))
            continue
        if isinstance(change, LinearConstraintChange):
            invalid = _Invalid(position, change.name)
            validated.append(_linear_constraint(structure, change, added, invalid))
            continue
        if isinstance(change, DeactivateChange):
            entry = _entry_text(change.constraint, change.index or ())
            invalid = _Invalid(position, entry)
            validated.append(_deactivation(structure, change, removed, invalid))
            continue
        if isinstance(change, RelaxChange):
            entry = _entry_text(change.constraint, change.index or ())
            invalid = _Invalid(position, entry)
            validated.append(
                _relaxation(structure, change, removed, relaxed, added, invalid)
            )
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


def _code_change(change: CodeChange, invalid: "_Invalid") -> CodeChange:
    """`change`, checked without running any of its code: compile() only
    parses and compiles it (no import, no statement runs)."""
    if not change.description.strip():
        raise invalid(
            "its description is empty: say in one line what the code changes."
        )
    if not change.code.strip():
        raise invalid("its code is empty.")
    if len(change.code) > MAX_CODE_CHARACTERS:
        raise invalid(
            f"its code has {len(change.code)} characters, more than the "
            f"{MAX_CODE_CHARACTERS} allowed."
        )
    try:
        compile(change.code, CODE_FILE_NAME, "exec", dont_inherit=True)
    except SyntaxError as e:
        raise invalid(f"its code is not valid Python: {e.msg} (line {e.lineno}).")
    except (ValueError, RecursionError, MemoryError) as e:
        # e.g. a null byte, or nesting too deep for the compiler
        raise invalid(f"its code is not valid Python: {type(e).__name__}: {e}.")
    return change


CODE_FILE_NAME = "<change>"
"""The file name a CodeChange's code is compiled under, so a traceback tells its
lines apart."""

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

    A relaxation warns when its penalty is smaller than the size of the dual of
    an instance it relaxes: the objective then gains more per unit that limit
    gives way than the penalty costs, so the solver relaxes it although the
    model can meet it. The dual is that exact gain; the objective's own
    coefficients cannot be compared, as the structure keeps the objective only
    as text (no coefficient per variable), and a coefficient is per unit of a
    variable, not of the limit. Without duals (a MIP, a model without a
    solution, e.g. an infeasible one) it cannot tell, and gives no warning.
    """
    variables = {v.name: v for v in structure.variables}
    warnings: list[str] = []
    for position, change in enumerate(changes, start=1):
        if isinstance(change, RelaxChange):
            warning = _penalty_warning(structure, position, change)
            if warning is not None:
                warnings.append(warning)
            continue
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


def _penalty_warning(
    structure: ModelStructure, position: int, change: RelaxChange
) -> str | None:
    """The warning about `change` (see change_warnings), None if none applies."""
    if not structure.has_duals:
        return None
    constraint = next(
        (c for c in structure.constraints if c.name == change.constraint), None
    )
    if constraint is None:
        return None
    values = [
        value
        for value in constraint.values
        if value.dual is not None
        and (
            change.index is None or _index_key(value.index) == _index_key(change.index)
        )
    ]
    if not values:
        return None
    largest = max(values, key=lambda value: abs(value.dual or 0.0))
    dual = largest.dual or 0.0
    if abs(dual) <= change.penalty:
        return None
    entry = _entry_text(change.constraint, change.index or ())
    instance = _entry_text(change.constraint, largest.index)
    return (
        f"Change {position} ({entry}): the dual of {instance} is {dual:g}, larger "
        f"in size than the penalty {change.penalty:g}: each unit that limit gives "
        "way gains the objective more than the penalty costs, so the solver will "
        "relax it even though the model can meet it; give a penalty above "
        f"{abs(dual):g} to keep it whenever possible."
    )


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
    constraint = _named_constraint(structure, name, invalid)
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


def _named_constraint(
    structure: ModelStructure, name: str, invalid: _Invalid
) -> Constraint:
    """The constraint `name` of the structure; an error, with its kind or
    similar names, if it names none."""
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
    return constraints[name]


def _relaxation(
    structure: ModelStructure,
    change: RelaxChange,
    removed: dict[str, _Removed],
    relaxed: dict[str, _Removed],
    added: dict[str, tuple[int, str]],
    invalid: _Invalid,
) -> RelaxChange:
    """`change` checked against the structure as the earlier changes of the
    list leave it (what they deactivate, `removed`, and add, `added`; what they
    relax, `relaxed`, which it updates), with its instance in the structure's
    own labels (None for every instance)."""
    name, index = change.constraint, change.index
    if name not in {c.name for c in structure.constraints} and (
        name.casefold() in added
    ):
        earlier, written = added[name.casefold()]
        raise invalid(
            f"change {earlier} adds the constraint '{written}' in this same list: "
            "relax it in a new version made from the version that adds it."
        )
    constraint = _named_constraint(structure, name, invalid)
    noun = f"the constraint '{name}'"
    if constraint.senses == ("nonbinding",):
        raise invalid(
            f"{noun} is nonbinding (the solver does not enforce it), so it has no "
            "limit to relax."
        )
    penalty = change.penalty
    if not (math.isfinite(penalty) and penalty > 0):
        raise invalid(
            "the penalty must be a finite number above 0 (what the objective pays "
            f"per unit the limit gives way), not {penalty!r}."
        )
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
            "label per position, or omit the index to relax every instance."
        )
    elif any(label == "*" for label in index):
        raise invalid(
            "the index names one instance: give one label at every position, "
            "without '*', or omit the index to relax every instance."
        )
    gone = removed.get(name, _Removed())
    state = relaxed.setdefault(name, _Removed())
    if index is None:
        if gone.whole is not None:
            raise invalid(
                f"change {gone.whole} deactivates it earlier in this list, so it "
                "cannot be relaxed: relax it or deactivate it, not both."
            )
        if state.whole is not None:
            raise invalid(
                f"change {state.whole} already relaxes it; give one change per entry."
            )
        if state.instances:
            earlier, instance = next(iter(state.instances.values()))
            raise invalid(
                f"change {earlier} already relaxes one of its instances, "
                f"{_entry_text(name, instance)}: relax every instance with this "
                "change alone, or each instance with a change of its own."
            )
        state.whole = invalid.position
        return change.model_copy(update={"index": None})
    if len(index) != arity:
        raise invalid(
            f"the index has {len(index)} positions, but the instances of '{name}' "
            f"have {arity}: give one label per position."
        )
    stored = _relaxed_instance(structure, constraint, index, invalid)
    key = _index_key(stored)
    if gone.whole is not None:
        raise invalid(
            f"change {gone.whole} deactivates every instance of '{name}' earlier "
            "in this list, so none of them can be relaxed."
        )
    if key in gone.instances:
        earlier, _ = gone.instances[key]
        raise invalid(
            f"change {earlier} deactivates this instance earlier in this list, so "
            "it cannot be relaxed: relax it or deactivate it, not both."
        )
    if state.whole is not None:
        raise invalid(
            f"change {state.whole} already relaxes every instance of '{name}'."
        )
    if key in state.instances:
        earlier, _ = state.instances[key]
        raise invalid(
            f"change {earlier} already relaxes it; give one change per entry."
        )
    state.instances[key] = (invalid.position, stored)
    return change.model_copy(update={"index": stored})


def _relaxed_instance(
    structure: ModelStructure,
    constraint: Constraint,
    index: Index,
    invalid: _Invalid,
) -> Index:
    """The one instance of `constraint` at `index`, in the structure's labels:
    one it lists or, when it lists none (e.g. GAMS after an infeasible stop),
    one whose label at each position is a member of that position's set."""
    name = constraint.name
    noun = f"the constraint '{name}'"
    if constraint.values:
        found = _find(constraint.values, constraint.index_sets, index, 0, 1)
        if isinstance(found, QueryError):
            raise invalid(_message(found))
        if not found.selected:
            hint = found.paging.get("hint") or ""
            raise invalid(f"{noun} has no instance at {tuple(index)}. {hint}".strip())
        if len(found.selected) > 1:
            matched = ", ".join(repr(value.index) for value in found.selected)
            raise invalid(
                f"the index {tuple(index)} matches {len(found.selected)} instances "
                f"of '{name}' ({matched}), not one."
            )
        return found.selected[0].index
    stored: list[Label] = []
    unlisted = (
        f"{noun} lists no instances (e.g. the solve stopped before generating "
        "them), and"
    )
    for position, (label, set_name) in enumerate(
        zip(index, constraint.index_sets, strict=True), start=1
    ):
        members = _set_labels(structure, set_name)
        if members is None:
            raise invalid(
                f"{unlisted} its position {position} is over '{set_name}', which is "
                "not a set of the model, so the index cannot be checked: omit the "
                "index to relax every instance."
            )
        member = next((m for m in members if _same_label(m, label)), None)
        if member is None:
            raise invalid(
                f"{unlisted} {label!r} is not a member of {set_name}, its position "
                f"{position}: give a member of {set_name}, or omit the index to "
                "relax every instance."
            )
        stored.append(member)
    return tuple(stored)


MAX_INSTANCES = 10_000
"""The most instances a linear constraint may expand to (L77)."""
MAX_TERMS = 100_000
"""The most variable instances, over all its instances, a linear constraint may
expand to (L77)."""

_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,62}")
"""A name every language accepts as is (GAMS allows at most 63 characters)."""

_RESERVED_PREFIX = "optichat_"
"""Names OptiChat gives its own helper components (casefolded), which the
structure hides."""


def _linear_constraint(
    structure: ModelStructure,
    change: LinearConstraintChange,
    added: dict[str, tuple[int, str]],
    invalid: _Invalid,
) -> LinearConstraintChange:
    """`change` checked against the structure and the names the earlier changes
    of the list add (`added`, which it updates), with its literal labels in the
    structure's own labels.

    Its expansion is counted before it is checked: at most `MAX_INSTANCES`
    instances and `MAX_TERMS` variable instances in all. A position whose index
    set is not a set of the model (a Pyomo implicit set, GAMS's "*") is checked
    against the labels the variable lists there."""
    name = change.name
    if not _NAME.fullmatch(name):
        raise invalid(
            f"the name '{name}' is not valid: use a letter followed by letters, "
            "digits or underscores, at most 63 characters."
        )
    if name.casefold().startswith(_RESERVED_PREFIX):
        raise invalid(
            f"names starting with '{_RESERVED_PREFIX}' are kept for OptiChat's own "
            "components; choose another name."
        )
    kinds = {component.name: kind for kind, component in _components(structure)}
    # GAMS names ignore case, so a name differing only in case is taken too
    existing = next((k for k in kinds if k.casefold() == name.casefold()), None)
    if existing is not None:
        noun = kinds[existing].replace("_", " ")
        same = (
            ""
            if existing == name
            else f" ('{existing}': names that differ only in case are the same "
            "name in GAMS)"
        )
        raise invalid(
            f"the name '{name}' is already a {noun} of the model{same}; give the "
            "new constraint a name of its own."
        )
    if name.casefold() in added:
        earlier, written = added[name.casefold()]
        raise invalid(
            f"change {earlier} already adds a constraint named '{written}'; give "
            "each new constraint a name of its own."
        )
    if not math.isfinite(change.rhs):
        raise invalid(
            f"the right-hand side must be a finite number, not {change.rhs!r}."
        )
    members = _BindingMembers(structure, kinds, invalid)
    _check_distinct(change.for_each, invalid, "")
    for_each = {b.name: members(b) for b in change.for_each}
    instances = math.prod(len(labels) for labels in for_each.values())
    terms = instances * sum(
        math.prod(len(members(b)) for b in term.sum_over) for term in change.terms
    )
    if instances > MAX_INSTANCES:
        raise invalid(
            f"it expands to {instances:,} instances, more than the "
            f"{MAX_INSTANCES:,} allowed: split it into smaller constraints."
        )
    if terms > MAX_TERMS:
        raise invalid(
            f"it expands to {terms:,} terms in all, more than the {MAX_TERMS:,} "
            "allowed: split it into smaller constraints."
        )
    if all(term.coefficient == 0 for term in change.terms):
        raise invalid(
            "every coefficient is 0, so the constraint has no variable: give at "
            "least one term a coefficient other than 0."
        )
    used: set[str] = set()
    checked = tuple(
        _linear_term(structure, change, number, term, members, used, invalid)
        for number, term in enumerate(change.terms, start=1)
    )
    for binding in change.for_each:
        if binding.name not in used:
            raise invalid(
                f"the binding '{binding.name}' (over {binding.set}) is used by no "
                "term: use it in an index, or drop it, as the constraint would "
                "only repeat."
            )
    added[name.casefold()] = (invalid.position, name)
    return change.model_copy(update={"terms": checked})


def _check_distinct(bindings: Sequence[Binding], invalid: _Invalid, where: str) -> None:
    seen: set[str] = set()
    for binding in bindings:
        if binding.name in seen:
            raise invalid(
                f"{where}the binding name '{binding.name}' is used twice; give "
                "each binding a name of its own."
            )
        seen.add(binding.name)


@dataclass
class _BindingMembers:
    """The labels a binding ranges over, from its set in the structure."""

    structure: ModelStructure
    kinds: dict[str, str]
    invalid: _Invalid

    def __call__(self, binding: Binding) -> tuple[Label, ...]:
        labels = _set_labels(self.structure, binding.set)
        if labels is not None:
            if not labels:
                raise self.invalid(
                    f"the binding '{binding.name}' ranges over '{binding.set}', "
                    "which has no members."
                )
            return labels
        where = f"the binding '{binding.name}' ranges over '{binding.set}'"
        kind = self.kinds.get(binding.set)
        if kind == "indexed_set":
            raise self.invalid(
                f"{where}, which is an indexed set: a binding ranges over a plain set."
            )
        model_set = _declared_set(self.structure, binding.set)
        if model_set is not None and model_set.members is not None:
            arity = len(model_set.members[0])
            raise self.invalid(
                f"{where}, whose members have {arity} positions: a binding ranges "
                "over a one-dimensional set."
            )
        if model_set is not None:
            raise self.invalid(f"{where}, which is infinite.")
        if kind is not None:
            noun = kind.replace("_", " ")
            raise self.invalid(
                f"{where}, which is not a set of the model; its kind is {noun}."
            )
        names = [s.name for s in self.structure.sets]
        names += [a.name for a in self.structure.aliases]
        raise self.invalid(
            _message(
                QueryError(
                    message=f"{where}, which is not a set of the model.",
                    similar_names=_similar(binding.set, names),
                )
            )
        )


def _declared_set(structure: ModelStructure, name: str):
    """The set `name` names, through an alias; None if it names no set."""
    aliases = {a.name: a.alias_of for a in structure.aliases}
    name = aliases.get(name, name)
    return next((s for s in structure.sets if s.name == name), None)


def _set_labels(structure: ModelStructure, name: str) -> tuple[Label, ...] | None:
    """The members of the one-dimensional finite set `name` (or of the set an
    alias `name` names); None if `name` names no such set."""
    model_set = _declared_set(structure, name)
    if model_set is None or model_set.members is None:
        return None
    if any(len(member) != 1 for member in model_set.members):
        return None
    return tuple(member[0] for member in model_set.members)


def _linear_term(
    structure: ModelStructure,
    change: LinearConstraintChange,
    number: int,
    term: Term,
    members: _BindingMembers,
    used: set[str],
    invalid: _Invalid,
) -> Term:
    """`term` (the `number`th of `change`) checked: its variable, its index's
    labels and refs, and every variable instance it expands to; with its literal
    labels in the structure's labels. Records in `used` the names of the
    `for_each` bindings its index takes."""
    where = f"term {number}"
    if not math.isfinite(term.coefficient):
        raise invalid(
            f"{where}: the coefficient must be a finite number, not "
            f"{term.coefficient!r}."
        )
    _check_distinct((*change.for_each, *term.sum_over), invalid, f"{where}: ")
    variables = {v.name: v for v in structure.variables}
    name = term.variable
    if name not in variables:
        kinds = {c.name: k for k, c in _components(structure)}
        if name in kinds:
            noun = kinds[name].replace("_", " ")
            raise invalid(f"{where}: '{name}' is not a variable; its kind is {noun}.")
        raise invalid(
            f"{where}: "
            + _message(
                QueryError(
                    message=f"No variable is named '{name}'.",
                    similar_names=_similar(name, list(variables)),
                )
            )
        )
    variable = variables[name]
    arity = len(variable.values[0].index) if variable.values else None
    if arity is None:
        arity = len(variable.index_sets)
    if len(term.index) != arity:
        raise invalid(
            f"{where}: the variable '{name}' has {arity} positions, but the index "
            f"gives {len(term.index)}: give one label or ref per position."
        )
    scope = {b.name: b for b in (*change.for_each, *term.sum_over)}
    index: list[Label | Ref] = []
    bound_labels: dict[str, tuple[Label, ...]] = {}
    for position, label in enumerate(term.index):
        at = f"{where}, position {position + 1} of '{name}'"
        labels = _position_labels(structure, variable, position, where, invalid)
        set_name = variable.index_sets[position] if variable.index_sets else "?"
        if isinstance(label, Ref):
            binding = scope.get(label.ref)
            if binding is None:
                raise invalid(
                    f"{at}: the ref '{label.ref}' names no binding in scope "
                    f"({', '.join(scope) or 'none'})."
                )
            bound = members(binding)
            if _declared_set(structure, set_name) is not None:
                # GAMS accepts only the set, an alias or a subset declared within
                # it, whatever its members (GAMSPy ValidationError, probe
                # 2026-12-01)
                if not _within(structure, binding.set, set_name):
                    raise invalid(
                        f"{at} is over {set_name}, but the ref '{label.ref}' "
                        f"ranges over {binding.set}, which is not {set_name}, an "
                        "alias of it, nor a set declared within it."
                    )
            else:
                keys = {_index_key((known,)) for known in labels}
                if any(_index_key((member,)) not in keys for member in bound):
                    raise invalid(
                        f"{at} is over {set_name}, but the ref '{label.ref}' "
                        f"ranges over {binding.set}, whose members are not all "
                        f"among the labels of '{name}' there."
                    )
            if any(binding.name == b.name for b in change.for_each):
                used.add(binding.name)
            index.append(label)
            bound_labels[binding.name] = bound
            continue
        stored = next((known for known in labels if _same_label(known, label)), None)
        if stored is None:
            raise invalid(
                f"{at}: no instance has the label {label!r} there (over {set_name})."
            )
        index.append(stored)
    if variable.values:
        existing = {_index_key(value.index) for value in variable.values}
        names = list(bound_labels)
        for assignment in _combinations(list(bound_labels.values())):
            labels_of = dict(zip(names, assignment))
            instance = tuple(
                labels_of[label.ref] if isinstance(label, Ref) else label
                for label in index
            )
            if _index_key(instance) not in existing:
                raise invalid(
                    f"{where}: the variable '{name}' has no instance at {instance}."
                )
    return term.model_copy(update={"index": tuple(index)})


def _position_labels(
    structure: ModelStructure,
    variable: Variable,
    position: int,
    where: str,
    invalid: _Invalid,
) -> tuple[Label, ...]:
    """The labels the variable's instances may have at `position`: those it
    lists, or, when it lists none, the members of the position's set."""
    if variable.values:
        return tuple(dict.fromkeys(value.index[position] for value in variable.values))
    set_name = variable.index_sets[position]
    labels = _set_labels(structure, set_name)
    if labels is None:
        raise invalid(
            f"{where}: the variable '{variable.name}' lists no instances and its "
            f"position {position + 1} is over '{set_name}', which is not a set of "
            "the model, so its labels cannot be checked."
        )
    return labels


def _within(structure: ModelStructure, name: str, superset: str) -> bool:
    """Whether the set `name` is `superset`, an alias of it, or a set declared
    within it, directly or through other sets (each one-dimensional)."""
    seen: set[str] = set()
    model_set = _declared_set(structure, name)
    while model_set is not None and model_set.name not in seen:
        if _same_set(structure, model_set.name, superset):
            return True
        seen.add(model_set.name)
        if len(model_set.domain) != 1:
            return False
        model_set = _declared_set(structure, model_set.domain[0])
    return False


def _same_set(structure: ModelStructure, a: str, b: str) -> bool:
    """Whether `a` and `b` name the same set, directly or through aliases."""
    aliases = {alias.name: alias.alias_of for alias in structure.aliases}
    return aliases.get(a, a) == aliases.get(b, b)


def _combinations(choices: Sequence[tuple[Label, ...]]) -> list[Index]:
    combinations: list[Index] = [()]
    for labels in choices:
        combinations = [c + (label,) for c in combinations for label in labels]
    return combinations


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


CREDENTIAL_VARIABLES = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "DEEPSEEK_API_KEY",
    "OLLAMA_API_KEY",
)
"""The environment variables with the API keys of the LLM providers OptiChat
knows (optichat/llm/providers/registry.py PROVIDERS), which LiteLLM reads.
run_code removes them, and every other variable whose name ends in _API_KEY,
before a CodeChange's code runs: a second line of defense, since run_in_child
already starts the child from a clean explicit environment
(optichat/modeling/child.py child_environment)."""


def run_code[M](
    model: M, change: CodeChange, model_class: type[M], description: str, **modules
) -> M:
    """Run `change`'s code with `model` and `modules` (each language's own, e.g.
    pyo=pyomo.environ) as its globals, and return what it leaves in `model`:
    `model` changed in place, or the model the code bound to that name.

    The code is written by an LLM and runs with this process's permissions, so
    only the child process that creates a version (what_if) or restores one may
    call it, and before it runs, the credential environment variables
    (CREDENTIAL_VARIABLES) are removed from this process. Raise TypeError if the
    code leaves in `model` something that is not a `model_class` (`description`
    names it, e.g. "Pyomo ConcreteModel"), RuntimeError if it exits, and
    whatever the code itself raises.
    """
    for name in list(os.environ):
        if name in CREDENTIAL_VARIABLES or name.upper().endswith("_API_KEY"):
            del os.environ[name]
    code = compile(change.code, CODE_FILE_NAME, "exec", dont_inherit=True)
    namespace = {"__name__": "optichat_change", **modules, "model": model}
    try:
        exec(code, namespace)
    except SystemExit as e:
        raise RuntimeError(
            f"the code called exit({e.code!r}); it must only change `model`."
        ).with_traceback(e.__traceback__) from None
    result = namespace.get("model")
    if not isinstance(result, model_class):
        raise TypeError(
            f"after the code, `model` is a {type(result).__name__}, not the "
            f"{description} to solve."
        )
    return result
