"""Typed changes to a model version, the same for every modeling language, and
their validation against the version's structure (odd/tasks/what-if-versions.md,
T2: S3). Applying them to a real model is each language's job."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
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


ModelChange = Annotated[
    ParameterChange | BoundChange | FixChange | UnfixChange,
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


def validate_changes(structure: ModelStructure, changes: Sequence[ModelChange]) -> None:
    """Check that `changes` can apply, in order, to the model whose structure is
    `structure`: each change against the model as the earlier ones leave it (e.g.
    raising an upper bound, then fixing above the old one). Raise InvalidChangeError
    for the first change that cannot."""
    if not changes:
        raise InvalidChangeError(None, None, "Give at least one change.")
    instances: dict[tuple[str, tuple], _Instance] = {}
    changed: dict[tuple, int] = {}
    for position, change in enumerate(changes, start=1):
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
    return _Instance(value.lower, value.upper, value.fixed, integer)


def _check_bound(instance: _Instance, change: BoundChange, invalid: _Invalid) -> None:
    if instance.fixed:
        raise invalid(
            "it is fixed, so its bounds cannot change: unfix it first, in an earlier "
            "change of this list."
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
    instance.fixed = True


def _message(error: QueryError) -> str:
    """The message of a read tool's error, with its similar names."""
    if not error.similar_names:
        return error.message
    return f"{error.message} Similar names: {', '.join(error.similar_names)}."
