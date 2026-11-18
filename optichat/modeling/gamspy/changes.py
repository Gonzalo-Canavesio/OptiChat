"""Applying typed model changes (optichat/modeling/changes.py) to a GAMSPy model."""

from collections.abc import Sequence
from types import EllipsisType

import gamspy as gp

from optichat.modeling.changes import (
    BoundChange,
    FixChange,
    ModelChange,
    ParameterChange,
    UnfixChange,
)
from optichat.modeling.structure import Index

_BOUNDS_BEFORE_FIX = "_optichat_bounds_before_fix"
"""The attribute of a gp.Model holding, for each variable instance a FixChange
fixed in it, keyed by (variable name, labels), its (lower, upper) bounds just
before: GAMS has no unfix, so UnfixChange puts them back."""


def apply_changes(model: gp.Model, changes: Sequence[ModelChange]) -> None:
    """Apply `changes` to `model` in place, in order (see
    ModelingLanguage.apply_changes), with GAMS assignments run in its container:
    a parameter entry (added if the parameter lists no value there, i.e. 0) and
    the .lo, .up and .fx of a variable instance (a bound removed with None
    becomes -inf or +inf).

    GAMS keeps no fixed flag: fixing sets both bounds to the value. Unfixing an
    instance a FixChange fixed in this same model object (in this call or an
    earlier one) gives back the bounds it had just before; one the model's own
    code fixed gets the default bounds of its variable's type (e.g. 0..+inf for
    a positive variable, -inf..+inf for a free one, 0..1 for a binary one), as
    what it had before is not known.
    """
    container = model.container
    for change in changes:
        match change:
            case ParameterChange():
                parameter = _symbol(container, change.parameter, gp.Parameter)
                labels = _labels(change.index)
                if not _in_domain(parameter, labels):
                    raise ValueError(
                        f"The parameter '{change.parameter}' has no entry at "
                        f"{change.index}."
                    )
                parameter[_at(labels)] = change.value
            case BoundChange():
                variable, labels = _instance(container, change.variable, change.index)
                if change.side == "lower":
                    lower = change.value
                    if lower is None:
                        lower = gp.SpecialValues.NEGINF
                    variable.lo[_at(labels)] = lower
                else:
                    upper = change.value
                    if upper is None:
                        upper = gp.SpecialValues.POSINF
                    variable.up[_at(labels)] = upper
            case FixChange():
                variable, labels = _instance(container, change.variable, change.index)
                saved = _saved_bounds(model)
                saved[(variable.name, labels)] = _bounds(variable, labels)
                variable.fx[_at(labels)] = change.value
            case UnfixChange():
                variable, labels = _instance(container, change.variable, change.index)
                bounds = _saved_bounds(model).pop((variable.name, labels), None)
                if bounds is None:
                    # GAMSPy's own defaults of the type (GAMSPy has no public API)
                    defaults = variable._default_records
                    bounds = defaults["lower"], defaults["upper"]
                variable.lo[_at(labels)] = bounds[0]
                variable.up[_at(labels)] = bounds[1]


def _labels(index: Index) -> tuple[str, ...]:
    """The GAMS labels of `index` (GAMS labels are texts)."""
    return tuple(str(label) for label in index)


def _at(labels: tuple[str, ...]) -> tuple[str, ...] | EllipsisType:
    """The subscript of the entry at `labels`: `...` for a scalar symbol."""
    return labels if labels else ...


def _symbol[S: gp.Parameter | gp.Variable](
    container: gp.Container, name: str, kind: type[S]
) -> S:
    symbol = container.data.get(name)
    if not isinstance(symbol, kind):
        raise ValueError(f"The model has no {kind.__name__.lower()} named '{name}'.")
    return symbol


def _in_domain(symbol: gp.Parameter | gp.Variable, labels: tuple[str, ...]) -> bool:
    """Whether `labels` is an index of `symbol`'s domain: each label a member of
    the set at its position (any label for the universe "*")."""
    if len(labels) != symbol.dimension:
        return False
    for domain, label in zip(symbol.domain, labels):
        if not isinstance(domain, gp.Set | gp.Alias):
            continue  # the universe "*" or a relaxed domain: any label
        records = domain.records
        if records is None or label not in set(records.iloc[:, 0].astype(str)):
            return False
    return True


def _instance(
    container: gp.Container, name: str, index: Index
) -> tuple[gp.Variable, tuple[str, ...]]:
    """The variable named `name` and the labels of its instance at `index`,
    checked to be one it has: one with a record, or, as a model not solved yet
    (e.g. a GAMSPy restore runs its file again) has no records, one in its
    domain."""
    variable = _symbol(container, name, gp.Variable)
    labels = _labels(index)
    if len(labels) != variable.dimension or (
        labels and _row(variable, labels) is None and not _in_domain(variable, labels)
    ):
        raise ValueError(f"The variable '{name}' has no instance at {index}.")
    return variable, labels


def _row(variable: gp.Variable, labels: tuple[str, ...]) -> dict | None:
    """The record of the variable's instance at `labels`, None if it has none."""
    records = variable.records
    if records is None or records.empty:
        return None
    mask = None
    for position, label in enumerate(labels):
        matches = records.iloc[:, position].astype(str) == label
        mask = matches if mask is None else mask & matches
    rows = records if mask is None else records[mask]
    return None if rows.empty else rows.iloc[0].to_dict()


def _bounds(variable: gp.Variable, labels: tuple[str, ...]) -> tuple[float, float]:
    """The instance's (lower, upper) bounds now: those of its type's defaults if
    it has no record yet."""
    row = _row(variable, labels)
    if row is None:
        row = variable._default_records
    return float(row["lower"]), float(row["upper"])


def _saved_bounds(model: gp.Model) -> dict[tuple[str, tuple[str, ...]], tuple]:
    saved = getattr(model, _BOUNDS_BEFORE_FIX, None)
    if saved is None:
        saved = {}
        setattr(model, _BOUNDS_BEFORE_FIX, saved)
    return saved
