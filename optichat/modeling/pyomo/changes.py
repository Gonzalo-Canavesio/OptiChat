"""Applying model changes (optichat/modeling/changes.py), code changes, to a
Pyomo model."""

from collections.abc import Sequence

import pyomo.environ as pyo

from optichat.modeling.changes import ModelChange, run_code


def apply_changes(
    model: pyo.ConcreteModel, changes: Sequence[ModelChange]
) -> pyo.ConcreteModel:
    """Apply `changes` to `model`, in order (see ModelingLanguage.apply_changes),
    and return the model to use from then on: `model`, changed in place, unless
    a code change bound another model to `model`.

    A code change runs with `model` and `pyo` (pyomo.environ) as its globals
    (changes.run_code); pickling the model keeps what it did, so a version
    restores from its pickle without applying its changes again.
    """
    for change in changes:
        model = run_code(
            model, change, pyo.ConcreteModel, "Pyomo ConcreteModel", pyo=pyo
        )
    return model
