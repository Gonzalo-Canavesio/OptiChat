"""Applying model changes (optichat/modeling/changes.py), code changes, to a
GAMSPy model."""

from collections.abc import Sequence

import gamspy as gp

from optichat.modeling.changes import CodeChange, ModelChange, run_code

_ATTRIBUTES = "_optichat_"
"""The start of the names of the attributes OptiChat keeps on a gp.Model (e.g.
the model file it was found in, gamspy/language.py), which a model the code
rebuilds carries over."""


def apply_changes(model: gp.Model, changes: Sequence[ModelChange]) -> gp.Model:
    """Apply `changes` to `model`, in order (see ModelingLanguage.apply_changes),
    and return the model to use from then on: `model`, unless a change rebuilt
    it.

    A code change runs with `model` and `gp` (gamspy) as its globals
    (changes.run_code). Adding or removing an equation, or changing the
    objective, needs a new gp.Model bound to `model` (assigning
    `model.equations` alone is not solved), under the same name: GAMSPy's
    restore runs the model file again and looks the model up by that name, then
    runs the code again. The new model gets the OptiChat attributes of `model`
    it lacks.
    """
    for change in changes:
        model = _after_code(model, change)
    return model


def _after_code(model: gp.Model, change: CodeChange) -> gp.Model:
    """The model `change`'s code leaves in `model` (see apply_changes)."""
    result = run_code(model, change, gp.Model, "GAMSPy Model", gp=gp)
    if result is model:
        return model
    if result.name != model.name:
        raise ValueError(
            f"the code rebuilt the model under the name '{result.name}'; keep its "
            f"name '{model.name}' (gp.Model(model.container, model.name, ...))."
        )
    for attribute, value in vars(model).items():
        if attribute.startswith(_ATTRIBUTES) and not hasattr(result, attribute):
            setattr(result, attribute, value)
    return result
