"""Applying a code change (optichat/modeling/execution/changes.py) to a GAMSPy model."""

import gamspy as gp

from optichat.modeling.execution.changes import CodeChange, run_code

_ATTRIBUTES = "_optichat_"
"""The start of the names of the attributes OptiChat keeps on a gp.Model (e.g.
the model file it was found in, gamspy/language.py), which a model the code
rebuilds carries over."""


def apply_change(model: gp.Model, change: CodeChange) -> gp.Model:
    """Apply `change` to `model` (see ModelingLanguage.apply_change) and return
    the model to use from then on: `model`, unless the code rebuilt it.

    The code runs with `model` and `gp` (gamspy) as its globals
    (changes.run_code). Adding or removing an equation, or changing the
    objective, needs a new gp.Model bound to `model` (assigning
    `model.equations` alone is not solved), under the same name: GAMSPy's
    restore runs the model file again and looks the model up by that name, then
    runs the code again. The new model gets the OptiChat attributes of `model`
    it lacks.
    """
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
