from types import ModuleType

import pyomo.environ as pyo

from optichat.modeling.execution.changes import CodeChange, run_code


def apply_change(model: pyo.ConcreteModel, change: CodeChange) -> pyo.ConcreteModel:
    """Apply `change` to `model` (see ModelingLanguage.apply_change) and return
    the model to use from then on: `model`, changed in place, unless the code
    bound another model to `model`.

    The code runs with `model`, `pyo` (pyomo.environ) and the names
    `from pyomo.environ import *` gives (Constraint, Var, ...) as its globals
    (changes.run_code): Pyomo models often import it so (examples/bid/bid.py),
    and code copied from one in that style must run
    (odd/tasks/structural-change-fixes.md, S18). Pickling the model keeps what
    the code did, so a version restores from its pickle without applying its
    change again.
    """
    return run_code(
        model,
        change,
        pyo.ConcreteModel,
        "Pyomo ConcreteModel",
        **_star_names(pyo),
        pyo=pyo,
    )


def _star_names(module: ModuleType) -> dict[str, object]:
    """The names `from <module> import *` gives: its __all__, or else every
    name not starting with an underscore."""
    exported = getattr(module, "__all__", None)
    if exported is None:
        exported = [name for name in vars(module) if not name.startswith("_")]
    return {name: getattr(module, name) for name in exported}
