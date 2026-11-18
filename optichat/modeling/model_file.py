"""Running a user's model file as a module, shared by loading it (loading.py) and by
a language whose restore re-runs it (GAMSPy)."""

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType


def run_model_file(model_path: Path | str) -> ModuleType:
    """Run the model file from its own directory and return it as a module.

    It runs user code and changes the process's cwd, sys.path and sys.modules, so
    it must run in its own process (a child of run_in_child). Raises ValueError if
    the file is not a .py file, and whatever the file itself raises.
    """
    model_path = os.path.abspath(model_path)
    if not model_path.endswith(".py"):
        raise ValueError(
            "Unsupported model file format: "
            f"{os.path.basename(model_path)}. Must be .py"
        )

    base_dir = os.path.dirname(model_path)
    os.chdir(base_dir)
    sys.path.insert(0, base_dir)

    # IMPORTANT: do NOT register the model module in sys.modules before pickling.
    # If cloudpickle sees the module in sys.modules it stores a lightweight
    # reference ("module: loaded_model, fn: supply_rule") instead of the actual
    # bytecode, which can't be loaded by another process. Kept out of sys.modules,
    # the functions are pickled by value, so the .pkl is self-contained and loads
    # without the .py file.
    spec = importlib.util.spec_from_file_location("loaded_model", model_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load {os.path.basename(model_path)} as a module.")
    module = importlib.util.module_from_spec(spec)
    modules_before = set(sys.modules)
    spec.loader.exec_module(module)
    # Helper modules the model imported from its directory are pickled by value too
    for name in set(sys.modules) - modules_before:
        module_file = getattr(sys.modules[name], "__file__", None) or ""
        if os.path.abspath(module_file).startswith(base_dir + os.sep):
            del sys.modules[name]

    return module
