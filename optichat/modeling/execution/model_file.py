import errno
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType


def run_model_file(model_path: Path | str) -> ModuleType:
    """Run the model file from its own directory and return it as a module.

    Runs user code and changes the process (cwd, sys.path, sys.modules):
    only a child process may call it.
    """
    model_path = os.path.abspath(model_path)
    if not model_path.endswith(".py"):
        raise ValueError(
            "Unsupported model file format: "
            f"{os.path.basename(model_path)}. Must be .py"
        )
    if not os.path.isfile(model_path):
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), model_path)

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
    assert spec is not None and spec.loader is not None  # .py always has a loader
    module = importlib.util.module_from_spec(spec)
    modules_before = set(sys.modules)
    try:
        spec.loader.exec_module(module)
    finally:
        # Helper modules the model imported from its directory are pickled by
        # value too, and do not outlive a model that raised
        for name in set(sys.modules) - modules_before:
            if _is_inside(sys.modules[name], base_dir):
                del sys.modules[name]

    return module


def _is_inside(module: ModuleType | None, directory: str) -> bool:
    """Whether `module` was loaded from `directory`: its file, or, for a
    package without __init__.py (namespace package, no __file__), every
    directory of its __path__. A module with neither (builtin) is outside."""
    module_file = getattr(module, "__file__", None)
    locations = [module_file] if module_file else getattr(module, "__path__", [])
    locations = list(locations or [])
    return bool(locations) and all(
        os.path.abspath(location).startswith(directory + os.sep)
        for location in locations
    )
