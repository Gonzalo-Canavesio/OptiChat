"""AMPL models, through amplpy.

Importing amplpy (and amplpy.modules.load(), which model files often call) puts
the directories of its solver modules (cbc, cplex, gurobi, highs, ...) on PATH.
Other languages' solvers that run an executable found on PATH (Pyomo's cbc and
cplex) would then run the AMPL drivers, with options those drivers reject, or get
no solution back. So they are kept off PATH: solve_ampl_model runs each solver
module's driver by its full path. The base module's directory, which holds only
AMPL's own executables, stays, so that amplpy.AMPL() finds AMPL."""

import os
from pathlib import Path

import amplpy  # noqa: F401
from amplpy import modules


def hide_solver_modules() -> None:
    """Remove the directories of the installed amplpy solver modules from PATH."""
    path = os.environ.get("PATH")
    if path is None:
        return
    solver_dirs = set()
    for name in modules.installed():
        executable = modules.find(name) if name != "base" else None
        if executable:
            solver_dirs.add(str(Path(executable).parent))
    os.environ["PATH"] = os.pathsep.join(
        p for p in path.split(os.pathsep) if p not in solver_dirs
    )


hide_solver_modules()
