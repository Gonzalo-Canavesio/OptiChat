"""AMPL models, through amplpy.

Importing amplpy puts the directories of its solver modules (cbc, cplex, gurobi,
highs, ...) at the front of PATH, so other languages' solvers that run an
executable found on PATH (Pyomo's cbc and cplex) would run the AMPL drivers
instead. They are moved to the end: AMPL still finds its own executable, and
solve_ampl_model runs each solver module's driver by its full path."""

import os

_PATH_BEFORE = os.environ.get("PATH", "").split(os.pathsep)

import amplpy  # noqa: E402, F401

_added = [
    p for p in os.environ.get("PATH", "").split(os.pathsep) if p not in _PATH_BEFORE
]
os.environ["PATH"] = os.pathsep.join(_PATH_BEFORE + _added)
