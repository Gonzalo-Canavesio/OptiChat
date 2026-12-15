"""Duals and reduced costs of a solved Pyomo LP, kept in the model's `dual` and
`rc` suffixes, where `model_structure` reads them.

Every solver gives them with one sign convention: the change of the objective
per unit increase of a constraint's bound, or of a variable's value. HiGHS and
Gurobi were checked against finite differences of the objective, for minimize
and maximize; CBC and CPLEX were not (they were not installed) and must be
checked the same way where they are.

Every solver of the catalog is read here, so an LP with a solution always has
its duals (`ModelStructure.has_duals`), unless the solve was cut short by a
limit, which leaves none. The one exception: a model whose own
component, not a Suffix, is named `dual` or `rc`, which the suffixes cannot
take; its duals and reduced costs stay None.
"""

from collections.abc import Mapping

import pyomo.environ as pyo

from optichat.modeling.core.solvers import Solver
from optichat.modeling.languages.pyomo.solver import _Solver
from optichat.modeling.languages.pyomo.structure import is_lp

DUAL = "dual"
"""Name of the suffix with the duals of the constraint instances."""
REDUCED_COST = "rc"
"""Name of the suffix with the reduced costs of the variable instances."""
_SUFFIXES = (DUAL, REDUCED_COST)

_IMPORTED = frozenset({Solver.GUROBI, Solver.CBC, Solver.CPLEX})
"""Solvers whose Pyomo interface fills the suffixes declared before solving."""
_FROM_SOLVER = frozenset({Solver.HIGHS})
"""Solvers whose duals and reduced costs are read from the solver after solving:
appsi HiGHS loses the reduced costs on the suffix path (it keeps one value for
every variable) and raises on a MIP when a `dual` suffix is declared."""


def remove_suffixes(model: pyo.ConcreteModel) -> None:
    """Delete the `dual` and `rc` suffixes, left from an earlier solve or declared
    by the model's file; a component with either name that is not a Suffix stays."""
    for name in _SUFFIXES:
        if isinstance(model.component(name), pyo.Suffix):
            model.del_component(name)


def _add_suffixes(model: pyo.ConcreteModel) -> tuple[pyo.Suffix, pyo.Suffix]:
    """Add the (dual, rc) import suffixes to `model` and return them."""
    dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    reduced_cost = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    model.add_component(DUAL, dual)
    model.add_component(REDUCED_COST, reduced_cost)
    return dual, reduced_cost


def prepare(model: pyo.ConcreteModel, solver: Solver) -> bool:
    """Get `model` ready to receive its duals from solving it with `solver`, and
    say whether they will be read: only for an LP, when no other component
    takes the suffixes' names. Removes the
    suffixes of an earlier solve in any case, so none is left stale and none
    makes a solver fail on a MIP."""
    remove_suffixes(model)
    if solver not in _IMPORTED | _FROM_SOLVER or not is_lp(model):
        return False
    if any(model.component(name) is not None for name in _SUFFIXES):
        return False
    if solver in _IMPORTED:
        _add_suffixes(model)
    return True


def collect(
    model: pyo.ConcreteModel, solver: Solver, pyomo_solver: _Solver, solved: bool
) -> None:
    """After solving a model `prepare` said its duals are read for: keep them in
    the suffixes if it has a solution, or remove the suffixes if it has none."""
    if not solved:
        remove_suffixes(model)
        return
    if solver in _FROM_SOLVER:
        dual, reduced_cost = _add_suffixes(model)
        _fill(dual, pyomo_solver.get_duals())
        _fill(reduced_cost, pyomo_solver.get_reduced_costs())


def _fill(suffix: pyo.Suffix, values: Mapping[object, float]) -> None:
    for component, value in values.items():
        suffix[component] = value
