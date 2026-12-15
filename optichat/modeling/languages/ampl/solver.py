"""What AMPL needs to know about solvers: their AMPL names, running a solve and
reading how it ended."""

import contextlib

from amplpy import AMPL, modules

from optichat.modeling.core.solvers import Solver
from optichat.modeling.core.termination import TerminationCondition
from optichat.modeling.languages.ampl import hide_solver_modules

# Solver -> AMPL solver name (an amplpy solver module)
AMPL_SOLVERS: dict[Solver, str] = {
    Solver.GUROBI: "gurobi",
    Solver.CPLEX: "cplex",
    Solver.CBC: "cbc",
    Solver.HIGHS: "highs",
}

FAILURE = 500
"""The first solve_result_num of a failed solve, which returned no solution.
Every amplpy solver module (all built on AMPL's MP library) numbers how a solve
ended alike: 0-99 solved, 100-199 solved?, 200-299 infeasible, 300-399
unbounded, 400-449 limit with a feasible solution, 450-469 limit with the
problem infeasible or unbounded, 470-499 limit without a solution, 500 and up
failure."""


def solver_name(solver: Solver) -> str:
    """AMPL name of the solver."""
    return AMPL_SOLVERS[solver]


def solver_executable(solver: Solver) -> str:
    """The full path of the solver's amplpy module driver, which is not on PATH
    (see optichat/modeling/languages/ampl/__init__), so that no other executable of that
    name is run instead; its AMPL name if the module is not installed."""
    name = solver_name(solver)
    return modules.find(name) or name


def solve_ampl_model(
    model: AMPL, solver: Solver, time_limit: float | None = None
) -> TerminationCondition:
    """Solve with `solver` and return how it ended; RuntimeError, with a
    user-facing message, if the solver can't be used or fails.

    A time limit is added to the solver's options the model already has, for this
    solve only."""
    # The model file may have put the solver modules back on PATH
    hide_solver_modules()
    name = solver_name(solver)
    option = f"{name}_options"
    model_options = model.get_option(option) or ""
    options = model_options
    if time_limit is not None:
        options = f"{options} lim:time={time_limit:g}".strip()
    try:
        model.solve(
            solver=solver_executable(solver), verbose=False, **{option: options}
        )
    except Exception as e:
        raise RuntimeError(
            f"The solver '{solver.display_name}' could not solve the AMPL model: {e}"
        ) from e
    finally:
        # amplpy keeps the options solve was given. Restoring them must not hide
        # why solve failed (e.g. a dead AMPL process)
        with contextlib.suppress(Exception):
            model.option[option] = model_options
    code = model.solve_result_num
    if code >= FAILURE:
        message = (model.get_value("solve_message") or "").strip()
        raise RuntimeError(
            f"The solver '{solver.display_name}' failed"
            + (f": {message}" if message else ".")
        )
    return to_termination_condition(code)


def to_termination_condition(solve_result_num: int) -> TerminationCondition:
    """OptiChat's name for how a solve that did not fail ended, from AMPL's
    solve_result_num (see FAILURE); "unknown" for a model never solved (-1)."""
    if 0 <= solve_result_num < 100:
        return "optimal"
    if 100 <= solve_result_num < 200:
        return "feasible"
    if 200 <= solve_result_num < 300:
        return "infeasible"
    if 300 <= solve_result_num < 400:
        return "unbounded"
    if 400 <= solve_result_num < 450:
        return "limitReachedFeasible"
    if 450 <= solve_result_num < 470:
        return "infeasibleOrUnbounded"
    if 400 <= solve_result_num < FAILURE:
        return "limitReached"
    return "unknown"
