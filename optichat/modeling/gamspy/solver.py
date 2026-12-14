"""What GAMSPy needs to know about solvers: their GAMS names, running a solve and
reading how it ended."""

import gamspy as gp

from optichat.modeling.core.solvers import Solver
from optichat.modeling.core.termination import TerminationCondition

# Solver -> GAMS solver name
GAMSPY_SOLVERS: dict[Solver, str] = {
    Solver.GUROBI: "gurobi",
    Solver.CPLEX: "cplex",
    Solver.CBC: "cbc",
    Solver.HIGHS: "highs",
}

OPTIMAL_STATUSES = {
    gp.ModelStatus.OptimalGlobal,
    gp.ModelStatus.OptimalLocal,
    gp.ModelStatus.Solved,
    gp.ModelStatus.SolvedUnique,
    gp.ModelStatus.SolvedSingular,
}
"""Model statuses of a solve that found an optimal solution."""
FEASIBLE_STATUSES = {gp.ModelStatus.Feasible, gp.ModelStatus.Integer}
"""Model statuses of a solve that found a solution not known to be optimal."""
_UNBOUNDED = {gp.ModelStatus.Unbounded, gp.ModelStatus.UnboundedNoSolution}
_INFEASIBLE = {
    gp.ModelStatus.InfeasibleGlobal,
    gp.ModelStatus.InfeasibleLocal,
    gp.ModelStatus.InfeasibleIntermed,
    gp.ModelStatus.InfeasibleNoSolution,
    gp.ModelStatus.IntegerInfeasible,
}
# The solver stopped at a limit or was interrupted
_INTERRUPTS = {
    gp.SolveStatus.IterationInterrupt,
    gp.SolveStatus.ResourceInterrupt,
    gp.SolveStatus.EvaluationInterrupt,
    gp.SolveStatus.UserInterrupt,
}
_SOLVE_FAILURES = {
    gp.SolveStatus.CapabilityError,
    gp.SolveStatus.SetupError,
    gp.SolveStatus.SolverError,
    gp.SolveStatus.InternalError,
    gp.SolveStatus.SystemError,
}


def solver_name(solver: Solver) -> str:
    """GAMS name of the solver."""
    return GAMSPY_SOLVERS[solver]


def solve_gamspy_model(
    model: gp.Model, solver: Solver, time_limit: float | None = None
) -> TerminationCondition:
    """Solve with `solver` and return how it ended; RuntimeError, with a
    user-facing message, if the solver can't be used or fails."""
    gams_solver = solver_name(solver)
    options = gp.Options(time_limit=time_limit) if time_limit is not None else None
    model.solve(solver=gams_solver, options=options)
    if (
        model.status == gp.ModelStatus.LicenseError
        or model.solve_status == gp.SolveStatus.LicenseError
    ):
        raise RuntimeError(
            f"The solver '{solver.display_name}' is not licensed for this "
            "GAMSPy model. Choose another solver."
        )
    if model.solve_status in _SOLVE_FAILURES:
        raise RuntimeError(
            f"The solver '{solver.display_name}' failed ({model.solve_status.name})."
        )
    return to_termination_condition(model.status, model.solve_status)


def to_termination_condition(
    status: gp.ModelStatus, solve_status: gp.SolveStatus
) -> TerminationCondition:
    """OptiChat's name for how a solve that did not fail ended."""
    if status in OPTIMAL_STATUSES:
        return "optimal"
    if status in _INFEASIBLE:
        return "infeasible"
    if status in _UNBOUNDED:
        return "unbounded"
    if status == gp.ModelStatus.NonIntegerIntermed:
        return "limitReached"
    if solve_status in _INTERRUPTS:
        # Integer or Feasible: the best solution found before the interrupt
        if status in FEASIBLE_STATUSES:
            return "limitReachedFeasible"
        return "limitReached"
    if status in FEASIBLE_STATUSES:
        return "feasible"
    return "unknown"
