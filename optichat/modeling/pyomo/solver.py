from pyomo.opt import SolverFactory
from pyomo.opt import TerminationCondition as PyomoCondition

from optichat.modeling.solvers import Solver
from optichat.modeling.termination import TerminationCondition

SOLVERS: dict[Solver, tuple[str, str]] = {
    Solver.GUROBI: ("gurobi", "TimeLimit"),
    Solver.CBC: ("cbc", "seconds"),
    Solver.HIGHS: ("appsi_highs", "time_limit"),
    Solver.SCIP: ("scip", "limits/time"),
    Solver.CPLEX: ("cplex", "timelimit"),
}


class _Solver:
    """Pyomo solver that reports a missing solution instead of raising.

    Pyomo loads the solution into the model by default. When there is none (e.g. an
    infeasible model) Gurobi only warns, but the APPSI solvers (HiGHS) raise. Solving
    with load_solutions=False and loading afterwards, only if a solution exists,
    makes every solver return its termination condition the same way.
    """

    def __init__(self, solver):
        self._solver = solver

    def __getattr__(self, name):
        return getattr(self._solver, name)

    def solve(self, model, load_solutions: bool = True, **kwargs):
        results = self._solver.solve(model, load_solutions=False, **kwargs)
        if load_solutions and len(results.solution) > 0:
            model.solutions.load_from(results)
        return results


def solver_name(solver: Solver) -> str:
    """Pyomo name of the solver."""
    return SOLVERS[solver][0]


# Every Pyomo termination condition but the solver failures
_TERMINATION_CONDITIONS: dict[PyomoCondition, TerminationCondition] = {
    PyomoCondition.optimal: "optimal",
    PyomoCondition.globallyOptimal: "optimal",
    PyomoCondition.locallyOptimal: "optimal",
    PyomoCondition.feasible: "feasible",
    PyomoCondition.infeasible: "infeasible",
    PyomoCondition.unbounded: "unbounded",
    PyomoCondition.infeasibleOrUnbounded: "infeasibleOrUnbounded",
    PyomoCondition.maxTimeLimit: "limitReached",
    PyomoCondition.maxIterations: "limitReached",
    PyomoCondition.maxEvaluations: "limitReached",
    PyomoCondition.minFunctionValue: "limitReached",
    PyomoCondition.minStepLength: "limitReached",
    PyomoCondition.intermediateNonInteger: "limitReached",
    PyomoCondition.userInterrupt: "limitReached",
    PyomoCondition.resourceInterrupt: "limitReached",
    PyomoCondition.unknown: "unknown",
    PyomoCondition.other: "unknown",
    PyomoCondition.noSolution: "unknown",
}


def to_termination_condition(
    condition: PyomoCondition, solver: Solver
) -> TerminationCondition:
    """OptiChat's name for how Pyomo says `solver` ended; RuntimeError, with a
    user-facing message, if the solver failed."""
    if condition == PyomoCondition.licensingProblems:
        raise RuntimeError(
            f"The solver '{solver.display_name}' is not licensed for this Pyomo "
            "model. Choose another solver."
        )
    if condition not in _TERMINATION_CONDITIONS:
        raise RuntimeError(f"The solver '{solver.display_name}' failed ({condition}).")
    return _TERMINATION_CONDITIONS[condition]


def make_solver(solver: Solver, time_limit: float | None = None) -> _Solver:
    """Pyomo solver for `solver`; RuntimeError if it can't be used."""
    pyomo_solver = SolverFactory(solver_name(solver))
    if not pyomo_solver.available(exception_flag=False):
        raise RuntimeError(
            f"The solver '{solver.display_name}' is not installed or not licensed on "
            "the machine running the backend. Choose another solver or install "
            "this one."
        )
    if time_limit is not None:
        pyomo_solver.options[SOLVERS[solver][1]] = time_limit
    return _Solver(pyomo_solver)
