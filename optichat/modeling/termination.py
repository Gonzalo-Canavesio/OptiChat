from typing import Literal

TerminationCondition = Literal[
    "optimal",
    "feasible",  # finished with a solution not known to be optimal
    "infeasible",
    "unbounded",
    "infeasibleOrUnbounded",  # the solver only knows it is one of the two
    "limitReached",  # stopped by a limit or an interrupt without a feasible solution
    "limitReachedFeasible",  # stopped by a limit or an interrupt with a feasible
    # solution, the best found by then, not known to be optimal
    "unknown",  # ended without telling anything about the model
]


def is_infeasible(status: TerminationCondition) -> bool:
    return status in ("infeasible", "infeasibleOrUnbounded")


def has_solution(status: TerminationCondition) -> bool:
    return status in ("optimal", "feasible", "limitReachedFeasible")


def stopped_by_limit(status: TerminationCondition) -> bool:
    """Whether the solver was cut short by a limit or an interrupt, so it did not
    finish: its solution, if any, is only the best found by then, without duals."""
    return status in ("limitReached", "limitReachedFeasible")
