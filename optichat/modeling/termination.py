from typing import Literal

TerminationCondition = Literal[
    "optimal",
    "feasible",  # a solution was found, but it is not known to be optimal
    "infeasible",
    "unbounded",
    "infeasibleOrUnbounded",  # the solver only knows it is one of the two
    "limitReached",  # stopped by a limit or an interrupt, with or without a solution
    "unknown",  # ended without telling anything about the model
]


def is_infeasible(status: TerminationCondition) -> bool:
    return status in ("infeasible", "infeasibleOrUnbounded")


def has_solution(status: TerminationCondition) -> bool:
    return status in ("optimal", "feasible")
