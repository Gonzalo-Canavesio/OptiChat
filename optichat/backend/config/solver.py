from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from optichat.modeling.solvers import Solver

_active_solver: ContextVar[Solver] = ContextVar("optichat_solver")


@contextmanager
def use_solver(solver: Solver) -> Iterator[Solver]:
    token = _active_solver.set(solver)
    try:
        yield solver
    finally:
        _active_solver.reset(token)


def get_active_solver() -> Solver:
    try:
        return _active_solver.get()
    except LookupError:
        raise RuntimeError("No active solver: run inside use_solver(...).") from None
