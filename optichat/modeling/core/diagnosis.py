import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal, Protocol, Self

from pydantic import Field, model_validator

from optichat.modeling.core.structure import Index, _Frozen
from optichat.modeling.core.termination import (
    TerminationCondition,
    has_solution,
    is_infeasible,
)

DIAGNOSIS_TIME_LIMIT_SECONDS: float = 60

TOLERANCE = 1e-6

MAX_TRIALS_PER_STEP = 7
"""How many candidates each step of the greedy reduction tries at most (K)."""

ViolationSide = Literal["lower", "upper"]


class Violation(_Frozen):
    """How much one constraint instance must be violated for the model to become
    feasible."""

    constraint: str
    index: Index | None
    """The index of the instance; None for a scalar constraint."""
    side: ViolationSide
    amount: float = Field(gt=0)
    """By how much the bound on `side` is violated."""


class IisMember(_Frozen):
    """One member of an irreducible infeasible subsystem: a constraint or a variable
    bound that, together with the other members, makes the model infeasible."""

    component: str
    index: Index | None
    """The index of the instance; None for a scalar component."""
    kind: Literal["constraint", "variable_lower_bound", "variable_upper_bound"]


class Diagnosis(_Frozen):
    """Why a model is infeasible."""

    status: Literal["relaxable", "bounds_conflict", "failed"]
    """"relaxable": violating `violations` makes the model feasible.
    "bounds_conflict": no relaxation of the constraints alone makes it feasible
    (its variable bounds, domains or integrality conflict).
    "failed": the diagnosis did not finish (time limit, solver error); `message`
    says why."""
    violations: tuple[Violation, ...]
    """For "relaxable", never empty, in the order of the elastic model's keys;
    empty otherwise."""
    reduced: bool
    """Whether the greedy reduction finished; if not, `violations` come from the
    first elastic solve and `message` says why. False unless "relaxable"."""
    minimum_total_violation: float | None
    """The objective of the first elastic solve, proven minimal only when
    `first_solve_status` is "optimal" (or None); None unless "relaxable"."""
    iis: tuple[IisMember, ...] | None
    """An irreducible infeasible subsystem, or None if not computed. Never a
    reason for "failed"."""
    message: str = ""
    """Why a "failed" diagnosis failed, or why a "relaxable" one is not reduced
    (empty if saved before this was recorded); empty otherwise."""
    first_solve_status: TerminationCondition | None = None
    """How the first elastic solve ended; None unless "relaxable", or for a
    diagnosis saved before this was recorded (then taken as optimal)."""

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.status == "relaxable":
            self._check_relaxable()
        else:
            self._check_unrelaxable()
        return self

    def _check_relaxable(self) -> None:
        if not self.violations:
            raise ValueError("A relaxable diagnosis needs at least one violation.")
        if self.minimum_total_violation is None:
            raise ValueError("A relaxable diagnosis needs its minimum total violation.")
        status = self.first_solve_status
        if status is not None and not has_solution(status):
            raise ValueError(
                "A relaxable diagnosis needs a first solve with a solution, not "
                f"{status}."
            )
        if self.reduced and self.message:
            raise ValueError("A reduced diagnosis has no message.")

    def _check_unrelaxable(self) -> None:
        if self.violations:
            raise ValueError(f"A {self.status} diagnosis has no violations.")
        if self.reduced:
            raise ValueError(f"A {self.status} diagnosis is not reduced.")
        if self.minimum_total_violation is not None:
            raise ValueError(
                f"A {self.status} diagnosis has no minimum total violation."
            )
        if self.first_solve_status is not None:
            raise ValueError(f"A {self.status} diagnosis has no first solve status.")
        if self.status == "failed" and not self.message:
            raise ValueError("A failed diagnosis needs a message saying why.")
        if self.status == "bounds_conflict" and self.message:
            raise ValueError("A bounds_conflict diagnosis has no message.")


@dataclass(frozen=True)
class ViolationKey:
    """One relaxable side of one constraint instance of an elastic model."""

    constraint: str
    index: Index | None
    """The index of the instance; None for a scalar constraint."""
    side: ViolationSide


@dataclass(frozen=True)
class ElasticSolution:
    """How one solve of an elastic model ended."""

    termination_condition: TerminationCondition
    objective: float | None
    """The weighted sum of the slacks; None if the solve found no solution."""
    slacks: Mapping[ViolationKey, float]
    """The slack of every key in the solution; empty if it found none."""


class ElasticModel(Protocol):
    """A copy of a model with a nonnegative slack per key and their weighted sum
    as objective; integrality, variable domains and bounds are kept."""

    @property
    def keys(self) -> tuple[ViolationKey, ...]:
        """One per relaxable side of every active constraint, in a fixed order."""
        ...

    def solve(
        self, weights: Mapping[ViolationKey, float], time_limit: float
    ) -> ElasticSolution:
        """Minimize the weighted sum of the slacks within `time_limit` seconds.

        A weight of 0 frees a key's slack; a key missing from `weights` has its
        slack fixed to 0. Each call replaces the previous weights.
        """
        ...


def diagnose(
    build_elastic_model: Callable[[], ElasticModel],
    iis: Callable[[float], tuple[IisMember, ...] | None] | None = None,
    time_limit: float = DIAGNOSIS_TIME_LIMIT_SECONDS,
) -> Diagnosis:
    """Diagnose an infeasible model within `time_limit` seconds, including building
    its elastic model.

    `iis`, if given, gets the seconds left after the elastic solves; its errors
    leave the IIS out. Errors of the elastic model make the diagnosis "failed", or
    unreduced after the first solve.
    """
    deadline = time.monotonic() + time_limit
    try:
        diagnosis = _diagnose_elastic(build_elastic_model(), deadline)
    except Exception as e:
        diagnosis = failed_diagnosis(f"{type(e).__name__}: {e}")
    if iis is None:
        return diagnosis
    return diagnosis.model_copy(update={"iis": _iis_or_none(iis, deadline)})


def _diagnose_elastic(elastic: ElasticModel, deadline: float) -> Diagnosis:
    keys = elastic.keys
    order = {key: position for position, key in enumerate(keys)}

    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return failed_diagnosis(
            "The time limit ran out before the first elastic solve."
        )
    phase1 = elastic.solve(dict.fromkeys(keys, 1.0), remaining)
    if is_infeasible(phase1.termination_condition):
        return Diagnosis(
            status="bounds_conflict",
            violations=(),
            reduced=False,
            minimum_total_violation=None,
            iis=None,
        )
    if not has_solution(phase1.termination_condition) or phase1.objective is None:
        return failed_diagnosis(
            "The first elastic solve found no solution "
            f"({phase1.termination_condition})."
        )
    phase1_violations = _violations(phase1.slacks, order)
    if not phase1_violations:
        return failed_diagnosis(
            "The first elastic solve needed no violation, so the model looks feasible."
        )

    reduction = _reduced_violations(elastic, keys, order, phase1.slacks, deadline)
    if isinstance(reduction, str):
        violations, message = phase1_violations, reduction
    else:
        violations, message = reduction, ""
    return Diagnosis(
        status="relaxable",
        violations=violations,
        reduced=not message,
        minimum_total_violation=phase1.objective,
        iis=None,
        message=message,
        first_solve_status=phase1.termination_condition,
    )


_TIME_RAN_OUT = "The time limit ran out before the reduction finished."


def _reduced_violations(
    elastic: ElasticModel,
    keys: tuple[ViolationKey, ...],
    order: Mapping[ViolationKey, int],
    phase1_slacks: Mapping[ViolationKey, float],
    deadline: float,
) -> tuple[Violation, ...] | str:
    """The violations of the greedy cover (Chinneck's greedy cover, without duals)
    with the amounts it needs, or why the reduction stopped first."""
    try:
        cover = _greedy_cover(elastic, keys, order, phase1_slacks, deadline)
        if isinstance(cover, str):
            return cover
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return _TIME_RAN_OUT
        amounts = elastic.solve(dict.fromkeys(cover, 1.0), remaining)
    except Exception as e:
        return f"A reduction solve failed: {type(e).__name__}: {e}"
    if not has_solution(amounts.termination_condition):
        return (
            "The solve of the amounts of the reduced set found no solution "
            f"({amounts.termination_condition})."
        )
    cover_slacks = {key: amounts.slacks.get(key, 0.0) for key in cover}
    violations = _violations(cover_slacks, order)
    return (
        violations or "The solve of the amounts of the reduced set needed no violation."
    )


def _greedy_cover(
    elastic: ElasticModel,
    keys: tuple[ViolationKey, ...],
    order: Mapping[ViolationKey, int],
    slacks: Mapping[ViolationKey, float],
    deadline: float,
) -> list[ViolationKey] | str:
    """The keys whose freeing makes the model feasible, added one per step from
    the keys violated by the previous step (`slacks` first), or why it stopped."""
    cover: list[ViolationKey] = []
    while True:
        candidates = sorted(
            (k for k in keys if k not in cover and slacks.get(k, 0.0) > TOLERANCE),
            key=lambda k: (-slacks[k], order[k]),
        )
        step = _greedy_step(
            elastic, keys, cover, candidates[:MAX_TRIALS_PER_STEP], deadline
        )
        if isinstance(step, str):
            return step
        candidate, trial_slacks = step
        cover.append(candidate)
        if trial_slacks is None:
            return cover
        slacks = trial_slacks


def _greedy_step(
    elastic: ElasticModel,
    keys: tuple[ViolationKey, ...],
    cover: list[ViolationKey],
    candidates: list[ViolationKey],
    deadline: float,
) -> tuple[ViolationKey, Mapping[ViolationKey, float] | None] | str:
    """The candidate to add to `cover` and the slacks of the trial freeing both:
    the first candidate needing no other violation (slacks None), else the one
    needing the least total violation; or why the step stopped."""
    best: tuple[float, ViolationKey, Mapping[ViolationKey, float]] | None = None
    for candidate in candidates:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return _TIME_RAN_OUT
        freed = {*cover, candidate}
        weights = {key: 0.0 if key in freed else 1.0 for key in keys}
        trial = elastic.solve(weights, remaining)
        status = trial.termination_condition
        if not has_solution(status):
            return f"A reduction solve found no solution ({status})."
        if trial.objective is None:
            return f"A reduction solve gave no objective ({status})."
        if trial.objective <= TOLERANCE:
            return candidate, None
        if best is None or trial.objective < best[0]:
            best = (trial.objective, candidate, trial.slacks)
    if best is None:
        return "The reduction found no further constraint to violate."
    _, candidate, trial_slacks = best
    return candidate, trial_slacks


def _violations(
    slacks: Mapping[ViolationKey, float], order: Mapping[ViolationKey, int]
) -> tuple[Violation, ...]:
    """A violation for every key with a slack above the tolerance, in key order."""
    violated = sorted(
        (key for key, slack in slacks.items() if key in order and slack > TOLERANCE),
        key=order.__getitem__,
    )
    return tuple(
        Violation(
            constraint=key.constraint,
            index=key.index,
            side=key.side,
            amount=slacks[key],
        )
        for key in violated
    )


def _iis_or_none(
    iis: Callable[[float], tuple[IisMember, ...] | None], deadline: float
) -> tuple[IisMember, ...] | None:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return None
    try:
        return iis(remaining)
    except Exception:
        return None


def failed_diagnosis(message: str) -> Diagnosis:
    """A "failed" diagnosis saying `message`, without IIS."""
    return Diagnosis(
        status="failed",
        violations=(),
        reduced=False,
        minimum_total_violation=None,
        iis=None,
        message=message,
    )
