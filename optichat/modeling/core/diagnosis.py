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
"""How long a whole diagnosis may take: every solve gets what remains of it."""

TOLERANCE = 1e-6
"""A slack or objective at most this is taken as 0."""

MAX_TRIALS_PER_STEP = 7
"""How many candidates each step of the greedy reduction tries at most (K)."""

ViolationSide = Literal["lower", "upper"]
"""Which bound of a constraint is violated: "lower" when its body falls short of
its lower bound, "upper" when it exceeds its upper bound. An equality or range
constraint can be violated on either side."""


class Violation(_Frozen):
    """How much one constraint instance must be violated for the model to become
    feasible."""

    constraint: str
    """Name of the constraint, one of `ModelStructure.constraints`."""
    index: Index | None
    """The index of the instance; None for a scalar constraint."""
    side: ViolationSide
    amount: float = Field(gt=0)
    """By how much the bound on `side` is violated."""


class IisMember(_Frozen):
    """One member of an irreducible infeasible subsystem: a constraint or a variable
    bound that, together with the other members, makes the model infeasible."""

    component: str
    """Name of the constraint or of the variable."""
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
    """Whether the greedy reduction finished: `violations` is then the reduced set
    with the amounts it needs; otherwise (the time ran out first) the solution of
    the first, unreduced elastic solve."""
    minimum_total_violation: float | None
    """The total violation of the first elastic solve (its objective): the least
    that makes the model feasible only when `first_solve_status` is "optimal"
    (or None); otherwise the least the solver found. None if it is unknown."""
    iis: tuple[IisMember, ...] | None
    """An irreducible infeasible subsystem; None when not computed (a solver other
    than Gurobi, or the IIS failed or ran out of time). Never a reason for
    "failed"."""
    message: str = ""
    first_solve_status: TerminationCondition | None = None
    """How the first elastic solve, whose objective is `minimum_total_violation`,
    ended: "optimal" proves it is the minimum; "limitReachedFeasible" means the
    time limit cut the solver short; "feasible" that it finished without proving
    it. None when there is no total violation, or for a diagnosis saved before
    this was recorded (then taken as the minimum, as it was shown)."""

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.status == "relaxable" and not self.violations:
            raise ValueError("A relaxable diagnosis needs at least one violation.")
        if self.status != "relaxable" and self.violations:
            raise ValueError(f"A {self.status} diagnosis has no violations.")
        if self.status == "failed" and not self.message:
            raise ValueError("A failed diagnosis needs a message saying why.")
        return self


@dataclass(frozen=True)
class ViolationKey:
    """One relaxable side of one constraint instance of an elastic model. Frozen,
    so it can key the weights and slacks."""

    constraint: str
    """Name of the constraint, one of `ModelStructure.constraints`."""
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
    """An elastic copy of a model, built by its language
    (ModelingLanguage.elastic_model).

    It is built on a copy (the loaded model is never modified), keeps integrality,
    variable domains and bounds, adds a nonnegative slack to every key and replaces
    the objective by the weighted sum of the slacks.
    """

    @property
    def keys(self) -> tuple[ViolationKey, ...]:
        """One per relaxable side of every active constraint, except the
        nonbinding ones, in a fixed order."""
        ...

    def solve(
        self, weights: Mapping[ViolationKey, float], time_limit: float
    ) -> ElasticSolution:
        """Minimize the weighted sum of the slacks within `time_limit` seconds.

        A key with weight w >= 0 is penalized with w (0 frees it); the slack of a
        key missing from `weights` is fixed to 0. Each call replaces the weights
        and fixings of the previous one.
        """
        ...


def diagnose(
    build_elastic_model: Callable[[], ElasticModel],
    iis: Callable[[float], tuple[IisMember, ...] | None] | None = None,
    time_limit: float = DIAGNOSIS_TIME_LIMIT_SECONDS,
) -> Diagnosis:
    """Diagnose an infeasible model within `time_limit` seconds.

    `build_elastic_model` builds its elastic model; building it counts towards the
    time limit. `iis`, when given, computes an IIS within the seconds it receives,
    or returns None; it gets what remains after the elastic solves, and any error
    of it leaves the IIS out. Any error building or solving the elastic model
    makes the diagnosis "failed" (or unreduced, after the first solve).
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

    # Phase 1: every slack penalized with weight 1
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

    violations = _reduced_violations(elastic, keys, order, phase1, deadline)
    return Diagnosis(
        status="relaxable",
        violations=phase1_violations if violations is None else violations,
        reduced=violations is not None,
        minimum_total_violation=phase1.objective,
        iis=None,
        first_solve_status=phase1.termination_condition,
    )


def _reduced_violations(
    elastic: ElasticModel,
    keys: tuple[ViolationKey, ...],
    order: Mapping[ViolationKey, int],
    phase1: ElasticSolution,
    deadline: float,
) -> tuple[Violation, ...] | None:
    """The violations of the greedy cover (Chinneck's greedy cover, without duals)
    with the amounts it needs; None if the time ran out or a solve failed first."""
    cover: list[ViolationKey] = []
    slacks = phase1.slacks
    candidates = [key for key in keys if slacks.get(key, 0.0) > TOLERANCE]
    try:
        while True:
            tried = sorted(candidates, key=lambda k: (-slacks[k], order[k]))
            best: tuple[float, ViolationKey, ElasticSolution] | None = None
            found = False
            for candidate in tried[:MAX_TRIALS_PER_STEP]:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                freed = {*cover, candidate}
                weights = {key: 0.0 if key in freed else 1.0 for key in keys}
                trial = elastic.solve(weights, remaining)
                if (
                    not has_solution(trial.termination_condition)
                    or trial.objective is None
                ):
                    return None
                if trial.objective <= TOLERANCE:
                    cover.append(candidate)
                    found = True
                    break
                if best is None or trial.objective < best[0]:
                    best = (trial.objective, candidate, trial)
            if found:
                break
            if best is None:
                return None
            cover.append(best[1])
            slacks = best[2].slacks
            candidates = [
                key
                for key in keys
                if key not in cover and slacks.get(key, 0.0) > TOLERANCE
            ]

        # Amounts: only the cover may be violated
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        amounts = elastic.solve(dict.fromkeys(cover, 1.0), remaining)
    except Exception:
        return None
    if not has_solution(amounts.termination_condition):
        return None
    cover_slacks = {key: amounts.slacks.get(key, 0.0) for key in cover}
    return _violations(cover_slacks, order) or None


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
