import re
from collections.abc import Mapping, Sequence

import pytest
from pydantic import ValidationError

from optichat.modeling.core import diagnosis as diagnosis_module
from optichat.modeling.core.diagnosis import (
    MAX_TRIALS_PER_STEP,
    TOLERANCE,
    Diagnosis,
    ElasticSolution,
    IisMember,
    Violation,
    ViolationKey,
    diagnose,
    failed_diagnosis,
)
from optichat.modeling.core.termination import TerminationCondition

A = ViolationKey(constraint="supply", index=("north",), side="upper")
B = ViolationKey(constraint="supply", index=("south",), side="upper")
C = ViolationKey(constraint="demand", index=None, side="lower")

IIS = (
    IisMember(component="supply", index=("north",), kind="constraint"),
    IisMember(component="x", index=None, kind="variable_upper_bound"),
)


class Clock:
    """A monotonic clock that only moves when a test moves it."""

    def __init__(self) -> None:
        self.now = 100.0

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    fake = Clock()
    monkeypatch.setattr(diagnosis_module, "time", fake)
    return fake


Call = tuple[dict[ViolationKey, float], float]


class ConflictElastic:
    """An elastic model whose infeasibility is a set of conflicts: each conflict is
    resolved by violating any one of its keys by the amount it names. A solve picks,
    per conflict, the usable key (one in `weights`) with the least weighted amount,
    the first in key order on a tie; a conflict without a usable key makes the solve
    infeasible. Every solve takes `seconds_per_solve` on `clock`."""

    def __init__(
        self,
        keys: Sequence[ViolationKey],
        conflicts: Sequence[Mapping[ViolationKey, float]],
        clock: Clock | None = None,
        seconds_per_solve: float = 0.0,
    ) -> None:
        self._keys = tuple(keys)
        self._conflicts = conflicts
        self._clock = clock
        self._seconds_per_solve = seconds_per_solve
        self.calls: list[Call] = []

    @property
    def keys(self) -> tuple[ViolationKey, ...]:
        return self._keys

    def solve(
        self, weights: Mapping[ViolationKey, float], time_limit: float
    ) -> ElasticSolution:
        self.calls.append((dict(weights), time_limit))
        if self._clock is not None:
            self._clock.now += self._seconds_per_solve
        slacks = dict.fromkeys(weights, 0.0)
        for conflict in self._conflicts:
            usable = [k for k in self._keys if k in conflict and k in weights]
            if not usable:
                return ElasticSolution("infeasible", None, {})
            chosen = min(usable, key=lambda k: weights[k] * conflict[k])
            slacks[chosen] += conflict[chosen]
        objective = sum(weights[k] * slack for k, slack in slacks.items())
        return ElasticSolution("optimal", objective, slacks)


class ScriptedElastic:
    """An elastic model whose solves end, in order, as `results` says (an exception
    is raised)."""

    def __init__(
        self,
        keys: Sequence[ViolationKey],
        results: Sequence[ElasticSolution | Exception],
    ) -> None:
        self._keys = tuple(keys)
        self._results = list(results)
        self.calls: list[Call] = []

    @property
    def keys(self) -> tuple[ViolationKey, ...]:
        return self._keys

    def solve(
        self, weights: Mapping[ViolationKey, float], time_limit: float
    ) -> ElasticSolution:
        self.calls.append((dict(weights), time_limit))
        result = self._results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def _freed(call: Call) -> set[ViolationKey]:
    weights, _ = call
    return {key for key, weight in weights.items() if weight == 0.0}


def _violation(key: ViolationKey, amount: float) -> Violation:
    return Violation(
        constraint=key.constraint, index=key.index, side=key.side, amount=amount
    )


def test_the_first_solve_penalizes_every_key_with_one():
    elastic = ConflictElastic([A, B], [{A: 1.0}, {B: 2.0}])

    diagnose(lambda: elastic)

    weights, _ = elastic.calls[0]
    assert weights == {A: 1.0, B: 1.0}


def test_freeing_one_violated_key_that_makes_the_model_feasible_ends_the_reduction():
    # The first solve violates A by 3 and B by 1; freeing A alone is enough, so B is
    # never tried, and A then needs 6 to cover both conflicts.
    elastic = ConflictElastic([A, B], [{A: 3.0}, {A: 3.0, B: 1.0}])

    diagnosis = diagnose(lambda: elastic)

    assert diagnosis.status == "relaxable"
    assert diagnosis.reduced
    assert diagnosis.message == ""
    assert diagnosis.violations == (_violation(A, 6.0),)
    assert diagnosis.minimum_total_violation == 4.0
    assert diagnosis.first_solve_status == "optimal"
    assert diagnosis.iis is None
    first, trial, amounts = elastic.calls
    assert _freed(trial) == {A}
    assert amounts[0] == {A: 1.0}


def test_each_step_tries_candidates_by_largest_violation_and_keeps_the_best():
    elastic = ConflictElastic([A, B, C], [{A: 3.0}, {B: 2.0}, {C: 1.0}])

    diagnosis = diagnose(lambda: elastic)

    trials = [_freed(call) for call in elastic.calls[1:-1]]
    assert trials == [
        {A},  # objective 3: the best of the first step
        {B},
        {C},
        {A, B},  # objective 1: the best of the second step
        {A, C},
        {A, B, C},  # objective 0: feasible
    ]
    assert elastic.calls[-1][0] == {A: 1.0, B: 1.0, C: 1.0}
    assert diagnosis.reduced
    assert diagnosis.violations == (
        _violation(A, 3.0),
        _violation(B, 2.0),
        _violation(C, 1.0),
    )
    assert diagnosis.minimum_total_violation == 6.0


def test_a_step_keeps_the_candidate_with_the_least_violation_even_if_tried_later():
    elastic = ScriptedElastic(
        [A, B, C],
        [
            ElasticSolution("optimal", 5.0, {A: 3.0, B: 2.0}),
            ElasticSolution("optimal", 2.0, {A: 3.0, C: 2.0}),  # frees A
            ElasticSolution("optimal", 1.0, {B: 4.0, C: 1.0}),  # frees B: the best
            ElasticSolution("optimal", 0.0, {}),  # frees B and C
            ElasticSolution("optimal", 5.0, {B: 4.0, C: 1.0}),  # the amounts
        ],
    )

    diagnosis = diagnose(lambda: elastic)

    assert [_freed(call) for call in elastic.calls[1:-1]] == [{A}, {B}, {B, C}]
    assert elastic.calls[-1][0] == {B: 1.0, C: 1.0}
    assert diagnosis.reduced
    assert diagnosis.violations == (_violation(B, 4.0), _violation(C, 1.0))


def test_equal_violations_are_tried_in_key_order():
    elastic = ConflictElastic([B, A], [{A: 1.0}, {B: 1.0}])

    diagnosis = diagnose(lambda: elastic)

    trials = [_freed(call) for call in elastic.calls[1:-1]]
    assert trials == [{B}, {A}, {B, A}]
    assert diagnosis.violations == (_violation(B, 1.0), _violation(A, 1.0))


def test_trials_with_equal_least_violation_keep_the_first_tried():
    elastic = ScriptedElastic(
        [A, B, C],
        [
            ElasticSolution("optimal", 2.0, {A: 1.0, B: 1.0}),
            ElasticSolution("optimal", 1.0, {A: 1.0, C: 1.0}),  # frees A
            ElasticSolution("optimal", 1.0, {B: 1.0, A: 1.0}),  # frees B: a tie
            ElasticSolution("optimal", 0.0, {}),  # frees A and C
            ElasticSolution("optimal", 2.0, {A: 1.0, C: 1.0}),  # the amounts
        ],
    )

    diagnosis = diagnose(lambda: elastic)

    assert [_freed(call) for call in elastic.calls[1:-1]] == [{A}, {B}, {A, C}]
    assert elastic.calls[-1][0] == {A: 1.0, C: 1.0}
    assert diagnosis.violations == (_violation(A, 1.0), _violation(C, 1.0))


def test_a_trial_needing_at_most_the_tolerance_makes_the_model_feasible():
    elastic = ScriptedElastic(
        [A, B],
        [
            ElasticSolution("optimal", 4.0, {A: 3.0, B: 1.0}),
            ElasticSolution("optimal", TOLERANCE, {A: 3.0, B: TOLERANCE}),
            ElasticSolution("optimal", 3.0, {A: 3.0}),
        ],
    )

    diagnosis = diagnose(lambda: elastic)

    assert [_freed(call) for call in elastic.calls[1:-1]] == [{A}]
    assert elastic.calls[-1][0] == {A: 1.0}
    assert diagnosis.reduced
    assert diagnosis.violations == (_violation(A, 3.0),)


def test_a_step_tries_at_most_max_trials_per_step_candidates():
    keys = [
        ViolationKey(constraint="limit", index=(i,), side="upper")
        for i in range(MAX_TRIALS_PER_STEP + 2)
    ]
    conflicts = [{key: float(i + 1)} for i, key in enumerate(keys)]
    elastic = ConflictElastic(keys, conflicts)

    diagnosis = diagnose(lambda: elastic)

    first_step = [_freed(call) for call in elastic.calls[1 : 1 + MAX_TRIALS_PER_STEP]]
    assert first_step == [{key} for key in reversed(keys[2:])]
    second_step_first_trial = _freed(elastic.calls[1 + MAX_TRIALS_PER_STEP])
    assert second_step_first_trial == {keys[-1], keys[-2]}
    assert diagnosis.reduced
    assert diagnosis.violations == tuple(
        _violation(key, float(i + 1)) for i, key in enumerate(keys)
    )


def test_trials_penalize_every_key_not_freed_with_one():
    elastic = ConflictElastic([A, B, C], [{A: 3.0}, {B: 2.0}, {C: 1.0}])

    diagnose(lambda: elastic)

    weights, _ = elastic.calls[1]
    assert weights == {A: 0.0, B: 1.0, C: 1.0}


def test_unreduced_violations_skip_slacks_within_the_tolerance_and_unknown_keys():
    unknown = ViolationKey(constraint="ghost", index=None, side="lower")
    elastic = ScriptedElastic(
        [A, B, C],
        [
            ElasticSolution(
                "optimal", 2.0, {C: 2.0, A: TOLERANCE, B: 0.0, unknown: 5.0}
            ),
            RuntimeError("solver crashed"),
        ],
    )

    diagnosis = diagnose(lambda: elastic)

    assert not diagnosis.reduced
    assert diagnosis.violations == (_violation(C, 2.0),)


def test_slacks_within_the_tolerance_are_not_candidates():
    elastic = ScriptedElastic(
        [A, B],
        [
            ElasticSolution("optimal", 2.0, {A: 2.0, B: TOLERANCE}),
            ElasticSolution("optimal", 1.0, {A: 2.0, B: 1.0}),  # frees A: not feasible
            ElasticSolution("optimal", 0.0, {}),  # frees A and B
            ElasticSolution("optimal", 3.0, {A: 2.0, B: 1.0}),  # the amounts
        ],
    )

    diagnose(lambda: elastic)

    assert [_freed(call) for call in elastic.calls[1:-1]] == [{A}, {A, B}]


def test_a_cover_key_missing_from_the_amounts_solve_needs_no_violation():
    elastic = ScriptedElastic(
        [A, B],
        [
            ElasticSolution("optimal", 3.0, {A: 2.0, B: 1.0}),
            ElasticSolution("optimal", 1.0, {A: 2.0, B: 1.0}),  # frees A
            ElasticSolution("optimal", 2.0, {A: 2.0, B: 1.0}),  # frees B
            ElasticSolution("optimal", 0.0, {}),  # frees A and B
            ElasticSolution("optimal", 2.0, {A: 2.0}),  # the amounts: B missing
        ],
    )

    diagnosis = diagnose(lambda: elastic)

    assert diagnosis.reduced
    assert diagnosis.violations == (_violation(A, 2.0),)


def test_a_trial_cut_by_a_limit_with_a_solution_still_counts():
    elastic = ScriptedElastic(
        [A, B],
        [
            ElasticSolution("optimal", 4.0, {A: 3.0, B: 1.0}),
            ElasticSolution("limitReachedFeasible", 0.0, {A: 3.0}),
            ElasticSolution("limitReachedFeasible", 6.0, {A: 6.0}),
        ],
    )

    diagnosis = diagnose(lambda: elastic)

    assert diagnosis.reduced
    assert diagnosis.violations == (_violation(A, 6.0),)


FIRST_SOLVE = ElasticSolution("optimal", 4.0, {A: 3.0, B: 1.0})
FREEING_A_IS_FEASIBLE = ElasticSolution("optimal", 0.0, {A: 3.0, B: 0.0})


@pytest.mark.parametrize(
    ("after_first_solve", "message"),
    [
        (
            [ElasticSolution("unknown", None, {})],
            "A reduction solve found no solution (unknown).",
        ),
        (
            [ElasticSolution("limitReached", None, {})],
            "A reduction solve found no solution (limitReached).",
        ),
        (
            [ElasticSolution("optimal", None, {A: 3.0})],
            "A reduction solve gave no objective (optimal).",
        ),
        (
            [RuntimeError("solver crashed")],
            "A reduction solve failed: RuntimeError: solver crashed",
        ),
        (
            # Freeing A leaves 2 to violate, but nowhere the next step can try.
            [
                ElasticSolution("optimal", 2.0, {A: 3.0, B: 0.0}),
                ElasticSolution("optimal", 3.0, {A: 3.0, B: 1.0}),
            ],
            "The reduction found no further constraint to violate.",
        ),
        (
            [FREEING_A_IS_FEASIBLE, ElasticSolution("unknown", None, {})],
            "The solve of the amounts of the reduced set found no solution (unknown).",
        ),
        (
            [FREEING_A_IS_FEASIBLE, ElasticSolution("optimal", 0.0, {A: TOLERANCE})],
            "The solve of the amounts of the reduced set needed no violation.",
        ),
        (
            [FREEING_A_IS_FEASIBLE, ValueError("bad weights")],
            "A reduction solve failed: ValueError: bad weights",
        ),
    ],
)
def test_a_stopped_reduction_keeps_the_first_solve_violations_and_says_why(
    after_first_solve: list[ElasticSolution | Exception], message: str
):
    elastic = ScriptedElastic([A, B], [FIRST_SOLVE, *after_first_solve])

    diagnosis = diagnose(lambda: elastic)

    assert diagnosis.status == "relaxable"
    assert not diagnosis.reduced
    assert diagnosis.violations == (_violation(A, 3.0), _violation(B, 1.0))
    assert diagnosis.minimum_total_violation == 4.0
    assert diagnosis.first_solve_status == "optimal"
    assert diagnosis.message == message
    assert len(elastic.calls) == 1 + len(after_first_solve)


@pytest.mark.parametrize("status", ["infeasible", "infeasibleOrUnbounded"])
def test_an_infeasible_first_solve_is_a_bounds_conflict(status: TerminationCondition):
    elastic = ScriptedElastic([A], [ElasticSolution(status, None, {})])

    diagnosis = diagnose(lambda: elastic)

    assert diagnosis == Diagnosis(
        status="bounds_conflict",
        violations=(),
        reduced=False,
        minimum_total_violation=None,
        iis=None,
    )
    assert len(elastic.calls) == 1


@pytest.mark.parametrize("status", ["optimal", "feasible", "limitReachedFeasible"])
def test_a_first_solve_with_a_solution_is_relaxable_and_records_how_it_ended(
    status: TerminationCondition,
):
    elastic = ScriptedElastic(
        [A, B],
        [
            ElasticSolution(status, 4.0, {A: 3.0, B: 1.0}),
            ElasticSolution("optimal", 0.0, {A: 3.0, B: 0.0}),
            ElasticSolution("optimal", 3.0, {A: 3.0}),
        ],
    )

    diagnosis = diagnose(lambda: elastic)

    assert diagnosis == Diagnosis(
        status="relaxable",
        violations=(_violation(A, 3.0),),
        reduced=True,
        minimum_total_violation=4.0,
        iis=None,
        first_solve_status=status,
    )


@pytest.mark.parametrize("status", ["unbounded", "limitReached", "unknown"])
def test_a_first_solve_without_a_solution_fails(status: TerminationCondition):
    elastic = ScriptedElastic([A], [ElasticSolution(status, None, {})])

    diagnosis = diagnose(lambda: elastic)

    assert diagnosis == failed_diagnosis(
        f"The first elastic solve found no solution ({status})."
    )


def test_a_first_solve_with_a_solution_but_no_objective_fails():
    elastic = ScriptedElastic([A], [ElasticSolution("optimal", None, {A: 1.0})])

    diagnosis = diagnose(lambda: elastic)

    assert diagnosis == failed_diagnosis(
        "The first elastic solve found no solution (optimal)."
    )


def test_a_first_solve_needing_no_violation_fails():
    elastic = ScriptedElastic(
        [A, B], [ElasticSolution("optimal", 0.0, {A: TOLERANCE, B: 0.0})]
    )

    diagnosis = diagnose(lambda: elastic)

    assert diagnosis == failed_diagnosis(
        "The first elastic solve needed no violation, so the model looks feasible."
    )
    assert len(elastic.calls) == 1


def test_a_first_solve_that_raises_fails():
    elastic = ScriptedElastic([A], [RuntimeError("license expired")])

    diagnosis = diagnose(lambda: elastic)

    assert diagnosis == failed_diagnosis("RuntimeError: license expired")


def test_building_the_elastic_model_that_raises_fails():
    def build() -> ConflictElastic:
        raise ValueError("no constraints")

    diagnosis = diagnose(build)

    assert diagnosis == failed_diagnosis("ValueError: no constraints")


def test_each_solve_gets_the_seconds_left(clock: Clock):
    elastic = ConflictElastic(
        [A, B, C],
        [{A: 3.0}, {B: 2.0}, {C: 1.0}],
        clock=clock,
        seconds_per_solve=1.0,
    )

    diagnose(lambda: elastic, time_limit=10.0)

    # The first solve, six trials and the amounts.
    assert [limit for _, limit in elastic.calls] == [
        10.0,
        9.0,
        8.0,
        7.0,
        6.0,
        5.0,
        4.0,
        3.0,
    ]


def test_building_the_elastic_model_counts_against_the_time_limit(clock: Clock):
    elastic = ConflictElastic([A], [{A: 1.0}])

    def build() -> ConflictElastic:
        clock.now += 4.0
        return elastic

    diagnose(build, time_limit=10.0)

    assert elastic.calls[0][1] == 6.0


@pytest.mark.parametrize("time_limit", [0.0, -1.0])
def test_no_time_for_the_first_solve_fails_without_solving(
    clock: Clock, time_limit: float
):
    elastic = ConflictElastic([A], [{A: 1.0}])

    diagnosis = diagnose(lambda: elastic, time_limit=time_limit)

    assert diagnosis == failed_diagnosis(
        "The time limit ran out before the first elastic solve."
    )
    assert elastic.calls == []


def test_no_time_left_for_a_trial_leaves_the_reduction_unfinished(clock: Clock):
    elastic = ConflictElastic(
        [A, B], [{A: 3.0}, {B: 1.0}], clock=clock, seconds_per_solve=1.0
    )

    diagnosis = diagnose(lambda: elastic, time_limit=2.0)

    assert diagnosis.status == "relaxable"
    assert not diagnosis.reduced
    assert diagnosis.violations == (_violation(A, 3.0), _violation(B, 1.0))
    assert diagnosis.message == "The time limit ran out before the reduction finished."
    assert len(elastic.calls) == 2


def test_no_time_left_for_the_amounts_solve_leaves_the_reduction_unfinished(
    clock: Clock,
):
    # The first solve and the only trial use the whole limit.
    elastic = ConflictElastic(
        [A, B], [{A: 3.0}, {A: 3.0, B: 1.0}], clock=clock, seconds_per_solve=1.0
    )

    diagnosis = diagnose(lambda: elastic, time_limit=2.0)

    assert not diagnosis.reduced
    assert diagnosis.violations == (_violation(A, 3.0), _violation(B, 1.0))
    assert diagnosis.message == "The time limit ran out before the reduction finished."
    assert len(elastic.calls) == 2


def test_the_iis_gets_the_seconds_left_after_the_elastic_solves(clock: Clock):
    elastic = ConflictElastic(
        [A, B], [{A: 3.0}, {A: 3.0, B: 1.0}], clock=clock, seconds_per_solve=1.0
    )
    seconds: list[float] = []

    def iis(remaining: float) -> tuple[IisMember, ...]:
        seconds.append(remaining)
        return IIS

    diagnosis = diagnose(lambda: elastic, iis, time_limit=10.0)

    assert seconds == [7.0]
    assert diagnosis.iis == IIS
    assert diagnosis.violations == (_violation(A, 6.0),)


def test_without_an_iis_function_the_iis_is_none():
    elastic = ConflictElastic([A], [{A: 1.0}])

    assert diagnose(lambda: elastic).iis is None


def test_an_iis_function_returning_none_leaves_the_iis_out():
    elastic = ConflictElastic([A], [{A: 1.0}])

    assert diagnose(lambda: elastic, lambda _: None).iis is None


def test_an_iis_function_that_raises_leaves_the_iis_out():
    elastic = ConflictElastic([A], [{A: 1.0}])

    def iis(remaining: float) -> tuple[IisMember, ...]:
        raise RuntimeError("IIS not supported")

    diagnosis = diagnose(lambda: elastic, iis)

    assert diagnosis.status == "relaxable"
    assert diagnosis.reduced
    assert diagnosis.iis is None


def test_no_time_left_for_the_iis_leaves_it_out_without_calling_it(clock: Clock):
    elastic = ConflictElastic([A], [{A: 1.0}], clock=clock, seconds_per_solve=1.0)
    calls: list[float] = []

    def iis(remaining: float) -> tuple[IisMember, ...]:
        calls.append(remaining)
        return IIS

    diagnosis = diagnose(lambda: elastic, iis, time_limit=3.0)

    assert calls == []
    assert diagnosis.iis is None
    assert diagnosis.reduced


@pytest.mark.parametrize(
    ("elastic", "status"),
    [
        (
            ScriptedElastic([A], [ElasticSolution("infeasible", None, {})]),
            "bounds_conflict",
        ),
        (ScriptedElastic([A], [RuntimeError("solver crashed")]), "failed"),
    ],
)
def test_an_unrelaxable_diagnosis_still_gets_the_iis(elastic, status):
    diagnosis = diagnose(lambda: elastic, lambda _: IIS)

    assert diagnosis.status == status
    assert diagnosis.iis == IIS


@pytest.mark.parametrize("amount", [0.0, -1.0])
def test_a_violation_needs_a_positive_amount(amount: float):
    with pytest.raises(ValidationError):
        Violation(constraint="supply", index=None, side="upper", amount=amount)


def test_a_violation_side_is_lower_or_upper():
    with pytest.raises(ValidationError):
        Violation(constraint="supply", index=None, side="middle", amount=1.0)  # type: ignore[arg-type]


def test_an_iis_member_kind_is_a_constraint_or_a_variable_bound():
    with pytest.raises(ValidationError):
        IisMember(component="x", index=None, kind="variable_domain")  # type: ignore[arg-type]


def test_a_diagnosis_is_frozen():
    diagnosis = failed_diagnosis("It broke.")

    with pytest.raises(ValidationError):
        diagnosis.message = "Something else."  # type: ignore[misc]


def test_failed_diagnosis_says_why_without_iis():
    assert failed_diagnosis("It broke.") == Diagnosis(
        status="failed",
        violations=(),
        reduced=False,
        minimum_total_violation=None,
        iis=None,
        message="It broke.",
    )


VIOLATIONS = (_violation(A, 3.0), _violation(C, 1.5))


def _fields(status: str, **changes: object) -> dict[str, object]:
    """The fields of a valid diagnosis with `status`, with `changes`."""
    fields: dict[str, object] = {
        "relaxable": {
            "violations": VIOLATIONS,
            "reduced": True,
            "minimum_total_violation": 4.5,
            "first_solve_status": "optimal",
        },
        "bounds_conflict": {
            "violations": (),
            "reduced": False,
            "minimum_total_violation": None,
        },
        "failed": {
            "violations": (),
            "reduced": False,
            "minimum_total_violation": None,
            "message": "It broke.",
        },
    }[status]  # type: ignore[assignment]
    return {"status": status, "iis": None, **fields, **changes}


@pytest.mark.parametrize(
    ("status", "changes"),
    [
        ("relaxable", {}),
        ("relaxable", {"iis": IIS}),
        ("relaxable", {"reduced": False, "message": "The time ran out."}),
        ("relaxable", {"reduced": False}),
        ("relaxable", {"first_solve_status": None}),
        ("relaxable", {"first_solve_status": "feasible"}),
        ("relaxable", {"first_solve_status": "limitReachedFeasible"}),
        ("bounds_conflict", {}),
        ("bounds_conflict", {"iis": IIS}),
        ("failed", {}),
        ("failed", {"iis": IIS}),
    ],
)
def test_consistent_diagnoses_are_valid(status: str, changes: dict[str, object]):
    fields = _fields(status, **changes)

    diagnosis = Diagnosis(**fields)  # type: ignore[arg-type]

    assert diagnosis.status == status


@pytest.mark.parametrize(
    ("status", "changes", "error"),
    [
        (
            "relaxable",
            {"violations": ()},
            "A relaxable diagnosis needs at least one violation.",
        ),
        (
            "relaxable",
            {"minimum_total_violation": None},
            "A relaxable diagnosis needs its minimum total violation.",
        ),
        *(
            (
                "relaxable",
                {"first_solve_status": status},
                "A relaxable diagnosis needs a first solve with a solution, not "
                f"{status}.",
            )
            for status in (
                "infeasible",
                "infeasibleOrUnbounded",
                "unbounded",
                "limitReached",
                "unknown",
            )
        ),
        (
            "relaxable",
            {"message": "Something."},
            "A reduced diagnosis has no message.",
        ),
        *(
            case
            for status in ("bounds_conflict", "failed")
            for case in (
                (
                    status,
                    {"violations": VIOLATIONS},
                    f"A {status} diagnosis has no violations.",
                ),
                (status, {"reduced": True}, f"A {status} diagnosis is not reduced."),
                (
                    status,
                    {"minimum_total_violation": 4.5},
                    f"A {status} diagnosis has no minimum total violation.",
                ),
                (
                    status,
                    {"first_solve_status": "optimal"},
                    f"A {status} diagnosis has no first solve status.",
                ),
            )
        ),
        (
            "bounds_conflict",
            {"message": "Something."},
            "A bounds_conflict diagnosis has no message.",
        ),
        (
            "failed",
            {"message": ""},
            "A failed diagnosis needs a message saying why.",
        ),
    ],
)
def test_inconsistent_diagnoses_are_rejected(
    status: str, changes: dict[str, object], error: str
):
    with pytest.raises(ValidationError, match=re.escape(error)):
        Diagnosis(**_fields(status, **changes))  # type: ignore[arg-type]


def test_a_diagnosis_rejects_unknown_fields():
    with pytest.raises(ValidationError, match="extra_forbidden"):
        Diagnosis(**_fields("failed", cause="Something."))  # type: ignore[arg-type]


@pytest.mark.parametrize("status", ["relaxable", "bounds_conflict", "failed"])
def test_a_diagnosis_survives_a_json_round_trip(status: str):
    diagnosis = Diagnosis(**_fields(status, iis=IIS))  # type: ignore[arg-type]

    assert Diagnosis.model_validate_json(diagnosis.model_dump_json()) == diagnosis


_SAVED_VIOLATIONS = '[{"constraint":"supply","index":null,"side":"upper","amount":3.0}]'


def test_a_diagnosis_saved_before_the_first_solve_status_was_recorded_loads():
    saved = (
        f'{{"status":"relaxable","violations":{_SAVED_VIOLATIONS},"reduced":true,'
        '"minimum_total_violation":3.0,"iis":null,"message":""}'
    )

    diagnosis = Diagnosis.model_validate_json(saved)

    assert diagnosis.first_solve_status is None
    assert diagnosis.minimum_total_violation == 3.0
    assert diagnosis.violations == (
        Violation(constraint="supply", index=None, side="upper", amount=3.0),
    )


def test_an_unreduced_diagnosis_saved_before_its_reason_was_recorded_loads():
    saved = (
        f'{{"status":"relaxable","violations":{_SAVED_VIOLATIONS},"reduced":false,'
        '"minimum_total_violation":3.0,"iis":null}'
    )

    diagnosis = Diagnosis.model_validate_json(saved)

    assert not diagnosis.reduced
    assert diagnosis.message == ""
