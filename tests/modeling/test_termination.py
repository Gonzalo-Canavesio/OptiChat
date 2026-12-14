from typing import get_args

import pytest

from optichat.modeling.core.termination import (
    TerminationCondition,
    has_solution,
    is_infeasible,
    stopped_by_limit,
)

ALL_STATUSES: tuple[TerminationCondition, ...] = get_args(TerminationCondition)


def test_termination_condition_lists_every_known_status():
    assert set(ALL_STATUSES) == {
        "optimal",
        "feasible",
        "infeasible",
        "unbounded",
        "infeasibleOrUnbounded",
        "limitReached",
        "limitReachedFeasible",
        "unknown",
    }


@pytest.mark.parametrize("status", ALL_STATUSES)
def test_is_infeasible_only_for_infeasible_statuses(status: TerminationCondition):
    expected = status in {"infeasible", "infeasibleOrUnbounded"}
    assert is_infeasible(status) is expected


@pytest.mark.parametrize("status", ALL_STATUSES)
def test_has_solution_only_for_statuses_with_a_feasible_point(
    status: TerminationCondition,
):
    expected = status in {"optimal", "feasible", "limitReachedFeasible"}
    assert has_solution(status) is expected


@pytest.mark.parametrize("status", ALL_STATUSES)
def test_stopped_by_limit_only_for_limit_statuses(status: TerminationCondition):
    expected = status in {"limitReached", "limitReachedFeasible"}
    assert stopped_by_limit(status) is expected


def test_limit_reached_feasible_has_solution_but_stopped_early():
    assert has_solution("limitReachedFeasible")
    assert stopped_by_limit("limitReachedFeasible")
    assert not is_infeasible("limitReachedFeasible")


def test_limit_reached_without_solution_is_not_infeasible():
    assert stopped_by_limit("limitReached")
    assert not has_solution("limitReached")
    assert not is_infeasible("limitReached")


@pytest.mark.parametrize("status", ["unbounded", "unknown"])
def test_statuses_outside_every_predicate(status: TerminationCondition):
    assert not is_infeasible(status)
    assert not has_solution(status)
    assert not stopped_by_limit(status)


@pytest.mark.parametrize("status", ALL_STATUSES)
def test_infeasible_status_never_has_solution(status: TerminationCondition):
    assert not (is_infeasible(status) and has_solution(status))
