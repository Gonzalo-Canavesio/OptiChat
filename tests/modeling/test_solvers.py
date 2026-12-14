import pytest

from optichat.modeling.core.solvers import Solver

EXPECTED = {
    Solver.CBC: ("cbc", "CBC"),
    Solver.HIGHS: ("highs", "HiGHS"),
    Solver.GUROBI: ("gurobi", "Gurobi"),
    Solver.CPLEX: ("cplex", "CPLEX"),
}


def test_solver_lists_every_supported_solver():
    assert list(Solver) == [Solver.CBC, Solver.HIGHS, Solver.GUROBI, Solver.CPLEX]


@pytest.mark.parametrize(("member", "expected"), EXPECTED.items())
def test_value_is_the_label_and_display_name_is_kept(
    member: Solver, expected: tuple[str, str]
):
    label, display_name = expected
    assert member.value == label
    assert member.display_name == display_name


@pytest.mark.parametrize("member", list(Solver))
def test_member_behaves_as_its_label_string(member: Solver):
    assert isinstance(member, str)
    assert member == member.value
    assert str(member) == member.value
    assert f"{member}" == member.value


@pytest.mark.parametrize("member", list(Solver))
def test_lookup_by_exact_label(member: Solver):
    assert Solver(member.value) is member


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("CBC", Solver.CBC),
        ("HiGHS", Solver.HIGHS),
        ("  gurobi  ", Solver.GUROBI),
        ("\tCplex\n", Solver.CPLEX),
    ],
)
def test_lookup_ignores_case_and_surrounding_whitespace(raw: str, expected: Solver):
    assert Solver(raw) is expected


@pytest.mark.parametrize("raw", ["glpk", "", "   ", "hi ghs", 42, None])
def test_lookup_rejects_unknown_values(raw: object):
    with pytest.raises(ValueError):
        Solver(raw)


def test_comparison_with_plain_strings_is_not_normalized():
    assert Solver.CBC != "CBC"
    assert Solver.HIGHS != " highs"
