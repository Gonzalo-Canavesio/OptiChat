import re

import pytest
from pydantic import ValidationError

from optichat.modeling.core.structure import (
    Constraint,
    ConstraintValue,
    ModelSet,
    ModelStructure,
    NamedExpression,
    Objective,
    Parameter,
    ParameterValue,
    SetAlias,
    Solution,
    Variable,
    VariableValue,
)
from optichat.modeling.core.termination import TerminationCondition

ALL_STATUSES: tuple[TerminationCondition, ...] = (
    "optimal",
    "feasible",
    "infeasible",
    "unbounded",
    "infeasibleOrUnbounded",
    "limitReached",
    "limitReachedFeasible",
    "unknown",
)


def _objective(name: str = "cost") -> Objective:
    return Objective(name=name, sense="minimize", expression="sum(x)")


def _structure(**overrides) -> ModelStructure:
    fields = {
        "objective": _objective(),
        "solution": Solution(status="optimal", objective_value=1.0),
        "problem_type": "LP",
        "expression_form": "symbolic",
        "unlisted_parameter_value": 0.0,
    }
    return ModelStructure(**(fields | overrides))


def _constraint(**overrides) -> Constraint:
    fields = {
        "name": "c",
        "expression": "x <= 1",
        "size": 1,
        "values": (ConstraintValue(index=(), body=1.0, upper=1.0),),
    }
    return Constraint(**(fields | overrides))


def _value_error(message: str) -> str:
    return re.escape(message)


def test_components_reject_unknown_fields():
    with pytest.raises(ValidationError, match="extra_forbidden"):
        ModelSet.model_validate({"name": "I", "members": (), "colour": "red"})


def test_components_are_immutable():
    model_set = ModelSet(name="I", members=((1,), (2,)))
    with pytest.raises(ValidationError, match="frozen_instance"):
        model_set.name = "J"


def test_component_name_cannot_be_empty():
    with pytest.raises(ValidationError, match="string_too_short"):
        ModelSet(name="", members=())


def test_component_defaults():
    model_set = ModelSet(name="I", members=None)
    parameter = Parameter(name="p", values=())
    assert model_set.doc == ""
    assert model_set.domain == ()
    assert model_set.members is None
    assert parameter.index_sets == ()
    assert parameter.mutable is True


def test_values_accept_mixed_labels_in_indexes():
    value = ParameterValue(index=("a", 1, 2.5), value=("x", 3))
    assert value.index == ("a", 1, 2.5)
    assert value.value == ("x", 3)


def test_variable_value_defaults():
    value = VariableValue(index=(), value=None)
    assert (value.lower, value.upper, value.fixed, value.reduced_cost) == (
        None,
        None,
        False,
        None,
    )


def test_variable_value_domains_default_to_unknown():
    assert Variable(name="x", values=()).value_domains is None


def test_variable_accepts_distinct_value_domains():
    variable = Variable(name="x", value_domains=("Binary", "Integers"), values=())
    assert variable.value_domains == ("Binary", "Integers")


def test_variable_rejects_empty_value_domains():
    with pytest.raises(ValidationError, match="too_short"):
        Variable(name="x", value_domains=(), values=())


def test_variable_rejects_repeated_value_domains():
    with pytest.raises(
        ValidationError,
        match=_value_error("Repeated value domain in ('Reals', 'Reals')"),
    ):
        Variable(name="x", value_domains=("Reals", "Reals"), values=())


def test_constraint_accepts_one_value_per_instance():
    values = tuple(ConstraintValue(index=(i,), body=float(i)) for i in range(3))
    constraint = _constraint(size=3, senses=("<=", "=="), values=values)
    assert constraint.values == values
    assert constraint.senses == ("<=", "==")


def test_constraint_defaults():
    constraint = Constraint(name="c", expression="x <= 1", values=())
    assert constraint.size is None
    assert constraint.senses is None
    assert constraint.sets is None
    assert constraint.parameters == ()
    assert constraint.variables == ()
    assert constraint.expressions == ()
    assert constraint.rule_source == ""


@pytest.mark.parametrize(
    ("size", "count"),
    [(2, 1), (1, 2), (1, 0), (None, 1)],
)
def test_constraint_rejects_a_value_count_different_from_its_size(
    size: int | None, count: int
):
    values = tuple(ConstraintValue(index=(i,), body=0.0) for i in range(count))
    with pytest.raises(
        ValidationError,
        match=_value_error(
            f"The constraint 'c' has {count} instance values for a size of {size}."
        ),
    ):
        _constraint(size=size, values=values)


@pytest.mark.parametrize("size", [0, -1])
def test_constraint_size_must_be_positive(size: int):
    with pytest.raises(ValidationError, match="greater_than_equal"):
        _constraint(size=size, values=())


def test_constraint_rejects_empty_senses():
    with pytest.raises(ValidationError, match="too_short"):
        _constraint(senses=())


def test_constraint_rejects_repeated_senses():
    with pytest.raises(
        ValidationError,
        match=_value_error("Repeated constraint sense in ('<=', '>=', '<=')"),
    ):
        _constraint(senses=("<=", ">=", "<="))


def test_constraint_rejects_unknown_sense():
    with pytest.raises(ValidationError, match="literal_error"):
        _constraint(senses=("<",))


@pytest.mark.parametrize("size", [0, -1])
def test_named_expression_size_must_be_positive(size: int):
    with pytest.raises(ValidationError, match="greater_than_equal"):
        NamedExpression(name="e", expression="x + y", size=size, values=())


def test_named_expression_defaults():
    expression = NamedExpression(name="e", expression="", values=())
    assert expression.size is None
    assert expression.parameters == ()
    assert expression.variables == ()
    assert expression.expressions == ()
    assert expression.rule_source == ""


def test_objective_rejects_unknown_sense():
    with pytest.raises(ValidationError, match="literal_error"):
        Objective.model_validate({"name": "o", "sense": "max", "expression": "x"})


def test_objective_rates_default_to_not_computed():
    assert _objective().rates is None


@pytest.mark.parametrize("status", ALL_STATUSES)
def test_solution_is_infeasible_follows_its_status(status: TerminationCondition):
    expected = status in ("infeasible", "infeasibleOrUnbounded")
    assert Solution(status=status).is_infeasible is expected


def test_solution_objective_value_defaults_to_none():
    assert Solution(status="infeasible").objective_value is None


def test_solution_rejects_unknown_status():
    with pytest.raises(ValidationError, match="literal_error"):
        Solution.model_validate({"status": "solved"})


@pytest.mark.parametrize("status", ALL_STATUSES)
def test_lp_has_duals_only_with_a_finished_solution(status: TerminationCondition):
    structure = _structure(solution=Solution(status=status))
    assert structure.has_duals is (status in ("optimal", "feasible"))


@pytest.mark.parametrize("problem_type", ["MIP", "other"])
def test_non_lp_never_has_duals(problem_type: str):
    assert _structure(problem_type=problem_type).has_duals is False


def test_structure_component_defaults():
    structure = _structure()
    assert structure.sets == ()
    assert structure.indexed_sets == ()
    assert structure.aliases == ()
    assert structure.parameters == ()
    assert structure.variables == ()
    assert structure.constraints == ()
    assert structure.expressions == ()


def test_structure_requires_its_reading_fields():
    with pytest.raises(ValidationError) as error:
        ModelStructure.model_validate(
            {"objective": _objective(), "solution": Solution(status="optimal")}
        )
    missing = {e["loc"][0] for e in error.value.errors() if e["type"] == "missing"}
    assert missing == {"problem_type", "expression_form", "unlisted_parameter_value"}


def test_structure_accepts_alias_of_a_set():
    structure = _structure(
        sets=(ModelSet(name="I", members=((1,),)),),
        aliases=(SetAlias(name="J", alias_of="I"),),
    )
    assert structure.aliases[0].alias_of == "I"


def test_structure_rejects_alias_of_a_missing_set():
    with pytest.raises(
        ValidationError,
        match=_value_error("The alias 'J' is of 'K', which is not a set of the model."),
    ):
        _structure(
            sets=(ModelSet(name="I", members=()),),
            aliases=(SetAlias(name="J", alias_of="K"),),
        )


def test_structure_rejects_alias_of_another_alias():
    with pytest.raises(
        ValidationError,
        match=_value_error("The alias 'K' is of 'J', which is not a set of the model."),
    ):
        _structure(
            sets=(ModelSet(name="I", members=()),),
            aliases=(
                SetAlias(name="J", alias_of="I"),
                SetAlias(name="K", alias_of="J"),
            ),
        )


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param(
            {"sets": (ModelSet(name="n", members=()), ModelSet(name="n", members=()))},
            id="two-sets",
        ),
        pytest.param(
            {
                "sets": (ModelSet(name="n", members=()),),
                "parameters": (Parameter(name="n", values=()),),
            },
            id="set-and-parameter",
        ),
        pytest.param(
            {
                "variables": (Variable(name="n", values=()),),
                "constraints": (Constraint(name="n", expression="n <= 1", values=()),),
            },
            id="variable-and-constraint",
        ),
        pytest.param(
            {
                "expressions": (NamedExpression(name="n", expression="", values=()),),
                "objective": _objective(name="n"),
            },
            id="expression-and-objective",
        ),
        pytest.param(
            {
                "sets": (ModelSet(name="I", members=()),),
                "aliases": (SetAlias(name="n", alias_of="I"),),
                "objective": _objective(name="n"),
            },
            id="alias-and-objective",
        ),
    ],
)
def test_structure_rejects_repeated_component_names(overrides: dict):
    with pytest.raises(
        ValidationError,
        match=_value_error(
            "Two components are named 'n'; component names must be unique."
        ),
    ):
        _structure(**overrides)
