from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from optichat.modeling.core.termination import (
    TerminationCondition,
    has_solution,
    is_infeasible,
    stopped_by_limit,
)

Label = str | int | float
"""One member of a set, or one position of an index."""
Index = tuple[Label, ...]
"""Where a value of an indexed component is: one label per index set, () if the
component is scalar."""
ConstraintSense = Literal["==", "<=", ">=", "range", "nonbinding"]
ExpressionForm = Literal["symbolic", "first_instance"]


def _distinct[T](values: tuple[T, ...] | None, what: str) -> tuple[T, ...] | None:
    """`values`, unchanged; an error if one of them is repeated."""
    if values is not None and len(set(values)) != len(values):
        raise ValueError(f"Repeated {what} in {values}")
    return values


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _Component(_Frozen):
    name: str = Field(min_length=1)
    doc: str = ""


class _IndexedComponent(_Component):
    index_sets: tuple[str, ...] = ()
    """Names of the sets or set aliases it is indexed by, in order; () if it is
    scalar."""


class ModelSet(_Component):
    domain: tuple[str, ...] = ()
    """Sets its members come from, one per position; () if it is not declared over
    other sets."""
    members: tuple[Index, ...] | None
    """Its members, one tuple each; None if it is infinite, so they cannot be listed.
    () is an empty set."""


class SetMembers(_Frozen):
    index: Index
    members: tuple[Index, ...] | None
    """Its members at `index`: None if they are infinite, () if there are none."""


class IndexedSet(_IndexedComponent):
    members: tuple[SetMembers, ...]


class SetAlias(_Component):
    alias_of: str


class ParameterValue(_Frozen):
    index: Index
    value: Label | tuple[Label, ...] | None
    """The parameter's value: a float, a text label, or a list of labels.
    None when it has no value or holds another type."""


class Parameter(_IndexedComponent):
    values: tuple[ParameterValue, ...]
    mutable: bool = True


class VariableValue(_Frozen):
    index: Index
    value: float | None
    """Its value in the solution, None if the model has no solution."""
    lower: float | None = None
    """Its lower bound at this index; None if it has none (an infinite bound is
    none)."""
    upper: float | None = None
    """Its upper bound at this index; None if it has none (an infinite bound is
    none)."""
    fixed: bool = False
    reduced_cost: float | None = None
    """How much the objective changes per unit increase of this variable, valid
    only for small changes. None when the solver reported none."""


class Variable(_IndexedComponent):
    value_domains: tuple[str, ...] | None = Field(default=None, min_length=1)
    values: tuple[VariableValue, ...]

    @field_validator("value_domains")
    @classmethod
    def _distinct_value_domains(
        cls, domains: tuple[str, ...] | None
    ) -> tuple[str, ...] | None:
        return _distinct(domains, "value domain")


class ParameterRate(_Frozen):
    parameter: str
    index: Index
    """The parameter's entry; () for a scalar parameter."""
    rate: float
    linear: bool = True


class SlackRate(_Frozen):
    parameter: str
    index: Index
    """The parameter's entry; () for a scalar parameter."""
    lower: float | None
    """Rate of the lower slack, `body - lower`; None if the instance has no lower
    bound."""
    upper: float | None
    """Rate of the upper slack, `upper - body`; None if the instance has no upper
    bound."""
    linear: bool = True


class ConstraintValue(_Frozen):
    index: Index
    body: float | None
    """The value of its body (the side with the variables) at the solution; None
    if the model has no solution."""
    lower: float | None = None
    """Its lower bound, written as the language normalizes it; None if it has
    none (an infinite bound is none). Equal to `upper` for an equality."""
    upper: float | None = None
    """Its upper bound, as `lower`; None if it has none."""
    dual: float | None = None
    """How much the objective changes per unit increase of the binding bound,
    as reported by the solver. 0 when no bound is binding; None when the
    solver reported none."""
    rates: tuple[SlackRate, ...] | None = None
    """The rate at which its slacks change with each parameter entry, one per
    nonzero rate, unordered. () if none; None if they were not computed."""


class Constraint(_IndexedComponent):
    expression: str
    """The constraint as a symbolic expression with its relation. For an indexed
    constraint, either the definition shared by all instances or its first instance."""
    size: int | None = Field(default=None, ge=1)
    """Number of instances: 1 for a scalar constraint. None when the number of
    instances is unknown."""
    senses: tuple[ConstraintSense, ...] | None = Field(default=None, min_length=1)
    """Its distinct relations, in the order its instances first show them.
    None when unknown. Never empty and never repeats a relation."""
    sets: tuple[str, ...] | None = None
    """Names of the sets and set aliases its definition uses, including those used
    only in conditions; () means it uses none. None means unknown."""
    parameters: tuple[str, ...] = ()
    """Names of the parameters in the expression."""
    variables: tuple[str, ...] = ()
    """Names of the variables in the expression."""
    expressions: tuple[str, ...] = ()
    """Names of the named expressions in the expression."""
    rule_source: str = ""
    """Source of the rule that builds the constraint, when it can be obtained."""
    values: tuple[ConstraintValue, ...]

    @field_validator("senses")
    @classmethod
    def _distinct_senses(
        cls, senses: tuple[ConstraintSense, ...] | None
    ) -> tuple[ConstraintSense, ...] | None:
        return _distinct(senses, "constraint sense")

    @model_validator(mode="after")
    def _one_value_per_instance(self) -> Self:
        if len(self.values) != (self.size or 0):
            raise ValueError(
                f"The constraint '{self.name}' has {len(self.values)} instance "
                f"values for a size of {self.size}."
            )
        return self


class Objective(_Component):
    sense: Literal["minimize", "maximize"]
    expression: str
    """What is minimized or maximized."""
    parameters: tuple[str, ...] = ()
    variables: tuple[str, ...] = ()
    expressions: tuple[str, ...] = ()
    rates: tuple[ParameterRate, ...] | None = None
    """The rate at which its value changes with each parameter entry, one per
    nonzero rate, unordered. () if none; None if they were not computed."""


class ExpressionValue(_Frozen):
    index: Index
    value: float | None
    """Its value in the solution, None if the model has no solution or the
    instance has no expression."""


class NamedExpression(_IndexedComponent):
    expression: str
    """Its symbolic expression, without a relation. For an indexed one, either
    the definition shared by all instances or its first instance. Empty when
    no expression has been set."""
    size: int | None = Field(default=None, ge=1)
    """Number of instances: 1 for a scalar named expression. None when
    unknown."""
    parameters: tuple[str, ...] = ()
    """Names of the mutable parameters in its instances, sorted."""
    variables: tuple[str, ...] = ()
    """Names of the variables in its instances, sorted, including those inside the
    named expressions it uses."""
    expressions: tuple[str, ...] = ()
    """Names of the other named expressions its instances use, sorted, including
    those nested inside them; never its own name."""
    values: tuple[ExpressionValue, ...]
    """Its value at each instance, in the modeling language's order."""
    rule_source: str = ""
    """Source code of the rule that builds it. Empty when unavailable."""


class Solution(_Frozen):
    status: TerminationCondition
    objective_value: float | None = None
    """None if solving found no solution."""

    @property
    def is_infeasible(self) -> bool:
        return is_infeasible(self.status)


class ModelStructure(_Frozen):

    sets: tuple[ModelSet, ...] = ()
    indexed_sets: tuple[IndexedSet, ...] = ()
    aliases: tuple[SetAlias, ...] = ()
    parameters: tuple[Parameter, ...] = ()
    variables: tuple[Variable, ...] = ()
    constraints: tuple[Constraint, ...] = ()
    expressions: tuple[NamedExpression, ...] = ()
    objective: Objective
    solution: Solution
    problem_type: Literal["LP", "MIP", "other"]
    expression_form: ExpressionForm
    """How to read the `expression` of indexed constraints and expressions:
    "symbolic" if it is the definition shared by all instances; "first_instance"
    if it is the expression of its first instance."""
    unlisted_parameter_value: float | None
    """The value of an index that `Parameter.values` does not list: 0.0 if
    unlisted indexes are zero; None if they have no value."""

    @property
    def has_duals(self) -> bool:
        status = self.solution.status
        return (
            self.problem_type == "LP"
            and has_solution(status)
            and not stopped_by_limit(status)
        )

    @model_validator(mode="after")
    def _check(self) -> Self:
        set_names = {s.name for s in self.sets}
        for alias in self.aliases:
            if alias.alias_of not in set_names:
                raise ValueError(
                    f"The alias '{alias.name}' is of '{alias.alias_of}', "
                    "which is not a set of the model."
                )
        seen: set[str] = set()
        for component in (
            *self.sets,
            *self.indexed_sets,
            *self.aliases,
            *self.parameters,
            *self.variables,
            *self.constraints,
            *self.expressions,
            self.objective,
        ):
            if component.name in seen:
                raise ValueError(
                    f"Two components are named '{component.name}'; "
                    "component names must be unique."
                )
            seen.add(component.name)
        return self
