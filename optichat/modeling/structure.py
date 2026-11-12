from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from optichat.modeling.termination import (
    TerminationCondition,
    has_solution,
    is_infeasible,
)

Label = str | int | float
"""One member of a set, or one position of an index."""
Index = tuple[Label, ...]
"""Where a value of an indexed component is: one label per index set, () if the
component is scalar."""
ConstraintSense = Literal["==", "<=", ">=", "range", "nonbinding"]
"""The relation of a constraint instance."""
ExpressionForm = Literal["symbolic", "first_instance"]
"""How to read the `expression` of an indexed constraint or named expression (see
`ModelStructure.expression_form`)."""


def _distinct[T](values: tuple[T, ...] | None, what: str) -> tuple[T, ...] | None:
    """`values`, unchanged; an error if one of them is repeated."""
    if values is not None and len(set(values)) != len(values):
        raise ValueError(f"Repeated {what} in {values}")
    return values


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _Component(_Frozen):
    name: str = Field(min_length=1)
    """Exact name in the model, which agents use to look the component up."""
    doc: str = ""
    """Its documentation in the model, if it has any."""


class _IndexedComponent(_Component):
    index_sets: tuple[str, ...] = ()
    """Names of the sets or set aliases it is indexed by, in order; () if it is
    scalar. For a GAMS equation, the sets or aliases the definition is written
    over (e.g. ("jp", "js") for one declared over (J, J)); a position written as a
    fixed label keeps its declared set. A name may also be one the model does not
    declare as a set, such as
    GAMS's universal set "*" or a set Pyomo builds implicitly (a range, a product
    of sets), so these names are not checked against `ModelStructure.sets`."""


class ModelSet(_Component):
    domain: tuple[str, ...] = ()
    """Sets its members come from, one per position (e.g. the superset of a subset,
    or ("plants", "markets") for a set of routes); () if it is not declared over
    other sets."""
    members: tuple[Index, ...] | None
    """Its members, one tuple each (a 1-tuple for a one-dimensional member); None
    if it is infinite (e.g. a Pyomo RangeSet without an upper bound), so they
    cannot be listed. () is an empty set. GAMS sets are always finite."""


class SetMembers(_Frozen):
    """The members of an indexed set at one index."""

    index: Index
    members: tuple[Index, ...] | None
    """Its members at `index`, as in `ModelSet.members`: None if they are infinite,
    () if there are none."""


class IndexedSet(_IndexedComponent):
    """A set whose members depend on an index (a Pyomo indexed Set, e.g. the inputs
    of each plant). GAMS has none: it writes the same data as a multi-dimensional
    set (a `ModelSet`)."""

    members: tuple[SetMembers, ...]
    """Its members at each index, in the modeling language's order."""


class SetAlias(_Component):
    """Another name for a set, which GAMS uses to index a component twice by the same
    set (e.g. dist(i, j) with j an alias of i). Pyomo has no aliases: it repeats the
    set instead. An alias has no members of its own: they are those of `alias_of`."""

    alias_of: str
    """Name of the set it is another name for."""


class ParameterValue(_Frozen):
    index: Index
    value: Label | tuple[Label, ...] | None
    """A number, a text label, or a list of labels (e.g. a Pyomo Param holding the
    vehicles of each request). None when the component exists but has no value (a
    scalar parameter without one), or when its value is not a number, a text or a
    list of labels (a dict, an object). An index of an indexed parameter without a
    value is not listed at all (see `Parameter.values` and
    `ModelStructure.unlisted_parameter_value`). A number is always a
    float, also when the model wrote an int: GAMS stores every number as a float,
    and the extractions convert them too. The labels of a list keep their type
    (an int label stays an int), and a numeric text stays a text."""


class Parameter(_IndexedComponent):
    values: tuple[ParameterValue, ...]
    """Its values, in the modeling language's order, which may leave out indexes:
    the value of an index left out is `ModelStructure.unlisted_parameter_value`.
    A scalar parameter always has exactly one value, None if it has none."""
    mutable: bool = True
    """Whether its value can change in the built model without rebuilding it.
    Always True in GAMS. In Pyomo, True only for a Param declared `mutable=True`:
    an immutable Param is replaced by its value when the model is built, so
    constraint and objective expressions show the number and their `parameters`
    do not list it."""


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
    """Whether it is fixed at this index (Pyomo's `fix`, GAMS's `.fx`), so the
    solver cannot change its value."""
    reduced_cost: float | None = None
    """How much the objective changes per unit increase of its value, from the
    solver, in every language and solver alike; None unless
    `ModelStructure.has_duals`, or when the solver reported none for this instance
    (e.g. a variable no constraint or objective uses). Like a dual, it holds
    only for small changes, and in a degenerate LP another solver may report
    another one."""


class Variable(_IndexedComponent):
    value_domains: tuple[str, ...] | None = Field(default=None, min_length=1)
    """Its distinct domains, the values it can take (e.g. "NonNegativeReals",
    "binary"), as the modeling language names them, in the order its instances
    first show them. A GAMS variable has one type, shared by every instance; a
    Pyomo variable can have a different domain per index. None when unknown, e.g.
    an indexed variable without instances. Never empty and never repeats a
    domain."""
    values: tuple[VariableValue, ...]

    @field_validator("value_domains")
    @classmethod
    def _distinct_value_domains(
        cls, domains: tuple[str, ...] | None
    ) -> tuple[str, ...] | None:
        return _distinct(domains, "value domain")


class ParameterRate(_Frozen):
    """How fast a quantity changes per unit increase of one parameter entry, at the
    solution, with the variables kept at their solution values."""

    parameter: str
    """Name of the parameter (a mutable one in Pyomo)."""
    index: Index
    """The parameter's entry; () for a scalar parameter."""
    rate: float
    linear: bool = True
    """Whether the quantity is linear in this entry, so the rate holds for any
    change of it; False when the entry appears nonlinearly (e.g. squared, or in a
    division), so the rate holds only for small changes."""


class SlackRate(_Frozen):
    """How fast the slacks of a constraint instance change per unit increase of one
    parameter entry, at the solution, with the variables kept at their solution
    values. Slacks, not the body or the bounds, because each language moves
    constants between them its own way (see `ConstraintValue.body`)."""

    parameter: str
    """Name of the parameter (a mutable one in Pyomo)."""
    index: Index
    """The parameter's entry; () for a scalar parameter."""
    lower: float | None
    """Rate of the lower slack, `body - lower`; None if the instance has no lower
    bound."""
    upper: float | None
    """Rate of the upper slack, `upper - body`; None if the instance has no upper
    bound."""
    linear: bool = True
    """As `ParameterRate.linear`."""


class ConstraintValue(_Frozen):
    """One instance of a constraint at the solution."""

    index: Index
    body: float | None
    """The value of its body (the side with the variables) at the solution; None
    if the model has no solution. Each language moves constants between the body
    and the bounds its own way (GAMS moves every constant to the bounds), so only
    `body - lower` and `upper - body`, its slacks, mean the same in every
    language."""
    lower: float | None = None
    """Its lower bound, written as the language normalizes it; None if it has
    none (an infinite bound is none). Equal to `upper` for an equality."""
    upper: float | None = None
    """Its upper bound, as `lower`; None if it has none."""
    dual: float | None = None
    """How much the objective changes per unit increase of the bound that holds
    it (the active one, for a range), from the solver, in every language and
    solver alike: 0 when no bound holds it. None unless
    `ModelStructure.has_duals`, or
    when the solver reported none for this instance. It holds only for small
    changes, and in a degenerate LP another solver may report another one."""
    rates: tuple[SlackRate, ...] | None = None
    """How its slacks change with each parameter entry it depends on, one per
    entry with a nonzero rate, in no particular order; () if it depends on none.
    None if they were not computed: the model has no solution, or the instance
    has an expression the differentiation does not support (e.g. a Pyomo
    Expr_if)."""


class Constraint(_IndexedComponent):
    """A relation the solution must satisfy: a Pyomo Constraint or a GAMS equation."""

    expression: str
    """Symbolic expression with its relation (e.g. "x <= c", "x =l= c", or a Pyomo
    ranged "lb <= x <= ub"). For an indexed constraint, either the symbolic
    definition shared by every instance or its first instance, as an example, as
    `ModelStructure.expression_form` says."""
    size: int | None = Field(default=None, ge=1)
    """Number of instances: 1 for a scalar constraint. It can be fewer than the
    combinations of its index sets, for a constraint defined only where a condition
    holds (a GAMS $ condition, Pyomo's Constraint.Skip). None when the number of
    instances is unknown, e.g. GAMS generated no instances because the solver
    stopped before (an infeasible model) or the model was not solved."""
    senses: tuple[ConstraintSense, ...] | None = Field(default=None, min_length=1)
    """Its distinct relations, in the order its instances first show them: "==",
    "<=", ">=", or "range" for a Pyomo lb <= body <= ub. A GAMS equation has one,
    shared by every instance; a Pyomo constraint can have several, e.g. a
    ConstraintList or a rule that returns a different relation for some indexes.
    "nonbinding" is a GAMS =n= equation: kept because the model defines it (e.g.
    to compute a value) but not enforced by the solver. None when unknown, e.g.
    the other GAMS relations (=x= external, =c= cone, =b= boolean), which only
    appear outside LP/MIP. Never empty and never repeats a relation."""
    sets: tuple[str, ...] | None = None
    """Names of the sets and set aliases its definition uses, including those used
    only in conditions (a GAMS $ condition); () means it uses none. None means
    unknown, as in Pyomo, whose instances have their indexes already resolved and
    whose rule loops leave no trace in the expression."""
    parameters: tuple[str, ...] = ()
    """Names of the parameters in the expression."""
    variables: tuple[str, ...] = ()
    """Names of the variables in the expression."""
    expressions: tuple[str, ...] = ()
    """Names of the named expressions (see `NamedExpression`) in the expression,
    sorted, including those nested inside another one. () in GAMS, which has
    none."""
    rule_source: str = ""
    """Source of the Pyomo rule that builds the constraint, when it can be obtained;
    empty otherwise (lambdas, ConstraintList, constraints built in a loop, GAMS)."""
    values: tuple[ConstraintValue, ...]
    """Its instances at the solution, one per instance in the modeling language's
    order, so as many as `size`; () when `size` is None."""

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
    """What is minimized or maximized. A GAMS model often optimizes a variable, so
    this is just its name and an equation in `constraints` defines it. A Pyomo
    objective that is exactly a named expression is just its name too, and
    `ModelStructure.expressions` defines it."""
    parameters: tuple[str, ...] = ()
    variables: tuple[str, ...] = ()
    expressions: tuple[str, ...] = ()
    """Names of the named expressions it uses, as in `Constraint.expressions`."""
    rates: tuple[ParameterRate, ...] | None = None
    """How its value changes with each parameter entry it depends on, one per entry
    with a nonzero rate, in no particular order; () if it depends on none. None
    if they were not computed, as in `ConstraintValue.rates`. A GAMS model that
    optimizes a variable defined by an equation depends on no parameter here:
    the equation's `rates` hold them."""


class ExpressionValue(_Frozen):
    index: Index
    value: float | None
    """Its value in the solution, None if the model has no solution or the
    instance has no expression."""


class NamedExpression(_IndexedComponent):
    """A named expression (a Pyomo Expression): a quantity the model defines once
    and uses in constraints or the objective, e.g. total cost. GAMS has none."""

    expression: str
    """Its symbolic expression, without a relation (e.g. "cost[a]*x[a] +
    cost[b]*x[b]"); for an indexed one, the symbolic definition or its first
    instance, as `ModelStructure.expression_form` says. Empty when the expression
    shown has none yet (an Expression declared without one, to be set later)."""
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
    """Source of the Pyomo rule that builds it, when it can be obtained; empty
    otherwise (lambdas, an `expr=` expression)."""


class Solution(_Frozen):
    status: TerminationCondition
    objective_value: float | None = None
    """None if solving found no solution."""

    @property
    def is_infeasible(self) -> bool:
        """Whether the solver found the model infeasible (or could not tell it from
        unbounded)."""
        return is_infeasible(self.status)


class ModelStructure(_Frozen):
    """The model's components and the solution the solver found."""

    sets: tuple[ModelSet, ...] = ()
    indexed_sets: tuple[IndexedSet, ...] = ()
    aliases: tuple[SetAlias, ...] = ()
    parameters: tuple[Parameter, ...] = ()
    variables: tuple[Variable, ...] = ()
    constraints: tuple[Constraint, ...] = ()
    expressions: tuple[NamedExpression, ...] = ()
    """Its named expressions; () in GAMS, which has none."""
    objective: Objective
    solution: Solution
    problem_type: Literal["LP", "MIP", "other"]
    """LP or MIP, the problems OptiChat analyzes; "other" for any model that is
    neither (nonlinear, quadratic, MCP, CNS...)."""
    expression_form: ExpressionForm
    """How to read the `expression` of an indexed constraint or named expression,
    which depends on the modeling language: "symbolic" if it is the definition
    shared by every instance, written over the names of its sets (GAMSPy);
    "first_instance" if it is the expression of its first instance, an example,
    because the language keeps no generic form (Pyomo). Each language's
    extraction must set it."""
    unlisted_parameter_value: float | None
    """The value of an index of an indexed parameter that `Parameter.values` does
    not list, which depends on the modeling language: 0.0 in GAMSPy, which stores
    no zeros; None in Pyomo, where an index not listed has no value (a sparse
    Param without `default`; with a `default`, every index is listed). Each
    language's extraction must set it."""

    @property
    def has_duals(self) -> bool:
        """Whether the constraint instances have their duals and the variable
        instances their reduced costs: for an LP with a solution, since every
        solver OptiChat offers gives them. False for a MIP, where duals do not
        apply."""
        return self.problem_type == "LP" and has_solution(self.solution.status)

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
