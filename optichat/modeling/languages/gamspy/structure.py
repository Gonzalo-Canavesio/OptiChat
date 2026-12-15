import math
from collections.abc import Iterable, Iterator
from numbers import Number
from typing import TYPE_CHECKING, Any, Literal

import gamspy as gp
from gamspy._algebra.condition import Condition
from gamspy._algebra.expression import _describe_graph_node
from gamspy._symbols.base import BaseSymbol
from gamspy._symbols.implicits.implicit_equation import ImplicitEquation
from gamspy._symbols.implicits.implicit_symbol import ImplicitSymbol

from optichat.modeling.core.structure import (
    Constraint,
    ConstraintValue,
    Index,
    ModelSet,
    ModelStructure,
    Objective,
    Parameter,
    ParameterValue,
    SetAlias,
    Solution,
    Variable,
    VariableValue,
)
from optichat.modeling.core.termination import (
    TerminationCondition,
    has_solution,
    stopped_by_limit,
)
from optichat.modeling.languages.gamspy.extractor import HELPER_PREFIX

if TYPE_CHECKING:
    from optichat.modeling.languages.gamspy.rates import ModelRates

_SENSES: dict[str, Literal["minimize", "maximize"]] = {
    "MIN": "minimize",
    "MAX": "maximize",
}
# Any other problem type (NLP, QCP, RMIP...) is "other".
_PROBLEM_TYPES: dict[gp.Problem, Literal["LP", "MIP"]] = {
    gp.Problem.LP: "LP",
    gp.Problem.MIP: "MIP",
}
_Sense = Literal["==", "<=", ">=", "nonbinding"]
_RELATIONS: dict[str, _Sense | None] = {
    "=e=": "==",
    "=l=": "<=",
    "=g=": ">=",
    "=n=": "nonbinding",
    "=x=": None,
    "=c=": None,
    "=b=": None,
}


def model_structure(
    model: gp.Model, termination_condition: TerminationCondition
) -> ModelStructure:
    """The structure of `model`, solved with `termination_condition`, with the
    marginals of an LP with a solution as its duals and reduced costs: GAMS gives
    them, for every solver, as the change of the objective per unit increase of
    an equation's bound or a variable's level, the convention of
    `ConstraintValue.dual`. With a solution of an LP or a MIP, also the rates of
    its equation instances and objective (see
    optichat.modeling.languages.gamspy.rates)."""
    # rates.py builds on this module's helpers
    from optichat.modeling.languages.gamspy.rates import model_rates

    container = model.container
    autogen = set(model._autogen_symbols)
    solved = has_solution(termination_condition)
    problem_type: Literal["LP", "MIP", "other"] = _PROBLEM_TYPES.get(
        model.problem, "other"
    )
    # A MIP's marginals are NaN, or those of a final fixed LP for some solvers;
    # a solve cut short by a limit has none, even with a solution
    has_duals = (
        solved and problem_type == "LP" and not stopped_by_limit(termination_condition)
    )
    variables = [
        v
        for v in container.getVariables()
        # OptiChat's own too (HELPER_PREFIX)
        if v.name not in autogen and not v.name.startswith(HELPER_PREFIX)
    ]
    parameters = [
        p for p in container.getParameters() if not p.name.startswith(HELPER_PREFIX)
    ]
    sets = tuple(_sets(container))
    aliases = tuple(_aliases(container))
    names = _Names(
        parameters={p.name for p in parameters},
        variables={v.name for v in variables},
        sets={s.name for s in (*sets, *aliases)},
    )
    rates = (
        model_rates(model, names.parameters)
        if solved and problem_type != "other"
        else None
    )
    return ModelStructure(
        sets=sets,
        aliases=aliases,
        parameters=tuple(_parameter(p) for p in parameters),
        variables=tuple(_variable(v, solved, has_duals) for v in variables),
        constraints=tuple(
            _constraints(model, autogen, names, solved, has_duals, rates)
        ),
        objective=_objective(model, names, rates),
        solution=Solution(
            status=termination_condition,
            objective_value=_number(model.objective_value) if solved else None,
        ),
        problem_type=problem_type,
        # An equation's definition is written over its sets, shared by every instance
        expression_form="symbolic",
        # GAMS stores no zeros, so an index not stored has the value 0
        unlisted_parameter_value=0.0,
    )


class _Names:
    """Names of the model's components a definition may use, by kind."""

    def __init__(
        self, parameters: set[str], variables: set[str], sets: set[str]
    ) -> None:
        self.parameters = parameters
        self.variables = variables
        self.sets = sets

    def split(
        self, used: set[str]
    ) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
        """(sets, parameters, variables) among `used`, each sorted."""
        return (
            tuple(sorted(used & self.sets)),
            tuple(sorted(used & self.parameters)),
            tuple(sorted(used & self.variables)),
        )


def _children(node: object) -> list[object]:
    """The child nodes of a node of a GAMSPy expression tree; [] for a leaf."""
    return [child for child, _ in _describe_graph_node(node)[2]]


def _walk(root: object) -> Iterator[object]:
    """Every node of the expression tree under `root`, symbols as leaves."""
    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        if node is None or isinstance(node, (str, Number, BaseSymbol)):
            continue
        if isinstance(node, ImplicitSymbol):
            # x(i): the symbol and the indices written, not its declared domain
            # Every ImplicitSymbol subclass sets `parent`; the base class does
            # not declare it
            stack.append(node.parent)  # type: ignore
            stack.extend(node.domain)
            continue
        stack.extend(_children(node))


def _tree_symbols(root: object) -> set[str]:
    """Names of the symbols written in the tree."""
    return {node.name for node in _walk(root) if isinstance(node, BaseSymbol)}


def _tree_relations(definition: gp.Expression) -> list[str]:
    """Relation operators in an equation's definition."""
    return [
        operator
        for node in _walk(definition.right)
        if isinstance(operator := getattr(node, "operator", None), str)
        and operator in _RELATIONS
    ]


def _sense(symbol: gp.Equation, definition: gp.Expression) -> _Sense | None:
    if str(symbol.type) == "nonbinding":
        # Whatever its definition shows: GAMSPy writes == as =n= but keeps <= and
        # >= as =l= and =g=, and the solver enforces none of them
        return "nonbinding"
    # GAMS allows one relation per equation; =x=, =c=, =b= give None
    relations = _tree_relations(definition)
    if len(set(relations)) != 1:
        return None
    return _RELATIONS.get(relations[0])


def _senses(symbol: gp.Equation, definition: gp.Expression) -> tuple[_Sense] | None:
    """The one relation of an equation as `Constraint.senses`, None if unknown."""
    sense = _sense(symbol, definition)
    return (sense,) if sense is not None else None


def _number(value: float | None) -> float | None:
    """The value as a float; None for GAMS's NA/undefined (NaN)."""
    if value is None or math.isnan(value):
        return None
    return float(value)


def _records(
    symbol: gp.Set | gp.Parameter | gp.Variable | gp.Equation,
) -> list[tuple[Index, tuple[Any, ...]]]:
    """(index labels, attribute values) of each record, in record order."""
    records = symbol.records
    if records is None or records.empty:
        return []
    dimension = symbol.dimension
    return [
        (tuple(str(label) for label in row[:dimension]), row[dimension:])
        for row in records.itertuples(index=False, name=None)
    ]


def _index_sets(symbol: gp.Parameter | gp.Variable | gp.Equation) -> tuple[str, ...]:
    return tuple(symbol.domain_names)


def _written_domain(definition: gp.Expression) -> list[object]:
    """Each position of the equation's left side as written in `definition`: a
    Set, an Alias or a fixed label (str), in declared order."""
    left = definition.left
    while isinstance(left, Condition):  # e(i) $ (...) ..
        left = left.conditioning_on
    if not isinstance(left, ImplicitEquation) or left.permutation is not None:
        raise TypeError(f"unexpected left side {type(left).__name__}")
    positions = list(left.domain)
    for position, label in left._scalar_domains:
        positions.insert(position, label)
    return positions


def _equation_index_sets(symbol: gp.Equation) -> tuple[str, ...]:
    """The sets or aliases the equation's definition is written over; the
    declared domain when it is scalar or never defined. Not the declared domain:
    GAMS lets an equation declared over (J, J) be defined over aliases
    (e(jp, js)) or over a subset of its declared set."""
    declared = _index_sets(symbol)
    definition = symbol._definition
    if not declared or definition is None:
        return declared
    positions = _written_domain(definition)
    if len(positions) != len(declared):
        raise ValueError(
            f"The definition of '{symbol.name}' has {len(positions)} index "
            f"positions; its declared domain has {len(declared)}."
        )
    names = []
    for position, declared_name in zip(positions, declared, strict=True):
        if isinstance(position, str):
            names.append(declared_name)  # a fixed label: keep the declared set
        elif isinstance(position, gp.Alias) and position.name.startswith(HELPER_PREFIX):
            # OptiChat's own alias (a linear constraint over one set twice):
            # the set it aliases
            names.append(position.alias_with.name)
        elif isinstance(position, (gp.Set, gp.Alias)):
            names.append(position.name)
        else:
            raise TypeError(
                f"Unexpected index {type(position).__name__} in the definition "
                f"of '{symbol.name}'."
            )
    return tuple(names)


def _sets(container: gp.Container) -> Iterable[ModelSet]:
    for symbol in container.getSets():
        if symbol.name.startswith(HELPER_PREFIX):
            continue  # OptiChat's, e.g. the instances a change left out
        domain = tuple(symbol.domain_names)
        yield ModelSet(
            name=symbol.name,
            doc=symbol.description or "",
            domain=domain if any(name != "*" for name in domain) else (),
            members=tuple(labels for labels, _ in _records(symbol)),
        )


def _aliases(container: gp.Container) -> Iterable[SetAlias]:
    for symbol in container.getAliases():
        if isinstance(symbol, gp.UniverseAlias) or symbol.name.startswith(
            HELPER_PREFIX
        ):
            continue  # OptiChat's, e.g. for a linear constraint over a set twice
        yield SetAlias(
            name=symbol.name,
            doc=symbol.description or "",
            # Always a Set: an alias of an alias points to the root set
            alias_of=symbol.alias_with.name,
        )


def _parameter(symbol: gp.Parameter) -> Parameter:
    records = _records(symbol)
    if symbol.dimension == 0 and not records:
        # A scalar at its default is stored without records
        records = [((), (symbol.toValue() or 0.0,))]
    return Parameter(
        name=symbol.name,
        doc=symbol.description or "",
        index_sets=_index_sets(symbol),
        values=tuple(
            ParameterValue(index=labels, value=_number(value))
            for labels, (value, *_) in records
        ),
        mutable=True,  # a GAMS parameter can always change without rebuilding
    )


def _bound(value: float | None) -> float | None:
    """A bound as a float; None when there is none (infinite or NaN)."""
    number = _number(value)
    return None if number is None or math.isinf(number) else number


def _marginal(value: float | None, has_duals: bool) -> float | None:
    """A marginal as a dual or reduced cost: None without duals or for NA, and
    0.0 for -0.0 (GAMS's EPS, a zero marginal of a basic-degenerate instance)."""
    number = _number(value) if has_duals else None
    return number + 0.0 if number is not None and math.isfinite(number) else None


def _variable(symbol: gp.Variable, has_solution: bool, has_duals: bool) -> Variable:
    records = _records(symbol)
    if symbol.dimension == 0 and not records:
        # A scalar without records (e.g. not solved) is at GAMS's default level, 0,
        # and has GAMS's default bounds for its type
        records = [((), (0.0, 0.0, symbol.lo.toValue(), symbol.up.toValue()))]
    values = []
    for labels, (level, marginal, lower, upper, *_) in records:
        lower, upper = _bound(lower), _bound(upper)
        values.append(
            VariableValue(
                index=labels,
                value=_number(level) if has_solution else None,
                lower=lower,
                upper=upper,
                # GAMSPy keeps no .fx flag: fixing sets lower == upper
                fixed=lower is not None and lower == upper,
                reduced_cost=_marginal(marginal, has_duals),
            )
        )
    return Variable(
        name=symbol.name,
        doc=symbol.description or "",
        index_sets=_index_sets(symbol),
        value_domains=(str(symbol.type),),
        values=tuple(values),
    )


def _constraint_values(
    symbol: gp.Equation,
    has_solution: bool,
    has_duals: bool,
    rates: "ModelRates | None",
) -> tuple[ConstraintValue, ...]:
    """Each generated instance of the equation: its level as the body, which
    GAMS computes with every constant moved to the bounds."""
    return tuple(
        ConstraintValue(
            index=labels,
            body=_number(level) if has_solution else None,
            lower=_bound(lower),
            upper=_bound(upper),
            dual=_marginal(marginal, has_duals),
            rates=None if rates is None else rates.of(symbol.name, labels),
        )
        for labels, (level, marginal, lower, upper, *_) in _records(symbol)
    )


def _constraints(
    model: gp.Model,
    autogen: set[str],
    names: _Names,
    has_solution: bool,
    has_duals: bool,
    rates: "ModelRates | None",
) -> Iterable[Constraint]:
    for symbol in model.equations:
        if symbol.name in autogen:
            continue
        # No records: GAMS generated no instance of it (an infeasible or unsolved
        # model, a $ condition that never holds), so the count is unknown. It is
        # kept, unlike Pyomo's skipped constraints, so an infeasible model keeps
        # its constraints.
        values = _constraint_values(symbol, has_solution, has_duals, rates)
        size = len(values) or None
        definition = symbol._definition
        if definition is None:  # gp.Model rejects an undefined equation
            raise ValueError(f"The equation '{symbol.name}' has no definition.")
        sets, parameters, variables = names.split(_tree_symbols(definition))
        yield Constraint(
            name=symbol.name,
            doc=symbol.description or "",
            index_sets=_equation_index_sets(symbol),
            expression=symbol.getDefinition(),
            size=size,
            senses=_senses(symbol, definition),
            sets=sets,
            parameters=parameters,
            variables=variables,
            values=values,
        )


def _objective(model: gp.Model, names: _Names, rates: "ModelRates | None") -> Objective:
    objective = model._objective
    if objective is None or model.sense.name not in _SENSES:
        raise ValueError(
            f"The GAMSPy model '{model.name}' has no objective; for now a model "
            "must minimize or maximize one."
        )
    if isinstance(objective, gp.Variable):
        expression = objective.name
        variable_doc = objective.description
    else:
        expression = objective.gamsRepr()
        variable_doc = ""
    _, parameters, variables = names.split(_tree_symbols(objective))
    return Objective(
        # Named after the model, whose name is unique in the container
        name=model.name,
        doc=model.description or variable_doc or "",
        sense=_SENSES[model.sense.name],
        expression=expression,
        parameters=parameters,
        variables=variables,
        rates=None if rates is None else rates.objective,
    )
