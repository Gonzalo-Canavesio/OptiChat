import inspect
import math
import textwrap
from collections.abc import Hashable, Iterable
from numbers import Integral, Real
from typing import Any, Literal

import pyomo.environ as pyo
from pyomo.core.base.component import Component, ComponentData
from pyomo.core.base.constraint import ConstraintData
from pyomo.core.base.expression import ExpressionData
from pyomo.core.base.indexed_component import IndexedComponent
from pyomo.core.base.objective import ObjectiveData
from pyomo.core.base.param import ParamData
from pyomo.core.base.set import SetProduct
from pyomo.core.base.var import VarData
from pyomo.core.expr.base import ExpressionBase
from pyomo.core.expr.numvalue import NumericValue, polynomial_degree
from pyomo.core.expr.visitor import (
    StreamBasedExpressionVisitor,
    identify_mutable_parameters,
    identify_variables,
)

from optichat.modeling.pyomo.rates import objective_rates, slack_rates
from optichat.modeling.structure import (
    Constraint,
    ConstraintSense,
    ConstraintValue,
    ExpressionValue,
    Index,
    IndexedSet,
    Label,
    ModelSet,
    ModelStructure,
    NamedExpression,
    Objective,
    Parameter,
    ParameterValue,
    SetMembers,
    Solution,
    Variable,
    VariableValue,
)
from optichat.modeling.termination import TerminationCondition, has_solution

AUXILIARY_PREFIX = "_optichat_"
"""The start of the names of the components that are OptiChat's, not the
model's, so the structure leaves them out: the block `_optichat_relax` a
relaxed constraint added before T10 of odd/tasks/modeler-repl-variants.md,
which the pickles of that version and of the versions made from it keep."""


def _own(name: str) -> bool:
    """Whether the component (or a component inside the block) named `name` is
    the model's own, not one OptiChat added."""
    return not name.startswith(AUXILIARY_PREFIX)


def model_structure(
    model: pyo.ConcreteModel, termination_condition: TerminationCondition
) -> ModelStructure:
    """The structure of `model`, solved with `termination_condition`, with the
    duals and reduced costs of its `dual` and `rc` suffixes (see `duals`) if it
    is an LP with a solution."""
    solved = has_solution(termination_condition)
    objective = _objective_data(model)
    problem_type = _problem_type(model, objective)
    # The names of duals.DUAL and duals.REDUCED_COST, which imports this module
    dual_suffix = model.component("dual")
    has_duals = solved and problem_type == "LP" and isinstance(dual_suffix, pyo.Suffix)
    rc_suffix = model.component("rc")
    duals = dual_suffix if has_duals else None
    reduced_costs = (
        rc_suffix if has_duals and isinstance(rc_suffix, pyo.Suffix) else None
    )
    return ModelStructure(
        sets=tuple(_sets(model)),
        indexed_sets=tuple(_indexed_sets(model)),
        parameters=tuple(_parameters(model)),
        variables=tuple(_variables(model, solved, reduced_costs)),
        constraints=tuple(_constraints(model, solved, duals)),
        expressions=tuple(_expressions(model, solved)),
        objective=_objective(objective, solved),
        solution=Solution(
            status=termination_condition,
            objective_value=_number(pyo.value(objective, exception=False))
            if solved
            else None,
        ),
        problem_type=problem_type,
        # Pyomo keeps no generic form of an indexed component, only its instances
        expression_form="first_instance",
        # An index a sparse Param does not list has no value
        unlisted_parameter_value=None,
    )


def is_lp(model: pyo.ConcreteModel) -> bool:
    """Whether `model` is an LP (see `_problem_type`); False if it has not
    exactly one active objective."""
    try:
        objective = _objective_data(model)
    except ValueError:
        return False
    return _problem_type(model, objective) == "LP"


def _is_linear(expression: NumericValue | float) -> bool:
    degree = polynomial_degree(expression)
    return degree is not None and degree <= 1


def _expression(objective: ObjectiveData) -> NumericValue | float:
    """The expression of `objective`, never None: Pyomo rejects an objective
    without one."""
    expression = objective.expr
    assert expression is not None
    return expression


def _problem_type(
    model: pyo.ConcreteModel, objective: ObjectiveData
) -> Literal["LP", "MIP", "other"]:
    """LP or MIP when the objective and every active constraint are linear;
    "other" otherwise (e.g. quadratic, nonlinear, or a degree that cannot be
    computed). MIP when an unfixed variable is integer or binary, or an active SOS
    constraint (a component apart from Constraint) needs branching."""
    if not _is_linear(_expression(objective)):
        return "other"
    for constraint in model.component_data_objects(pyo.Constraint, active=True):
        if not _is_linear(constraint.body):
            return "other"
    sos_constraints = model.component_data_objects(pyo.SOSConstraint, active=True)
    if next(sos_constraints, None) is not None:
        return "MIP"
    for var in model.component_data_objects(pyo.Var, active=True):
        if not var.fixed and (var.is_integer() or var.is_binary()):
            return "MIP"
    return "LP"


def _is_declared(component: Component) -> bool:
    """Whether the model declares `component` under its name, rather than Pyomo
    creating it implicitly (a product of sets, a range, a global set like Reals)."""
    block = component.parent_block()
    if block is None:
        return False
    return block.component(component.local_name) is component


def _set_names(pyomo_set: Component) -> tuple[str, ...]:
    """The name of `pyomo_set`, or of its factors if it is an implicit product."""
    if _is_declared(pyomo_set):
        return (pyomo_set.name,)
    if isinstance(pyomo_set, SetProduct):
        return tuple(
            f.name if _is_declared(f) else str(f)
            for f in pyomo_set.subsets(expand_all_set_operators=False)
        )
    return (str(pyomo_set),)


def _index_sets(component: IndexedComponent) -> tuple[str, ...]:
    # The index set of an indexed component is always a set component; only a
    # scalar one has a placeholder that is not.
    index_set = component.index_set()
    if not component.is_indexed() or not isinstance(index_set, Component):
        return ()
    return _set_names(index_set)


def _label(label: Any) -> Label:
    return label if isinstance(label, str | int | float) else str(label)


def _index(component: IndexedComponent, key: Hashable) -> Index:
    if not component.is_indexed():
        return ()
    keys = key if isinstance(key, tuple) else (key,)
    return tuple(_label(k) for k in keys)


def _member(member: Any) -> Index:
    """A set member as a tuple of labels: a 1-tuple for a one-dimensional member."""
    if isinstance(member, tuple):
        return tuple(_label(x) for x in member)
    return (_label(member),)


def _param_entry(param: ParamData) -> tuple[str, Index]:
    """The name of the component of `param` (`Parameter.name`) and its index
    (`ParameterValue.index`)."""
    component = param.parent_component()
    if component is None:  # never for a parameter in a built model
        return param.name, ()
    return component.name, _index(component, param.index())


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, Real) else None


def _bound(value: Any) -> float | None:
    """A finite bound as a float; None for no bound or an infinite one."""
    number = _number(value)
    return number if number is not None and math.isfinite(number) else None


def _reported(suffix: pyo.Suffix | None, component: ComponentData) -> float | None:
    """The finite value the solver reported in `suffix` for `component`; None if
    there is no suffix or no such value. -0.0 becomes 0.0."""
    if suffix is None:
        return None
    number = _number(suffix.get(component))
    return number + 0.0 if number is not None and math.isfinite(number) else None


def _doc(component: Component | None) -> str:
    return (component.doc or "") if component is not None else ""


def _family(component_data: ComponentData) -> str:
    """Name of the component an instance belongs to, e.g. 'b[1].x' for 'b[1].x[2]';
    the instance's own name if it belongs to none."""
    component = component_data.parent_component()
    return component.name if component is not None else component_data.name


def _built_from_declared(domain: Component) -> bool:
    """Whether `domain` is a declared set or a product of at least one."""
    return _is_declared(domain) or (
        isinstance(domain, SetProduct)
        and any(_is_declared(f) for f in domain.subsets(False))
    )


def _sets(model: pyo.ConcreteModel) -> Iterable[ModelSet]:
    for s in model.component_objects((pyo.Set, pyo.RangeSet), active=True):
        if not _is_declared(s) or s.is_indexed() or not _own(s.name):
            continue
        domain = getattr(s, "domain", None)
        domain_names = (
            _set_names(domain)
            if domain is not None and _built_from_declared(domain)
            else ()
        )
        members = tuple(_member(m) for m in s) if s.isfinite() else None
        yield ModelSet(name=s.name, doc=_doc(s), domain=domain_names, members=members)


def _indexed_sets(model: pyo.ConcreteModel) -> Iterable[IndexedSet]:
    for s in model.component_objects(pyo.Set, active=True):
        if not _is_declared(s) or not s.is_indexed() or not _own(s.name):
            continue
        yield IndexedSet(
            name=s.name,
            doc=_doc(s),
            index_sets=_index_sets(s),
            members=tuple(
                SetMembers(
                    index=_index(s, key),
                    members=tuple(_member(m) for m in data)
                    if data.isfinite()
                    else None,
                )
                for key, data in s.items()
            ),
        )


def _list_label(label: Any) -> Label | None:
    """`label` as one label of a list value, None if it is not one."""
    if isinstance(label, str | int | float):
        return label
    if isinstance(label, Integral):
        return int(label)
    if isinstance(label, Real):
        return float(label)
    return None


def _labels(values: Iterable[Any]) -> tuple[Label, ...] | None:
    """`values` as a tuple of labels, None if any of them is not a label."""
    labels: list[Label] = []
    for value in values:
        label = _list_label(value)
        if label is None:
            return None
        labels.append(label)
    return tuple(labels)


def _parameter_value(value: Any) -> Label | tuple[Label, ...] | None:
    """A parameter value as a number, a text, or a tuple of labels; None for no
    value or any other kind of value (a dict, an object, nested lists)."""
    if isinstance(value, str):
        return value
    number = _number(value)
    if number is not None:
        return number
    if isinstance(value, list | tuple):
        return _labels(value)
    if isinstance(value, set | frozenset):
        return _labels(sorted(value, key=str))
    if callable(getattr(value, "isordered", None)):  # a Pyomo set
        try:
            members = list(value) if value.isordered() else sorted(value, key=str)
        except Exception:  # an infinite set cannot be listed
            return None
        return _labels(members)
    return None


def _raw_parameter_value(param: pyo.Param, key: Hashable) -> Any:
    """The value of `param` at `key`, None if it has none."""
    try:
        data = param[key]
        if callable(getattr(data, "is_parameter_type", None)):
            return pyo.value(data, exception=False)
        return data  # Pyomo gives the stored value of an immutable indexed Param
    except ValueError:  # an immutable parameter without a value
        return None


def _parameters(model: pyo.ConcreteModel) -> Iterable[Parameter]:
    for param in model.component_objects(pyo.Param, active=True):
        if not _own(param.name):
            continue
        values = []
        if param.is_indexed():
            # `keys()` lists, in the index set's order, the indexes that have a
            # value or take the `default`, not every index of the index set; and
            # unlike `param[key]` on a mutable Param, it adds no valueless instance.
            # A mutable Param may still hold one (e.g. a rule read `p[k]`), so
            # indexes whose value is None are skipped too.
            for key in param.keys():
                raw = _raw_parameter_value(param, key)
                if raw is not None:
                    values.append(
                        ParameterValue(
                            index=_index(param, key), value=_parameter_value(raw)
                        )
                    )
        else:
            # A scalar Param is listed even without a value: the component exists.
            value = _parameter_value(_raw_parameter_value(param, None))
            values.append(ParameterValue(index=(), value=value))
        yield Parameter(
            name=param.name,
            doc=_doc(param),
            index_sets=_index_sets(param),
            values=tuple(values),
            mutable=param.mutable,
        )


def _value_domains(instances: Iterable[VarData]) -> tuple[str, ...] | None:
    """The distinct domain names of `instances`, in the order they first appear;
    None if there are no instances or the domain of any of them is unknown."""
    names: dict[str, None] = {}  # a dict keeps the insertion order
    for data in instances:
        if data.domain is None:
            return None
        names[data.domain.name] = None
    return tuple(names) or None


def _variables(
    model: pyo.ConcreteModel, has_solution: bool, reduced_costs: pyo.Suffix | None
) -> Iterable[Variable]:
    for var in model.component_objects(pyo.Var, active=True):
        if not _own(var.name):
            continue
        instances = list(var.items())
        yield Variable(
            name=var.name,
            doc=_doc(var),
            index_sets=_index_sets(var),
            value_domains=_value_domains(data for _, data in instances),
            values=tuple(
                VariableValue(
                    index=_index(var, key),
                    value=_number(data.value) if has_solution else None,
                    lower=_bound(data.lb),
                    upper=_bound(data.ub),
                    fixed=data.fixed,
                    reduced_cost=_reported(reduced_costs, data),
                )
                for key, data in instances
            ),
        )


def _named_expressions(
    expression: ExpressionBase | NumericValue | float,
) -> list[ExpressionData]:
    """The named expressions (Expression instances) in `expression`, including
    those nested inside another one, as `identify_variables` descends into them.
    Pyomo's `identify_components` matches exact classes, so it would need every
    ExpressionData subclass (ScalarExpression...) listed. An objective is a named
    expression too in Pyomo, but not an ExpressionData, so it is never found."""
    found: list[ExpressionData] = []

    def exit_node(node: object, data: object) -> None:
        if isinstance(node, ExpressionData):
            found.append(node)

    StreamBasedExpressionVisitor(exitNode=exit_node).walk_expression(expression)
    return found


def _used(
    expressions: Iterable[ExpressionBase | NumericValue | float],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Sorted names of the mutable parameters, variables and named expressions in
    `expressions`, but OptiChat's own (AUXILIARY_PREFIX)."""
    parameters: set[str] = set()
    variables: set[str] = set()
    named: set[str] = set()
    for expression in expressions:
        parameters.update(_family(p) for p in identify_mutable_parameters(expression))
        variables.update(_family(v) for v in identify_variables(expression))
        named.update(_family(e) for e in _named_expressions(expression))

    def own(names: set[str]) -> tuple[str, ...]:
        return tuple(sorted(name for name in names if _own(name)))

    return own(parameters), own(variables), own(named)


def _rule_source(component: pyo.Constraint | pyo.Expression) -> str:
    """Source of the function `component` is built by, "" if it cannot be read."""
    try:
        # An Expression has no public `rule` attribute, only Pyomo's `_rule`.
        function = getattr(component._rule, "_fcn", None)
        if function is None or function.__name__ == "<lambda>":
            return ""
        return textwrap.dedent(inspect.getsource(function))
    except Exception:
        return ""


def _sense(constraint: ConstraintData) -> Literal["==", "<=", ">=", "range"] | None:
    """The relation of a constraint instance."""
    if constraint.equality:
        return "=="
    if constraint.has_lb() and constraint.has_ub():
        return "range"
    if constraint.has_ub():
        return "<="
    if constraint.has_lb():
        return ">="
    return None


def _senses(instances: Iterable[ConstraintData]) -> tuple[ConstraintSense, ...] | None:
    """The distinct relations of `instances`, in the order they first appear; None
    if the relation of any of them is unknown."""
    senses: dict[ConstraintSense, None] = {}  # a dict keeps the insertion order
    for instance in instances:
        sense = _sense(instance)
        if sense is None:
            return None
        senses[sense] = None
    return tuple(senses)


def _constraint_value(
    constraint: IndexedComponent,
    key: Hashable,
    data: ConstraintData,
    has_solution: bool,
    duals: pyo.Suffix | None,
) -> ConstraintValue:
    return ConstraintValue(
        index=_index(constraint, key),
        body=_number(pyo.value(data.body, exception=False)) if has_solution else None,
        lower=_bound(data.lb),
        upper=_bound(data.ub),
        dual=_reported(duals, data),
        # with the variables at their solution values
        rates=slack_rates(data, _param_entry) if has_solution else None,
    )


def _constraints(
    model: pyo.ConcreteModel, has_solution: bool, duals: pyo.Suffix | None
) -> Iterable[Constraint]:
    for constraint in model.component_objects(pyo.Constraint, active=True):
        if not _own(constraint.name):
            continue
        items = [(key, c) for key, c in constraint.items() if c.active]
        instances = [c for _, c in items]
        if not instances:  # every instance skipped or deactivated
            continue
        parameters, variables, expressions = _used(c.expr for c in instances)
        yield Constraint(
            name=constraint.name,
            doc=_doc(constraint),
            index_sets=_index_sets(constraint),
            expression=str(instances[0].expr),
            size=len(instances),
            senses=_senses(instances),
            sets=None,  # unknown: the rule's loops leave no trace in the instances
            parameters=parameters,
            variables=variables,
            expressions=expressions,
            rule_source=_rule_source(constraint),
            values=tuple(
                _constraint_value(constraint, key, data, has_solution, duals)
                for key, data in items
            ),
        )


def _expressions(
    model: pyo.ConcreteModel, has_solution: bool
) -> Iterable[NamedExpression]:
    # Pyomo's Expression cannot be deactivated, so `active=True` keeps them all
    # except those in a deactivated block.
    for component in model.component_objects(pyo.Expression, active=True):
        if not _own(component.name):
            continue
        instances: list[tuple[Hashable, ExpressionData]] = list(component.items())
        # An Expression declared without one (to be set later) has instances whose
        # `expr` is None: they are listed, with an empty expression and no value,
        # rather than Pyomo's "None".
        defined = [data.expr for _, data in instances if data.expr is not None]
        parameters, variables, expressions = _used(defined)
        first = instances[0][1].expr if instances else None
        yield NamedExpression(
            name=component.name,
            doc=_doc(component),
            index_sets=_index_sets(component),
            expression="" if first is None else str(first),
            size=len(instances) or None,
            parameters=parameters,
            variables=variables,
            # its own `expr`, not itself, so it does not list its own name
            expressions=expressions,
            values=tuple(
                ExpressionValue(
                    index=_index(component, key),
                    value=_number(pyo.value(data, exception=False))
                    if has_solution
                    else None,
                )
                for key, data in instances
            ),
            rule_source=_rule_source(component),
        )


def _objective_data(model: pyo.ConcreteModel) -> ObjectiveData:
    objectives = list(model.component_data_objects(pyo.Objective, active=True))
    if len(objectives) != 1:
        raise ValueError(
            f"The model has {len(objectives)} active objectives; "
            "it must have exactly one."
        )
    return objectives[0]


def _objective(objective: ObjectiveData, has_solution: bool) -> Objective:
    """`objective`, with its rates (with the variables at their solution values)
    if the model has a solution."""
    expression = _expression(objective)
    parameters, variables, expressions = _used((expression,))
    return Objective(
        name=objective.name,
        doc=_doc(objective.parent_component()),
        sense="minimize" if objective.sense == pyo.minimize else "maximize",
        expression=str(expression),
        parameters=parameters,
        variables=variables,
        expressions=expressions,
        rates=objective_rates(expression, _param_entry) if has_solution else None,
    )
