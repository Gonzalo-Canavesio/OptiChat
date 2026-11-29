"""What the infeasibility diagnosis needs from GAMSPy: the elastic model of a loaded
model and its Gurobi IIS (see optichat.modeling.diagnosis).

Both solve new models in the loaded model's container, and GAMSPy loads every
symbol of a solved model back into the container whatever `load_symbols` says.
So the records of the loaded model's variables and equations are saved before and
put back after every solve: the loaded `gp.Model`, its equations and its
variables stay as they were.
"""

import io
import math
import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import reduce
from typing import Any, cast

import gamspy as gp
from gamspy._algebra.condition import Condition
from gamspy._types import OperableType

from optichat.modeling.diagnosis import (
    ElasticSolution,
    IisMember,
    ViolationKey,
    ViolationSide,
)
from optichat.modeling.gamspy.extractor import HELPER_PREFIX
from optichat.modeling.gamspy.solver import solver_name, to_termination_condition
from optichat.modeling.gamspy.structure import _written_domain
from optichat.modeling.solvers import Solver
from optichat.modeling.structure import Index
from optichat.modeling.termination import TerminationCondition, has_solution

_RELAXED_SIDES: dict[str, tuple[ViolationSide, ...]] = {
    "=e=": ("lower", "upper"),
    "=l=": ("upper",),
    "=g=": ("lower",),
}
"""The sides of each relation an elastic model relaxes; any other relation (=n=,
=x=, =c=, =b=) is kept as it is."""

_Position = Any
"""One index position of an equation's definition: a Set, an Alias or a fixed
label (str)."""


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _unique_prefix(container: gp.Container, base: str) -> str:
    """`base`, or `base` with a number, such that no symbol of the container
    starts with it."""
    names = [name.casefold() for name in container.listSymbols()]
    prefix, number = base, 1
    while any(name.startswith(prefix.casefold()) for name in names):
        number += 1
        prefix = f"{base}{number}"
    return prefix


@contextmanager
def _records_kept(symbols: Sequence[gp.Variable | gp.Equation]) -> Iterator[None]:
    """Put back the records of `symbols` after the block, which may solve models
    that use them."""
    saved = [
        (symbol, None if symbol.records is None else symbol.records.copy())
        for symbol in symbols
    ]
    try:
        yield
    finally:
        for symbol, records in saved:
            symbol.setRecords(records)


def _loaded_symbols(model: gp.Model) -> list[gp.Variable | gp.Equation]:
    """The symbols a solve of a model built on `model`'s symbols may change."""
    return [*model.container.getVariables(), *model.equations]


def _solve(
    model: gp.Model,
    solver: Solver,
    time_limit: float,
    solver_options: dict[str, Any] | None = None,
    output: io.StringIO | None = None,
) -> TerminationCondition:
    """Solve like gamspy.solver.solve_gamspy_model, but also with solver options
    and a log; RuntimeError if the solver can't be used or fails."""
    model.solve(
        solver=solver_name(solver),
        options=gp.Options(time_limit=max(time_limit, 0.01)),
        solver_options=solver_options,
        output=output,
    )
    if (
        model.status == gp.ModelStatus.LicenseError
        or model.solve_status == gp.SolveStatus.LicenseError
    ):
        raise RuntimeError(f"The solver '{solver.display_name}' is not licensed.")
    termination = to_termination_condition(model.status, model.solve_status)
    if termination == "unknown":
        raise RuntimeError(
            f"The solver '{solver.display_name}' failed ({model.solve_status.name})."
        )
    return termination


def _labels(index: Index) -> tuple[str, ...]:
    return tuple(str(label) for label in index)


# ---------------------------------------------------------------------------
# Elastic model
# ---------------------------------------------------------------------------


@dataclass
class _Slack:
    """The slack of one side of one equation, over the equation's domain."""

    constraint: str
    side: ViolationSide
    positions: list[_Position]
    """Where the slack is indexed in the elastic equation: its written domain."""
    variable: gp.Variable
    weight: gp.Parameter
    upper: gp.Parameter
    """The slack's upper bound: +inf for a key in the weights, 0 (fixed) otherwise."""
    indexes: tuple[Index | None, ...]
    """The equation's generated instances."""

    def at(self, symbol: gp.Variable | gp.Parameter) -> Any:
        return symbol[*self.positions] if self.positions else symbol

    def levels(self) -> dict[Index | None, float]:
        records = self.variable.records
        if records is None or records.empty:
            return {}
        if self.variable.dimension == 0:
            return {None: float(records["level"].iloc[0])}
        dimension = self.variable.dimension
        return {
            tuple(str(label) for label in row[:dimension]): float(row[dimension])
            for row in records.itertuples(index=False, name=None)
        }


def definition_conditions(definition: gp.Expression) -> list[Any]:
    """The $ conditions on the left side of an equation's definition."""
    conditions = []
    left = definition.left
    while isinstance(left, Condition):
        conditions.append(left.condition)
        left = left.conditioning_on
    return conditions


def _objective_definition(model: gp.Model) -> gp.Equation | None:
    """The scalar =e= equation defining the model's objective variable, if the
    objective is a variable defined by one (z =e= ... or ... =e= z)."""
    objective = model._objective
    if not isinstance(objective, gp.Variable):
        return None
    for equation in model.equations:
        definition = equation._definition
        if equation.dimension or definition is None:
            continue
        right = definition.right
        # Only an Expression has an operator: a relation is one
        if not isinstance(right, gp.Expression) or right.operator != "=e=":
            continue
        for side in (right.left, right.right):
            symbol = getattr(side, "parent", side)
            if isinstance(symbol, gp.Variable) and symbol.name == objective.name:
                return equation
    return None


def _relaxable(model: gp.Model) -> list[gp.Equation]:
    """The equations of the model that are constraints (as in its structure:
    not autogenerated, not the objective's definition) with a relaxable
    relation."""
    autogen = set(model._autogen_symbols)
    objective = _objective_definition(model)
    relaxable = []
    for equation in model.equations:
        if equation.name in autogen or equation is objective:
            continue
        if str(equation.type) == "nonbinding":
            continue
        definition = equation._definition
        if definition is None:
            continue
        if isinstance(definition.right, str):
            # A deserialized model keeps its definitions only as text; skipping
            # them would report a bounds conflict that does not exist
            raise ValueError(
                f"The definition of '{equation.name}' is only available as text "
                "(a restored model?), so it cannot be relaxed."
            )
        if getattr(definition.right, "operator", None) in _RELAXED_SIDES:
            relaxable.append(equation)
    return relaxable


def equation_definition(equation: gp.Equation) -> gp.Expression:
    """The definition of an equation of a model (gp.Model rejects an undefined
    one)."""
    definition = equation._definition
    if definition is None:
        raise ValueError(f"The equation '{equation.name}' has no definition.")
    return definition


def equation_relation(equation: gp.Equation) -> gp.Expression:
    """The relation (lhs =e=/=l=/=g= rhs) of a relaxable equation's definition."""
    relation = equation_definition(equation).right
    if not isinstance(relation, gp.Expression):
        raise TypeError(
            f"The definition of '{equation.name}' has no relation "
            f"({type(relation).__name__})."
        )
    return relation


def equation_positions(equation: gp.Equation) -> list[_Position]:
    if not equation.dimension:
        return []
    positions = _written_domain(equation_definition(equation))
    if len(positions) != equation.dimension:
        raise ValueError(
            f"The definition of '{equation.name}' has {len(positions)} index "
            f"positions; its declared domain has {equation.dimension}."
        )
    return positions


def _instances(
    container: gp.Container,
    name: str,
    equation: gp.Equation,
    positions: list[_Position],
    condition: Any,
) -> tuple[Index | None, ...]:
    """The instances of `equation` GAMS generates: its written domain where its
    $ conditions hold."""
    if not positions:
        flag = gp.Parameter(container, name)
        flag[...] = 1 if condition is None else gp.Number(1).where[condition]
        return (None,) if flag.toValue() else ()
    instances = gp.Set(container, name, domain=equation.domain)
    if condition is None:
        instances[*positions] = True
    else:
        instances[*positions].where[condition] = True
    records = instances.records
    if records is None or records.empty:
        return ()
    dimension = equation.dimension
    return tuple(
        tuple(str(label) for label in row[:dimension])
        for row in records.itertuples(index=False, name=None)
    )


class GamspyElasticModel:
    """An elastic model of a loaded GAMSPy model, in its container
    (diagnosis.ElasticModel)."""

    def __init__(self, model: gp.Model, solver: Solver) -> None:
        container = model.container
        self._solver = solver
        self._kept = _loaded_symbols(model)
        prefix = _unique_prefix(container, f"{HELPER_PREFIX}elastic")
        relaxable = _relaxable(model)
        self._slacks: list[_Slack] = []
        relaxed_equations = []
        keys: list[ViolationKey] = []
        for number, equation in enumerate(relaxable):
            definition = equation_definition(equation)
            relation = equation_relation(equation)
            positions = equation_positions(equation)
            conditions = definition_conditions(definition)
            condition = reduce(lambda a, b: a & b, conditions) if conditions else None
            indexes = _instances(
                container, f"{prefix}_i{number}", equation, positions, condition
            )
            sides = _RELAXED_SIDES[relation.operator]
            slacks = {
                side: self._slack(
                    container,
                    f"{prefix}_{side[0]}{number}",
                    equation,
                    side,
                    positions,
                    indexes,
                )
                for side in sides
            }
            self._slacks.extend(slacks.values())
            expression = relaxed_relation(
                relation,
                slacks["lower"].at(slacks["lower"].variable)
                if "lower" in slacks
                else None,
                slacks["upper"].at(slacks["upper"].variable)
                if "upper" in slacks
                else None,
            )
            elastic = gp.Equation(
                container,
                f"{prefix}_e{number}",
                domain=equation.domain,
                description=f"Elastic copy of {equation.name}",
            )
            assign_equation(elastic, positions, condition, expression)
            relaxed_equations.append(elastic)
            keys.extend(
                ViolationKey(equation.name, index, side)
                for index in indexes
                for side in sides
            )
        self._keys = tuple(keys)

        total = gp.Variable(container, f"{prefix}_total")
        total_definition = gp.Equation(container, f"{prefix}_total_def")
        terms = [self._term(slack) for slack in self._slacks]
        total_definition[...] = total == (
            reduce(lambda a, b: a + b, terms) if terms else gp.Number(0)
        )
        relaxed = {equation.name for equation in relaxable}
        kept = [e for e in model.equations if e.name not in relaxed]
        self._model = gp.Model(
            container,
            f"{prefix}_model",
            equations=[*relaxed_equations, *kept, total_definition],
            problem=model.problem,
            sense=gp.Sense.MIN,
            objective=total,
        )

    @staticmethod
    def _slack(
        container: gp.Container,
        name: str,
        equation: gp.Equation,
        side: ViolationSide,
        positions: list[_Position],
        indexes: tuple[Index | None, ...],
    ) -> _Slack:
        domain = equation.domain
        return _Slack(
            constraint=equation.name,
            side=side,
            positions=positions,
            variable=gp.Variable(
                container,
                name,
                type="positive",
                domain=domain,
                description=f"Elastic slack of the {side} side of {equation.name}",
            ),
            weight=gp.Parameter(container, f"{name}_w", domain=domain),
            upper=gp.Parameter(container, f"{name}_u", domain=domain),
            indexes=indexes,
        )

    @staticmethod
    def _term(slack: _Slack) -> Any:
        """The slack's weighted sum over its written domain."""
        product = slack.at(slack.weight) * slack.at(slack.variable)
        return sum_over_positions(slack.positions, product)

    @property
    def keys(self) -> tuple[ViolationKey, ...]:
        return self._keys

    def solve(
        self, weights: Mapping[ViolationKey, float], time_limit: float
    ) -> ElasticSolution:
        with _records_kept(self._kept):
            for slack in self._slacks:
                own = {
                    index: weights[key]
                    for index in slack.indexes
                    if (key := ViolationKey(slack.constraint, index, slack.side))
                    in weights
                }
                _set_values(slack.weight, own)
                _set_values(slack.upper, dict.fromkeys(own, math.inf))
                if slack.positions:
                    slack.variable.up[*slack.positions] = slack.upper[*slack.positions]
                else:
                    slack.variable.up[...] = slack.upper
            termination = _solve(self._model, self._solver, time_limit)
            if not has_solution(termination):
                return ElasticSolution(termination, None, {})
            slacks: dict[ViolationKey, float] = {}
            for slack in self._slacks:
                levels = slack.levels()
                for index in slack.indexes:
                    key = ViolationKey(slack.constraint, index, slack.side)
                    slacks[key] = levels.get(index, 0.0)
            return ElasticSolution(
                termination, float(self._model.objective_value), slacks
            )


def relaxed_relation(relation: gp.Expression, lower: Any, upper: Any) -> Any:
    """The relation `relation` (lhs =e=/=l=/=g= rhs) with the slack `upper`
    subtracted from its left side (so it may exceed its upper limit by it) and
    the slack `lower` added (so it may fall short of its lower one); None
    leaves that side as it is. The step both the elastic model and a
    RelaxChange (gamspy/changes.py) relax one equation with."""
    # A cast, not a check: at runtime an operand can also be special-value
    # text (e.g. "inf"), which GAMSPy's arithmetic and relations accept
    # although their annotations allow only OperableType
    body = cast(OperableType, relation.left)
    if upper is not None:
        body = body - upper
    if lower is not None:
        body = body + lower
    operator = relation.operator
    rhs = cast(OperableType, relation.right)
    if operator == "=e=":
        return body == rhs
    if operator == "=l=":
        return body <= rhs
    if operator == "=g=":
        return body >= rhs
    raise ValueError(f"The relation {operator} cannot be relaxed.")


def relaxed_sides(relation: gp.Expression) -> tuple[ViolationSide, ...]:
    """The sides of `relation` that can be relaxed; () for one that cannot
    (=n=, =x=, =c=, =b=)."""
    return _RELAXED_SIDES.get(str(relation.operator), ())


def sum_over_positions(positions: list[_Position], expression: Any) -> Any:
    """The sum of `expression` over the sets and aliases among `positions` (an
    equation's written domain); `expression` itself if they are all fixed
    labels."""
    free = [p for p in positions if not isinstance(p, str)]
    if not free:
        return expression
    domain = free[0] if len(free) == 1 else gp.Domain(*free)
    return gp.Sum(domain, expression)


def assign_equation(
    equation: gp.Equation,
    positions: list[_Position],
    condition: Any,
    expression: Any,
) -> None:
    """equation[positions].where[condition] = expression."""
    if condition is None:
        if positions:
            equation[*positions] = expression
        else:
            equation[...] = expression
        return
    target = equation[*positions] if positions else equation[...]
    target.where[condition] = expression


def _set_values(parameter: gp.Parameter, values: Mapping[Index | None, float]) -> None:
    """Set the parameter's records to `values` (index None for a scalar)."""
    if parameter.dimension == 0:
        parameter.setRecords(values.get(None, 0.0))
        return
    parameter.setRecords(
        [(*_labels(index), value) for index, value in values.items() if index]
    )


def elastic_model(model: gp.Model, solver: Solver) -> GamspyElasticModel:
    """The elastic model of `model`, solved with `solver`."""
    with _records_kept(_loaded_symbols(model)):
        return GamspyElasticModel(model, solver)


# ---------------------------------------------------------------------------
# Gurobi IIS
# ---------------------------------------------------------------------------

_SECTION = re.compile(r"^\.\.\. Number of (?P<what>.+) in the IIS: (?P<count>\d+)$")
_NUMBER = r"[-+]?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|inf|INF)"
_LOWER_BOUND = re.compile(rf"^\.\.\. {_NUMBER} < (?P<name>.+)$")
_UPPER_BOUND = re.compile(rf"^\.\.\. (?P<name>.+?) < {_NUMBER}$")
_FIXED = re.compile(rf"^\.\.\. (?P<name>.+?) = {_NUMBER}$")
_ROW = re.compile(rf"^\.\.\. (?P<name>.+?) [<>=] {_NUMBER}$")
_NAME = re.compile(r"^(?P<symbol>[A-Za-z_][A-Za-z0-9_]*)(?:\((?P<labels>.*)\))?$")
_LABEL = re.compile(r"'([^']*)'|\"([^\"]*)\"|([^,]+)")


def _component(
    text: str, dimensions: Mapping[str, int]
) -> tuple[str, Index | None] | None:
    """(symbol, index) of a GAMS row or column name, e.g. "e('b c',2)"; None if it
    is not one of `dimensions` with that many labels."""
    match = _NAME.match(text.strip())
    if match is None or match["symbol"] not in dimensions:
        return None
    dimension = dimensions[match["symbol"]]
    if match["labels"] is None:
        return (match["symbol"], None) if dimension == 0 else None
    labels = tuple(
        next(group for group in label.groups() if group is not None).strip()
        for label in _LABEL.finditer(match["labels"])
    )
    if len(labels) != dimension:
        return None
    return match["symbol"], labels


def _parse_iis(
    log: str, equations: Mapping[str, int], variables: Mapping[str, int]
) -> tuple[IisMember, ...] | None:
    """The IIS GAMS/Gurobi writes in its log with option `iis 1`; None if it
    computed none or any member can't be read."""
    if "IIS computed" not in log:
        return None
    members: list[IisMember] = []
    lines = iter(log.splitlines())
    sections = 0
    for line in lines:
        section = _SECTION.match(line.strip())
        if section is None:
            continue
        sections += 1
        bounds = section["what"] == "variable bounds"
        for _ in range(int(section["count"])):
            row = next(lines, "").strip()
            parsed = _iis_member(row, bounds, equations, variables)
            if parsed is None:
                return None
            members.extend(parsed)
    return tuple(members) if sections and members else None


def _iis_member(
    row: str,
    bounds: bool,
    equations: Mapping[str, int],
    variables: Mapping[str, int],
) -> list[IisMember] | None:
    if not bounds:
        match = _ROW.match(row)
        component = match and _component(match["name"], equations)
        if not component:
            return None
        return [
            IisMember(component=component[0], index=component[1], kind="constraint")
        ]
    kinds: list[Any]
    if match := _FIXED.match(row):
        kinds = ["variable_lower_bound", "variable_upper_bound"]
    elif (match := _LOWER_BOUND.match(row)) and _component(match["name"], variables):
        kinds = ["variable_lower_bound"]
    elif match := _UPPER_BOUND.match(row):
        kinds = ["variable_upper_bound"]
    else:
        return None
    component = _component(match["name"], variables)
    if not component:
        return None
    return [
        IisMember(component=component[0], index=component[1], kind=kind)
        for kind in kinds
    ]


def gurobi_iis(model: gp.Model, time_limit: float) -> tuple[IisMember, ...] | None:
    """An IIS of `model`, computed by GAMS/Gurobi (option `iis 1`) on a copy of
    it within `time_limit` seconds; None if Gurobi computed none."""
    container = model.container
    autogen = set(model._autogen_symbols)
    equations = [e for e in model.equations if e.name not in autogen]
    if not equations:
        return None
    variables = {
        v.name: v.dimension for v in container.getVariables() if v.name not in autogen
    }
    rows = {e.name: e.dimension for e in equations}
    log = io.StringIO()
    with _records_kept(_loaded_symbols(model)):
        prefix = _unique_prefix(container, f"{HELPER_PREFIX}iis")
        feasibility = gp.Model(
            container,
            f"{prefix}_model",
            equations=equations,
            problem=model.problem,
            sense=gp.Sense.FEASIBILITY,
        )
        termination = _solve(
            feasibility, Solver.GUROBI, time_limit, {"iis": 1}, output=log
        )
    if termination != "infeasible":
        return None
    return _parse_iis(log.getvalue(), rows, variables)
