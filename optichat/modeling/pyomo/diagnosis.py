import math
import time
from collections.abc import Hashable, Iterable, Mapping
from typing import Any, cast

import pyomo.environ as pyo
from pyomo.common.modeling import unique_component_name
from pyomo.core.base.block import ScalarBlock
from pyomo.core.base.component import ComponentData
from pyomo.core.base.constraint import ConstraintData, ConstraintList
from pyomo.core.base.indexed_component import IndexedComponent
from pyomo.core.base.param import IndexedParam
from pyomo.core.base.var import IndexedVar
from pyomo.opt import SolverFactory
from pyomo.solvers.plugins.solvers.gurobi_persistent import GurobiPersistent

from optichat.modeling.diagnosis import (
    ElasticSolution,
    IisMember,
    ViolationKey,
    ViolationSide,
)
from optichat.modeling.pyomo.solver import make_solver, to_termination_condition
from optichat.modeling.pyomo.structure import _index
from optichat.modeling.solvers import Solver
from optichat.modeling.structure import Index
from optichat.modeling.termination import has_solution


def _instance_index(component: IndexedComponent, key: Hashable) -> Index | None:
    """The index of an instance as `ModelStructure` writes it; None for a scalar
    component."""
    return _index(component, key) if component.is_indexed() else None


def _data_name_and_index(data: ComponentData) -> tuple[str, Index | None]:
    """The name of the component `data` belongs to and the index of `data` in it."""
    component = data.parent_component()
    # The data of a constraint or a variable always belongs to an indexed
    # component (a scalar one is an IndexedComponent too)
    if not isinstance(component, IndexedComponent):
        raise TypeError(f"'{data.name}' belongs to no indexed component.")
    return component.name, _instance_index(component, data.index())


def _binding_constraints(
    model: pyo.ConcreteModel,
) -> Iterable[tuple[str, Index | None, ConstraintData]]:
    """Every active constraint instance, with its component's name and its index,
    in the order `ModelStructure.constraints` lists the components."""
    for constraint in model.component_objects(pyo.Constraint, active=True):
        for key, data in constraint.items():
            if data.active:
                yield constraint.name, _instance_index(constraint, key), data


def _sides(data: ConstraintData) -> tuple[ViolationSide, ...]:
    """The relaxable sides of a constraint instance; none for a nonbinding one."""
    if data.equality:
        return ("lower", "upper")
    sides: list[ViolationSide] = []
    if data.has_lb():
        sides.append("lower")
    if data.has_ub():
        sides.append("upper")
    return tuple(sides)


class PyomoElasticModel:
    """An elastic copy of a Pyomo model (see diagnosis.ElasticModel).

    Built once on a clone: every active binding constraint instance is deactivated
    and replaced by one with a nonnegative slack per relaxable side, the original
    objectives are deactivated, and a new one minimizes the weighted sum of the
    slacks. Each solve only changes the weights (mutable Params) and fixes or
    unfixes the slacks.
    """

    def __init__(self, model: pyo.ConcreteModel, solver: Solver) -> None:
        self._solver = solver
        self._model = clone = model.clone()

        # The solver's results are read from the slacks, not from suffixes; an
        # import suffix (e.g. duals) left on the model could make a MIP solve fail.
        for suffix in list(clone.component_objects(pyo.Suffix)):
            if suffix.import_enabled():
                suffix.parent_block().del_component(suffix)

        for objective in clone.component_data_objects(pyo.Objective, active=True):
            objective.deactivate()

        relaxed: list[tuple[ConstraintData, tuple[ViolationSide, ...]]] = []
        keys: list[ViolationKey] = []
        for name, index, data in list(_binding_constraints(clone)):
            # A nonbinding instance (no bound) restricts nothing: dropped
            data.deactivate()
            sides = _sides(data)
            if sides:
                relaxed.append((data, sides))
                keys.extend(ViolationKey(name, index, side) for side in sides)
        self._keys = tuple(keys)
        self._positions = {key: position for position, key in enumerate(keys)}

        # The concrete classes pyo.Block / Var / Param would build here, so
        # their attributes and instances are typed
        block = ScalarBlock(concrete=True)
        clone.add_component(unique_component_name(clone, "elastic"), block)
        positions = range(len(keys))
        block.slack = slack = IndexedVar(
            positions, within=pyo.NonNegativeReals, initialize=0
        )
        block.weight = weight = IndexedParam(
            positions,
            mutable=True,
            # Pyomo's typed signature gives `initialize` its sentinel's type
            initialize=1.0,  # pyright: ignore[reportArgumentType]
        )
        # Constraint.__new__'s overloads type a ConstraintList as an
        # IndexedConstraint, whose `add` takes an index
        block.constraints = constraints = cast(ConstraintList, ConstraintList())
        position = 0
        for data, sides in relaxed:
            lower = upper = None
            for side in sides:
                if side == "lower":
                    lower = slack[position]
                else:
                    upper = slack[position]
                position += 1
            body = relaxed_body(data, lower, upper)
            if data.equality:
                constraints.add(body == data.lb)
            elif lower is not None and upper is not None:
                constraints.add(pyo.inequality(data.lb, body, data.ub))
            elif lower is not None:
                constraints.add(body >= _bound(data, "lower"))
            else:
                constraints.add(body <= _bound(data, "upper"))
        block.objective = objective = pyo.Objective(
            expr=sum(weight[i] * slack[i] for i in positions),
            sense=pyo.minimize,
        )
        self._slack = slack
        self._weight = weight
        self._objective = objective

    @property
    def keys(self) -> tuple[ViolationKey, ...]:
        return self._keys

    def solve(
        self, weights: Mapping[ViolationKey, float], time_limit: float
    ) -> ElasticSolution:
        unknown = [key for key in weights if key not in self._positions]
        if unknown:
            raise ValueError(f"Unknown elastic keys: {unknown}")
        slack = self._slack
        weight = self._weight
        for position, key in enumerate(self._keys):
            w = weights.get(key)
            if w is None:
                weight[position] = 0.0
                # fix(0) does the same, but Pyomo types its value by its sentinel
                slack[position].fix()
                slack[position].set_value(0)
                continue
            if not (w >= 0 and math.isfinite(w)):
                raise ValueError(f"The weight of {key} is {w}; it must be >= 0.")
            weight[position] = w
            slack[position].unfix()

        results = make_solver(self._solver, time_limit=time_limit).solve(
            self._model, tee=False
        )
        condition = to_termination_condition(
            results.solver.termination_condition, self._solver
        )
        if not has_solution(condition):
            return ElasticSolution(condition, objective=None, slacks={})
        objective = pyo.value(self._objective, exception=False)
        return ElasticSolution(
            condition,
            objective=None if objective is None else float(objective),
            slacks={
                key: max(0.0, float(slack[position].value or 0.0))
                for position, key in enumerate(self._keys)
            },
        )


def relaxed_body(data: ConstraintData, lower: Any, upper: Any) -> Any:
    """The body of the constraint instance `data` with the slack `lower` added
    (so the body may fall short of its lower bound by it) and the slack
    `upper` subtracted (so it may exceed its upper bound by it); None leaves
    that side as it is. The step both the elastic model and a RelaxChange
    (pyomo/changes.py) relax one constraint instance with."""
    body = data.body
    if body is None:
        raise ValueError(f"The constraint '{data.name}' has no body.")
    if lower is not None:
        body = body + lower
    if upper is not None:
        body = body - upper
    return body


def _bound(data: ConstraintData, side: ViolationSide) -> float:
    """The bound of `data` on `side`, which a relaxable side always has."""
    bound = data.lb if side == "lower" else data.ub
    if bound is None:
        raise ValueError(f"The constraint '{data.name}' has no {side} bound.")
    return bound


def elastic_model(model: pyo.ConcreteModel, solver: Solver) -> PyomoElasticModel:
    """An elastic model of `model`, solved with `solver`; `model` is not modified."""
    return PyomoElasticModel(model, solver)


def gurobi_iis(
    model: pyo.ConcreteModel, time_limit: float
) -> tuple[IisMember, ...] | None:
    """An IIS of the infeasible `model`, computed by Gurobi (gurobipy, through
    Pyomo's gurobi_persistent) within `time_limit` seconds; None if Gurobi found
    none or did not finish it in time. `model` is not modified (a clone is used).
    """
    deadline = time.monotonic() + time_limit
    clone = model.clone()
    # Gurobi rejects a constraint without bounds; it restricts nothing anyway
    for _, _, data in list(_binding_constraints(clone)):
        if not _sides(data):
            data.deactivate()

    opt = SolverFactory("gurobi_persistent", manage_env=True)
    if not isinstance(opt, GurobiPersistent):
        raise RuntimeError("Pyomo's gurobi_persistent solver is not available.")
    opt.options["OutputFlag"] = 0
    try:
        opt.set_instance(clone)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        opt.set_gurobi_param("TimeLimit", remaining)
        # Pyomo has no public call for an IIS nor for the gurobipy-to-Pyomo maps
        gurobi_model = opt._solver_model
        if gurobi_model is None:
            raise RuntimeError("gurobi_persistent built no Gurobi model.")
        gurobi_model.computeIIS()
        if not gurobi_model.IISMinimal:  # interrupted (time limit) before the end
            return None
        members = _iis_members(
            gurobi_model,
            opt._solver_con_to_pyomo_con_map,
            opt._solver_var_to_pyomo_var_map,
        )
    finally:
        opt.close()
    return members or None


def _iis_members(gurobi_model, constraint_map, variable_map) -> tuple[IisMember, ...]:
    """The IIS gurobi_model holds, mapped back to Pyomo components and indexes."""
    members: list[IisMember] = []
    constraint_groups = (
        (gurobi_model.getConstrs(), "IISConstr"),
        (gurobi_model.getQConstrs(), "IISQConstr"),
        (gurobi_model.getSOSs(), "IISSOS"),
    )
    for constraints, attribute in constraint_groups:
        if not constraints:
            continue
        for constraint, in_iis in zip(
            constraints, gurobi_model.getAttr(attribute, constraints), strict=True
        ):
            if in_iis and constraint in constraint_map:
                name, index = _data_name_and_index(constraint_map[constraint])
                members.append(
                    IisMember(component=name, index=index, kind="constraint")
                )
    variables = gurobi_model.getVars()
    if variables:
        lower = gurobi_model.getAttr("IISLB", variables)
        upper = gurobi_model.getAttr("IISUB", variables)
        for variable, in_lower, in_upper in zip(variables, lower, upper, strict=True):
            # A variable missing from the map is one Gurobi added (e.g. the
            # range variable of a range constraint, which is in the IIS itself)
            if variable not in variable_map or not (in_lower or in_upper):
                continue
            name, index = _data_name_and_index(variable_map[variable])
            if in_lower:
                members.append(
                    IisMember(component=name, index=index, kind="variable_lower_bound")
                )
            if in_upper:
                members.append(
                    IisMember(component=name, index=index, kind="variable_upper_bound")
                )
    return tuple(members)
