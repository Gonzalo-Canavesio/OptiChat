"""How constraint slacks and the objective change with each mutable parameter
entry, at the solution (`SlackRate`, `ParameterRate`), by Pyomo's reverse-mode
differentiation."""

import math
from collections.abc import Callable, Iterable
from typing import Any

from pyomo.common.collections import ComponentMap, ComponentSet
from pyomo.core.base.constraint import ConstraintData
from pyomo.core.base.param import ParamData
from pyomo.core.base.var import VarData
from pyomo.core.expr.calculus import diff_with_pyomo
from pyomo.core.expr.numeric_expr import (
    MonomialTermExpression,
    NegationExpression,
    ProductExpression,
    SumExpression,
)
from pyomo.core.expr.numvalue import native_numeric_types
from pyomo.core.expr.visitor import identify_mutable_parameters

from optichat.modeling.core.structure import Index, ParameterRate, SlackRate

Naming = Callable[[ParamData], tuple[str, Index]]
"""The name of a parameter entry's component and its index, as the structure
writes them."""

# Typed here: pyright infers that Pyomo's untyped functions never return.
_reverse_ad: Callable[[Any], ComponentMap] = diff_with_pyomo.reverse_ad
"""The numeric derivatives of an expression (see `differentiate`'s
reverse_numeric mode), for every node in it."""
_reverse_sd: Callable[[Any], ComponentMap] = diff_with_pyomo.reverse_sd
"""The symbolic derivatives (reverse_symbolic mode), for every node in it."""


def slack_rates(data: ConstraintData, naming: Naming) -> tuple[SlackRate, ...] | None:
    """The rates of the slacks of `data` (see `ConstraintValue.rates`) at the
    current variable values. None if any of its expressions cannot be
    differentiated or evaluated."""
    try:
        lower_bound, upper_bound = data.lower, data.upper
        parts = [_scan(e) for e in (data.body, lower_bound, upper_bound)]
        body, lower, upper = (_derivatives(part) for part in parts)
        rates: list[tuple[ParamData, float | None, float | None]] = []
        for param in ComponentSet([*body, *lower, *upper]):
            d_body = body.get(param, 0.0)
            lower_rate = None if lower_bound is None else d_body - lower.get(param, 0.0)
            upper_rate = None if upper_bound is None else upper.get(param, 0.0) - d_body
            if lower_rate or upper_rate:
                rates.append((param, lower_rate, upper_rate))
        nonlinear = _nonlinear(parts, [param for param, _, _ in rates])
    except Exception:  # an unsupported node (Expr_if...) or an evaluation error
        return None
    result: list[SlackRate] = []
    for param, lower_rate, upper_rate in rates:
        name, index = naming(param)
        result.append(
            SlackRate(
                parameter=name,
                index=index,
                lower=_clean(lower_rate),
                upper=_clean(upper_rate),
                linear=param not in nonlinear,
            )
        )
    return tuple(result)


def objective_rates(
    expression: Any, naming: Naming
) -> tuple[ParameterRate, ...] | None:
    """The rates of `expression`, an objective's (see `Objective.rates`), at the
    current variable values; None if it cannot be differentiated or evaluated."""
    try:
        part = _scan(expression)
        derivatives = [(p, d) for p, d in _derivatives(part).items() if d]
        nonlinear = _nonlinear([part], [param for param, _ in derivatives])
    except Exception:  # an unsupported node (Expr_if...) or an evaluation error
        return None
    result: list[ParameterRate] = []
    for param, rate in derivatives:
        name, index = naming(param)
        result.append(
            ParameterRate(
                parameter=name,
                index=index,
                rate=rate + 0.0,
                linear=param not in nonlinear,
            )
        )
    return tuple(result)


def _clean(rate: float | None) -> float | None:
    """`rate`, with -0.0 as 0.0."""
    return None if rate is None else rate + 0.0


class _Part:
    """An expression (None for a missing bound), the mutable parameter entries in
    it, and whether its form alone makes it linear in each of them."""

    def __init__(self, expression: Any, params: ComponentSet, simple: bool) -> None:
        self.expression = expression
        self.params = params
        self.simple = simple


def _scan(expression: Any) -> _Part:
    """`expression` with its mutable parameter entries, in one walk. Simple when
    it is only sums, negations and products of a variable with a number or a
    parameter entry (every LP row Pyomo builds from `p * x` terms), so that it is
    linear in each entry and needs no symbolic pass."""
    params = ComponentSet()
    simple = True
    stack = [] if expression is None else [expression]
    while stack:
        node = stack.pop()
        if node.__class__ in native_numeric_types:
            continue
        if not node.is_expression_type():
            if isinstance(node, ParamData) and _is_mutable(node):
                params.add(node)
            continue
        args = list(node.args)
        if simple and not (
            node.is_named_expression_type()
            or isinstance(node, SumExpression | NegationExpression)
            or (
                isinstance(node, MonomialTermExpression | ProductExpression)
                and _is_coefficient_times_variable(args)
            )
        ):
            simple = False
        stack.extend(args)
    return _Part(expression, params, simple)


def _is_coefficient_times_variable(args: list[Any]) -> bool:
    """Whether `args`, a product's, are a number or a parameter entry times a
    variable."""
    if len(args) != 2:
        return False
    first, second = args
    if isinstance(first, VarData):
        first, second = second, first
    return isinstance(second, VarData) and (
        first.__class__ in native_numeric_types or isinstance(first, ParamData)
    )


def _derivatives(part: _Part) -> ComponentMap:
    """The derivative of `part` with respect to each mutable parameter entry in
    it, zero or not, at the current variable values, in one numeric pass.
    Raises if it cannot be differentiated, or a derivative is not finite."""
    derivatives = ComponentMap()
    if not part.params and part.simple:
        return derivatives
    # Also without parameters when not simple: it raises on an unsupported node
    # (an Expr_if, a parameter indexed by a variable), which leaves no rates.
    for node, derivative in _reverse_ad(part.expression).items():
        if node in part.params:
            rate = float(derivative)
            if not math.isfinite(rate):
                raise ValueError(f"The derivative for {node.name} is {rate}")
            derivatives[node] = rate
    return derivatives


def _nonlinear(parts: Iterable[_Part], params: list[ParamData]) -> ComponentSet:
    """The entries among `params` that any of `parts` is nonlinear in: their
    symbolic derivative still contains them. One symbolic pass per part that is
    not simple and has one of them; none when `params` is empty."""
    wanted = ComponentSet(params)
    nonlinear = ComponentSet()
    for part in parts:
        present = [p for p in part.params if p in wanted]
        if part.simple or not present:
            continue
        symbolic = _reverse_sd(part.expression)
        for param in present:
            derivative = symbolic.get(param, 0.0)
            if any(p is param for p in identify_mutable_parameters(derivative)):
                nonlinear.add(param)
    return nonlinear


def _is_mutable(param: ParamData) -> bool:
    component = param.parent_component()
    return component is not None and component.mutable
