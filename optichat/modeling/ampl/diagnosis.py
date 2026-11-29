"""Infeasibility diagnosis of AMPL models: the elastic model and the Gurobi IIS
(T5 of odd/tasks/ampl-language.md, S5; see optichat.modeling.diagnosis).

Both work on a copy of the model (persistence.copy_model) with AMPL's presolve
off (`option presolve 0`): presolve runs whenever AMPL generates the problem,
also to read a suffix, and on a model it finds infeasible it raises instead of
reading (e.g. "constraint ... cannot hold") or ends a solve with
solve_result_num 299 before any solver runs, so the IIS would never be
computed. The loaded model is never modified.

The elastic model. Every active constraint instance with a body and a finite
bound is relaxed; logical constraints (no body nor bounds, as structure.py
reads them) are kept as they are. AMPL writes the body of `L op R` as L - R
(the constants moved to the bounds), whatever side has the variables, and the
body of a range `a op E op b` as E (probed: `5 <= x` has body -x and upper bound
-5). So relaxing `L op R` into `L + lower - upper op R`, and `a op E op b` into
`a op E + lower - upper op b`, makes `lower` raise the body (relaxing its lower
bound) and `upper` lower it (relaxing its upper bound), the sides
`ModelStructure` reports. Each side of each constraint gets a slack variable
over the constraint's own indexing, bounded above by a parameter (0 fixes it)
and weighted by another, so a solve only sets parameters. Keys use the model's
constraint names and the index labels structure.py reports (None for a scalar
constraint).

The IIS. AMPL's MP gurobi driver computes it with `iis:find=1` (aliases
`iisfind`, `alg:iisfind`) and returns it in the `.iis` suffix: "low", "upp",
"fix" (both) for variable bounds, "mem" (or a bound name) for constraints, and
"pmem"/"plow"/"pupp" for possible members of an IIS that is not minimal. One
case cannot be mapped back: when the driver's own bound propagation turns
single-variable constraints into bounds that contradict a variable's declared
ones, it sends those bounds to Gurobi (warning "_svar best-known bounds ...
contradict") and the IIS names only the variable's bounds, not the
constraints; no driver option (cvt:pre:all=0, boundsbest=0) prevents it, so
that IIS is reported as none.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from amplpy import AMPL

from optichat.modeling.ampl.changes import AUXILIARY_PREFIX
from optichat.modeling.ampl.persistence import _subscript, copy_model
from optichat.modeling.ampl.solver import solve_ampl_model
from optichat.modeling.ampl.structure import (
    _DUMMY_IN,
    _declaration,
    _identifiers,
    _outside_quotes,
    _own,
    _rows,
    _split_top_level,
)
from optichat.modeling.diagnosis import (
    ElasticSolution,
    IisMember,
    ViolationKey,
    ViolationSide,
)
from optichat.modeling.solvers import Solver
from optichat.modeling.structure import Index
from optichat.modeling.termination import has_solution

_RELATIONS = ("<=", ">=", "==", "!=", "=", "<", ">")
"""Relational operators, the two-character ones first."""

_DUMMY = "optichat_elastic_index_"
"""Prefix of the dummy indexes given to an indexing piece written without one."""


def _diagnosis_copy(model: AMPL) -> AMPL:
    """A copy of `model` with AMPL's presolve off (see the module docstring)."""
    copy = copy_model(model)
    copy.option["presolve"] = 0
    return copy


def _instance_index(index: Index, arity: int) -> Index | None:
    return index if arity else None


def _amplpy_key(index: Index | None) -> Any:
    """The amplpy key of an instance: its label, or a tuple of labels."""
    if index is None:
        return None
    return index[0] if len(index) == 1 else tuple(index)


def _unique_prefix(model: AMPL, base: str) -> str:
    names = [
        name
        for entities in (
            model.get_sets(),
            model.get_parameters(),
            model.get_variables(),
            model.get_constraints(),
            model.get_objectives(),
        )
        for name, _ in entities
    ]
    prefix, number = base, 1
    while any(name.startswith(prefix) for name in names):
        number += 1
        prefix = f"{base}{number}_"
    return prefix


# ---------------------------------------------------------------------------
# Elastic model
# ---------------------------------------------------------------------------


def _relations(definition: str) -> list[tuple[int, int]]:
    """(start, end) of each relational operator of `definition` outside brackets
    and string literals; ValueError if it has an if-then-else outside brackets,
    whose condition could hold one."""
    found: list[tuple[int, int]] = []
    depth = 0
    skip_until = -1
    top_level = []
    for position, char in _outside_quotes(definition):
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        if depth == 0:
            top_level.append((position, char))
        if position < skip_until or depth != 0:
            continue
        for operator in _RELATIONS:
            if definition.startswith(operator, position):
                found.append((position, position + len(operator)))
                skip_until = position + len(operator)
                break
    code = "".join(char if depth == 0 else " " for _, char in top_level)
    if "if" in _identifiers(code):
        raise ValueError("an if-then-else outside brackets")
    return found


def _relaxed(definition: str, lower: str, upper: str) -> str:
    """The relation `definition` with the slack `lower` raising its body and
    `upper` lowering it (see the module docstring); ValueError if it is not a
    relation AMPL keeps as body and bounds. The step both the elastic model and
    a RelaxChange (ampl/changes.py) relax one constraint with."""
    relations = _relations(definition)
    operators = [definition[start:end] for start, end in relations]
    if any(operator in ("!=", "<", ">") for operator in operators):
        raise ValueError(f"unsupported relation {operators}")
    slacks = f" + {lower} - {upper}"
    if len(relations) == 1:
        ((start, end),) = relations
        left = definition[:start].strip()
        return f"({left}){slacks} {definition[start:end]} {definition[end:].strip()}"
    if len(relations) == 2 and operators[0] == operators[1] != "==":
        (start1, end1), (start2, end2) = relations
        middle = definition[end1:start2].strip()
        return (
            f"{definition[:start1].strip()} {operators[0]} ({middle}){slacks} "
            f"{operators[1]} {definition[end2:].strip()}"
        )
    raise ValueError(f"{len(relations)} relational operators")


def _indexing(
    model: AMPL, indexing: str | None, dummy: str = _DUMMY
) -> tuple[str, list[str]]:
    """The indexing `{...}` text and its dummy indexes, with a dummy added to each
    piece written without one (`{J}` becomes `{<dummy>1 in J}`). Shared with a
    RelaxChange (ampl/changes.py), which relaxes one constraint with _relaxed
    too."""
    if indexing is None:
        return "", []
    domain, *condition = _split_top_level(indexing, ":")
    pieces = []
    dummies: list[str] = []
    for piece in _split_top_level(domain, ","):
        match = _DUMMY_IN.match(piece)
        if match:
            head = piece[: match.start(1)].strip().removesuffix("in").strip()
            dummies.extend(d.strip() for d in head.strip("()").split(","))
            pieces.append(piece)
            continue
        try:
            arity = model.get_set(piece).arity()
        except Exception:  # not the name of a set (e.g. 1..n): one position
            arity = 1
        own = [f"{dummy}{len(dummies) + k}" for k in range(1, arity + 1)]
        dummies.extend(own)
        head = own[0] if arity == 1 else f"({', '.join(own)})"
        pieces.append(f"{head} in {piece}")
    text = ", ".join(pieces)
    if condition:
        text += ": " + ":".join(condition)
    return "{" + text + "}", dummies


def _sides(lower: Any, upper: Any) -> tuple[ViolationSide, ...]:
    """The relaxable sides of an instance with these bounds; none for a
    nonbinding one."""
    has_lower = isinstance(lower, int | float) and math.isfinite(lower)
    has_upper = isinstance(upper, int | float) and math.isfinite(upper)
    sides: list[ViolationSide] = []
    if has_lower:
        sides.append("lower")
    if has_upper:
        sides.append("upper")
    return tuple(sides)


@dataclass
class _Relaxed:
    """One relaxed constraint of the elastic model: its slack variables, weight
    and slack upper bound parameters, by side."""

    constraint: str
    arity: int
    slack: dict[ViolationSide, str]
    weight: dict[ViolationSide, str]
    upper: dict[ViolationSide, str]
    keys: list[ViolationKey]


class AmplElasticModel:
    """An elastic copy of an AMPL model (see diagnosis.ElasticModel and the
    module docstring)."""

    def __init__(self, model: AMPL, solver: Solver) -> None:
        self._solver = solver
        self._model = copy = _diagnosis_copy(model)
        prefix = _unique_prefix(copy, f"{AUXILIARY_PREFIX}elastic_")
        statements: list[str] = []
        terms: list[str] = []
        self._relaxed: list[_Relaxed] = []
        keys: list[ViolationKey] = []
        for number, (name, entity) in enumerate(_own(copy.get_constraints())):
            arity = entity.indexarity()
            try:
                rows = _rows(copy, name, arity, ("lb", "ub", "astatus"))
            except Exception:
                continue  # a logical constraint: kept as it is
            declaration = _declaration(copy, name)
            try:
                indexing, dummies = _indexing(copy, declaration.indexing)
                subscript = f"[{', '.join(dummies)}]" if dummies else ""
                names = {
                    side: f"{prefix}{side[0]}{number}" for side in ("lower", "upper")
                }
                relaxed = _relaxed(
                    declaration.definition(),
                    f"{names['lower']}{subscript}",
                    f"{names['upper']}{subscript}",
                )
            except ValueError as e:
                raise ValueError(f"The constraint '{name}' cannot be relaxed: {e}")
            item = _Relaxed(
                constraint=name,
                arity=arity,
                slack=dict(names),
                weight={side: f"{n}_w" for side, n in names.items()},
                upper={side: f"{n}_u" for side, n in names.items()},
                keys=[],
            )
            for side in ("lower", "upper"):
                statements += [
                    f"param {item.weight[side]} {indexing} default 0;",
                    f"param {item.upper[side]} {indexing} default 0;",
                    f"var {item.slack[side]} {indexing} >= 0, "
                    f"<= {item.upper[side]}{subscript};",
                ]
                term = f"{item.weight[side]}{subscript} * {item.slack[side]}{subscript}"
                terms.append(f"sum {indexing} {term}" if indexing else term)
            elastic = f"{prefix}c{number}"
            statements += [
                f"subject to {elastic} {indexing}: {relaxed};",
                f"drop {name};",
            ]
            for index, (lower, upper, status) in rows:
                if status == "drop":
                    statements.append(f"drop {elastic}{_subscript(list(index))};")
                    continue
                item.keys += [
                    ViolationKey(name, _instance_index(index, arity), side)
                    for side in _sides(lower, upper)
                ]
            keys += item.keys
            self._relaxed.append(item)
        self._objective = f"{prefix}total"
        statements += [
            f"minimize {self._objective}: {' + '.join(terms) or '0'};",
            f"objective {self._objective};",
        ]
        copy.eval("\n".join(statements))
        self._keys = tuple(keys)
        self._known = set(keys)

    @property
    def keys(self) -> tuple[ViolationKey, ...]:
        return self._keys

    def solve(
        self, weights: Mapping[ViolationKey, float], time_limit: float
    ) -> ElasticSolution:
        unknown = [key for key in weights if key not in self._known]
        if unknown:
            raise ValueError(f"Unknown elastic keys: {unknown}")
        for key, w in weights.items():
            if not (w >= 0 and math.isfinite(w)):
                raise ValueError(f"The weight of {key} is {w}; it must be >= 0.")
        model = self._model
        for item in self._relaxed:
            for side in ("lower", "upper"):
                own = [key for key in item.keys if key.side == side]
                if not own:
                    continue
                weight = {_amplpy_key(k.index): weights.get(k, 0.0) for k in own}
                upper = {
                    _amplpy_key(k.index): math.inf if k in weights else 0.0 for k in own
                }
                _set(model, item.weight[side], weight)
                _set(model, item.upper[side], upper)
        condition = solve_ampl_model(model, self._solver, time_limit=time_limit)
        if not has_solution(condition):
            return ElasticSolution(condition, objective=None, slacks={})
        slacks: dict[ViolationKey, float] = {}
        for item in self._relaxed:
            for side in ("lower", "upper"):
                if not any(key.side == side for key in item.keys):
                    continue
                values = {
                    _instance_index(index, item.arity): value
                    for index, (value,) in _rows(
                        model, item.slack[side], item.arity, ("val",)
                    )
                }
                for key in item.keys:
                    if key.side == side:
                        slacks[key] = max(0.0, float(values.get(key.index) or 0.0))
        return ElasticSolution(
            condition,
            objective=float(model.get_value(self._objective)),
            slacks=slacks,
        )


def _set(model: AMPL, name: str, values: Mapping[Any, float]) -> None:
    parameter = model.get_parameter(name)
    if None in values:
        parameter.set(values[None])
    else:
        parameter.set_values(dict(values))


def elastic_model(model: AMPL, solver: Solver) -> AmplElasticModel:
    """An elastic model of `model`, solved with `solver`; `model` is not
    modified."""
    return AmplElasticModel(model, solver)


# ---------------------------------------------------------------------------
# Gurobi IIS
# ---------------------------------------------------------------------------

_CONSTRAINT_IN_IIS = {"mem", "low", "upp", "fix"}
_BOUNDS_IN_IIS: dict[str, tuple[Any, ...]] = {
    "low": ("variable_lower_bound",),
    "upp": ("variable_upper_bound",),
    "fix": ("variable_lower_bound", "variable_upper_bound"),
}
_NOT_MINIMAL = {"pmem", "plow", "pupp", "bug"}
"""Suffix values of an IIS that is not minimal (or of a driver error)."""

_CONTRADICTED_BOUNDS = "best-known bounds"
"""In the solve message when the driver sent Gurobi bounds it derived from
single-variable constraints (see the module docstring)."""


def gurobi_iis(model: AMPL, time_limit: float) -> tuple[IisMember, ...] | None:
    """An IIS of the infeasible `model`, computed by Gurobi (AMPL's MP driver,
    `iis:find=1`) on a copy within `time_limit` seconds; None if Gurobi found
    none in time, the IIS can't be mapped back to the model, or anything
    fails. `model` is not modified."""
    if not time_limit > 0:
        return None
    try:
        copy = _diagnosis_copy(model)
    except Exception:
        return None
    try:
        options = copy.get_option("gurobi_options") or ""
        copy.option["gurobi_options"] = f"{options} iis:find=1".strip()
        condition = solve_ampl_model(copy, Solver.GUROBI, time_limit=time_limit)
        if condition != "infeasible":
            return None
        if _CONTRADICTED_BOUNDS in (copy.get_value("solve_message") or ""):
            return None
        members = _iis_members(copy)
    except Exception:
        return None
    finally:
        try:
            copy.close()
        except Exception:
            pass
    return members or None


def _iis_members(model: AMPL) -> tuple[IisMember, ...] | None:
    """The IIS in the `.iis` suffix of `model`'s constraints and variables;
    None if it is not minimal."""
    members: list[IisMember] = []
    for name, entity in _own(model.get_constraints()):
        arity = entity.indexarity()
        for index, (value,) in _rows(model, name, arity, ("iis",)):
            if value in _NOT_MINIMAL:
                return None
            if value in _CONSTRAINT_IN_IIS:
                members.append(
                    IisMember(
                        component=name,
                        index=_instance_index(index, arity),
                        kind="constraint",
                    )
                )
    for name, entity in _own(model.get_variables()):
        arity = entity.indexarity()
        for index, (value,) in _rows(model, name, arity, ("iis",)):
            if value in _NOT_MINIMAL:
                return None
            for kind in _BOUNDS_IN_IIS.get(value, ()):
                members.append(
                    IisMember(
                        component=name, index=_instance_index(index, arity), kind=kind
                    )
                )
    return tuple(members)
