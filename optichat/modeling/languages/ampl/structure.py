"""ModelStructure of a solved AMPL model (T3 of odd/tasks/ampl-language.md).

What it reads from AMPL, and why:

- Declarations come from AMPL's `show <name>;`, which prints each one in a
  canonical form: its documentation (an AMPL alias, the quoted text after the
  name), its indexing, a set's `within` clause, whether a parameter is defined
  with `=`, a variable's `integer`/`binary`, and a constraint's or objective's
  definition, which AMPL keeps written over its sets ("symbolic", as GAMSPy).
- Values come from AMPL's suffixes: `.val`, `.lb0`/`.ub0` (the declared bounds:
  after presolve `.lb`/`.ub` hold the bounds it tightened), `.rc`, `.astatus`
  for variables; `.body`, `.lb`, `.ub`, `.dual` for constraints, where AMPL moves
  the constants of the body to the bounds, as GAMS does.
- Presolve: AMPL may remove constraints or turn single-variable ones into
  variable bounds before the solver sees them. They are still reported, with
  every instance, the body computed from the variables, and the dual AMPL
  recovers for them: the dual of a constraint turned into an active bound is
  that bound's multiplier (and the variable's reduced cost no longer includes
  it), the same values as solving with `option presolve 0`. The problem type is
  the one of the problem sent to the solver (`_snivars`, `_snnlcons`...), so an
  integer variable presolve fixes does not make a MIP.
- Duals and reduced costs only for an LP with a solution, as Pyomo and GAMSPy,
  and not when a limit cut the solve short: after a MIP solve AMPL reports 0
  duals and meaningless reduced costs.
- Without a solution (infeasible, also when AMPL's presolve finds it so before
  any solver runs, or unbounded) values, bodies, duals and the objective value
  are None. AMPL generates the instances itself, so constraint sizes stay known.
- Rates (`ConstraintValue.rates`, `Objective.rates`) are not computed: None.
"""

import math
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any, Literal

from amplpy import AMPL

from optichat.modeling.core.structure import (
    Constraint,
    ConstraintSense,
    ConstraintValue,
    Index,
    IndexedSet,
    Label,
    ModelSet,
    ModelStructure,
    Objective,
    Parameter,
    ParameterValue,
    SetMembers,
    Solution,
    Variable,
    VariableValue,
)
from optichat.modeling.core.termination import (
    TerminationCondition,
    has_solution,
    stopped_by_limit,
)
from optichat.modeling.languages.ampl.changes import AUXILIARY_PREFIX

_KEYWORDS = ("subject to", "minimize", "maximize", "param", "set", "var")
_IDENTIFIER = re.compile(r"(?<![\w.])[A-Za-z_]\w*")
_DUMMY_IN = re.compile(r"^(?:\([^()]*\)|[A-Za-z_]\w*)\s+in\s+(.+)$", re.DOTALL)
_DEFINED = re.compile(r"(?:^|[\s}])=(?!=)")
_DUMMY = "optichat_index_"
"""Prefix of the dummy indexes used to list every index of a parameter."""


def model_structure(
    model: AMPL, termination_condition: TerminationCondition
) -> ModelStructure:
    """The structure of `model`, solved with `termination_condition` (see the
    module docstring); ValueError if it has no objective to optimize."""
    solved = has_solution(termination_condition)
    objective = _objective(model, solved)
    problem_type = _problem_type(model)
    # a solve cut short by a limit has no duals, even with a solution
    has_duals = (
        solved and problem_type == "LP" and not stopped_by_limit(termination_condition)
    )
    set_entities = _own(model.get_sets())
    parameter_entities = _own(model.get_parameters())
    variable_entities = _own(model.get_variables())
    names = _Names(
        sets={name for name, _ in set_entities},
        parameters={name for name, _ in parameter_entities},
        variables={name for name, _ in variable_entities},
    )
    sets: list[ModelSet] = []
    indexed_sets: list[IndexedSet] = []
    for name, entity in set_entities:
        declaration = _declaration(model, name)
        if entity.indexarity() == 0:
            sets.append(_set(name, entity, declaration, names))
        else:
            indexed_sets.append(_indexed_set(name, entity, declaration))
    return ModelStructure(
        sets=tuple(sets),
        indexed_sets=tuple(indexed_sets),
        parameters=tuple(
            _parameter(model, name, entity) for name, entity in parameter_entities
        ),
        variables=tuple(
            _variable(model, name, entity, solved, has_duals)
            for name, entity in variable_entities
        ),
        constraints=tuple(
            constraint
            for name, entity in _own(model.get_constraints())
            if (
                constraint := _constraint(model, name, entity, names, solved, has_duals)
            )
        ),
        objective=objective.component(names),
        solution=Solution(
            status=termination_condition,
            objective_value=objective.value if solved else None,
        ),
        problem_type=problem_type,
        # AMPL keeps every definition written over its sets
        expression_form="symbolic",
        # An index a parameter without `default` has no data for has no value;
        # with a `default`, every index is listed
        unlisted_parameter_value=None,
    )


def _own(entities: Iterable[tuple[str, Any]]) -> list[tuple[str, Any]]:
    """The entities the model itself declares: not those apply_change adds."""
    return [(n, e) for n, e in entities if not n.startswith(AUXILIARY_PREFIX)]


@dataclass(frozen=True)
class _Names:
    """Names of the model's components a definition may use, by kind."""

    sets: set[str]
    parameters: set[str]
    variables: set[str]


@dataclass(frozen=True)
class _Declaration:
    """A declaration as AMPL's `show` prints it, on one line."""

    text: str
    doc: str
    indexing: str | None
    """What its indexing braces hold, None if it has none."""
    rest: str
    """What follows the name, alias and indexing (attributes, or `: definition`),
    without the final `;`."""

    def index_sets(self) -> tuple[str, ...]:
        """The set each position of its indexing is taken from: `I` for `{I}`
        or `{i in I}`, `P` for `{(i, j) in P}`, in order."""
        if self.indexing is None:
            return ()
        domain = _split_top_level(self.indexing, ":")[0]
        return tuple(_piece_set(piece) for piece in _split_top_level(domain, ","))

    def definition(self) -> str:
        """The definition of a constraint or objective, after its `:`."""
        rest = self.rest.strip()
        return rest[1:].strip() if rest.startswith(":") else rest


def _declaration(model: AMPL, name: str) -> _Declaration:
    text = " ".join(model.get_output(f"show {name};").split())
    position = 0
    for keyword in _KEYWORDS:
        if text.startswith(keyword + " "):
            position = len(keyword) + 1
            break
    if text[position:].startswith(name):
        position += len(name)
    position = _skip_spaces(text, position)
    doc = ""
    if position < len(text) and text[position] in "'\"":
        doc, position = _quoted(text, position)
        position = _skip_spaces(text, position)
    indexing = None
    if position < len(text) and text[position] == "{":
        end = _closing_brace(text, position)
        indexing = text[position + 1 : end]
        position = end + 1
    rest = text[position:].strip()
    return _Declaration(
        text=text, doc=doc, indexing=indexing, rest=rest.removesuffix(";").strip()
    )


def _skip_spaces(text: str, position: int) -> int:
    while position < len(text) and text[position] == " ":
        position += 1
    return position


def _quoted(text: str, start: int) -> tuple[str, int]:
    """The content of the AMPL string literal at `start` (a doubled quote is one
    quote) and the position after it."""
    quote = text[start]
    content = []
    position = start + 1
    while position < len(text):
        char = text[position]
        if char == quote:
            if text[position + 1 : position + 2] == quote:
                content.append(quote)
                position += 2
                continue
            return "".join(content), position + 1
        content.append(char)
        position += 1
    return "".join(content), position


def _outside_quotes(text: str) -> Iterator[tuple[int, str]]:
    """(position, char) of each char of `text` outside string literals."""
    position = 0
    while position < len(text):
        char = text[position]
        if char in "'\"":
            _, position = _quoted(text, position)
            continue
        yield position, char
        position += 1


def _closing_brace(text: str, start: int) -> int:
    """Position of the `}` closing the `{` at `start`."""
    depth = 0
    for position, char in _outside_quotes(text[start:]):
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return start + position
    raise ValueError(f"Unbalanced braces in '{text}'.")


def _split_top_level(text: str, separator: str) -> list[str]:
    """`text` split at each `separator` outside brackets and string literals."""
    pieces = []
    depth = 0
    start = 0
    for position, char in _outside_quotes(text):
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == separator and depth == 0:
            pieces.append(text[start:position])
            start = position + 1
    pieces.append(text[start:])
    return [piece.strip() for piece in pieces]


def _piece_set(piece: str) -> str:
    """The set of one indexing piece: `I` for `I`, `i in I` or `(i, j) in I`."""
    match = _DUMMY_IN.match(piece)
    return match.group(1).strip() if match else piece


def _identifiers(text: str) -> set[str]:
    """The names written in `text`, outside string literals."""
    outside = dict(_outside_quotes(text))
    # a space for each char of a literal keeps the names around it apart
    code = "".join(outside.get(position, " ") for position in range(len(text)))
    return set(_IDENTIFIER.findall(code))


def _uses(
    declaration: _Declaration, names: _Names
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Sorted names of the sets, parameters and variables its definition uses,
    including in its indexing and conditions. AMPL forbids a dummy index named
    like a component, so every name found is one."""
    used = _identifiers((declaration.indexing or "") + " " + declaration.definition())
    return (
        tuple(sorted(used & names.sets)),
        tuple(sorted(used & names.parameters)),
        tuple(sorted(used & names.variables)),
    )


def _label(value: Any) -> Label:
    return value if isinstance(value, str | int | float) else str(value)


def _index(key: Any, arity: int) -> Index:
    """An amplpy key as an index: () for a scalar entity."""
    if arity == 0:
        return ()
    keys = key if isinstance(key, tuple) else (key,)
    return tuple(_label(k) for k in keys)


def _member(member: Any) -> Index:
    if isinstance(member, tuple):
        return tuple(_label(m) for m in member)
    return (_label(member),)


def _rows(
    model: AMPL, name: str, arity: int, suffixes: Iterable[str]
) -> list[tuple[Index, tuple[Any, ...]]]:
    """(index, suffix values) of each instance of `name`, in AMPL's order."""
    rows = model.get_data(*(f"{name}.{suffix}" for suffix in suffixes)).to_list()
    result = []
    for row in rows:
        row = row if isinstance(row, tuple) else (row,)
        result.append((_index(row[:arity], arity), row[arity:]))
    return result


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return None if math.isnan(value) else float(value)


def _bound(value: Any) -> float | None:
    """A finite bound as a float; None for no bound (an infinite one)."""
    number = _number(value)
    return number if number is not None and math.isfinite(number) else None


def _marginal(value: Any, has_duals: bool) -> float | None:
    """A dual or reduced cost: None without duals; 0.0 for -0.0."""
    number = _bound(value) if has_duals else None
    return number + 0.0 if number is not None else None


def _set(name: str, entity: Any, declaration: _Declaration, names: _Names) -> ModelSet:
    return ModelSet(
        name=name,
        doc=declaration.doc,
        domain=_within(declaration.rest, names),
        members=tuple(_member(m) for m in entity.get_values().to_list()),
    )


def _within(attributes: str, names: _Names) -> tuple[str, ...]:
    """The sets of a `within` clause, one per position; () unless it is written
    with the names of sets of the model (`within I`, `within {I, J}`)."""
    match = re.search(r"\bwithin\s+(.*)$", attributes)
    if match is None:
        return ()
    clause = match.group(1)
    if clause.startswith("{"):
        end = _closing_brace(clause, 0)
        if clause[end + 1 :].strip():
            return ()
        pieces = [
            _piece_set(p) for p in _split_top_level(clause[1:end], ",") if ":" not in p
        ]
    else:
        pieces = [clause.split()[0]]
    if not pieces or any(piece not in names.sets for piece in pieces):
        return ()
    return tuple(pieces)


def _indexed_set(name: str, entity: Any, declaration: _Declaration) -> IndexedSet:
    arity = entity.indexarity()
    return IndexedSet(
        name=name,
        doc=declaration.doc,
        index_sets=declaration.index_sets(),
        members=tuple(
            SetMembers(
                index=_index(key, arity),
                members=tuple(_member(m) for m in instance.get_values().to_list()),
            )
            for key, instance in entity.instances()
        ),
    )


def _parameter_value(value: Any) -> Label | None:
    """A number as a float, a symbolic value as a text; None for no value."""
    if isinstance(value, str):
        return value
    return _number(value)


def _parameter(model: AMPL, name: str, entity: Any) -> Parameter:
    declaration = _declaration(model, name)
    defined = _DEFINED.search(declaration.rest) is not None
    arity = entity.indexarity()
    if arity == 0:
        try:
            raw = entity.value()
        except Exception:  # AMPL has no value for it
            raw = None
        values = (ParameterValue(index=(), value=_parameter_value(raw)),)
    else:
        if (defined or entity.has_default()) and declaration.indexing is not None:
            # Its data holds only the indexes given a value; list every index
            dummies = [f"{_DUMMY}{k}" for k in range(1, arity + 1)]
            joined = ", ".join(dummies)
            dummy = dummies[0] if arity == 1 else f"({joined})"
            data = model.get_data(
                f"{{{dummy} in {{{declaration.indexing}}}}} {name}[{joined}]"
            ).to_dict()
        else:
            data = entity.get_values().to_dict()
        values = tuple(
            ParameterValue(index=_index(key, arity), value=_parameter_value(value))
            for key, value in data.items()
            if value is not None
        )
    return Parameter(
        name=name,
        doc=declaration.doc,
        index_sets=declaration.index_sets() if arity else (),
        values=values,
        # `let` cannot change a parameter defined with = in the model
        mutable=not defined,
    )


def _value_domain(declaration: _Declaration) -> str:
    """`binary`, `integer` or `continuous`, as the variable is declared."""
    words = _identifiers(declaration.rest)
    if "binary" in words:
        return "binary"
    if "integer" in words:
        return "integer"
    return "continuous"


def _variable(
    model: AMPL, name: str, entity: Any, solved: bool, has_duals: bool
) -> Variable:
    declaration = _declaration(model, name)
    arity = entity.indexarity()
    values = []
    for index, (value, lower, upper, reduced_cost, status) in _rows(
        model, name, arity, ("val", "lb0", "ub0", "rc", "astatus")
    ):
        values.append(
            VariableValue(
                index=index,
                value=_number(value) if solved else None,
                lower=_bound(lower),
                upper=_bound(upper),
                fixed=status == "fix",
                # A defined variable ("sub") is substituted: the solver never sees it
                reduced_cost=_marginal(reduced_cost, has_duals and status != "sub"),
            )
        )
    return Variable(
        name=name,
        doc=declaration.doc,
        index_sets=declaration.index_sets() if arity else (),
        value_domains=(_value_domain(declaration),),
        values=tuple(values),
    )


def _sense(lower: float | None, upper: float | None) -> ConstraintSense | None:
    if lower is not None and lower == upper:
        return "=="
    if lower is not None and upper is not None:
        return "range"
    if upper is not None:
        return "<="
    if lower is not None:
        return ">="
    return None


def _constraint_values(
    model: AMPL, name: str, arity: int, solved: bool, has_duals: bool
) -> tuple[tuple[ConstraintValue, ...], bool]:
    """Its instances not dropped (`drop`), and whether it had any (dropped or
    not)."""
    try:
        rows = _rows(model, name, arity, ("body", "lb", "ub", "dual", "astatus"))
    except Exception:
        # A logical constraint has no body nor bounds: only its instances
        try:
            statuses = _rows(model, name, arity, ("astatus",))
        except Exception:
            return (), False
        values = tuple(
            ConstraintValue(index=index, body=None)
            for index, (status,) in statuses
            if status != "drop"
        )
        return values, bool(statuses)
    values = tuple(
        ConstraintValue(
            index=index,
            body=_number(body) if solved else None,
            lower=_bound(lower),
            upper=_bound(upper),
            dual=_marginal(dual, has_duals),
        )
        for index, (body, lower, upper, dual, status) in rows
        if status != "drop"
    )
    return values, bool(rows)


def _constraint(
    model: AMPL,
    name: str,
    entity: Any,
    names: _Names,
    solved: bool,
    has_duals: bool,
) -> Constraint | None:
    """The constraint `name`; None if every instance it has is dropped (`drop`,
    by the model or a code change)."""
    arity = entity.indexarity()
    values, has_instances = _constraint_values(model, name, arity, solved, has_duals)
    if has_instances and not values:
        return None
    declaration = _declaration(model, name)
    senses: dict[ConstraintSense, None] = {}
    for value in values:
        sense = _sense(value.lower, value.upper)
        if sense is None:
            senses = {}
            break
        senses[sense] = None
    sets, parameters, variables = _uses(declaration, names)
    return Constraint(
        name=name,
        doc=declaration.doc,
        index_sets=declaration.index_sets() if arity else (),
        expression=declaration.text,
        # No instances: its indexing is empty (e.g. a condition that never holds);
        # it is kept, as GAMSPy keeps an equation without records
        size=len(values) or None,
        senses=tuple(senses) or None,
        sets=sets,
        parameters=parameters,
        variables=variables,
        values=values,
    )


@dataclass(frozen=True)
class _CurrentObjective:
    """The objective the solver optimizes."""

    name: str
    declaration: _Declaration
    value: float | None

    def component(self, names: _Names) -> Objective:
        _, parameters, variables = _uses(self.declaration, names)
        sense: Literal["minimize", "maximize"] = (
            "maximize" if self.declaration.text.startswith("maximize") else "minimize"
        )
        return Objective(
            name=self.name,
            doc=self.declaration.doc,
            sense=sense,
            expression=self.declaration.definition(),
            parameters=parameters,
            variables=variables,
        )


def _ampl_label(label: Label) -> str:
    return f"'{label}'" if isinstance(label, str) else str(label)


def _objective(model: AMPL, solved: bool) -> _CurrentObjective:
    """The first objective instance not dropped, which is the one AMPL's solvers
    optimize (`objective o;` drops the others); ValueError if there is none."""
    for name, entity in model.get_objectives():
        arity = entity.indexarity()
        for key, instance in entity.instances():
            if instance.astatus() == "drop":
                continue
            index = _index(key, arity)
            instance_name = (
                f"{name}[{','.join(_ampl_label(k) for k in index)}]" if index else name
            )
            return _CurrentObjective(
                name=instance_name,
                declaration=_declaration(model, name),
                value=_number(instance.value()) if solved else None,
            )
    raise ValueError(
        "The AMPL model has no objective; for now a model must minimize or "
        "maximize one."
    )


def _problem_type(model: AMPL) -> Literal["LP", "MIP", "other"]:
    """LP or MIP from the problem AMPL sends to the solver, after presolve;
    "other" if it has a nonlinear objective or constraint, a logical or a
    complementarity constraint."""
    try:
        if any(
            model.get_value(stat) for stat in ("_snnlobjs", "_snnlcons", "_snlogcons")
        ) or model.get_value("_snccons"):
            return "other"
        if model.get_value("_snivars") or model.get_value("_snbvars"):
            return "MIP"
    except Exception:
        return "other"
    return "LP"
