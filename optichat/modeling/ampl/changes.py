"""Applying typed model changes (optichat/modeling/changes.py) to an AMPL model
(T4 of odd/tasks/ampl-language.md, S5)."""

import itertools
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

from amplpy import AMPL

from optichat.modeling.changes import (
    BoundChange,
    CodeChange,
    DeactivateChange,
    FixChange,
    LinearConstraintChange,
    ModelChange,
    ParameterChange,
    Ref,
    RelaxChange,
    Term,
    UnfixChange,
    run_code,
)
from optichat.modeling.structure import Index, Label
from optichat.modeling.termination import has_solution
from optichat.modeling.versions import Relaxation, RelaxedLimit

AUXILIARY_PREFIX = "_optichat_"
"""The start of the names of the components apply_changes adds to a model (the
parameters that change variable bounds, see _redeclare; a relaxed constraint's
slacks and penalties, see _RELAX): they are OptiChat's, not the model's."""

_RELAX = f"{AUXILIARY_PREFIX}relax_"
"""The start of the names of what a RelaxChange adds for the constraint <c>:
the slacks `_optichat_relax_<c>_l` and `_optichat_relax_<c>_u` and the
penalties `_optichat_relax_<c>_p`, over the constraint's indexing."""

_NONZERO = 1e-9
"""The smallest slack reported as a limit that gives way."""

_SIDES: tuple[tuple[Literal["lower", "upper"], str], ...] = (
    ("lower", "l"),
    ("upper", "u"),
)
"""Each side of a relaxed constraint and the last letter of its slack's name."""


def apply_changes(model: AMPL, changes: Sequence[ModelChange]) -> AMPL:
    """Apply `changes` to `model`, in order (see ModelingLanguage.apply_changes),
    and return the model to use from then on: `model`, changed in place, unless
    a code change bound another AMPL object to `model`.

    A parameter entry is set with AMPL's `let` (an entry its parameter lists no
    value for, a default, too). Fixing and unfixing use AMPL's own `fix`/`unfix`,
    which keep the variable's bounds, so unfixing gives back the bounds it had
    before, however it was fixed (as Pyomo).

    AMPL computes a variable's bounds from its declaration: `.lb`/`.ub` cannot
    be assigned (`let x.ub` is "not an assignable suffix") and an added
    constraint could only tighten them. So the first bound change of a variable
    redeclares it (_redeclare), with each bound overridable per instance by
    parameters added to the model, and later ones only set those parameters. The
    other instances keep their declared bound expressions (they still follow the
    parameters in them), and the variable keeps the rest of its declaration:
    e.g. `binary` still keeps its bounds 0..1 in force, like Pyomo's Binary.

    A constraint, or one instance, is deactivated with AMPL's `drop`, which the
    saved snapshot keeps. A later data change (`let`, a redeclared variable)
    makes AMPL take a dropped instance back, so every instance already dropped
    before this call is dropped again after all the changes, with those this
    call deactivates.

    A linear constraint is declared with `subject to`, indexed over its
    `for_each` sets, with a `sum` over each term's `sum_over` sets.

    The first time a constraint is relaxed, it is redeclared (`redeclare
    subject to`, same name and indexing) with the slacks raising and lowering
    its body (as the elastic model does, ampl/diagnosis._relaxed), each slack
    bounded to 0 where its penalty parameter is 0, and the objective is
    redeclared paying the penalty times the slacks, added when it minimizes,
    subtracted when it maximizes. A relaxation then only sets penalties (see
    _RELAX).

    A code change runs with `model`, the AMPL object, as its only global (it
    changes the model with `model.eval(...)`; changes.run_code); the saved
    snapshot keeps what it did.
    """
    drops = _dropped(model)
    for change in changes:
        match change:
            case ParameterChange():
                _set_parameter(model, change)
            case BoundChange():
                _set_bound(model, change)
            case FixChange():
                _instance(model, change.variable, change.index).fix(change.value)
            case UnfixChange():
                _instance(model, change.variable, change.index).unfix()
            case DeactivateChange():
                _constraint(model, change.constraint, change.index)  # checks it
                drops.append((change.constraint, change.index or None))
            case LinearConstraintChange():
                _add_linear_constraint(model, change)
            case RelaxChange():
                _relax(model, change)
            case CodeChange():
                model = run_code(model, change, AMPL, "AMPL object")
    # By name, after the changes: redeclaring a relaxed constraint replaces the
    # amplpy objects of its instances
    for name, index in drops:
        _constraint(model, name, index).drop()
    return model


def _key(index: Index) -> object:
    """The amplpy key of the entry at `index`: the label for a one-dimensional
    index, the tuple otherwise."""
    return index[0] if len(index) == 1 else tuple(index)


def _names(entities) -> set[str]:
    return {name for name, _ in entities if not name.startswith(AUXILIARY_PREFIX)}


def _set_parameter(model: AMPL, change: ParameterChange) -> None:
    name, index = change.parameter, change.index
    if name not in _names(model.get_parameters()):
        raise ValueError(f"The model has no parameter named '{name}'.")
    parameter = model.param[name]
    if len(index) != parameter.indexarity():
        raise ValueError(f"The parameter '{name}' has no entry at {index}.")
    try:
        if index:
            parameter[_key(index)] = change.value
        else:
            parameter.set(change.value)
    except RuntimeError as e:
        if "invalid subscript" in str(e):
            raise ValueError(f"The parameter '{name}' has no entry at {index}.") from e
        raise ValueError(f"The parameter '{name}' cannot be set: {e}") from e


def _instance(model: AMPL, name: str, index: Index):
    """The amplpy instance of the variable `name` at `index` (the variable itself
    if it is scalar), checked to be one it has."""
    if name not in _names(model.get_variables()):
        raise ValueError(f"The model has no variable named '{name}'.")
    variable = model.var[name]
    arity = variable.indexarity()
    if len(index) != arity:
        raise ValueError(f"The variable '{name}' has no instance at {index}.")
    if not arity:
        return variable
    instances = {
        key if isinstance(key, tuple) else (key,) for key, _ in variable.instances()
    }
    if tuple(index) not in instances:
        raise ValueError(f"The variable '{name}' has no instance at {index}.")
    return variable[_key(index)]


def _constraint(model: AMPL, name: str, index: Index | None):
    """The amplpy constraint `name`, or its instance at `index`, checked to be
    one it has."""
    if name not in _names(model.get_constraints()):
        raise ValueError(f"The model has no constraint named '{name}'.")
    constraint = model.get_constraint(name)
    if not index:
        return constraint
    instances = {
        key if isinstance(key, tuple) else (key,) for key, _ in constraint.instances()
    }
    if len(index) != constraint.indexarity() or tuple(index) not in instances:
        raise ValueError(f"The constraint '{name}' has no instance at {index}.")
    # amplpy's stubs type the key as a tuple, though a label is accepted too
    return constraint[cast(Any, _key(index))]


def _dropped(model: AMPL) -> list[tuple[str, Index | None]]:
    """The model's own constraints, and the instances, that are dropped now:
    (name, index), the index None for a scalar constraint. Each constraint's
    statuses come in one read (`name.astatus`), as the structure reads them,
    not one per instance.

    Reading a suffix makes AMPL generate the problem, and its presolve raises
    on a model it finds infeasible ("constraint ... cannot hold"), which an
    infeasible version to change (e.g. to relax) is: so presolve is off for the
    read, and set back after."""
    dropped: list[tuple[str, Index | None]] = []
    presolve = model.get_option("presolve")
    model.option["presolve"] = 0
    try:
        for name, constraint in model.get_constraints():
            if name.startswith(AUXILIARY_PREFIX):
                continue
            arity = constraint.indexarity()
            for row in model.get_data(f"{name}.astatus").to_list():
                row = row if isinstance(row, tuple) else (row,)
                if row[arity] != "drop":
                    continue
                index = cast(Index, tuple(row[:arity])) if arity else None
                dropped.append((name, index))
    finally:
        model.option["presolve"] = presolve if presolve is not None else 10
    return dropped


def _relax(model: AMPL, change: RelaxChange) -> None:
    """Relax the constraint (or instance) `change` names (see apply_changes)."""
    # ampl/diagnosis.py imports this module (AUXILIARY_PREFIX)
    from optichat.modeling.ampl.diagnosis import _indexing, _relaxed
    from optichat.modeling.ampl.structure import _declaration

    name = change.constraint
    _constraint(model, name, change.index)  # checks it
    lower, upper, penalty = (f"{_RELAX}{name}_{side}" for side in "lup")
    declaration = _declaration(model, name)
    indexing, dummies = _indexing(
        model, declaration.indexing, f"{AUXILIARY_PREFIX}relax_index_"
    )
    subscript = f"[{', '.join(dummies)}]" if dummies else ""
    if penalty not in {n for n, _ in model.get_parameters()}:
        try:
            relaxed = _relaxed(
                declaration.definition(), f"{lower}{subscript}", f"{upper}{subscript}"
            )
        except ValueError as e:
            raise ValueError(f"The constraint '{name}' cannot be relaxed: {e}") from e
        statements = [f"param {penalty}{indexing} default 0;"]
        for slack in (lower, upper):
            statements.append(
                f"var {slack}{indexing} >= 0, <= if {penalty}{subscript} > 0 then "
                "Infinity else 0;"
            )
        statements.append(f"redeclare subject to {name}{indexing}: {relaxed};")
        paid = f"{penalty}{subscript} * ({lower}{subscript} + {upper}{subscript})"
        if indexing:
            paid = f"sum {indexing} {paid}"
        statements.append(_objective_paying(model, paid))
        try:
            model.eval("\n".join(statements))
        except Exception as e:  # amplpy raises several kinds; none should pass
            raise ValueError(f"The constraint '{name}' cannot be relaxed: {e}") from e
    value = _number(change.penalty)
    if change.index:
        # amplpy's stubs type the key as a tuple, though a label is accepted too
        model.param[penalty][cast(Any, _key(change.index))] = change.penalty
    elif indexing:
        model.eval(f"let {indexing} {penalty}{subscript} := {value};")
    else:
        model.eval(f"let {penalty} := {value};")


def _objective_paying(model: AMPL, paid: str) -> str:
    """The statement that redeclares the model's objective to pay `paid`: plus
    it when it minimizes, minus when it maximizes."""
    from optichat.modeling.ampl.structure import _objective

    objective = _objective(model, solved=False)
    if "[" in objective.name:
        raise ValueError(
            f"The objective '{objective.name}' is indexed, so it cannot pay the "
            "penalty of a relaxed constraint."
        )
    declaration = objective.declaration
    maximize = declaration.text.startswith("maximize")
    sense, operator = ("maximize", "-") if maximize else ("minimize", "+")
    doc = ""
    if declaration.doc:
        doc = " '" + declaration.doc.replace("'", "''") + "'"
    return (
        f"redeclare {sense} {objective.name}{doc}: ({declaration.definition()}) "
        f"{operator} {paid};"
    )


def relaxation(model: AMPL) -> Relaxation | None:
    """What the model's relaxed constraints did in its last solve; None if it
    has none."""
    from optichat.modeling.ampl.solver import to_termination_condition
    from optichat.modeling.ampl.structure import _index, _objective

    relaxed = [
        n.removeprefix(_RELAX).removesuffix("_p")
        for n, _ in model.get_parameters()
        if n.startswith(_RELAX) and n.endswith("_p")
    ]
    if not relaxed:
        return None
    termination = to_termination_condition(model.solve_result_num)
    if not has_solution(termination):
        return Relaxation(objective_value=None, objective_without_penalty=None)
    objective = _objective(model, solved=True).value
    if objective is None:
        return Relaxation(objective_value=None, objective_without_penalty=None)
    limits = []
    paid = 0.0
    for name in relaxed:
        arity = model.get_constraint(name).indexarity()
        penalties = _values(model, f"{_RELAX}{name}_p", arity)
        for side, letter in _SIDES:
            for key, amount in _values(
                model, f"{_RELAX}{name}_{letter}", arity
            ).items():
                paid += penalties.get(key, 0.0) * amount
                if amount > _NONZERO:
                    limits.append(
                        RelaxedLimit(
                            constraint=name,
                            index=_index(key, arity),
                            side=side,
                            amount=amount,
                        )
                    )
    maximize = _objective(model, solved=False).declaration.text.startswith("maximize")
    return Relaxation(
        objective_value=objective,
        objective_without_penalty=objective + paid if maximize else objective - paid,
        limits=tuple(limits),
    )


def _values(model: AMPL, name: str, arity: int) -> dict[Any, float]:
    """The value of each instance of the parameter or variable `name`, by its
    amplpy key (a tuple of labels; () for a scalar one)."""
    values = {}
    for row in model.get_data(name).to_list():
        row = row if isinstance(row, tuple) else (row,)
        values[tuple(row[:arity])] = float(cast(float, row[arity]))
    return values


def _add_linear_constraint(model: AMPL, change: LinearConstraintChange) -> None:
    """Declare `change` in `model`: `subject to <name> {<t> in <set>, ...}:
    <terms> <sense> <rhs>;`. The names (validated by validate_changes) and the
    model's set and variable names are written as they are; a binding's name is
    its dummy when it is a plain name the model does not use and AMPL does not
    reserve, otherwise one of OptiChat's own (`_optichat_i<n>`); labels are
    written as AMPL literals."""
    taken = {
        name
        for entities in (
            model.get_sets(),
            model.get_parameters(),
            model.get_variables(),
            model.get_constraints(),
            model.get_objectives(),
        )
        for name, _ in entities
    }
    dummies: dict[str, str] = {}
    numbers = itertools.count(1)

    def indexing(bindings) -> str:
        items = []
        for binding in bindings:
            dummy = binding.name
            if (
                not _DUMMY.fullmatch(dummy)
                or dummy in taken
                or dummy.casefold() in _RESERVED
            ):
                dummy = f"{AUXILIARY_PREFIX}i{next(numbers)}"
            dummies[binding.name] = dummy
            items.append(f"{dummy} in {binding.set}")
        return "{" + ", ".join(items) + "}" if items else ""

    over = indexing(change.for_each)
    body = ""
    for number, term in enumerate(change.terms):
        text = _term_text(term, dummies, indexing)
        if number == 0:
            body = f"-{text}" if term.coefficient < 0 else text
        else:
            body += f" - {text}" if term.coefficient < 0 else f" + {text}"
    sense = "=" if change.sense == "==" else change.sense
    statement = f"subject to {change.name}{over}: {body} {sense} {_number(change.rhs)};"
    try:
        model.eval(statement)
    except Exception as e:  # amplpy raises several kinds; none should pass silently
        raise ValueError(
            f"The constraint '{change.name}' cannot be added to the AMPL model: {e}"
        ) from e


_DUMMY = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_RESERVED = frozenset(
    {
        "all", "and", "binary", "by", "check", "complements", "contains",
        "cross", "current", "default", "diff", "dimen", "div", "else",
        "environ", "exists", "forall", "if", "in", "infinity", "initial",
        "inout", "integer", "inter", "less", "local", "logical", "max", "maximize",
        "min", "minimize", "mod", "not", "option", "or", "out", "param", "prod",
        "set", "setof", "subject", "subj", "suffix", "sum", "symbolic",
        "symdiff", "table", "then", "to", "union", "until", "var", "while",
        "within",
    }
)  # fmt: skip
"""AMPL's reserved words (casefolded) and others a dummy should not be, which
a binding's name is never written as: it gets a dummy of OptiChat's own."""


def _term_text(term: Term, dummies: dict[str, str], indexing) -> str:
    """`term` in AMPL without the sign of its coefficient (the caller adds or
    subtracts it): `<size> * <variable>[<index>]`, the size left out when it is
    1, inside a `sum` over its `sum_over` sets if it has any."""
    over = indexing(term.sum_over)
    index = [
        dummies[label.ref] if isinstance(label, Ref) else _literal(label)
        for label in term.index
    ]
    text = f"{term.variable}[{', '.join(index)}]" if index else term.variable
    size = abs(term.coefficient)
    if size != 1:
        text = f"{_number(size)} * {text}"
    return f"(sum {over} {text})" if over else text


def _number(value: float) -> str:
    return repr(float(value))


def _literal(label: Label) -> str:
    """`label` as an AMPL literal: a number as a number, a text quoted, with its
    quotes doubled."""
    if isinstance(label, str):
        return "'" + label.replace("'", "''") + "'"
    return repr(label)


def _set_bound(model: AMPL, change: BoundChange) -> None:
    _instance(model, change.variable, change.index)  # checks it exists
    side = "lb" if change.side == "lower" else "ub"
    override, value = _bound_parameters(change.variable, side)
    if override not in {name for name, _ in model.get_parameters()}:
        _redeclare(model, change.variable)
    bound = change.value
    if bound is None:
        bound = float("-inf") if side == "lb" else float("inf")
    if change.index:
        key = _key(change.index)
        model.param[value][key] = bound
        model.param[override][key] = 1
    else:
        model.param[value].set(bound)
        model.param[override].set(1)


def _bound_parameters(variable: str, side: str) -> tuple[str, str]:
    """The names of the parameters _redeclare adds for the `side` ("lb" or "ub")
    bound of `variable`: whether an instance's bound is overridden (0/1) and its
    bound then."""
    return (
        f"{AUXILIARY_PREFIX}{side}_set_{variable}",
        f"{AUXILIARY_PREFIX}{side}_{variable}",
    )


def _redeclare(model: AMPL, name: str) -> None:
    """Redeclare the variable `name` so that each bound of each instance can be
    set by parameters: `>= if <lb_set>[i] then <lb>[i] else (<declared lower
    bound>)`, and alike for the upper one, with the parameters (indexed as the
    variable, 0 by default) declared first.

    The declaration is read back from AMPL (`show`) and kept but for its bounds
    (`>=`, `<=` or `in interval[...]`); its indexing gets a dummy for each
    position that has none, so the parameters can be subscripted. AMPL keeps the
    variable's values, fixes and the constraints using it.
    """
    declaration = _Declaration.parse(model.get_output(f"show {name};"))
    indexing, dummies = _indexing_with_dummies(
        model, declaration.indexing, model.var[name].indexarity()
    )
    subscript = f"[{', '.join(dummies)}]" if dummies else ""
    statements = []
    bounds = []
    for side, operator, declared, unbounded in (
        ("lb", ">=", declaration.lower, "-Infinity"),
        ("ub", "<=", declaration.upper, "Infinity"),
    ):
        override, value = _bound_parameters(name, side)
        statements.append(f"param {override}{indexing} binary default 0;")
        statements.append(f"param {value}{indexing} default 0;")
        bounds.append(
            f"{operator} if {override}{subscript} then {value}{subscript} "
            f"else ({declared or unbounded})"
        )
    attributes = " ".join([*declaration.others, *bounds])
    statements.append(f"redeclare var {declaration.head}{indexing} {attributes};")
    try:
        model.eval("\n".join(statements))
    except Exception as e:  # amplpy raises several kinds; none should pass silently
        raise ValueError(
            f"The bounds of the AMPL variable '{name}' cannot be changed: {e}"
        ) from e


_TOKEN = re.compile(
    r"""
    (?P<string>'(?:[^']|'')*'|"(?:[^"]|"")*")
    |(?P<word>[A-Za-z_][A-Za-z0-9_]*)
    |(?P<operator>>=|<=|==|!=|<>|:=|\.\.|[=<>{}()\[\],:;])
    |(?P<other>\S)
    """,
    re.VERBOSE,
)
_ATTRIBUTE_WORDS = frozenset(
    {"binary", "integer", "symbolic", "default", "in", "coeff", "cover", "obj"}
)
_ATTRIBUTE_OPERATORS = frozenset({">=", "<=", ":=", "="})
_INTERVAL = re.compile(r"in\s+interval\s*\[(?P<bounds>.*)\]", re.DOTALL)


@dataclass(frozen=True)
class _Token:
    kind: str
    text: str
    start: int
    end: int


def _tokens(text: str) -> list[_Token]:
    return [
        _Token(m.lastgroup or "other", m.group(), m.start(), m.end())
        for m in _TOKEN.finditer(text)
    ]


def _top_level(tokens: list[_Token]):
    """Each token with whether it is outside every bracket and `if` condition
    (between `if` and its `then`) of `tokens`."""
    depth = conditions = 0
    for token in tokens:
        if token.text in "([{" and token.kind == "operator":
            depth += 1
        elif token.text in ")]}" and token.kind == "operator":
            depth -= 1
        elif depth == 0 and token.text == "if":
            conditions += 1
        elif depth == 0 and token.text == "then":
            conditions -= 1
        yield token, depth == 0 and conditions == 0 and token.text not in "([{"


def _split(text: str, separator: str) -> list[str]:
    """`text` split at its top-level `separator`s."""
    parts, start = [], 0
    for token, top in _top_level(_tokens(text)):
        if top and token.text == separator:
            parts.append(text[start : token.start].strip())
            start = token.end
    parts.append(text[start:].strip())
    return parts


@dataclass(frozen=True)
class _Declaration:
    """A variable declaration as AMPL's `show` prints it."""

    head: str
    """`<name>` and its alias, if any."""
    indexing: str
    """Its indexing expression, `{...}`; "" for a scalar variable."""
    lower: str | None
    upper: str | None
    """Its declared bound expressions, None if it declares none."""
    others: tuple[str, ...]
    """Its other attributes, as written (e.g. `integer`, `:= 2`)."""

    @classmethod
    def parse(cls, text: str) -> "_Declaration":
        text = text.strip()
        tokens = _tokens(text)
        if len(tokens) < 2 or tokens[0].text != "var" or tokens[1].kind != "word":
            raise ValueError(f"Unexpected AMPL variable declaration: {text!r}")
        position = 2
        if position < len(tokens) and tokens[position].kind == "string":
            position += 1
        head = text[tokens[1].start : tokens[position - 1].end]
        indexing = ""
        if position < len(tokens) and tokens[position].text == "{":
            depth = 0
            for end, token in enumerate(tokens[position:], start=position):
                depth += {"{": 1, "}": -1}.get(token.text, 0)
                if depth == 0:
                    break
            indexing = text[tokens[position].start : tokens[end].end]
            position = end + 1
        attributes: list[str] = []
        start = None
        rest = tokens[position:]
        for token, top in _top_level(rest):
            starts = top and (
                token.text in _ATTRIBUTE_OPERATORS
                or (token.kind == "word" and token.text in _ATTRIBUTE_WORDS)
            )
            if top and token.text in {",", ";"} or starts:
                if start is not None:
                    attributes.append(text[start : token.start].strip())
                start = None if token.text in {",", ";"} else token.start
        if start is not None:
            attributes.append(text[start:].strip())
        lower = upper = None
        others = []
        for attribute in attributes:
            interval = _INTERVAL.fullmatch(attribute)
            if attribute.startswith(">="):
                lower = attribute[2:].strip()
            elif attribute.startswith("<="):
                upper = attribute[2:].strip()
            elif interval:
                bounds = _split(interval["bounds"], ",")
                if len(bounds) != 2:
                    raise ValueError(f"Unexpected AMPL interval: {attribute!r}")
                lower, upper = bounds
            elif attribute.split()[0] == "in":
                raise ValueError(
                    f"its values are declared `{attribute}`, which OptiChat cannot "
                    "combine with other bounds"
                )
            else:
                others.append(attribute)
        return cls(head, indexing, lower, upper, tuple(others))


def _indexing_with_dummies(
    model: AMPL, indexing: str, arity: int
) -> tuple[str, list[str]]:
    """`indexing` with a dummy for every position of each of its sets that has
    none, and every dummy, in order.

    A set without dummies gets as many as its dimension: the variable's arity
    minus the others' if it is the only one, otherwise the first number of
    dummies AMPL accepts for it (after the sets before it)."""
    if not indexing:
        return "", []
    inner = indexing.strip()[1:-1]
    parts = _split(inner, ":")
    members, condition = parts[0], ":".join(parts[1:])
    items = _split(members, ",")
    dummies_of: list[list[str] | None] = []
    for item in items:
        top_in = next(
            (t for t, top in _top_level(_tokens(item)) if top and t.text == "in"),
            None,
        )
        if top_in is None:
            dummies_of.append(None)
        else:
            dummies_of.append(
                [t.text for t in _tokens(item[: top_in.start]) if t.kind == "word"]
            )
    missing = [i for i, d in enumerate(dummies_of) if d is None]
    remaining = arity - sum(len(d) for d in dummies_of if d is not None)
    counter = iter(range(1, arity + 1))
    new_items: list[str] = []
    for position, item in enumerate(items):
        dummies = dummies_of[position]
        if dummies is not None:
            new_items.append(item)
            continue
        if position == missing[-1]:
            dimension = remaining
        else:
            dimension = _dimension(model, new_items, item, remaining)
        names = [f"{AUXILIARY_PREFIX}d{next(counter)}" for _ in range(dimension)]
        dummies_of[position] = names
        remaining -= dimension
        tuple_ = names[0] if len(names) == 1 else f"({', '.join(names)})"
        new_items.append(f"{tuple_} in {item}")
    dummies = [name for names in dummies_of if names for name in names]
    condition = f": {condition}" if condition else ""
    return "{" + ", ".join(new_items) + condition + "}", dummies


def _dimension(model: AMPL, before: list[str], item: str, most: int) -> int:
    """The dimension of the set `item` of an indexing expression, after the
    (dummied) sets `before`."""
    for dimension in range(1, most + 1):
        names = [f"{AUXILIARY_PREFIX}p{i}" for i in range(dimension)]
        tuple_ = names[0] if dimension == 1 else f"({', '.join(names)})"
        try:
            model.get_value(f"card({{{', '.join([*before, f'{tuple_} in {item}'])}}})")
        except Exception:
            continue
        return dimension
    raise ValueError(f"Cannot tell the dimension of the AMPL set {item!r}.")
