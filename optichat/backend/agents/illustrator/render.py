from collections.abc import Callable, Sequence

from optichat.backend.initialization import InitializedModel, UploadedFile
from optichat.modeling.diagnosis import Diagnosis, IisMember, Violation
from optichat.modeling.structure import (
    Constraint,
    ExpressionForm,
    Index,
    IndexedSet,
    Label,
    ModelSet,
    NamedExpression,
    Objective,
    Parameter,
    ParameterValue,
    SetAlias,
    SetMembers,
    Variable,
    VariableValue,
)

MAX_ITEMS = 20
"""Most entries (values, members, instances) shown of one list; the rest are
counted."""
MAX_EXPRESSION_CHARS = 1500
"""Most characters shown of one expression; the rest are counted."""

EXPRESSION_NOTES: dict[ExpressionForm, str] = {
    "first_instance": (
        "The expression of an indexed component is its first instance, as an "
        "example: the modeling language keeps no generic form."
    ),
    "symbolic": (
        "The expression of an indexed component is its symbolic definition, "
        "shared by every instance."
    ),
}
"""How to read the expression of an indexed constraint or named expression, by
the structure's `expression_form`."""
IMMUTABLE_NOTE = (
    "An immutable parameter is replaced by its value when the model is built: "
    "expressions show the number, not its name, and do not list it."
)


def render_model_for_illustrator(model: InitializedModel) -> str:
    """`model` as the Markdown text the illustrator reads to describe it."""
    structure = model.structure
    expression_note = EXPRESSION_NOTES[structure.expression_form]
    parameter_notes = [parameter_note(structure.unlisted_parameter_value)]
    if any(not p.mutable for p in structure.parameters):
        parameter_notes.append(IMMUTABLE_NOTE)
    blocks = [
        _overview(model),
        _section("Objective", [structure.objective], _objective),
        _section("Sets", structure.sets, _set),
        _section("Indexed sets", structure.indexed_sets, _indexed_set),
        _section("Set aliases", structure.aliases, _alias),
        _section("Parameters", structure.parameters, _parameter, *parameter_notes),
        _section("Variables", structure.variables, _variable),
        _section(
            "Constraints",
            structure.constraints,
            lambda c: _constraint(c, model.source_code),
            expression_note,
        ),
        _section(
            "Named expressions",
            structure.expressions,
            lambda e: _named_expression(e, model.source_code),
            expression_note,
        ),
        _uploaded_files(model.uploaded_files),
        f"## Model file\n\n{_fenced(model.source_code, 'python')}",
    ]
    return "\n\n".join(block for block in blocks if block) + "\n"


def parameter_note(unlisted_value: float | None) -> str:
    """How to read the values listed of an indexed parameter, given the value of an
    index not listed (the structure's `unlisted_parameter_value`)."""
    if unlisted_value is None:
        return (
            "The values counted are the indexes that have one; any other index "
            "has no value."
        )
    return (
        "The values counted are the indexes the model stores; any other index has "
        f"the value {_number(unlisted_value)} (it is not stored)."
    )


def render_diagnosis(diagnosis: Diagnosis) -> str:
    """The "Infeasibility diagnosis" Markdown section of the illustrator's request:
    why the model is infeasible, as `diagnosis` found it."""
    lines = ["## Infeasibility diagnosis", "", _DIAGNOSIS_STATUS[diagnosis.status]]
    if diagnosis.status == "failed":
        lines[-1] += f" Reason: {diagnosis.message.strip()}"
    elif diagnosis.message.strip():
        lines += ["", f"Note: {diagnosis.message.strip()}"]
    if diagnosis.violations:
        count = len(diagnosis.violations)
        lines += [
            "",
            _VIOLATIONS_REDUCED if diagnosis.reduced else _VIOLATIONS_NOT_REDUCED,
            "",
            f"Violations ({count:,}):",
            "",
            *_items(diagnosis.violations, _violation, "violations"),
        ]
    if diagnosis.minimum_total_violation is not None:
        lines += [
            "",
            "Minimum total violation (the smallest possible sum of the amounts by "
            "which constraints must be violated for the model to become feasible, "
            "over all constraints; a reduced set minimizes how many constraints "
            "are violated instead, so its amounts can add up to more): "
            f"{_number(diagnosis.minimum_total_violation)}",
        ]
    if diagnosis.iis is None:
        lines += ["", "No irreducible infeasible subsystem (IIS) was computed."]
    elif diagnosis.iis:
        count = len(diagnosis.iis)
        lines += [
            "",
            f"Irreducible infeasible subsystem (IIS, {count:,} "
            f"{_plural(count, 'member', 'members')}): together these constraints "
            "and variable bounds cannot all hold, and removing any one of them "
            "leaves the others satisfiable.",
            "",
            *_items(diagnosis.iis, _iis_member, "members"),
        ]
    return "\n".join(lines) + "\n"


_DIAGNOSIS_STATUS = {
    "relaxable": (
        "The model is infeasible: no solution satisfies all its constraints. "
        "Violating the constraints listed below by the amounts shown makes it "
        "feasible."
    ),
    "bounds_conflict": (
        "The model is infeasible, and it stays infeasible even when every "
        "constraint may be violated: the conflict is in the variables themselves "
        "(their bounds, domains or integrality)."
    ),
    "failed": (
        "The model is infeasible: no solution satisfies all its constraints. The "
        "diagnosis of which constraints cause it did not finish."
    ),
}
_VIOLATIONS_REDUCED = (
    "These violations are a reduced set: violating only these constraints, by "
    "these amounts, is enough for the model to become feasible."
)
_VIOLATIONS_NOT_REDUCED = (
    "The time ran out before this set could be reduced: these are the violations "
    "of the least total violation found, and some of them may not be needed for "
    "the model to become feasible."
)
_SIDES = {
    "lower": "falls short of its lower bound by",
    "upper": "exceeds its upper bound by",
}
_IIS_KINDS = {
    "constraint": "constraint",
    "variable_lower_bound": "lower bound of the variable",
    "variable_upper_bound": "upper bound of the variable",
}


def _violation(violation: Violation) -> str:
    instance = _instance(violation.constraint, violation.index)
    return f"{instance} {_SIDES[violation.side]} {_number(violation.amount)}"


def _iis_member(member: IisMember) -> str:
    return f"{_IIS_KINDS[member.kind]} {_instance(member.component, member.index)}"


def _instance(name: str, index: Index | None) -> str:
    """A component instance as `name[index]`, or `name` if it is scalar."""
    if not index:
        return _code(name)
    return _code(f"{name}[{', '.join(map(_label, index))}]")


def _items[T](entries: Sequence[T], render: Callable[[T], str], noun: str) -> list[str]:
    """The first MAX_ITEMS entries as list items, then how many more there are."""
    lines = [f"- {render(entry)}" for entry in entries[:MAX_ITEMS]]
    hidden = len(entries) - MAX_ITEMS
    if hidden > 0:
        lines.append(f"- ... {hidden:,} more {noun} not shown")
    return lines


def _overview(model: InitializedModel) -> str:
    solution = model.structure.solution
    value = (
        "none (no solution was found)"
        if solution.objective_value is None
        else _number(solution.objective_value)
    )
    return "\n".join(
        [
            "# Optimization model",
            "",
            f"- Modeling language: {model.modeling_language}",
            f"- Problem type: {model.structure.problem_type}",
            f"- Solver result: {solution.status}",
            f"- Objective value: {value}",
        ]
    )


def _section[T](
    title: str, components: Sequence[T], render: Callable[[T], str], *notes: str | None
) -> str:
    """A `## title` section with one list item per component; empty if there are no
    components."""
    if not components:
        return ""
    lines = [f"## {title} ({len(components)})", ""]
    lines += [f"{note}\n" for note in notes if note]
    lines += [render(component) for component in components]
    return "\n".join(lines)


def _uploaded_files(files: Sequence[UploadedFile]) -> str:
    if not files:
        return ""
    lines = [
        f"## Other uploaded files ({len(files)})",
        "",
        "Their content is not included here.",
        "",
    ]
    lines += [f"- {_code(f.name)} ({_file_size(f)})" for f in files]
    return "\n".join(lines)


def _file_size(file: UploadedFile) -> str:
    """Its size in bytes and lines, or that it cannot be read."""
    size = f"{file.size_bytes:,} {_plural(file.size_bytes, 'byte', 'bytes')}"
    if file.line_count is None:
        return f"{size}, not text: cannot be read"
    if file.line_count == 0:
        return f"{size}, empty"
    return f"{size}, {file.line_count:,} {_plural(file.line_count, 'line', 'lines')}"


def _objective(objective: Objective) -> str:
    return _item(
        f"{_code(objective.name)} ({objective.sense}){_doc(objective.doc)}",
        f"expression: {_expression(objective.expression)}",
        _uses(
            parameters=objective.parameters,
            variables=objective.variables,
            named_expressions=objective.expressions,
        ),
    )


def _set(model_set: ModelSet) -> str:
    within = f" within ({', '.join(model_set.domain)})" if model_set.domain else ""
    head = f"{_code(model_set.name)}{within}{_doc(model_set.doc)}"
    return _item(f"{head}: {_members(model_set.members)}")


def _indexed_set(indexed_set: IndexedSet) -> str:
    def at(entry: SetMembers) -> str:
        return f"{_index(entry.index)}: {_members(entry.members)}"

    count = len(indexed_set.members)
    return _item(
        f"{_signature(indexed_set)}{_doc(indexed_set.doc)}: "
        f"members at {count:,} {_plural(count, 'index', 'indexes')}",
        _listing(indexed_set.members, at, "indexes", separator=" | "),
    )


def _alias(alias: SetAlias) -> str:
    return _item(
        f"{_code(alias.name)}{_doc(alias.doc)}: another name for "
        f"{_code(alias.alias_of)}"
    )


def _parameter(parameter: Parameter) -> str:
    head = f"{_signature(parameter)}{'' if parameter.mutable else ' (immutable)'}"
    head += _doc(parameter.doc)
    if not parameter.index_sets:
        (only,) = parameter.values or (ParameterValue(index=(), value=None),)
        return _item(f"{head}: {_value(only.value)}")

    def at(entry: ParameterValue) -> str:
        return f"{_index(entry.index)}: {_value(entry.value)}"

    count = len(parameter.values)
    if not count:
        return _item(f"{head}: no values")
    numbers = [v.value for v in parameter.values if isinstance(v.value, float)]
    return _item(
        f"{head}: {count:,} {_plural(count, 'value', 'values')}",
        _listing(parameter.values, at, "values"),
        _range(f"all {len(numbers):,} numeric values", numbers)
        if count > MAX_ITEMS and numbers
        else None,
    )


def _variable(variable: Variable) -> str:
    domains = (
        f" ({', '.join(variable.value_domains)})" if variable.value_domains else ""
    )
    head = f"{_signature(variable)}{domains}{_doc(variable.doc)}"
    values = variable.values
    bounds = {(v.lower, v.upper) for v in values}
    same_bounds = len(bounds) <= 1

    def at(entry: VariableValue) -> str:
        text = "no value" if entry.value is None else _number(entry.value)
        if not same_bounds:
            text += f" in {_bounds(entry.lower, entry.upper)}"
        return text + (" (fixed)" if entry.fixed else "")

    if not variable.index_sets and len(values) == 1:
        (only,) = values
        return _item(
            f"{head}: {at(only)}, bounds {_bounds(only.lower, only.upper)}"
            if same_bounds
            else f"{head}: {at(only)}"
        )
    count = len(values)
    if not count:
        return _item(f"{head}: no instances")
    fixed = sum(v.fixed for v in values)
    return _item(
        f"{head}: {count:,} {_plural(count, 'instance', 'instances')}",
        f"bounds of every instance: {_bounds(*bounds.pop())}" if same_bounds else None,
        f"fixed: {fixed:,} of {count:,} instances" if fixed else None,
        _solution_values(
            values, lambda v: v.value, lambda v: f"{_index(v.index)}: {at(v)}"
        ),
    )


def _constraint(constraint: Constraint, source_code: str) -> str:
    relations = (
        ", ".join(constraint.senses) if constraint.senses else "relation unknown"
    )
    return _item(
        f"{_signature(constraint)} ({relations}){_doc(constraint.doc)}"
        f"{_size(constraint.size, bool(constraint.index_sets))}",
        f"expression: {_expression(constraint.expression)}",
        _uses(
            sets=constraint.sets,
            parameters=constraint.parameters,
            variables=constraint.variables,
            named_expressions=constraint.expressions,
        ),
        _rule(constraint.rule_source, source_code),
    )


def _named_expression(expression: NamedExpression, source_code: str) -> str:
    return _item(
        f"{_signature(expression)}{_doc(expression.doc)}"
        f"{_size(expression.size, bool(expression.index_sets))}",
        "expression: "
        + (_expression(expression.expression) if expression.expression else "none"),
        _uses(
            parameters=expression.parameters,
            variables=expression.variables,
            named_expressions=expression.expressions,
        ),
        _solution_values(
            expression.values,
            lambda v: v.value,
            lambda v: (
                f"{_index(v.index)}: "
                + ("no value" if v.value is None else _number(v.value))
            ),
        ),
        _rule(expression.rule_source, source_code),
    )


def _item(head: str, *details: str | None) -> str:
    """A list item: `head`, then each detail that is not None on its own indented
    line."""
    lines = [f"- {head}"]
    for detail in details:
        if detail is not None:
            lines += [f"  {line}" if line else "" for line in detail.split("\n")]
    return "\n".join(lines)


def _listing[T](
    entries: Sequence[T],
    render: Callable[[T], str],
    noun: str,
    separator: str = "; ",
) -> str:
    """The first MAX_ITEMS entries, then how many more there are."""
    shown = separator.join(render(entry) for entry in entries[:MAX_ITEMS])
    hidden = len(entries) - MAX_ITEMS
    if hidden <= 0:
        return shown
    return f"{shown}{separator}... {hidden:,} more {noun} not shown"


def _solution_values[T](
    entries: Sequence[T],
    value: Callable[[T], float | None],
    render: Callable[[T], str],
) -> str:
    """The values of a variable or named expression in the solution.

    Every entry if they fit in MAX_ITEMS; otherwise only the nonzero ones, the
    first MAX_ITEMS of them, then how many more nonzero, zero and valueless entries
    there are, and the range of the nonzero values if not all of them are shown.
    """
    values = [value(entry) for entry in entries]
    if all(v is None for v in values):
        return "values: none (no solution)"
    if len(entries) <= MAX_ITEMS:
        return "values: " + "; ".join(render(entry) for entry in entries)
    nonzero = [e for e, v in zip(entries, values, strict=True) if v not in (None, 0)]
    zeros = sum(1 for v in values if v == 0)
    missing = sum(1 for v in values if v is None)
    lines = [
        f"values, {len(nonzero):,} of {len(entries):,} nonzero"
        + (": " + "; ".join(render(e) for e in nonzero[:MAX_ITEMS]) if nonzero else "")
    ]
    rest = []
    if len(nonzero) > MAX_ITEMS:
        rest.append(f"{len(nonzero) - MAX_ITEMS:,} more nonzero not shown")
    if zeros:
        other = "the other" if nonzero else "all"
        rest.append(f"{other} {zeros:,} {_plural(zeros, 'is', 'are')} 0")
    if missing:
        rest.append(f"{missing:,} {_plural(missing, 'has', 'have')} no value")
    if rest:
        lines.append("; ".join(rest))
    if len(nonzero) > MAX_ITEMS:
        numbers = [v for v in values if v not in (None, 0)]
        lines.append(_range(f"the {len(numbers):,} nonzero values", numbers))
    return "\n".join(lines)


def _range(what: str, numbers: Sequence[float]) -> str:
    """The range of `numbers` (at least one), described as `what`."""
    return f"range of {what}: {_number(min(numbers))} to {_number(max(numbers))}"


def _members(members: tuple[Index, ...] | None) -> str:
    if members is None:
        return "infinite, members not listed"
    if not members:
        return "empty"
    count = len(members)
    listed = _listing(members, _index, "members", separator=", ")
    return f"{count:,} {_plural(count, 'member', 'members')}: {listed}"


def _uses(**names: tuple[str, ...] | None) -> str | None:
    """The components an expression uses, by kind; None if it uses none (or they
    are unknown)."""
    parts = [
        f"{kind.replace('_', ' ')} {', '.join(values)}"
        for kind, values in names.items()
        if values
    ]
    return f"uses: {'; '.join(parts)}" if parts else None


def _rule(rule_source: str, source_code: str) -> str | None:
    """The rule's source, unless it is empty or the model file already shows it."""
    if not rule_source.strip() or rule_source.strip() in source_code:
        return None
    return f"rule (not in the model file):\n{_fenced(rule_source, 'python')}"


def _size(size: int | None, indexed: bool) -> str:
    if size is None:
        return ": unknown number of instances"
    if not indexed and size == 1:
        return ""
    return f": {size:,} {_plural(size, 'instance', 'instances')}"


def _signature(
    component: Parameter | Variable | Constraint | NamedExpression | IndexedSet,
) -> str:
    """Its name, with its index sets in brackets if it is indexed."""
    sets = f"[{', '.join(component.index_sets)}]" if component.index_sets else ""
    return _code(component.name + sets)


def _doc(doc: str) -> str:
    return f' — "{doc.strip()}"' if doc.strip() else ""


def _expression(text: str) -> str:
    cut = len(text) - MAX_EXPRESSION_CHARS
    if cut <= 0:
        return _code(text)
    shown = _code(text[:MAX_EXPRESSION_CHARS])
    return f"{shown} ... ({cut:,} more characters not shown)"


def _bounds(lower: float | None, upper: float | None) -> str:
    low = "-inf" if lower is None else _number(lower)
    up = "+inf" if upper is None else _number(upper)
    return f"[{low}, {up}]"


def _value(value: Label | tuple[Label, ...] | None) -> str:
    if value is None:
        return "no value"
    if isinstance(value, tuple):
        return f"[{', '.join(map(_label, value))}]"
    if isinstance(value, str):
        return f'"{value}"'
    return _label(value)


def _index(index: Index) -> str:
    if len(index) == 1:
        return _label(index[0])
    return f"({', '.join(map(_label, index))})"


def _label(label: Label) -> str:
    return _number(label) if isinstance(label, float) else str(label)


def _number(value: float) -> str:
    """The exact value, without a trailing .0 for whole numbers."""
    if value.is_integer() and abs(value) < 1e16:
        return str(int(value))
    return repr(value)


def _plural(count: int, one: str, many: str) -> str:
    return one if count == 1 else many


def _code(text: str) -> str:
    """`text` as inline code, with a longer delimiter if it has backticks."""
    if "`" not in text:
        return f"`{text}`"
    return f"`` {text} ``"


def _fenced(text: str, language: str) -> str:
    """`text` as a fenced code block, with a fence longer than any run of backticks
    in it."""
    longest = run = 0
    for char in text:
        run = run + 1 if char == "`" else 0
        longest = max(longest, run)
    fence = "`" * max(3, longest + 1)
    return f"{fence}{language}\n{text.rstrip()}\n{fence}"
