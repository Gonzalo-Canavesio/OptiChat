from collections.abc import Callable, Sequence

from optichat.backend.agents.illustrator.render import (
    EXPRESSION_NOTES,
    IMMUTABLE_NOTE,
    parameter_note,
)
from optichat.modeling.queries import (
    AliasInfo,
    ComponentList,
    ComponentSummary,
    ConstraintInfo,
    ExpressionValues,
    IndexedSetValues,
    ObjectiveInfo,
    ParameterValues,
    QueryError,
    SetValues,
    ValueSummary,
    VariableValues,
)
from optichat.modeling.structure import ExpressionForm, Index, Label

NO_VALUE = "no value"
"""What a table or text shows for a value that is missing (e.g. a variable of a
model without a solution)."""

QueryResult = (
    ComponentList
    | SetValues
    | IndexedSetValues
    | AliasInfo
    | ParameterValues
    | VariableValues
    | ConstraintInfo
    | ExpressionValues
    | ObjectiveInfo
    | QueryError
)


def render_query_result(result: QueryResult) -> str:
    """`result` as Markdown, with the notes on how to read it."""
    match result:
        case QueryError():
            return render_error(result)
        case ComponentList():
            text = _component_list(result)
        case SetValues():
            text = _set(result)
        case IndexedSetValues():
            text = _indexed_set(result)
        case AliasInfo():
            text = _alias(result)
        case ParameterValues():
            text = _parameter(result)
        case VariableValues():
            text = _variable(result)
        case ConstraintInfo():
            text = _constraint(result)
        case ExpressionValues():
            text = _named_expression(result)
        case ObjectiveInfo():
            text = _objective(result)
    return text + "\n"


def render_error(error: QueryError) -> str:
    """`error` as Markdown: its message and the similar names, if any."""
    lines = [f"Error: {error.message}"]
    if error.similar_names:
        lines.append(f"Similar names: {', '.join(map(_code, error.similar_names))}.")
    return "\n".join(lines) + "\n"


def _component_list(result: ComponentList) -> str:
    solution = result.solution
    value = (
        f"{NO_VALUE} (no solution was found)"
        if solution.objective_value is None
        else _number(solution.objective_value)
    )
    lines = [
        "## Solution",
        "",
        f"- Solver status: {solution.status}",
        f"- Infeasible: {_yes_no(solution.infeasible)}",
        f"- Problem type: {solution.problem_type}",
        f"- Objective: {_code(solution.objective_name)} ({solution.objective_sense}), "
        f"value {value}",
        "",
        "## Components",
        "",
        _paging(
            result.total,
            result.offset,
            len(result.components),
            result.next_offset,
            "components",
        ),
    ]
    if result.components:
        lines += [
            "",
            _table(
                ("name", "kind", "index sets", "size", "doc"),
                [_component_row(c) for c in result.components],
            ),
        ]
    return "\n".join(lines)


def _component_row(component: ComponentSummary) -> list[str]:
    return [
        component.name,
        component.kind,
        ", ".join(component.index_sets),
        "unknown" if component.size is None else str(component.size),
        component.doc,
    ]


def _set(result: SetValues) -> str:
    within = [f"Within: {', '.join(result.domain)}"] if result.domain else []
    lines = _head("Set", result.name, result.doc, None, *within)
    if result.infinite:
        lines += ["", "It is infinite: its members cannot be listed."]
        return "\n".join(lines)
    lines += _entries(
        result,
        result.members,
        result.domain,
        lambda member: member,
        (),
        lambda member: [],
        "members",
    )
    return "\n".join(lines)


def _indexed_set(result: IndexedSetValues) -> str:
    lines = _head("Indexed set", result.name, result.doc, result.index_sets)
    lines += _entries(
        result,
        result.members,
        result.index_sets,
        lambda entry: entry.index,
        ("members",),
        lambda entry: [_members(entry.members)],
        "indexes",
    )
    return "\n".join(lines)


def _alias(result: AliasInfo) -> str:
    lines = _head("Set alias", result.name, result.doc)
    lines += [
        "",
        f"Another name for the set {_code(result.alias_of)}, which holds its members.",
    ]
    return "\n".join(lines)


def _parameter(result: ParameterValues) -> str:
    lines = _head("Parameter", result.name, result.doc, result.index_sets)
    lines.append(f"Mutable: {_yes_no(result.mutable)}")
    notes = [parameter_note(result.unlisted_value) if result.index_sets else None]
    notes.append(None if result.mutable else IMMUTABLE_NOTE)
    lines += _notes(notes)
    lines += _entries(
        result,
        result.values,
        result.index_sets,
        lambda entry: entry.index,
        ("value",),
        lambda entry: [_value(entry.value)],
        "values",
        result.summary,
    )
    if result.unlisted_index is not None:
        has = (
            f"it has {NO_VALUE}"
            if result.unlisted_value is None
            else f"its value is {_number(result.unlisted_value)}"
        )
        lines.append(
            f"The index {_index(result.unlisted_index)} is valid (each of its labels "
            f"is stored at its position) but is not stored: {has}."
        )
    return "\n".join(lines)


def _variable(result: VariableValues) -> str:
    lines = _head("Variable", result.name, result.doc, result.index_sets)
    if result.value_domains:
        lines.append(f"Domain: {', '.join(result.value_domains)}")
    lines += _entries(
        result,
        result.values,
        result.index_sets,
        lambda entry: entry.index,
        ("value", "lower", "upper", "fixed"),
        lambda entry: [
            _optional_number(entry.value),
            "-inf" if entry.lower is None else _number(entry.lower),
            "+inf" if entry.upper is None else _number(entry.upper),
            _yes_no(entry.fixed),
        ],
        "values",
        result.summary,
        "solution values",
    )
    return "\n".join(lines)


def _constraint(result: ConstraintInfo) -> str:
    lines = _head("Constraint", result.name, result.doc, result.index_sets)
    lines.append(f"Instances: {_size(result.size)}")
    senses = ", ".join(result.senses) if result.senses else "unknown"
    lines.append(f"Relations: {senses}")
    lines += _definition(
        result.expression,
        result.index_sets,
        result.expression_form,
        sets=result.sets,
        parameters=result.parameters,
        variables=result.variables,
        named_expressions=result.expressions,
    )
    lines += _rule(result.rule_source)
    lines += ["", "No values are stored for constraints, only their definition."]
    return "\n".join(lines)


def _named_expression(result: ExpressionValues) -> str:
    lines = _head("Named expression", result.name, result.doc, result.index_sets)
    lines.append(f"Instances: {_size(result.size)}")
    lines += _definition(
        result.expression,
        result.index_sets,
        result.expression_form,
        parameters=result.parameters,
        variables=result.variables,
        named_expressions=result.expressions,
    )
    lines += _rule(result.rule_source)
    lines += _entries(
        result,
        result.values,
        result.index_sets,
        lambda entry: entry.index,
        ("value",),
        lambda entry: [_optional_number(entry.value)],
        "values",
        result.summary,
        "solution values",
    )
    return "\n".join(lines)


def _objective(result: ObjectiveInfo) -> str:
    lines = _head("Objective", result.name, result.doc)
    lines.append(f"Sense: {result.sense}")
    value = (
        f"{NO_VALUE} (no solution was found)"
        if result.value is None
        else _number(result.value)
    )
    lines += [f"Value: {value}", f"Solver status: {result.status}"]
    lines += _definition(
        result.expression,
        (),
        None,
        parameters=result.parameters,
        variables=result.variables,
        named_expressions=result.expressions,
    )
    return "\n".join(lines)


def _head(
    kind: str,
    name: str,
    doc: str,
    index_sets: tuple[str, ...] | None = None,
    *details: str,
) -> list[str]:
    """The title of a component, then its documentation, its index sets (unless
    None: it has none) and `details`, one per line."""
    fields = [f"Documentation: {' '.join(doc.split())}"] if doc.strip() else []
    if index_sets is not None:
        fields.append(
            f"Indexed by: {', '.join(index_sets)}" if index_sets else "Scalar"
        )
    fields += details
    title = f"## {kind} {_code(name)}"
    return [title, "", *fields] if fields else [title]


def _notes(notes: Sequence[str | None]) -> list[str]:
    shown = [note for note in notes if note]
    return [line for note in shown for line in ("", f"Note: {note}")]


def _entries[T](
    page: SetValues
    | IndexedSetValues
    | ParameterValues
    | VariableValues
    | ExpressionValues,
    entries: Sequence[T],
    index_sets: tuple[str, ...],
    index_of: Callable[[T], Index],
    value_headers: tuple[str, ...],
    values_of: Callable[[T], list[str]],
    noun: str,
    summary: ValueSummary | None = None,
    summary_of: str = "values",
) -> list[str]:
    """The paging facts, the summary, the hint and the table of a page's
    entries; a scalar's single entry as lines instead of a table."""
    lines = ["", _paging(page.total, page.offset, len(entries), page.next_offset, noun)]
    if summary is not None and page.total:
        lines.append(_summary(summary, page.total, summary_of))
    if page.hint:
        lines.append(f"Hint: {page.hint}")
    if not entries:
        return lines
    arity = len(index_of(entries[0]))
    if arity == 0 and len(entries) == 1 and value_headers:
        values = values_of(entries[0])
        lines += [""] + [
            f"- {header}: {value}"
            for header, value in zip(value_headers, values, strict=True)
        ]
        return lines
    headers = (*_index_headers(index_sets, arity), *value_headers)
    rows = [
        [*(_label(label) for label in index_of(entry)), *values_of(entry)]
        for entry in entries
    ]
    return [*lines, "", _table(headers, rows)]


def _index_headers(index_sets: tuple[str, ...], arity: int) -> tuple[str, ...]:
    """One header per index position: the index sets' names when there is one per
    position, else "index 1", "index 2"..."""
    if len(index_sets) == arity:
        return index_sets
    return tuple(f"index {k}" for k in range(1, arity + 1))


def _paging(
    total: int, offset: int, shown: int, next_offset: int | None, noun: str
) -> str:
    """Which of the `total` matching entries a page shows and where the next page
    starts."""
    if total == 0:
        return f"No {noun} match: 0 in total."
    if shown == 0:
        return (
            f"None shown: offset={offset} is past the end of the {total:,} matching "
            f"{noun} (offsets 0 to {total - 1:,})."
        )
    if offset == 0 and next_offset is None:
        return f"Showing all {total:,} matching {noun}."
    text = f"Showing {offset + 1:,}-{offset + shown:,} of {total:,} matching {noun}"
    if next_offset is not None:
        return f"{text}; the list is cut, next page: offset={next_offset}."
    return f"{text}; this is the last page."


def _summary(summary: ValueSummary, total: int, of: str) -> str:
    """The summary of the values of every matching entry, not only the page."""
    text = (
        f"Summary of the {of} of all {total:,} matching entries: "
        f"{summary.numeric:,} numeric, {summary.nonzero:,} nonzero, "
        f"{summary.without_value:,} without value"
    )
    if summary.minimum is not None and summary.maximum is not None:
        text += f"; min {_number(summary.minimum)}, max {_number(summary.maximum)}"
    return text + "."


def _definition(
    expression: str,
    index_sets: tuple[str, ...],
    expression_form: ExpressionForm | None,
    **uses: tuple[str, ...] | None,
) -> list[str]:
    """The expression, the note on how to read it as `expression_form` says (for
    an indexed component; None for none), and the components it uses."""
    lines = [
        "",
        f"Expression: {_expression(expression)}" if expression else "Expression: none",
    ]
    if index_sets and expression_form is not None:
        lines += _notes([EXPRESSION_NOTES[expression_form]])
    parts = [
        f"{kind.replace('_', ' ')}: {', '.join(names)}"
        for kind, names in uses.items()
        if names
    ]
    if parts:
        lines += ["", f"Uses: {'; '.join(parts)}"]
    return lines


def _rule(rule_source: str) -> list[str]:
    """The source of the rule that builds the component, if any."""
    if not rule_source.strip():
        return []
    return ["", "Rule that builds every instance:", "", _fenced(rule_source, "python")]


def _expression(text: str) -> str:
    """An expression as inline code, or as a code block if it has several lines."""
    if "\n" in text:
        return "\n\n" + _fenced(text, "")
    return _code(text)


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    def row(cells: Sequence[str]) -> str:
        return "| " + " | ".join(map(_cell, cells)) + " |"

    return "\n".join([row(headers), row(["---"] * len(headers)), *map(row, rows)])


def _cell(text: str) -> str:
    """`text` for a table cell: on one line and with its `|` escaped, so it does not
    break the table."""
    return " ".join(text.split("\n")).replace("\r", " ").replace("|", "\\|")


def _members(members: tuple[Index, ...] | None) -> str:
    if members is None:
        return "infinite, not listed"
    if not members:
        return "empty"
    return ", ".join(_index(member) for member in members)


def _index(index: Index) -> str:
    if len(index) == 1:
        return _label(index[0])
    return f"({', '.join(map(_label, index))})"


def _label(label: Label) -> str:
    return _number(label) if isinstance(label, float) else str(label)


def _value(value: Label | tuple[Label, ...] | None) -> str:
    if value is None:
        return NO_VALUE
    if isinstance(value, tuple):
        return f"[{', '.join(map(_label, value))}]"
    if isinstance(value, str):
        return f'"{value}"'
    return _label(value)


def _optional_number(value: float | None) -> str:
    return NO_VALUE if value is None else _number(value)


def _number(value: float) -> str:
    """The exact value: the shortest text that reads back as the same float."""
    return repr(value)


def _size(size: int | None) -> str:
    return "unknown" if size is None else f"{size:,}"


def _yes_no(flag: bool) -> str:
    return "yes" if flag else "no"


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
