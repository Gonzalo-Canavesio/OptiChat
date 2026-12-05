from collections.abc import Callable, Sequence

from optichat.backend.agents.illustrator.render import (
    EXPRESSION_NOTES,
    IMMUTABLE_NOTE,
    parameter_note,
)
from optichat.modeling.changes import (
    Binding,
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
)
from optichat.modeling.diagnosis import Diagnosis, IisMember, Violation
from optichat.modeling.queries import (
    ACTIVE_TOLERANCE,
    MAX_ENTRIES,
    VALUE_TOLERANCE,
    AliasInfo,
    BindingChange,
    ChangeApplied,
    ComponentList,
    ComponentSummary,
    ConstraintPresence,
    ConstraintValues,
    EntryRef,
    ExpressionValues,
    Headroom,
    IndexedSetValues,
    ListPage,
    NoDualsReason,
    ObjectiveInfo,
    ParameterDifference,
    ParameterEffects,
    ParameterUse,
    ParameterValues,
    QueryError,
    ScenarioCheck,
    SetValues,
    SortApplied,
    SortKey,
    SortOrder,
    ValueChange,
    ValueSummary,
    VariableDifference,
    VariableState,
    VariableValues,
    VersionComparison,
    ViolatedInstance,
)
from optichat.modeling.structure import ExpressionForm, Index, Label, ModelStructure
from optichat.modeling.termination import (
    TerminationCondition,
    has_solution,
    is_infeasible,
)
from optichat.modeling.versions import Relaxation, VersionInfo

NO_VALUE = "no value"
"""What a table or text shows for a value that is missing (e.g. a variable of a
model without a solution)."""

NO_DUALS: dict[NoDualsReason, str] = {
    "mip": (
        "The model is a MIP (it has integer or binary variables): duals and reduced "
        "costs do not apply to it, so sensitivity is not available."
    ),
    "not_lp": (
        "The model is not an LP: duals and reduced costs are not available for it."
    ),
    "no_solution": ("The model has no solution, so it has no duals or reduced costs."),
}
"""Why a result shows no duals or reduced costs, for each reason."""

SORT_COLUMNS: dict[SortKey, str] = {
    "value": "value",
    "reduced_cost": "reduced cost",
    "body": "body",
    "slack": "slack",
    "dual": "dual",
}
SORT_ORDERS: dict[SortOrder, str] = {
    "ascending": "ascending (smallest first)",
    "descending": "descending (largest first)",
    "largest_magnitude": "largest absolute value first",
}

QueryResult = (
    ComponentList
    | SetValues
    | IndexedSetValues
    | AliasInfo
    | ParameterValues
    | VariableValues
    | ConstraintValues
    | ExpressionValues
    | ObjectiveInfo
    | ParameterEffects
    | ScenarioCheck
    | VersionComparison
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
        case ConstraintValues():
            text = _constraint(result)
        case ExpressionValues():
            text = _named_expression(result)
        case ObjectiveInfo():
            text = _objective(result)
        case ParameterEffects():
            text = _parameter_effects(result)
        case ScenarioCheck():
            text = _scenario_check(result)
        case VersionComparison():
            text = _version_comparison(result)
    return text + "\n"


def render_error(error: QueryError) -> str:
    """`error` as Markdown: its message and the similar names, if any."""
    lines = [f"Error: {error.message}"]
    if error.similar_names:
        lines.append(f"Similar names: {', '.join(map(_code, error.similar_names))}.")
    return "\n".join(lines) + "\n"


def render_read_version(version: str) -> str:
    """The line that starts every read tool's result: the model version read."""
    return f"Model version: {_code(version)}\n\n"


def render_versions(
    versions: Sequence[VersionInfo | str], base: ModelStructure | None
) -> str:
    """The versions of a chat's model, oldest first, as Markdown: each one's
    name, parent, the changes that created it, solver result and objective. A
    version given only by its name is the base version without version.json,
    described from its structure `base` (None if it could not be read)."""
    count = len(versions)
    lines = [
        "## Model versions",
        "",
        f"{count} version{'' if count == 1 else 's'}, oldest first.",
        "",
    ]
    for version in versions:
        if isinstance(version, str):
            name, parent, changes = version, None, ()
            status = None if base is None else base.solution.status
            objective = None if base is None else base.solution.objective_value
        else:
            name, parent, changes = version.name, version.parent, version.changes
            status, objective = version.status, version.objective_value
        if parent is None:
            origin = "the base version, loaded from the model file."
        elif changes:
            origin = (
                f"created from {_code(parent)} by these changes: "
                f"{'; '.join(map(_change, changes))}."
            )
        else:
            origin = f"created from {_code(parent)} without changes."
        if status is None:
            outcome = "Solver result: unknown (its structure could not be read)."
        else:
            value = "none (no solution)" if objective is None else _number(objective)
            outcome = f"Solver result: {status}. Objective value: {value}."
        lines.append(f"- {_code(name)}: {origin} {outcome}")
    return "\n".join(lines) + "\n"


def render_created_version(
    info: VersionInfo,
    parent_objective: float | None,
    warnings: Sequence[str],
    relaxation: Relaxation | None = None,
) -> str:
    """The version make_code_change created, as Markdown: its name, its parent
    and the changes as applied, the warnings about them, how solving ended and
    its objective against the parent's objective `parent_objective`; for an
    infeasible version, where to read why. With a `relaxation` (the version
    has relaxed constraints), how far each relaxed limit gives way and the
    objective without the penalty they cost."""
    name = _code(info.name)
    parent = _code(info.parent or "")
    lines = [f"## New model version {name}", ""]
    if info.changes:
        lines.append(
            f"Created from {parent} by these changes: "
            f"{'; '.join(map(_change, info.changes))}."
        )
    else:
        lines.append(f"Created from {parent} without changes.")
    lines.append("")
    if warnings:
        lines += ["Warnings:", *(f"- {warning}" for warning in warnings), ""]
    objective = info.objective_value
    outcome = f"Solver result: {info.status}."
    if objective is None:
        before = (
            f"the parent {parent} has none either"
            if parent_objective is None
            else f"the parent {parent}: {_number(parent_objective)}"
        )
        outcome += f" It has no solution, so it has no objective value ({before})."
        if is_infeasible(info.status):
            outcome += (
                " To see why, call get_infeasibility_diagnosis with version "
                f'"{info.name}".'
            )
    elif parent_objective is None:
        outcome += (
            f" Objective value: {_number(objective)} (the parent {parent} has no "
            "objective value, so there is no change to compare)."
        )
    else:
        delta = objective - parent_objective
        change = f"{'+' if delta >= 0 else ''}{_number(delta)}"
        if parent_objective == 0:
            change += "; no relative change, the parent's objective is 0"
        else:
            change += f", {_percent(delta / abs(parent_objective))}"
        outcome += (
            f" Objective value: {_number(objective)} (the parent {parent}: "
            f"{_number(parent_objective)}; change: {change})."
        )
    lines += [outcome, ""]
    if relaxation is not None:
        lines += _relaxation(relaxation)
    lines.append(f'Read it with the other tools by passing version "{info.name}".')
    return "\n".join(lines) + "\n"


SOLUTION_ENTRIES = MAX_ENTRIES
"""Most variable instances the solution of a created version lists (S21), as
many as one get_component page; a longer list ends with how many more there are
and where to read them."""


def render_created_solution(
    name: str,
    structure: ModelStructure,
    parent_name: str,
    parent: ModelStructure | None,
) -> str:
    """The solution of the version `name` make_code_change created, `structure`, as
    Markdown, for root (S21): every variable instance whose value changed from
    its parent `parent_name` (`parent`, None if it could not be read), those
    that became 0 included, and every other nonzero one, in one list with each
    variable's instances together, in the model's order (S24); a changed one
    ends with the parent's value. Each is named and written as the read tools
    do. At most SOLUTION_ENTRIES of them, every changed one first, then how
    many more there are, per variable, and to read them with get_component. A
    value counts as changed or nonzero as compare_versions counts it: beyond
    VALUE_TOLERANCE. Without a solution, it says so instead; without a parent
    solution, it lists the nonzero values only."""
    title = f"## Solution of {_code(name)}"
    status = structure.solution.status
    if not has_solution(status):
        return (
            f"{title}\n\nIt has no solution (solver result: {status}), so it has no "
            "variable values to list.\n"
        )
    compared = parent is not None and has_solution(parent.solution.status)
    before: dict[tuple[str, Index], float | None] = {}
    if compared and parent is not None:
        before = {
            (variable.name, entry.index): entry.value
            for variable in parent.variables
            for entry in variable.values
        }
    # (variable name, line, changed), in the model's order
    entries: list[tuple[str, str, bool]] = []
    for variable in structure.variables:
        for entry in variable.values:
            value = entry.value
            if value is None:
                continue
            shown = f"- {_code(_instance_name(variable.name, entry.index))} = "
            shown += _number(value)
            nonzero = abs(value) > VALUE_TOLERANCE
            key = (variable.name, entry.index)
            note = None
            if not compared:
                pass
            elif key not in before:
                note = "new in this version"
            elif (old := before[key]) is None:
                note = "the parent has none"
            elif abs(value - old) > VALUE_TOLERANCE * max(1.0, abs(value), abs(old)):
                entries.append((variable.name, f"{shown} (was {_number(old)})", True))
                continue
            if nonzero:
                shown += f" ({note})" if note else ""
                entries.append((variable.name, shown, note is not None))
    parent_code = _code(parent_name)
    changed = sum(1 for _, _, is_changed in entries if is_changed)
    if compared:
        if not entries:
            return (
                f"{title}\n\nNo variable value changed from its parent "
                f"{parent_code}, and every one is 0.\n"
            )
        intro = (
            f"The variable values of {_code(name)} that changed from its parent "
            f"{parent_code} or are nonzero, exactly as get_component gives them, "
            "each variable's values together; a changed one ends with its value "
            f"in {parent_code}. Every other one is 0 in both versions."
        )
        heading = f"Values ({len(entries):,}; {changed:,} changed from {parent_code}):"
    else:
        why = (
            "has no solution"
            if parent is not None
            else "could not be read, so there is no solution"
        )
        if not entries:
            return (
                f"{title}\n\nNo variable has a nonzero value, and its parent "
                f"{parent_code} {why} to compare with.\n"
            )
        intro = (
            f"The nonzero variable values of {_code(name)}, exactly as "
            f"get_component gives them; its parent {parent_code} {why} to compare "
            "them with."
        )
        heading = f"Nonzero ({len(entries):,}):"
    # The cap keeps every changed value (up to it), then the first other ones
    room = max(0, SOLUTION_ENTRIES - changed)
    kept: list[bool] = []
    for _, _, is_changed in entries:
        keep = is_changed or room > 0
        if not is_changed and keep:
            room -= 1
        kept.append(keep)
    if changed > SOLUTION_ENTRIES:
        kept = [False] * len(entries)
        for position in [p for p, e in enumerate(entries) if e[2]][:SOLUTION_ENTRIES]:
            kept[position] = True
    lines = [title, "", intro, "", heading]
    lines += [shown for (_, shown, _), keep in zip(entries, kept) if keep]
    left = [
        variable_name for (variable_name, _, _), keep in zip(entries, kept) if not keep
    ]
    if left:
        per_variable: dict[str, int] = {}
        for variable_name in left:
            per_variable[variable_name] = per_variable.get(variable_name, 0) + 1
        counts = ", ".join(
            f"{_code(variable_name)}: {count:,}"
            for variable_name, count in per_variable.items()
        )
        among = (
            "every changed one among them"
            if changed <= SOLUTION_ENTRIES
            else "all of them changed ones"
        )
        lines += [
            "",
            f"Only {SOLUTION_ENTRIES:,} of these {len(entries):,} values are "
            f"listed, {among}; {len(left):,} more are not ({counts}). Read them "
            f'with get_component and version "{name}".',
        ]
    return "\n".join(lines) + "\n"


def no_effect_warning(structure: ModelStructure, parent: ModelStructure) -> str | None:
    """The warning for a version a code change created, `structure`, whose
    change had no effect on the solution (S28): both it and its `parent` have a
    solution, it has variable instances its parent does not have (a new
    variable, or a new index of one), every one of them is 0 (or has no value)
    within VALUE_TOLERANCE, and its objective equals the parent's as
    compare_versions compares values (VALUE_TOLERANCE relative to their size, at
    least 1). None otherwise."""
    if not (
        has_solution(structure.solution.status) and has_solution(parent.solution.status)
    ):
        return None
    objective = structure.solution.objective_value
    before = parent.solution.objective_value
    if objective is None or before is None:
        return None
    if abs(objective - before) > VALUE_TOLERANCE * max(
        1.0, abs(objective), abs(before)
    ):
        return None
    known = {
        (variable.name, entry.index)
        for variable in parent.variables
        for entry in variable.values
    }
    names: list[str] = []
    for variable in structure.variables:
        for entry in variable.values:
            if (variable.name, entry.index) in known:
                continue
            if entry.value is not None and abs(entry.value) > VALUE_TOLERANCE:
                return None
            if variable.name not in names:
                names.append(variable.name)
    if not names:
        return None
    return (
        "The code change had no effect on the solution: its new variable "
        f"instances (of {', '.join(map(_code, names))}) are all 0 and the "
        "objective equals the parent's. Check that each new variable appears in "
        "the constraints and the objective it should, in the units of the "
        "existing data, and that a limit it should raise was changed in place, "
        "not duplicated."
    )


def _relaxation(relaxation: Relaxation) -> list[str]:
    """The lines about what a version's relaxed constraints did; none when it
    has no solution."""
    if relaxation.objective_without_penalty is None:
        return []
    if relaxation.limits:
        lines = [
            "How far each relaxed limit gives way (the objective pays the penalty "
            "for it):"
        ]
        for limit in relaxation.limits:
            instance = _code(_instance_name(limit.constraint, limit.index))
            amount = _number(limit.amount)
            lines.append(
                f"- the limit of {instance} gives way by {amount}: it "
                f"{_SIDES[limit.side]} {amount}"
            )
    else:
        lines = [
            "No relaxed limit gives way: the solution meets every relaxed "
            "constraint as it is."
        ]
    with_penalty = (
        ""
        if relaxation.objective_value is None
        else f" (with the penalty, as above: {_number(relaxation.objective_value)})"
    )
    lines += [
        "",
        "Objective value without the penalty: "
        f"{_number(relaxation.objective_without_penalty)}{with_penalty}.",
        "",
    ]
    return lines


def _percent(relative: float) -> str:
    """A relative change (0.25 for +25%) as a signed percentage."""
    percent = relative * 100
    shown = f"{percent:+,.0f}" if abs(percent) >= 1000 else f"{percent:+.3g}"
    return f"{shown}%"


def _version_comparison(result: VersionComparison) -> str:
    a, b = _code(result.a), _code(result.b)
    objective = result.objective
    sides = []
    for name, value, status in (
        (a, objective.a_value, objective.a_status),
        (b, objective.b_value, objective.b_status),
    ):
        shown = "no value" if value is None else _number(value)
        sides.append(f"{name} {shown} ({status})")
    if objective.change is None:
        change = "none (a version has no objective value)"
    else:
        delta = objective.change
        change = f"{'+' if delta >= 0 else ''}{_number(delta)}"
        if objective.relative_change is None:
            change += f"; no relative change, {a}'s objective is 0"
        else:
            change += f", {_percent(objective.relative_change)}"
    lines = [
        f"## Comparison of model versions {a} and {b}",
        "",
        f"From {a} to {b}: each change is the value in {b} minus the value in {a}.",
        "",
        f"Objective ({objective.sense}): {'; '.join(sides)}; change: {change}.",
    ]
    lines += _comparison_list(
        "Parameter entries that differ",
        result.parameters,
        ("entry", a, b),
        _parameter_difference,
    )
    lines += _comparison_list(
        "Variable bounds and fixings that differ",
        result.variable_data,
        ("entry", a, b),
        _variable_difference,
    )
    if result.constraint_presence.total:
        # Listed only when there are some: the output of versions with the same
        # constraints stays as it was
        lines += _comparison_list(
            "Constraints and instances only one version has",
            result.constraint_presence,
            ("entry", a, b),
            _constraint_presence,
            note=(
                "A constraint or instance only one version has, e.g. deactivated "
                "in the other."
            ),
        )
    if not result.solutions_compared:
        sides_status: tuple[tuple[str, TerminationCondition], ...] = (
            (result.a, objective.a_status),
            (result.b, objective.b_status),
        )
        for name, status in sides_status:
            if has_solution(status):
                continue
            text = (
                f"{_code(name)} has no solution (solver result: {status}), so only "
                "the data is compared: no variable values or binding constraints."
            )
            if is_infeasible(status):
                text += (
                    " To see why it is infeasible, call get_infeasibility_diagnosis "
                    f'with version "{name}".'
                )
            lines += ["", text]
        return "\n".join(lines)
    lines += _comparison_list(
        "Variable values that changed",
        result.values,
        ("entry", a, b, "change"),
        _value_change,
        note=(
            "Largest absolute change first; changes of at most "
            f"{VALUE_TOLERANCE:g} (relative to the value's size, at least 1) are "
            "not listed."
        ),
    )
    binding = (
        f"Binding: at one of its bounds (slack within {ACTIVE_TOLERANCE:g} of it, "
        "relative to the bound's size, at least 1), as `active` in the read tools."
    )
    slack_headers = ("entry", f"slack in {a}", f"slack in {b}")
    lines += _comparison_list(
        f"Constraint instances that became binding in {b}",
        result.became_binding,
        slack_headers,
        _binding_change,
        note=binding,
    )
    lines += _comparison_list(
        f"Constraint instances that stopped being binding in {b}",
        result.stopped_binding,
        slack_headers,
        _binding_change,
        note=binding,
    )
    return "\n".join(lines)


def _comparison_list[T](
    title: str,
    page: ListPage[T],
    headers: tuple[str, ...],
    row_of: Callable[[T], list[str]],
    note: str = "",
) -> list[str]:
    """A section of a comparison: its paging, `note` when it lists something,
    and the table of its page."""
    shown = len(page.items)
    total, offset = page.total, page.offset
    if total == 0:
        paging = "None."
    elif shown == 0:
        paging = (
            f"None shown: offset={offset} is past the end of the {total:,} "
            f"(offsets 0 to {total - 1:,})."
        )
    elif offset == 0 and page.next_offset is None:
        paging = f"All {total:,}:"
    else:
        paging = f"Showing {offset + 1:,}-{offset + shown:,} of {total:,}"
        if page.next_offset is not None:
            paging += f"; the list is cut, next page: offset={page.next_offset}."
        else:
            paging += "; this is the last page."
    lines = ["", f"### {title}", "", paging]
    if note and total:
        lines += ["", note]
    if shown:
        lines += ["", _table(headers, [row_of(item) for item in page.items])]
    return lines


def _parameter_difference(difference: ParameterDifference) -> list[str]:
    def side(value: Label | tuple[Label, ...] | None, stored: bool) -> str:
        return _value(value) if stored else f"{_value(value)} (not stored)"

    return [
        _code(_instance_name(difference.parameter, difference.index)),
        side(difference.a_value, difference.a_stored),
        side(difference.b_value, difference.b_stored),
    ]


def _variable_state(state: VariableState | None) -> str:
    if state is None:
        return "no such instance"
    parts = [
        "no lower" if state.lower is None else f"lower {_number(state.lower)}",
        "no upper" if state.upper is None else f"upper {_number(state.upper)}",
    ]
    if state.fixed:
        value = state.fixed_value  # None: no solution, so no value stored
        parts.append("fixed" if value is None else f"fixed at {_number(value)}")
    return ", ".join(parts)


def _variable_difference(difference: VariableDifference) -> list[str]:
    return [
        _code(_instance_name(difference.variable, difference.index)),
        _variable_state(difference.a),
        _variable_state(difference.b),
    ]


def _value_change(change: ValueChange) -> list[str]:
    return [
        _code(_instance_name(change.variable, change.index)),
        _number(change.a_value),
        _number(change.b_value),
        _number(change.change),
    ]


def _constraint_presence(presence: ConstraintPresence) -> list[str]:
    if presence.index is None:
        entry = f"{_code(presence.constraint)} (every instance)"
    else:
        entry = _code(_instance_name(presence.constraint, presence.index))
    return [
        entry,
        "present" if presence.in_a else "absent",
        "present" if presence.in_b else "absent",
    ]


def _binding_change(change: BindingChange) -> list[str]:
    return [
        _code(_instance_name(change.constraint, change.index)),
        _optional_number(change.a_slack),
        _optional_number(change.b_slack),
    ]


def _change(change: ModelChange) -> str:
    """One change that created a version, naming its entry as the read tools
    do (e.g. `x[wheat]`). A code change by its description alone: the chat
    never shows its code (S11)."""
    match change:
        case ParameterChange():
            entry = _code(_instance_name(change.parameter, change.index))
            return f"{entry} set to {_number(change.value)}"
        case BoundChange():
            entry = _code(_instance_name(change.variable, change.index))
            if change.value is None:
                return f"{change.side} bound of {entry} removed"
            return f"{change.side} bound of {entry} set to {_number(change.value)}"
        case FixChange():
            entry = _code(_instance_name(change.variable, change.index))
            return f"{entry} fixed at {_number(change.value)}"
        case UnfixChange():
            return f"{_code(_instance_name(change.variable, change.index))} unfixed"
        case DeactivateChange():
            entry = _code(_instance_name(change.constraint, change.index or ()))
            return f"{entry} deactivated"
        case LinearConstraintChange():
            return f"{_code(change.name)} added: {_code(_linear_formula(change))}"
        case RelaxChange():
            entry = _code(_instance_name(change.constraint, change.index or ()))
            return (
                f"{entry} relaxed, at a penalty of {_number(change.penalty)} per "
                "unit its limit gives way"
            )
        case CodeChange():
            return f"{change.description.strip()} (a change written as code)"
    return f"{change.kind} change"


def _linear_formula(change: LinearConstraintChange) -> str:
    """The new constraint as a reader writes it, e.g. `for each t in W:
    start[A, t] - start[B, t] <= 0.0`, a sum as `sum over a in P of land[a,
    r1]` (in parentheses unless it is the whole left side)."""
    alone = len(change.terms) == 1
    left = ""
    for number, term in enumerate(change.terms):
        coefficient = term.coefficient
        if number == 0:
            sign = "-" if coefficient < 0 else ""
        else:
            sign = " - " if coefficient < 0 else " + "
        left += sign + _linear_term(term, alone)
    formula = f"{left} {change.sense} {_number(change.rhs)}"
    if not change.for_each:
        return formula
    return f"for each {_bindings(change.for_each)}: {formula}"


def _linear_term(term: Term, alone: bool) -> str:
    """`term` without its sign: `x[a]`, `2.0 * x[a]`, or a sum."""
    index = tuple(
        label.ref if isinstance(label, Ref) else _label(label) for label in term.index
    )
    text = _instance_name(term.variable, index)
    size = abs(term.coefficient)
    if term.sum_over:
        text = f"sum over {_bindings(term.sum_over)} of {text}"
        if not alone or size != 1:
            text = f"({text})"
    return text if size == 1 else f"{_number(size)} * {text}"


def _bindings(bindings: Sequence[Binding]) -> str:
    return ", ".join(f"{b.name} in {b.set}" for b in bindings)


def _component_list(result: ComponentList) -> str:
    lines = [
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
    shows_costs = result.reduced_costs is not None
    if shows_costs:
        lines.append(
            "Reduced costs: shown. A reduced cost is how much the objective changes "
            "per unit increase of the variable's value, with this meaning for every "
            "modeling language and solver."
        )
    elif result.no_duals_reason is not None:
        lines.append(f"Reduced costs: none. {NO_DUALS[result.no_duals_reason]}")
    more = []
    if result.reduced_costs is not None and result.total:
        more.append(_reduced_cost_summary(result.reduced_costs, result.total))
    lines += _entries(
        result,
        result.values,
        result.index_sets,
        lambda entry: entry.index,
        ("value", "lower", "upper", "fixed")
        + (("reduced cost",) if shows_costs else ()),
        lambda entry: (
            [
                _optional_number(entry.value),
                "-inf" if entry.lower is None else _number(entry.lower),
                "+inf" if entry.upper is None else _number(entry.upper),
                _yes_no(entry.fixed),
            ]
            + ([_optional_number(entry.reduced_cost)] if shows_costs else [])
        ),
        "values",
        result.summary,
        "solution values",
        more,
    )
    return "\n".join(lines)


def _reduced_cost_summary(summary: ValueSummary, total: int) -> str:
    text = (
        f"Summary of the reduced costs of all {total:,} matching entries: "
        f"{summary.nonzero:,} nonzero, {summary.without_value:,} without value"
    )
    if summary.minimum is not None and summary.maximum is not None:
        text += f"; min {_number(summary.minimum)}, max {_number(summary.maximum)}"
    return text + "."


def _constraint(result: ConstraintValues) -> str:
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
    lines.append("")
    if result.no_duals_reason is None:
        lines.append(
            "Duals: shown. A dual is how much the objective changes per unit "
            "increase of the bound that holds the instance, with this meaning for "
            "every modeling language and solver."
        )
    else:
        lines.append(f"Duals: none. {NO_DUALS[result.no_duals_reason]}")
    lines.append(
        "Slack: how far the body is from its nearest bound (negative if a bound "
        "is violated); an instance is active when its slack is zero."
    )
    more = []
    if result.total:
        more.append(_constraint_summary(result, result.total))
    lines += _entries(
        result,
        result.instances,
        result.index_sets,
        lambda entry: entry.index,
        ("body", "lower", "upper", "slack", "active")
        + (("dual",) if result.duals else ()),
        lambda entry: (
            [
                _optional_number(entry.body),
                "-inf" if entry.lower is None else _number(entry.lower),
                "+inf" if entry.upper is None else _number(entry.upper),
                _optional_number(entry.slack),
                _yes_no(entry.active),
            ]
            + ([_optional_number(entry.dual)] if result.duals else [])
        ),
        "instances",
        more_summaries=more,
    )
    return "\n".join(lines)


def _constraint_summary(result: ConstraintValues, total: int) -> str:
    summary = result.summary
    text = f"Summary of all {total:,} matching instances: {summary.active:,} active"
    if result.duals:
        text += f", {summary.nonzero_duals:,} with a nonzero dual"
        if summary.minimum_dual is not None and summary.maximum_dual is not None:
            text += (
                f"; min dual {_number(summary.minimum_dual)}, "
                f"max dual {_number(summary.maximum_dual)}"
            )
    return text + "."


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
    lines += [
        f"Value: {value}",
        f"Solver status: {result.status}",
        f"Infeasible: {_yes_no(result.infeasible)}",
        "Duals and reduced costs: "
        + (
            "yes"
            if result.no_duals_reason is None
            else f"no. {NO_DUALS[result.no_duals_reason]}"
        ),
    ]
    lines += _definition(
        result.expression,
        (),
        None,
        parameters=result.parameters,
        variables=result.variables,
        named_expressions=result.expressions,
    )
    return "\n".join(lines)


def _parameter_effects(result: ParameterEffects) -> str:
    entry = _instance_name(result.name, result.index)
    details = [f"Current value: {_value(result.value)}"]
    if result.index:
        details.insert(0, f"Entry: {_index(result.index)}")
    lines = _head("Parameter entry", entry, result.doc, result.index_sets, *details)
    lines.append("")
    if not result.mutable:
        lines.append(
            "It is an immutable parameter: it is replaced by its value when the "
            "model is built, so it cannot change in the model, and rates, headroom "
            "and its effect on the objective do not apply."
        )
        return "\n".join(lines)
    if not result.rates_available:
        lines.append(
            "The model has no solution, so the rates of this entry, its headroom "
            "and its effect on the objective are not available."
        )
        return "\n".join(lines)
    not_computed = (
        _notes(
            [
                f"The rates of {result.not_computed:,} constraint instances could "
                "not be computed (an expression the differentiation does not "
                "support), so this answer may miss them."
            ]
        )
        if result.not_computed
        else []
    )
    if not result.appears and not result.used_by and not result.in_objective:
        lines.append(
            "This entry appears in no constraint and not in the objective (only in "
            "variable bounds or while building the model): changing it alone does "
            "not change the slack of any constraint, so there is no rate or "
            "headroom to report."
        )
        return "\n".join(lines + not_computed)
    lines.append(
        "Every rate is per unit increase of this entry, at the current solution "
        "with the variables kept at their solution values, with this meaning for "
        "every modeling language and solver."
    )
    if not result.appears:
        lines += ["", _zero_rate(result)]
    lines += ["", "### Effect on the objective", ""]
    lines.append(f"- Exact rate of the objective: {_objective_rate(result)}")
    if result.objective_rate is not None:
        # Only beside the exact rate: alone (a MIP, no duals) it could read as
        # the objective's sensitivity.
        lines.append(
            f"- Direct rate in the objective's expression: {_direct_rate(result)}"
        )
    lines += [
        "",
        "### Headroom",
        "",
        "How much this entry can rise or fall, alone, before the current solution "
        "(the variables kept at their values) violates a constraint instance. It "
        "checks the current solution without re-solving: the solution may stop "
        "being optimal before that.",
        "",
        f"- Rise: {_headroom(result.rise, 'rise')}",
        f"- Fall: {_headroom(result.fall, 'fall')}",
    ]
    if not result.headroom_linear:
        lines.append(
            "- Approximate: the entry appears nonlinearly in some instances "
            "(linear: no below), so these limits hold only approximately, for small "
            "changes."
        )
    lines += not_computed
    if not result.appears:
        return "\n".join(lines)
    lines += ["", "### Constraint instances where it appears", ""]
    if not result.total:
        lines.append("None: it appears only in the objective.")
        return "\n".join(lines)
    shown = len(result.uses)
    lines.append(
        _paging(result.total, result.offset, shown, result.next_offset, "instances")
    )
    lines.append(
        "Sorted by the tightest limit (rise or fall) first. A slack rate is how "
        "much that slack changes per unit increase of the entry; a limit is how "
        "much the entry can move before that instance's slack reaches 0."
    )
    duals = result.no_duals_reason is None
    if not result.uses:
        return "\n".join(lines)
    headers = (
        "instance",
        "lower slack",
        "upper slack",
        "lower slack rate",
        "upper slack rate",
        "linear",
        "rise limit",
        "fall limit",
    ) + (("dual", "objective rate part") if duals else ())
    lines += ["", _table(headers, [_use_row(use, duals) for use in result.uses])]
    return "\n".join(lines)


def _objective_rate(result: ParameterEffects) -> str:
    if result.no_duals_reason is not None:
        return f"not available. {NO_DUALS[result.no_duals_reason]}"
    if not result.objective_computed:
        return "not available: the objective's rates could not be computed."
    if result.missing_duals:
        return (
            f"not available: the solver reported no dual for {result.missing_duals:,} "
            "instances where the entry appears."
        )
    if result.objective_rate is None:
        return "not available."
    if not result.appears:
        return (
            f"{_number(result.objective_rate)} per unit increase of this entry. "
            "Like a dual, it holds only for small changes."
        )
    text = (
        f"{_number(result.objective_rate)} per unit increase of this entry: its "
        "direct rate plus, for each instance, its dual times how the entry moves "
        "the bound that holds it. Like a dual, it holds only for small changes."
    )
    if result.not_computed:
        text += " It may miss the instances whose rates could not be computed."
    if not result.objective_rate_linear:
        text += (
            " Approximate: the entry appears nonlinearly, so it holds only for very "
            "small changes."
        )
    return text


def _zero_rate(result: ParameterEffects) -> str:
    """Why an entry of a parameter the model uses has no rate: it is 0."""
    places = []
    if result.used_by:
        names = ", ".join(_code(name) for name in result.used_by)
        places.append(f"the constraints that use the parameter ({names})")
    if result.in_objective and result.objective_computed:
        places.append("the objective")
    moves = "no slack" + (" and not the objective" if result.objective_computed else "")
    text = (
        f"Its rate is 0 at the current solution in {' and '.join(places)}: "
        f"changing this entry alone moves {moves} (e.g. it multiplies variables "
        "that are 0 in the solution)."
        if places
        else ""
    )
    if not result.objective_computed:
        text += " The objective's rates could not be computed."
    text = text.strip()
    if result.value == 0:
        text += (
            " While it is 0, the model may leave out a term it multiplies (a "
            "condition on the parameter); such a term could appear if it becomes "
            "nonzero, which these rates cannot predict."
        )
    return text


def _direct_rate(result: ParameterEffects) -> str:
    if result.objective_direct_rate is None:
        if result.in_objective:
            return "0 at the current solution."
        return "none: the entry is not in the objective's expression."
    text = (
        f"{_number(result.objective_direct_rate)}, with the variables kept at their "
        "values."
    )
    if not result.objective_direct_linear:
        text += " The entry appears nonlinearly there."
    return text


def _headroom(headroom: Headroom | None, direction: str) -> str:
    if headroom is None or headroom.limit is None:
        return f"unlimited: no constraint instance limits a {direction}."
    names = ", ".join(
        _code(_instance_name(ref.constraint, ref.index)) for ref in headroom.limiting
    )
    more = len(headroom.limiting)
    if headroom.limiting_total > more:
        names += f" and {headroom.limiting_total - more:,} more"
    if headroom.limit == 0:
        return f"0: any {direction} violates {names}, already at its bound."
    return f"up to {_number(headroom.limit)}, limited by {names}."


def _use_row(use: ParameterUse, duals: bool) -> list[str]:
    def side(number: float | None) -> str:
        return "no bound" if number is None else _number(number)

    def limit(number: float | None) -> str:
        return "unlimited" if number is None else _number(number)

    row = [
        _instance_name(use.constraint, use.index),
        side(use.lower_slack),
        side(use.upper_slack),
        side(use.lower_rate),
        side(use.upper_rate),
        _yes_no(use.linear),
        limit(use.rise_limit),
        limit(use.fall_limit),
    ]
    if duals:
        row += [_optional_number(use.dual), _optional_number(use.objective_rate)]
    return row


def _scenario_check(result: ScenarioCheck) -> str:
    draws = (
        "uniformly in its range"
        if result.distribution == "uniform"
        else "from a normal centered in its range (standard deviation a sixth of "
        "the range), clipped to the range"
    )
    lines = [
        "## Scenario check of the current solution",
        "",
        "It checks the current solution only, the variables kept at their solution "
        "values, against random scenarios of the changes below; it does not solve "
        "the model again. A violated scenario does not mean the model becomes "
        "infeasible, only that this solution stops being valid; a feasible "
        "scenario does not mean the solution stays optimal.",
        "",
        f"Scenarios: {result.scenarios:,}, seed {result.seed}: in each one, every "
        f"changed entry gets a new value drawn independently, {draws}. The same "
        "changes, number of scenarios and seed give the same scenarios.",
        "",
        "### Changes",
        "",
        _table(
            ("parameter", "index", "new value of each entry", "entries"),
            [
                [
                    change.parameter,
                    ", ".join(
                        "*" if label is None else _label(label)
                        for label in change.index
                    ),
                    _change_range(change),
                    f"{change.entries:,}",
                ]
                for change in result.changes
            ],
        ),
        "",
        "### Result",
        "",
    ]
    if not result.available:
        lines.append(
            "Not available: the model has no solution, so there is no current "
            "solution to check."
        )
        return "\n".join(lines)
    share = _number(round(100 * result.feasible / result.scenarios, 2))
    lines += [
        f"- The current solution stays feasible in {result.feasible:,} of "
        f"{result.scenarios:,} scenarios ({share}%).",
        f"- Constraint instances checked: {result.checked_instances:,}, those whose "
        "slacks depend on a changed entry (no other instance can change). New "
        "slack = current slack + the sum of each slack rate times its entry's "
        "change; an instance is violated when a new slack is below "
        f"-{_number(ACTIVE_TOLERANCE)} x max(1, |bound|).",
        f"- {_exactness(result)}",
    ]
    if result.not_computed:
        lines.append(
            f"- Not checked: {result.not_computed:,} instances of constraints that "
            "use a changed parameter, whose rates could not be computed (an "
            "expression the differentiation does not support); they could be "
            "violated too."
        )
    lines += ["", "### Violated constraint instances", ""]
    if not result.total:
        lines.append("None: no instance is violated in any scenario.")
    else:
        lines.append(
            _paging(
                result.total,
                result.offset,
                len(result.violations),
                result.next_offset,
                "violated instances",
            )
        )
        lines.append(
            "Sorted by the number of scenarios in which they are violated, then "
            "by the worst violation: the largest amount by which the solution "
            "passes the bound."
        )
        if result.violations:
            rows = [
                [
                    _instance_name(v.constraint, v.index),
                    f"{v.scenarios:,}",
                    f"{_number(round(100 * v.scenarios / result.scenarios, 2))}%",
                    _number(v.worst),
                    _bound_passed(v),
                ]
                for v in result.violations
            ]
            lines += [
                "",
                _table(
                    (
                        "instance",
                        "violated in scenarios",
                        "share",
                        "worst violation",
                        "bound passed",
                    ),
                    rows,
                ),
            ]
        if result.violated_equalities:
            lines += _notes(
                [
                    f"{result.violated_equalities:,} violated instances are "
                    "equalities, which any change of their slack violates while "
                    "every variable keeps its value, also a variable the equality "
                    "only defines (e.g. a total that solving again would "
                    "recompute)."
                ]
            )
    if result.zero_rate_total or result.nowhere_total:
        lines += ["", "### Changed entries that move no slack", ""]
    if result.zero_rate_total:
        lines.append(
            f"- Rate 0 at the current solution ({result.zero_rate_total:,}): "
            f"{_entry_list(result.zero_rate, result.zero_rate_total)}. Their "
            "parameter is in the constraints, but changing these entries moves no "
            "slack of the current solution (e.g. they multiply variables that are "
            "0 in it), so they cannot violate anything here."
        )
    if result.nowhere_total:
        lines.append(
            f"- In no constraint ({result.nowhere_total:,}): "
            f"{_entry_list(result.nowhere, result.nowhere_total)}. Their parameter "
            "appears in no constraint (only in variable bounds, the objective or "
            "while building the model), so they change no slack."
        )
    return "\n".join(lines)


def _bound_passed(violated: ViolatedInstance) -> str:
    if violated.equality:
        sides = {"lower": "below", "upper": "above", "both": "below or above"}
        return f"equality ({sides[violated.bounds]})"
    if violated.bounds == "both":
        return "lower in some scenarios, upper in others"
    return violated.bounds


def _change_range(change: ChangeApplied) -> str:
    numbers = [_number(n) for n in change.numbers]
    match change.mode:
        case "absolute":
            return f"between {numbers[0]} and {numbers[1]}"
        case "plus_minus":
            return f"between its value - {numbers[0]} and its value + {numbers[0]}"
        case "plus":
            return f"between its value and its value + {numbers[0]}"
        case "minus":
            return f"between its value - {numbers[0]} and its value"
        case "times":
            return f"its value times a factor between {numbers[0]} and {numbers[1]}"


def _exactness(result: ScenarioCheck) -> str:
    if not result.linear:
        return (
            "Approximate: some changed entries appear nonlinearly, so their rates "
            "hold only for small changes and the result may be wrong for larger "
            "ones."
        )
    if result.shared_instances:
        return (
            f"Exact if the effects add up: {result.shared_instances:,} checked "
            "instances depend on more than one changed entry, and the check adds "
            "up their effects, which is exact unless two of those entries multiply "
            "each other there (the stored rates cannot tell). Every rate is linear "
            "in its entry."
        )
    return (
        "Exact: every rate is linear in its entry and no instance depends on more "
        "than one changed entry."
    )


def _entry_list(entries: Sequence[EntryRef], total: int) -> str:
    text = ", ".join(_code(_instance_name(e.parameter, e.index)) for e in entries)
    if total > len(entries):
        text += f" and {total - len(entries):,} more"
    return text


def render_diagnosis(
    version: str,
    status: TerminationCondition,
    diagnosis: Diagnosis | None,
    offset: int,
) -> str:
    """Why the model version `version`, whose solve ended with `status`, is
    infeasible, as Markdown: the `diagnosis` saved when it was loaded (None if none
    was saved), with at most MAX_ENTRIES violations and IIS members from
    `offset`."""
    title = f"## Infeasibility diagnosis of the model version {_code(version)}"
    if not is_infeasible(status):
        return (
            f"{title}\n\nThe model version is not infeasible (solver result: "
            f"{status}), so it has no infeasibility diagnosis.\n"
        )
    if diagnosis is None:
        return (
            f"{title}\n\nThe solver found the model infeasible (solver result: "
            f"{status}), but no infeasibility diagnosis was saved for this version, "
            "so why it is infeasible is not known.\n"
        )
    lines = [title, "", _DIAGNOSIS_STATUS[diagnosis.status]]
    if diagnosis.status == "failed":
        lines[-1] += f" Reason: {diagnosis.message.strip()}"
    elif diagnosis.message.strip():
        lines += ["", f"Note: {diagnosis.message.strip()}"]
    if diagnosis.violations:
        lines += [
            "",
            "### Violations",
            "",
            _VIOLATIONS_REDUCED if diagnosis.reduced else _VIOLATIONS_NOT_REDUCED,
            *_diagnosis_page(diagnosis.violations, offset, _violation, "violations"),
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
        lines += ["", _NO_IIS]
    elif diagnosis.iis:
        count = len(diagnosis.iis)
        lines += [
            "",
            f"### Irreducible infeasible subsystem (IIS, {count:,} "
            f"{'member' if count == 1 else 'members'})",
            "",
            "Together these constraints and variable bounds cannot all hold, and "
            "removing any one of them leaves the others satisfiable.",
            *_diagnosis_page(diagnosis.iis, offset, _iis_member, "members"),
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
_NO_IIS = (
    "No irreducible infeasible subsystem (IIS) was computed: it is computed only "
    "when the chat's solver is Gurobi, and only when it finishes within the "
    "diagnosis's time limit."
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


def _diagnosis_page[T](
    entries: Sequence[T], offset: int, render: Callable[[T], str], noun: str
) -> list[str]:
    """The paging facts, then at most MAX_ENTRIES `entries` from `offset` as list
    items."""
    page = entries[offset : offset + MAX_ENTRIES]
    next_offset = offset + MAX_ENTRIES if offset + MAX_ENTRIES < len(entries) else None
    lines = ["", _paging(len(entries), offset, len(page), next_offset, noun)]
    if page:
        lines += ["", *(f"- {render(entry)}" for entry in page)]
    return lines


def _violation(violation: Violation) -> str:
    instance = _code(_instance_name(violation.constraint, violation.index or ()))
    return f"{instance} {_SIDES[violation.side]} {_number(violation.amount)}"


def _iis_member(member: IisMember) -> str:
    instance = _code(_instance_name(member.component, member.index or ()))
    return f"{_IIS_KINDS[member.kind]} {instance}"


def _instance_name(name: str, index: Index) -> str:
    """`name[labels]`, or `name` for a scalar."""
    if not index:
        return name
    return f"{name}[{', '.join(map(_label, index))}]"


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
    | ConstraintValues
    | ExpressionValues,
    entries: Sequence[T],
    index_sets: tuple[str, ...],
    index_of: Callable[[T], Index],
    value_headers: tuple[str, ...],
    values_of: Callable[[T], list[str]],
    noun: str,
    summary: ValueSummary | None = None,
    summary_of: str = "values",
    more_summaries: Sequence[str] = (),
) -> list[str]:
    """The paging facts, the summary and `more_summaries`, the hint and the table
    of a page's entries; a scalar's single entry as lines instead of a table."""
    lines = ["", _paging(page.total, page.offset, len(entries), page.next_offset, noun)]
    if page.sort is not None:
        lines.append(_sorting(page.sort, noun))
    if summary is not None and page.total:
        lines.append(_summary(summary, page.total, summary_of))
    lines += more_summaries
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


def _sorting(sort: SortApplied, noun: str) -> str:
    """The order applied to every matching entry before paging."""
    column = SORT_COLUMNS[sort.by]
    text = f"Sorted by {column}, {SORT_ORDERS[sort.order]}, over all matching {noun}."
    if sort.without_value:
        text += (
            f" {sort.without_value:,} without a {column} come last, in the model's "
            "order."
        )
    return text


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
