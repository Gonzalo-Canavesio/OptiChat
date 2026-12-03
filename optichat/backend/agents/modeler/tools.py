"""The modeler's tools: the component reads it shares with root, and
make_change, the only tool that changes the model (S14)."""

import asyncio
import logging
from collections.abc import Callable, Coroutine, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Literal, NotRequired, TypedDict

from google.adk.tools import ToolContext
from pydantic import TypeAdapter, ValidationError

from optichat.backend.agents.root.render_queries import render_created_version
from optichat.backend.agents.root.tools import (
    ChatVersions,
    ToolResult,
    choice,
    component_tools,
    tool_error,
    version_structure,
)
from optichat.modeling import what_if
from optichat.modeling.changes import InvalidChangeError, ModelChange
from optichat.modeling.solvers import Solver
from optichat.modeling.structure import ModelStructure

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CreatedSolution:
    """A version make_change created and saved: its name, its structure (with
    its solution) and its parent's, as make_change read them."""

    name: str
    structure: ModelStructure
    parent_name: str
    parent: ModelStructure


_created_versions: ContextVar[list[CreatedSolution] | None] = ContextVar(
    "created_versions", default=None
)
"""Where make_change records each version it creates, for the change_model call
it runs in (S21); None outside one. A context variable, so each change_model
call, and the modeler run inside it (ADK copies the context into the tasks and
threads it runs tools in), has its own list."""


@contextmanager
def recording_created_versions() -> Iterator[list[CreatedSolution]]:
    """The versions make_change creates within the `with` block, in order."""
    created: list[CreatedSolution] = []
    token = _created_versions.set(created)
    try:
        yield created
    finally:
        _created_versions.reset(token)


MAX_FAILED_CHANGES = 3
"""Most failed make_change calls of one modeler run (one change_model call);
the calls after them are refused, so the modeler stops and reports why. A
version that could not be created (its solve failed, took too long or its
process died) ends the attempts at once: no other change can fix it."""

_RETRY = (
    "No version was created: correct what the error points to and call "
    "make_change again.\n"
)
"""What follows an error the request's changes can fix: an unknown name, index
or version, a value the change cannot take, a malformed change."""

_STOP = (
    "No version was created, and no other make_change call can fix this: do not "
    "call make_change again; answer why no version was created, with this error.\n"
)
"""What follows an error no other change can fix: creating the version failed
(its solve failed, took too long or its process died, or the tool failed)."""


class VersionBinding(TypedDict):
    """One quantifier of a linear constraint: "for each `name` in `set`"."""

    name: str
    set: str


class VersionTerm(TypedDict):
    """One term of a linear constraint, as an LLM writes it."""

    coefficient: float
    variable: str
    index: NotRequired[list[str | dict[str, str]]]
    sum_over: NotRequired[list[VersionBinding]]


class VersionChange(TypedDict):
    """One change to a model version, as an LLM writes it for make_change:
    `kind` and the fields of that kind (optichat/modeling/changes.py)."""

    kind: str
    parameter: NotRequired[str]
    variable: NotRequired[str]
    constraint: NotRequired[str]
    index: NotRequired[list[str]]
    side: NotRequired[str]
    value: NotRequired[float | None]
    name: NotRequired[str]
    for_each: NotRequired[list[VersionBinding]]
    terms: NotRequired[list[VersionTerm]]
    sense: NotRequired[str]
    rhs: NotRequired[float]
    penalty: NotRequired[float]
    description: NotRequired[str]
    code: NotRequired[str]


_CHANGE_KINDS = (
    "parameter",
    "bound",
    "fix",
    "unfix",
    "deactivate",
    "linear_constraint",
    "relax",
    "code",
)
_MODEL_CHANGE: TypeAdapter[ModelChange] = TypeAdapter(ModelChange)


def modeler_tools(
    versions: ChatVersions, solver: Solver
) -> list[Callable[..., Coroutine[Any, Any, ToolResult]]]:
    """The tools `list_components` and `get_component` over any of `versions`
    (the same ones root reads with), and `make_change`, which creates a new
    version of one of them solved with `solver`, the solver of the run's
    message: each message brings its own, so it is never stored (S2).

    `make_change` answers at most MAX_FAILED_CHANGES failed calls per modeler
    run (one ADK invocation, i.e. one change_model call of root), and none after
    a version that could not be created; it refuses any call after them without
    changing anything.
    """
    failures: dict[str, int] = {}

    async def make_change(
        changes: list[VersionChange], tool_context: ToolContext, version: str = ""
    ) -> ToolResult:
        """Changes a version of the model, solves it again and saves the result
        as a new version (v1, v2, ...), created from that version (its parent);
        returns what happened as Markdown text. The parent never changes. Use it
        for what-if requests ("what if the demand rises to 120?") and why-not
        requests (fix the variable at the value asked about). Solving may take
        a while. Give every change of one request in one call: each call that
        succeeds creates one version.

        The text gives the new version's name and its parent, the changes as
        applied (entries named as the read tools name them, e.g. `x[wheat]`),
        warnings about changes that applied without the effect they ask for
        (e.g. a lower bound the variable's domain keeps at 0), how solving
        ended, the new objective value and its change from the parent's
        objective (absolute and relative); when the new version is infeasible
        the text says so. With relaxed constraints, the text also lists how far
        each relaxed limit gives way and the objective without the penalty
        they cost. A change that cannot apply (an unknown or immutable
        parameter, a wrong index, a bound the variable's type cannot take, two
        changes to the same entry, every instance of a constraint deactivated
        one by one) comes back as an error to correct and try
        again; a version that could not be created (its solve failed or took too
        long) comes back as an error to report, not to retry. Either way no
        version is created. After 3 failed calls for one request, or one version
        that could not be created, it refuses any other call.

        Args:
            changes: The changes, applied in order, each an object with "kind"
                and the fields of that kind:
                "parameter": set one entry of a parameter: "parameter" (its
                exact name), "index" (one label per index set, e.g.
                ["wheat", "calorie"]; omit for a scalar parameter), "value"
                (its new value, a number).
                "bound": set or remove one bound of one variable instance:
                "variable" (its exact name), "index" (one label per index set;
                omit for a scalar variable), "side" ("lower" or "upper"),
                "value" (the new bound, or null to remove it).
                "fix": fix one variable instance at a value, so solving cannot
                change it: "variable", "index", "value".
                "unfix": free a fixed variable instance: "variable", "index".
                "deactivate": remove a constraint from the model: "constraint"
                (its exact name) and, to remove only one instance, "index" (one
                label per index set);
                omit "index" to remove every instance.
                "linear_constraint": add a new linear constraint over existing
                variables: "name" (new, letters, digits, underscores),
                "for_each" (optional, quantifiers, each {"name": "t", "set":
                "W"}, one instance per combination of their members), "terms"
                (each {"coefficient", "variable", "index", "sum_over"}: in
                "index" a label, or {"ref": "t"} for a quantifier's member;
                "sum_over" optional, quantifiers the term is summed over),
                "sense" ("<=", ">=" or "=="), "rhs" (a number). E.g. "for each
                week t: start[A, t] <= start[B, t]" is for_each [{"name": "t",
                "set": "W"}], terms [{"coefficient": 1, "variable": "start",
                "index": ["A", {"ref": "t"}]}, {"coefficient": -1, "variable":
                "start", "index": ["B", {"ref": "t"}]}], sense "<=", rhs 0.
                "relax": let a constraint give way at a penalty, so solving
                finds the cheapest way its limit gives way (e.g. the minimum
                change that makes an infeasible model feasible): "constraint"
                (its exact name), "index" (one label per index set, to relax
                one instance; omit it to relax every instance),
                "penalty" (optional, default 1000: what the objective pays per
                unit the limit gives way, above 0; give it larger than what
                giving way gains, or the solver gives way even where it need
                not).
                "code": only when no other kind expresses the change (a new
                set, parameter or variable, a nonlinear formula, a rewritten
                rule, a new objective): "description" (one line, what it
                changes, in the request's words: the only part ever shown),
                "code" (Python for the model's language, at most 20000
                characters; never shown to the user). It runs with `model`,
                the model of the version, and must leave in `model` the model
                to solve. A code change must be the only change of its call;
                an error it raises comes back as a version that could not be
                created. A new option in Pyomo (a new member of a set, e.g. a
                new plant): add its index to the set and to every set of pairs
                built from it (model.P.add('new'); model.PR.add(('new',
                'r1'))), set its parameter data
                (model.unit_cost['new', 'r1'] = 9.5), add its instances of the
                constraints indexed by that set (model.cap['new', 'r1'] =
                model.make['new', 'r1'] <= model.limit['new', 'r1']), then
                rebuild every constraint and the objective that sums over that
                set, since one built before keeps only the old members:
                set_value a single constraint (model.balance.set_value(
                model.need == sum(model.make[k] for k in model.PR))), or
                deactivate the old one and add a new one over the new members
                (model.total.deactivate(); model.total_all =
                pyo.Constraint(expr=...)). Build new components beside the old
                ones: never delete a variable or other component that a
                constraint or the objective still uses.
                No "*" in an index: each change names one entry; give one
                change per entry, at most one per entry and side.
            version: The model version to change, as the request gives it
                (e.g. "v1"). Omit it when the chat has only one version.
        """
        run = tool_context.invocation_id
        if failures.get(run, 0) >= MAX_FAILED_CHANGES:
            return tool_error(
                "make_change accepts no more changes for this request: it failed "
                f"{MAX_FAILED_CHANGES} times, or it could not create a version in a "
                "way no other call can fix. Stop, make no other attempt, and answer "
                "why the change could not be made, with the errors it gave."
            )
        result, outcome = await _make_change(versions, solver, changes, version)
        if outcome == "retry":
            failures[run] = failures.get(run, 0) + 1
            return {"result": result["result"] + _RETRY}
        if outcome == "stop":
            failures[run] = MAX_FAILED_CHANGES
            return {"result": result["result"] + _STOP}
        return result

    return [*component_tools(versions), make_change]


_Outcome = Literal["created", "retry", "stop"]
"""How a make_change call ended: it created a version, or failed with an error
the changes can fix ("retry") or one no other call can fix ("stop")."""


async def _make_change(
    versions: ChatVersions, solver: Solver, changes: object, version: object
) -> tuple[ToolResult, _Outcome]:
    """What make_change answers, and how the call ended."""
    parsed = _version_changes(changes)
    if isinstance(parsed, dict):
        return parsed, "retry"
    try:
        structure = await asyncio.to_thread(version_structure, versions, version)
        if isinstance(structure, dict):
            return structure, "retry"
        parent = await asyncio.to_thread(structure.get)
        if isinstance(parent, str):  # its structure could not be read
            return tool_error(parent), "stop"
        try:
            created = await asyncio.to_thread(
                what_if.create_version,
                versions.model_objects_dir,
                structure.version,
                parsed,
                solver,
            )
        except InvalidChangeError as e:
            return tool_error(str(e)), "retry"
        except FileNotFoundError:  # its structure vanished meanwhile
            return (
                tool_error(f"The chat has no model version {structure.version!r}."),
                "retry",
            )
        except what_if.VersionError as e:
            return tool_error(str(e)), "stop"
        result = render_created_version(
            created.info,
            parent.solution.objective_value,
            created.warnings,
            created.relaxation,
        )
        recorder = _created_versions.get()
        if recorder is not None:
            recorder.append(
                CreatedSolution(
                    created.info.name, created.structure, structure.version, parent
                )
            )
        return {"result": result}, "created"
    except Exception:
        logger.exception("The tool make_change failed")
        return (
            tool_error(
                "The tool make_change failed unexpectedly while creating the version."
            ),
            "stop",
        )


def _version_changes(changes: object) -> list[ModelChange] | ToolResult:
    """The changes an LLM wrote for make_change, as typed changes, or the
    error to answer for the first one that is not well formed. Whether they
    apply to the model is create_version's check."""
    if not isinstance(changes, list | tuple) or not changes:
        return tool_error(
            "changes must be a list of changes, each an object with kind and the "
            f"fields of its kind, not {changes!r}."
        )
    parsed: list[ModelChange] = []
    for number, change in enumerate(changes, start=1):
        where = f"Change {number}"
        if not isinstance(change, dict):
            return tool_error(
                f"{where} must be an object with kind and the fields of its kind, "
                f"not {change!r}."
            )
        kind = change.get("kind")
        kind_name = choice(kind) if isinstance(kind, str) else None
        if kind_name not in _CHANGE_KINDS:
            return tool_error(
                f"{where}: kind must be one of "
                f"{', '.join(f'{k!r}' for k in _CHANGE_KINDS)}, not {kind!r}."
            )
        fields = _with_index_list({**change, "kind": kind_name})
        terms = fields.get("terms")
        if isinstance(terms, list):
            fields["terms"] = [
                _with_index_list(term) if isinstance(term, dict) else term
                for term in terms
            ]
        try:
            parsed.append(_MODEL_CHANGE.validate_python(fields))
        except ValidationError as e:
            problems = "; ".join(
                f"{'.'.join(map(str, error['loc'][1:])) or 'change'}: {error['msg']}"
                for error in e.errors()
            )
            return tool_error(f"{where} ({kind_name}): {problems}.")
    return parsed


def _with_index_list(fields: dict) -> dict:
    """`fields` with its "index" as a list: a label or ref alone becomes a list
    of it, and a null index is left out."""
    fields = dict(fields)
    index = fields.get("index")
    if index is None:
        fields.pop("index", None)
    elif isinstance(index, str | int | float | dict) and not isinstance(index, bool):
        fields["index"] = [index]
    return fields
