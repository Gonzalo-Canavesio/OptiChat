"""The modeler's tools: the component reads it shares with root, and
make_change, the only tool that changes the model (S14)."""

import asyncio
import logging
from collections.abc import Callable, Coroutine
from typing import Any, NotRequired, TypedDict

from google.adk.tools import ToolContext
from pydantic import TypeAdapter, ValidationError

from optichat.backend.agents.root.render_queries import render_created_version
from optichat.backend.agents.root.tools import (
    ChatVersions,
    ToolResult,
    _choice,
    _error,
    _version_structure,
    component_tools,
)
from optichat.modeling import what_if
from optichat.modeling.changes import InvalidChangeError, ModelChange
from optichat.modeling.solvers import Solver

logger = logging.getLogger(__name__)

MAX_FAILED_CHANGES = 3
"""Most failed make_change calls of one modeler run (one change_model call);
the calls after them are refused, so the modeler stops and reports why."""


class VersionChange(TypedDict):
    """One change to a model version, as an LLM writes it for make_change:
    `kind` and the fields of that kind (optichat/modeling/changes.py)."""

    kind: str
    parameter: NotRequired[str]
    variable: NotRequired[str]
    index: NotRequired[list[str]]
    side: NotRequired[str]
    value: NotRequired[float | None]


_CHANGE_KINDS = ("parameter", "bound", "fix", "unfix")
_MODEL_CHANGE: TypeAdapter[ModelChange] = TypeAdapter(ModelChange)


def modeler_tools(
    versions: ChatVersions, solver: Solver
) -> list[Callable[..., Coroutine[Any, Any, ToolResult]]]:
    """The tools `list_components` and `get_component` over any of `versions`
    (the same ones root reads with), and `make_change`, which creates a new
    version of one of them solved with `solver`, the solver of the run's
    message: each message brings its own, so it is never stored (S2).

    `make_change` answers at most MAX_FAILED_CHANGES failed calls per modeler
    run (one ADK invocation, i.e. one change_model call of root); it refuses
    any call after them without changing anything.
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
        the text says so. A change that cannot apply (an unknown or immutable
        parameter, a wrong index, a bound the variable's type cannot take, two
        changes to the same entry) or a failed solve comes back as an error
        message, and no version is created. After 3 failed calls for one
        request, it refuses any other call.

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
                No "*" in an index: each change names one entry; give one
                change per entry, at most one per entry and side.
            version: The model version to change, as the request gives it
                (e.g. "v1"). Omit it when the chat has only one version.
        """
        run = tool_context.invocation_id
        if failures.get(run, 0) >= MAX_FAILED_CHANGES:
            return _error(
                f"make_change already failed {MAX_FAILED_CHANGES} times for this "
                "request, so it accepts no more changes: stop, make no other "
                "attempt, and answer why the change could not be made, with the "
                "errors it gave."
            )
        result, created = await _make_change(versions, solver, changes, version)
        if not created:
            failures[run] = failures.get(run, 0) + 1
        return result

    return [*component_tools(versions), make_change]


async def _make_change(
    versions: ChatVersions, solver: Solver, changes: object, version: object
) -> tuple[ToolResult, bool]:
    """What make_change answers, and whether it created a version."""
    parsed = _version_changes(changes)
    if isinstance(parsed, dict):
        return parsed, False
    try:
        structure = await asyncio.to_thread(_version_structure, versions, version)
        if isinstance(structure, dict):
            return structure, False
        parent = await asyncio.to_thread(structure.get)
        if isinstance(parent, str):
            return _error(parent), False
        try:
            created = await asyncio.to_thread(
                what_if.create_version,
                versions.model_objects_dir,
                structure.version,
                parsed,
                solver,
            )
        except InvalidChangeError as e:
            return _error(str(e)), False
        except FileNotFoundError:  # its structure vanished meanwhile
            return (
                _error(f"The chat has no model version {structure.version!r}."),
                False,
            )
        except what_if.VersionError as e:
            return _error(str(e)), False
        result = render_created_version(
            created.info, parent.solution.objective_value, created.warnings
        )
        return {"result": result}, True
    except Exception:
        logger.exception("The tool make_change failed")
        return (
            _error("The tool make_change failed unexpectedly; try another question."),
            False,
        )


def _version_changes(changes: object) -> list[ModelChange] | ToolResult:
    """The changes an LLM wrote for make_change, as typed changes, or the
    error to answer for the first one that is not well formed. Whether they
    apply to the model is create_version's check."""
    if not isinstance(changes, list | tuple) or not changes:
        return _error(
            "changes must be a list of changes, each an object with kind and the "
            f"fields of its kind, not {changes!r}."
        )
    parsed: list[ModelChange] = []
    for number, change in enumerate(changes, start=1):
        where = f"Change {number}"
        if not isinstance(change, dict):
            return _error(
                f"{where} must be an object with kind and the fields of its kind, "
                f"not {change!r}."
            )
        kind = change.get("kind")
        kind_name = _choice(kind) if isinstance(kind, str) else None
        if kind_name not in _CHANGE_KINDS:
            return _error(
                f"{where}: kind must be one of "
                f"{', '.join(f'{k!r}' for k in _CHANGE_KINDS)}, not {kind!r}."
            )
        fields = {**change, "kind": kind_name}
        index = fields.get("index")
        if index is None:
            fields.pop("index", None)
        elif isinstance(index, str | int | float) and not isinstance(index, bool):
            fields["index"] = [index]
        try:
            parsed.append(_MODEL_CHANGE.validate_python(fields))
        except ValidationError as e:
            problems = "; ".join(
                f"{'.'.join(map(str, error['loc'][1:])) or 'change'}: {error['msg']}"
                for error in e.errors()
            )
            return _error(f"{where} ({kind_name}): {problems}.")
    return parsed
