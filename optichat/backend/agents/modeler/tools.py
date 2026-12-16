"""The modeler's tools: the component reads it shares with root, try_code,
which runs code on a scratch copy of a version, and make_code_change, the only
tool that changes the model (S14), with code, one version per request."""

import asyncio
import logging
from collections.abc import Callable, Coroutine, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Literal

from google.adk.tools import ToolContext
from pydantic import ValidationError

from optichat.backend.agents.root.render_queries import (
    no_effect_warning,
    render_created_solution,
    render_created_version,
    unchanged_warning,
)
from optichat.backend.agents.root.tools import (
    ChatVersions,
    ToolResult,
    component_tools,
    tool_error,
    version_structure,
)
from optichat.modeling.core.solvers import Solver
from optichat.modeling.core.structure import ModelStructure
from optichat.modeling.execution.changes import CodeChange, invalid_change_message
from optichat.modeling.lifecycle import what_if

logger = logging.getLogger(__name__)

MAX_TRIALS = 10
"""Most try_code calls of one request, as the old generator's REPL turns."""


@dataclass(frozen=True)
class CreatedSolution:
    """A version make_code_change created and saved: its name, its structure
    (with its solution) and its parent's, as make_code_change read them."""

    name: str
    structure: ModelStructure
    parent_name: str
    parent: ModelStructure


_created_versions: ContextVar[list[CreatedSolution] | None] = ContextVar(
    "created_versions", default=None
)
"""Where make_code_change records the version it creates, for the change_model
call it runs in (S21); None outside one. A context variable, so each
change_model call, and the modeler run inside it (ADK copies the context into
the tasks and threads it runs tools in), has its own list."""


@contextmanager
def recording_created_versions() -> Iterator[list[CreatedSolution]]:
    """The versions make_code_change creates within the `with` block, in order."""
    created: list[CreatedSolution] = []
    token = _created_versions.set(created)
    try:
        yield created
    finally:
        _created_versions.reset(token)


MAX_FAILED_CHANGES = 3
"""Most failed make_code_change calls of one modeler run (one change_model
call): its code raised, or built a model the solve rejects. Once they are
spent, or after a version no call can fix (it took too long or its process
died), every call is refused, so the modeler stops and reports why."""

_REFUSED = (
    "make_code_change accepts no more changes for this request: it failed "
    f"{MAX_FAILED_CHANGES} times, or it could not create a version in a way no "
    "other call can fix. Stop, make no other attempt, and answer why the change "
    "could not be made, with the errors it gave."
)
"""The refusal once the failed calls are spent, or after a version no call can
fix."""

_RETRY = (
    "No version was created: correct what the error points to and call "
    "make_code_change again.\n"
)
"""What follows an error the request's code can fix: its code failed, the model
it built could not be solved, an unknown version, or an unexpected failure of
the tool."""

_STOP = (
    "No version was created, and no other make_code_change call can fix this: do "
    "not call make_code_change again; answer why no version was created, with "
    "this error.\n"
)
"""What follows an error no other code can fix: creating the version failed (it
took too long or its process died)."""

_ONE_VERSION = (
    "This request already created version {version}: it creates one version "
    "per request, so no other version was created. Answer with the text that "
    "created {version}."
)
"""The refusal of a change after the request created its version (S1)."""

_NO_MORE_TRIALS = (
    f"No more trials for this request: it already ran {MAX_TRIALS}. Save the "
    "change that works, or answer why the change could not be made."
)
"""The refusal of a trial beyond MAX_TRIALS."""


def modeler_tools(
    versions: ChatVersions, solver: Solver
) -> list[Callable[..., Coroutine[Any, Any, ToolResult]]]:
    """The tools `list_components` and `get_component` over any of `versions`
    (the same ones root reads with); `try_code`, which runs code on a scratch
    copy of one of them without creating a version; and `make_code_change`,
    which creates a new version of one of them with code, solved with `solver`,
    the solver of the run's message: each message brings its own, so it is
    never stored (S2).

    Per modeler run (one ADK invocation, i.e. one change_model call of root),
    `try_code` answers at most MAX_TRIALS calls, and `make_code_change` creates
    at most one version (S1), answers at most MAX_FAILED_CHANGES failed calls
    and none after a version no other call can fix (it took too long or its
    process died); it refuses a call beyond them without changing anything.
    """
    failures: dict[str, int] = {}
    created: dict[str, str] = {}
    """The version each run created."""
    locks: dict[str, asyncio.Lock] = {}
    """One lock per run: calls the LLM makes in parallel in one turn are run
    one after the other, so only one creates a version."""
    trials: dict[str, int] = {}

    async def try_code(
        code: str, tool_context: ToolContext, version: str = "", solve: bool = True
    ) -> ToolResult:
        """Runs Python code on a scratch copy of a version of the model, as
        make_code_change runs it, then solves the result (unless solve is
        false) and returns what happened as Markdown text: what the code
        printed, its error (line and message) if it failed, how solving ended,
        the objective and its change from the version's, the solution values
        that changed from the version's or are nonzero ("(was ...)" after a
        changed one), a warning when the code left the model as the version's
        (e.g. it built a new model without binding it to `model`), and a
        warning when the new variable instances all end at 0 with the
        version's objective. Nothing is saved: no version is created
        and the version never changes. Every trial starts again from the
        version, so give the whole code each time.

        Use it to inspect the model (print a constraint's expression, a set's
        members, a parameter's data, which constraints are indexed by a set)
        and to test a change before saving it: check with prints that the
        solution does what the request asks. At most 10 trials per request.

        Args:
            code: Python for the model's language, at most 20000 characters.
                It runs with `model`, the model of the version, and must leave
                in `model` the model to solve; in Pyomo `pyo` is
                pyomo.environ, and its names (Constraint, Var, ...) are there
                bare too. It must not read or write files.
            version: The model version to try it on (e.g. "v1"). Omit it when
                the chat has only one version.
            solve: False to only run the code (e.g. to print parts of the
                model), without solving.
        """
        run = tool_context.invocation_id
        if trials.get(run, 0) >= MAX_TRIALS:
            return tool_error(_NO_MORE_TRIALS)
        trials[run] = trials.get(run, 0) + 1
        return await _try_code(versions, solver, code, version, solve)

    async def make_code_change(
        code: str, description: str, tool_context: ToolContext, version: str = ""
    ) -> ToolResult:
        """Saves a code change as the request's new version: runs `code` on
        the version's model as try_code does, solves it again and saves the
        result as a new version (v1, v2, ...), created from that version (its
        parent); returns what happened as Markdown text. The parent never
        changes. It creates one version per request: once it created one, it
        refuses another call. Give it code a trial showed to do what the
        request asks. Solving may take a while.

        The text gives the new version's name and its parent, the change's
        description, how solving ended, the new objective value and its change
        from the parent's objective (absolute and relative), a warning when
        the code left the model as the parent's, and a warning when the new
        variable instances all end at 0 with the parent's objective; when the
        new version is infeasible the text says so. An error its code raises,
        or a model it builds that cannot be solved (e.g. a nonlinear term in a
        linear model), comes back as an error to correct and try again, at
        most 3 failed calls per request; a version that could not be created
        otherwise (its solve took too long or its process died) comes back as
        an error to report, not to retry. Either way no version is created.

        Args:
            code: Python for the model's language, at most 20000 characters,
                as try_code takes it; never shown to the user.
            description: One line, what it changes, in the request's words:
                the only part ever shown.
            version: The model version to change, as the request gives it
                (e.g. "v1"). Omit it when the chat has only one version.
        """
        run = tool_context.invocation_id
        async with locks.setdefault(run, asyncio.Lock()):
            if run in created:
                return tool_error(_ONE_VERSION.format(version=created[run]))
            if failures.get(run, 0) >= MAX_FAILED_CHANGES:
                return tool_error(_REFUSED)
            result, outcome, name = await _make_code_change(
                versions, solver, code, description, version
            )
            if outcome == "retry":
                failures[run] = failures.get(run, 0) + 1
                return {"result": result["result"] + _RETRY}
            if outcome == "stop":
                failures[run] = MAX_FAILED_CHANGES
                return {"result": result["result"] + _STOP}
            if name is not None:
                created[run] = name
            return result

    return [*component_tools(versions), try_code, make_code_change]


async def _try_code(
    versions: ChatVersions, solver: Solver, code: object, version: object, solve: bool
) -> ToolResult:
    """What try_code answers."""
    if not isinstance(code, str) or not code.strip():
        return tool_error("code must be Python text.")
    structure = await asyncio.to_thread(version_structure, versions, version)
    if isinstance(structure, dict):
        return structure
    parent = await asyncio.to_thread(structure.get)
    if isinstance(parent, str):
        return tool_error(parent)
    try:
        tried = await asyncio.to_thread(
            what_if.try_code,
            versions.model_objects_dir,
            structure.version,
            code,
            solver,
            solve=bool(solve),
        )
    except ValidationError as e:
        return tool_error(f"{invalid_change_message(e)}\nNo version was created.")
    except what_if.VersionError as e:
        return tool_error(f"{e}\nNo version was created.")
    except Exception:
        logger.exception("The tool try_code failed")
        return tool_error("The tool try_code failed unexpectedly; try again.")
    return {"result": _render_trial(tried, structure.version, parent)}


def _render_trial(
    tried: what_if.TriedCode, version: str, parent: ModelStructure
) -> str:
    """A trial's result as Markdown, for the modeler."""
    lines = [f"# Trial on `{version}` (nothing saved, no version created)", ""]
    if tried.output:
        lines += ["Printed:", "```text", tried.output.rstrip("\n"), "```", ""]
    else:
        lines += ["It printed nothing.", ""]
    if tried.error is not None:
        lines += [f"Error: {tried.error}", ""]
        return "\n".join(lines)
    if tried.structure is None:
        lines.append("Not solved (solve was false).")
        return "\n".join(lines)
    solution, before = tried.structure.solution, parent.solution
    objective = (
        f"Solving ended: {solution.status}; objective {solution.objective_value}"
    )
    if solution.objective_value is not None and before.objective_value is not None:
        delta = solution.objective_value - before.objective_value
        objective += f" (was {before.objective_value}, change {delta:+g})"
    lines += [objective, ""]
    for warning in _warnings(tried.structure, parent):
        lines += [f"Warning: {warning}", ""]
    lines.append(render_created_solution("trial", tried.structure, version, parent))
    return "\n".join(lines)


def _warnings(structure: ModelStructure, parent: ModelStructure) -> tuple[str, ...]:
    """The warnings about a code change that made `structure` from `parent`:
    it changed nothing, or its new variables had no effect (S28)."""
    found = (unchanged_warning(structure, parent), no_effect_warning(structure, parent))
    return tuple(warning for warning in found if warning is not None)


_Outcome = Literal["created", "retry", "stop"]
"""How a make_code_change call ended: it created a version, or failed with an
error other code can fix ("retry") or one no other call can fix ("stop")."""


async def _make_code_change(
    versions: ChatVersions,
    solver: Solver,
    code: object,
    description: object,
    version: object,
) -> tuple[ToolResult, _Outcome, str | None]:
    """What make_code_change answers, how the call ended, and the name of the
    version it created (None when it created none)."""
    try:
        change = CodeChange(description=description, code=code)  # type: ignore[arg-type]
    except ValidationError as e:
        return tool_error(invalid_change_message(e)), "retry", None
    try:
        structure = await asyncio.to_thread(version_structure, versions, version)
        if isinstance(structure, dict):
            return structure, "retry", None
        parent = await asyncio.to_thread(structure.get)
        if isinstance(parent, str):  # its structure could not be read
            return tool_error(parent), "stop", None
        try:
            created = await asyncio.to_thread(
                what_if.create_version,
                versions.model_objects_dir,
                structure.version,
                change,
                solver,
            )
        except FileNotFoundError:  # its structure vanished meanwhile
            return (
                tool_error(f"The chat has no model version {structure.version!r}."),
                "retry",
                None,
            )
        except what_if.VersionError as e:
            # Failing code is fixable by other code; a timeout or a dead
            # process is not
            return tool_error(str(e)), "retry" if e.raised_in_child else "stop", None
        result = render_created_version(
            created.info,
            parent.solution.objective_value,
            _warnings(created.structure, parent),
        )
        recorder = _created_versions.get()
        if recorder is not None:
            recorder.append(
                CreatedSolution(
                    created.info.name, created.structure, structure.version, parent
                )
            )
        return {"result": result}, "created", created.info.name
    except Exception:
        # Unexpected, so possibly due to one way of writing the code: another
        # way may work, within the request's failed attempts
        logger.exception("The tool make_code_change failed")
        return (
            tool_error(
                "The tool make_code_change failed unexpectedly while creating the "
                "version; the code written another way may work."
            ),
            "retry",
            None,
        )
