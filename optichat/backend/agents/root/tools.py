import asyncio
import logging
import threading
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any, NotRequired, TypedDict

from pydantic import TypeAdapter, ValidationError

from optichat.backend.agents.root.render_queries import (
    QueryResult,
    render_created_version,
    render_diagnosis,
    render_error,
    render_query_result,
    render_read_version,
    render_versions,
)
from optichat.modeling import queries, what_if
from optichat.modeling.changes import InvalidChangeError, ModelChange
from optichat.modeling.diagnosis import Diagnosis
from optichat.modeling.persistence import (
    list_versions,
    load_diagnosis,
    load_structure,
    load_version_info,
)
from optichat.modeling.solvers import Solver
from optichat.modeling.structure import Label, ModelStructure
from optichat.modeling.versions import VersionInfo

logger = logging.getLogger(__name__)

ANY_LABEL = "*"
"""The label an LLM writes in an index filter for any label at that position."""

ToolResult = dict[str, str]
"""What a tool returns: {"result": <Markdown text>}."""

_MODE_ALIASES = {"+-": "plus_minus", "±": "plus_minus", "+/-": "plus_minus"}
_MODE_ALIASES |= {"+": "plus", "-": "minus", "plusminus": "plus_minus"}
"""Other spellings of the scenario modes an LLM may write (the legacy tool's
symbols); the legacy "*" is not one: its delta d is the factor range [1 - d,
1 + d] of "times"."""


class ScenarioChange(TypedDict):
    """How some entries of one parameter change in the scenarios."""

    parameter: str
    index: NotRequired[list[str]]
    mode: str
    numbers: list[float]


class VersionChange(TypedDict):
    """One change to a model version, as an LLM writes it for solve_with_changes:
    `kind` and the fields of that kind (optichat/modeling/changes.py)."""

    kind: str
    parameter: NotRequired[str]
    variable: NotRequired[str]
    index: NotRequired[list[str]]
    side: NotRequired[str]
    value: NotRequired[float | None]


_CHANGE_KINDS = ("parameter", "bound", "fix", "unfix")
_MODEL_CHANGE: TypeAdapter[ModelChange] = TypeAdapter(ModelChange)


class ChatStructure:
    """The structure of one version of a chat's model, read from its
    structure.json the first time it is needed and then kept, so a run that asks
    nothing about the model does not read it; likewise its infeasibility
    diagnosis, from its diagnosis.json."""

    def __init__(self, model_objects_dir: Path, version: str):
        self._model_objects_dir = model_objects_dir
        self._version = version
        self._lock = threading.Lock()
        self._loaded: ModelStructure | str | None = None
        self._diagnosis: Diagnosis | str | None = None
        self._diagnosis_loaded = False

    @property
    def version(self) -> str:
        return self._version

    def get(self) -> ModelStructure | str:
        """The structure, or why it could not be read."""
        with self._lock:
            if self._loaded is None:
                self._loaded = self._load_structure()
            return self._loaded

    def get_diagnosis(self) -> Diagnosis | str | None:
        """The infeasibility diagnosis saved when the version was loaded, None if
        none was saved, or why it could not be read."""
        with self._lock:
            if not self._diagnosis_loaded:
                self._diagnosis = self._load_diagnosis()
                self._diagnosis_loaded = True
            return self._diagnosis

    def _load_diagnosis(self) -> Diagnosis | str | None:
        try:
            return load_diagnosis(self._model_objects_dir, self._version)
        except (OSError, ValueError) as e:
            logger.warning(
                "The diagnosis of version '%s' in %s could not be read: %s",
                self._version,
                self._model_objects_dir,
                e,
            )
            return (
                f"The infeasibility diagnosis of the model version '{self._version}' "
                "could not be read, so why it is infeasible is not available."
            )

    def _load_structure(self) -> ModelStructure | str:
        try:
            return load_structure(self._model_objects_dir, self._version)
        except (OSError, ValueError) as e:
            logger.warning(
                "The structure of version '%s' in %s could not be read: %s",
                self._version,
                self._model_objects_dir,
                e,
            )
            return (
                f"The structure of the model version '{self._version}' could not be "
                "read, so its components and values are not available."
            )


class ChatVersions:
    """The versions of a chat's model, for one run: the base version, saved when
    the model file was loaded, and those created from it (v1, v2, ...).

    Each version's ChatStructure is made the first time it is read and then kept,
    so a version is read from disk at most once per run. The base version is
    always known (a chat created before versions had no version.json for it);
    any other name only once its version.json exists, which is the last file
    written for a version. A name that is not a version yet is never remembered,
    so a version created later in the same run can be read.
    """

    def __init__(self, model_objects_dir: Path, base_version: str):
        self._model_objects_dir = model_objects_dir
        self._base_version = base_version
        self._lock = threading.Lock()
        self._structures: dict[str, ChatStructure] = {}

    @property
    def base_version(self) -> str:
        return self._base_version

    @property
    def model_objects_dir(self) -> Path:
        """The directory holding one directory per version."""
        return self._model_objects_dir

    def structure(self, version: str) -> ChatStructure | None:
        """The structure of `version`; None if the chat has no such version."""
        with self._lock:
            known = self._structures.get(version)
        if known is not None:
            return known
        if version != self._base_version and not self._is_version(version):
            return None
        with self._lock:
            return self._structures.setdefault(
                version, ChatStructure(self._model_objects_dir, version)
            )

    def infos(self) -> list[VersionInfo | str]:
        """Every version, oldest first: its saved info, or only its name for a
        base version without version.json. Raise OSError or ValueError if they
        cannot be read."""
        infos = list_versions(self._model_objects_dir)
        if any(info.name == self._base_version for info in infos):
            return list(infos)
        return [self._base_version, *infos]

    def names(self) -> list[str]:
        """The names of every version, oldest first (see `infos`)."""
        return [i if isinstance(i, str) else i.name for i in self.infos()]

    def _is_version(self, version: str) -> bool:
        try:
            load_version_info(self._model_objects_dir, version)
        except (OSError, ValueError):
            return False
        return True


def model_tools(
    versions: ChatVersions, solver: Solver
) -> list[Callable[..., Coroutine[Any, Any, ToolResult]]]:
    """The tools `list_versions` and, over any of `versions`, `list_components`,
    `get_component`, `get_parameter_effects`, `check_scenarios`,
    `get_infeasibility_diagnosis`, `solve_with_changes`, which creates a new
    version the other tools then read in the same run, and `compare_versions`.

    Each of them but `compare_versions` takes an optional `version`; without
    it, it uses the chat's only version, and asks for one when the chat has
    several (S1). `compare_versions` always needs both versions.

    `solver` is the solver of the run's message, the one `solve_with_changes`
    solves new versions with: each message brings its own, so it is never
    stored (S2).
    """

    async def list_versions() -> ToolResult:
        """Lists the versions of the chat's model, oldest first, as Markdown
        text.

        The chat starts with one version, named after the model file; each
        later version (v1, v2, ...) was created from another one (its parent) by
        changing the model and solving it again. For each version the text gives
        its name, its parent and the changes that created it, how solving it
        ended and its objective value. Pass a version's name as `version` to the
        other tools to read it.
        """
        try:
            infos = await asyncio.to_thread(versions.infos)
            base = versions.structure(versions.base_version)
            base_model = None if base is None else await asyncio.to_thread(base.get)
            return {
                "result": render_versions(
                    infos, None if isinstance(base_model, str) else base_model
                )
            }
        except (OSError, ValueError) as e:
            logger.warning("The versions of the chat could not be read: %s", e)
            return _error(_VERSIONS_UNREADABLE)
        except Exception:
            logger.exception("The tool list_versions failed")
            return _error(
                "The tool list_versions failed unexpectedly; try another question."
            )

    async def list_components(
        kind: str = "", pattern: str = "", offset: int = 0, version: str = ""
    ) -> ToolResult:
        """Lists the model's components, without their values, as Markdown text.

        Each component comes with its kind, the sets it is indexed by, its number
        of entries (size) and the start of its documentation. At most 50
        components per call: when the text says the list is cut and gives the
        next page's offset, call again with that offset. A problem with the
        arguments comes back as an error message.

        Args:
            kind: Only components of this kind: "set", "indexed_set", "alias",
                "parameter", "variable", "constraint", "expression" or
                "objective". Empty for every kind.
            pattern: Only components whose name or documentation contains this
                text, ignoring case (e.g. "demand"). Empty for every component.
            offset: Position of the first component to return, 0 for the first
                page.
            version: The model version to read, as `list_versions` gives it
                (e.g. "v1"). Omit it when the chat has only one version; when it
                has several, always give it.
        """
        return await _answer(
            versions,
            version,
            "list_components",
            lambda model: _list_components(model, kind, pattern, offset),
        )

    async def get_component(
        name: str,
        index: list[str] | None = None,
        offset: int = 0,
        sort_by: str = "",
        order: str = "",
        version: str = "",
    ) -> ToolResult:
        """Reads one component of the model by its exact name, as Markdown text:
        its definition and its entries in a table (values of a parameter,
        solution values, bounds and reduced costs of a variable, members of a
        set, instances of a constraint with their body, bounds, slack, whether
        they are active and their dual). Reading the objective gives its value,
        the status of the solution and whether it has duals and reduced costs;
        when it has none, the text says why.

        At most 50 entries per call. The text says how many entries match the
        filter and which are shown; when the list is cut it gives the next
        page's offset: call again with it or narrow the filter. The summary
        counts and bounds the values of every matching entry, not only those
        shown. When the filter matches nothing, a hint says where its labels do
        appear. Notes say how to read the expressions and parameters. A
        parameter index without a stored value is not listed; asking for it by
        its labels says what value it has. An unknown name returns an error with
        similar names.

        To get the smallest, largest, top or ranked entries, sort them with
        `sort_by` instead of sorting the table yourself: every matching entry is
        sorted before the page is cut, so the first page holds the first ones,
        and the text says the order applied. Entries without that value come
        last.

        Args:
            name: Exact name of the component, as `list_components` gives it.
            index: Only the entries at these indexes: one label per index set,
                "*" for any label at that position (e.g. ["bread", "*"]). For a
                set, one label per position of its members. Omit for every entry.
            offset: Position of the first entry to return, 0 for the first page.
            sort_by: The column to sort the entries by: "value" for a
                parameter, a variable or a named expression; also
                "reduced_cost" for a variable; "body", "slack" or "dual" for a
                constraint. Sets and the objective cannot be sorted. Empty to
                keep the model's order.
            order: "ascending" (smallest first, the default), "descending"
                (largest first) or "largest_magnitude" (largest absolute value
                first, whatever its sign). Only with `sort_by`; empty for
                ascending.
            version: The model version to read, as `list_versions` gives it
                (e.g. "v1"). Omit it when the chat has only one version; when it
                has several, always give it.
        """
        return await _answer(
            versions,
            version,
            "get_component",
            lambda model: _get_component(model, name, index, offset, sort_by, order),
        )

    async def get_parameter_effects(
        name: str,
        index: list[str] | None = None,
        offset: int = 0,
        version: str = "",
    ) -> ToolResult:
        """Reads how one entry of a parameter affects the current solution, as
        Markdown text, from rates computed at the solution (the variables kept at
        their solution values). It never re-solves the model.

        It gives the entry's current value and:
        - Exact rate of the objective: how much the objective changes per unit
          increase of the entry, whether the entry is a right-hand side (a
          demand, a capacity) or multiplies variables (a cost, a yield). It
          combines the entry's direct rate in the objective with the duals of the
          constraint instances where it appears. LP only, and like a dual it
          holds only for small changes; for a MIP or a model without duals the
          text says why it is not available.
        - Headroom: how much the entry can rise and how much it can fall, alone,
          before the current solution violates a constraint instance, with the
          limiting instances; "unlimited" when no instance limits that
          direction. LP and MIP. It checks the current solution only: the
          solution may stop being optimal before that limit.
        - The constraint instances where it appears (at most 50 per call, the
          tightest limit first): their slacks now, how fast each slack changes
          per unit increase of the entry, and how much the entry can rise or fall
          before that instance's slack reaches 0.
        The text says when a value is approximate (the entry appears
        nonlinearly), when some instances could not be computed, when the entry
        appears in no constraint or objective, when the parameter cannot change
        (an immutable Pyomo parameter) and when the model has no solution. An
        unknown name returns an error with similar names.

        Args:
            name: Exact name of the parameter, as `list_components` gives it.
            index: The entry of an indexed parameter: one label per index set
                (e.g. ["wheat", "calorie"]), no "*". Omit for a scalar
                parameter.
            offset: Position of the first constraint instance to list, 0 for the
                first page.
            version: The model version to read, as `list_versions` gives it
                (e.g. "v1"). Omit it when the chat has only one version; when it
                has several, always give it.
        """
        return await _answer(
            versions,
            version,
            "get_parameter_effects",
            lambda model: _get_parameter_effects(model, name, index, offset),
        )

    async def check_scenarios(
        changes: list[ScenarioChange],
        scenarios: int = queries.DEFAULT_SCENARIOS,
        seed: int = queries.DEFAULT_SEED,
        distribution: str = "uniform",
        offset: int = 0,
        version: str = "",
    ) -> ToolResult:
        """Checks the current solution against random scenarios in which several
        parameter entries change at once, as Markdown text, from rates computed
        at the solution (the variables kept at their solution values). It never
        solves the model again.

        In each scenario every selected entry gets a new value drawn
        independently in its range; the text gives:
        - How many scenarios keep the current solution feasible (count and
          share). It checks this solution only: a violated scenario does not
          mean the model becomes infeasible (solving again could find another
          solution), and a feasible one does not mean the solution stays
          optimal. It gives no objective values. LP and MIP.
        - The constraint instances violated, in how many scenarios and by how
          much at worst (at most 50 per call, the most often violated first).
        - Whether the result is exact or approximate (an entry that appears
          nonlinearly), instances it could not check, and the changed entries
          that move no slack (rate 0 at the solution, or in no constraint), which
          cannot violate anything here.
        The same arguments and seed always give the same scenarios. When the
        model has no solution the text says it is not available. A problem with
        the arguments (an unknown or immutable parameter, a wrong index, bad
        numbers) comes back as an error message.

        Args:
            changes: One item per parameter that changes, each with:
                "parameter": its exact name;
                "index": one label per index set, "*" for any label (each entry
                selected changes independently), e.g. ["wheat", "*"]; omit for a
                scalar parameter;
                "mode" and "numbers", the range of each entry's new value:
                "absolute" [low, high] (new value between them);
                "plus_minus" [amount] (value - amount to value + amount);
                "plus" [amount] (value to value + amount);
                "minus" [amount] (value - amount to value);
                "times" [low, high] (value times a factor between them, e.g.
                [0.9, 1.1] for +-10%, [1, 1.2] for up to +20%).
                At most 200 entries in all, each in one change only.
            scenarios: How many scenarios to draw, 40 by default, at most 1000.
            seed: The seed of the random draws; keep the default unless the user
                asks for other scenarios.
            distribution: "uniform" (default) draws uniformly in the range;
                "normal" draws from a normal centered in the range, clipped to
                it.
            offset: Position of the first violated instance to list, 0 for the
                first page.
            version: The model version to read, as `list_versions` gives it
                (e.g. "v1"). Omit it when the chat has only one version; when it
                has several, always give it.
        """
        return await _answer(
            versions,
            version,
            "check_scenarios",
            lambda model: _check_scenarios(
                model, changes, scenarios, seed, distribution, offset
            ),
        )

    async def get_infeasibility_diagnosis(
        offset: int = 0, version: str = ""
    ) -> ToolResult:
        """Reads why a version of the model is infeasible, as Markdown text,
        from the diagnosis computed when that version was solved. It never
        solves the model again and never changes it.

        For an infeasible model the text gives:
        - The outcome: the constraints can be relaxed to make the model feasible;
          or the conflict is in the variables themselves (their bounds, domains
          or integrality), so relaxing constraints does not help; or the
          diagnosis did not finish, with its reason.
        - The violations: the constraint instances to violate, which bound
          (lower or upper) and by how much, for the model to become feasible;
          whether it is a reduced set (only these are needed) or the time ran out
          before reducing it. Also the least total violation over all
          constraints.
        - An irreducible infeasible subsystem (IIS) when one was computed (only
          with the Gurobi solver): constraints and variable bounds that cannot
          all hold together.
        At most 50 violations and 50 IIS members per call: when the text says a
        list is cut and gives the next page's offset, call again with it. When
        the model is not infeasible, or no diagnosis was saved, the text says
        so.

        Args:
            offset: Position of the first violation and of the first IIS member
                to return, 0 for the first page.
            version: The model version to read, as `list_versions` gives it
                (e.g. "v1"). Omit it when the chat has only one version; when it
                has several, always give it.
        """
        page_offset = _integer(offset)
        if page_offset is None or page_offset < 0:
            return _error(f"offset must be an integer of at least 0, not {offset!r}.")
        try:
            structure = await asyncio.to_thread(_version_structure, versions, version)
            if isinstance(structure, dict):
                return structure
            model = await asyncio.to_thread(structure.get)
            if isinstance(model, str):
                return _error(model)
            diagnosis = None
            if model.solution.is_infeasible:
                diagnosis = await asyncio.to_thread(structure.get_diagnosis)
                if isinstance(diagnosis, str):
                    return _error(diagnosis)
            return {
                "result": render_read_version(structure.version)
                + render_diagnosis(
                    structure.version, model.solution.status, diagnosis, page_offset
                )
            }
        except Exception:
            logger.exception("The tool get_infeasibility_diagnosis failed")
            return _error(
                "The tool get_infeasibility_diagnosis failed unexpectedly; try "
                "another question."
            )

    async def solve_with_changes(
        changes: list[VersionChange], version: str = ""
    ) -> ToolResult:
        """Changes a version of the model, solves it again and saves the result
        as a new version (v1, v2, ...), created from that version (its parent);
        returns what happened as Markdown text. The parent never changes. Use it
        for what-if questions ("what if the demand rises to 120?") and why-not
        questions (fix the variable at the value the user asks about and compare
        the objectives). Solving may take a while.

        The text gives the new version's name and its parent, the changes as
        applied (entries named as the read tools name them, e.g. `x[wheat]`),
        warnings about changes that applied without the effect they ask for
        (e.g. a lower bound the variable's domain keeps at 0): tell the user
        about them; how solving ended, the new objective value and its change
        from the parent's objective (absolute and relative). When the new
        version is infeasible the text says so: read why with
        `get_infeasibility_diagnosis` and that version. Read the new version
        with the other tools by passing its name as `version`. A change that
        cannot apply (an unknown or immutable parameter, a wrong index, a bound
        the variable's type cannot take, two changes to the same entry) or a
        failed solve comes back as an error message, and no version is created.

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
            version: The model version to change, as `list_versions` gives it
                (e.g. "v1"). Omit it when the chat has only one version; when it
                has several, always give it.
        """
        parsed = _version_changes(changes)
        if isinstance(parsed, dict):
            return parsed
        try:
            structure = await asyncio.to_thread(_version_structure, versions, version)
            if isinstance(structure, dict):
                return structure
            parent = await asyncio.to_thread(structure.get)
            if isinstance(parent, str):
                return _error(parent)
            try:
                created = await asyncio.to_thread(
                    what_if.create_version,
                    versions.model_objects_dir,
                    structure.version,
                    parsed,
                    solver,
                )
            except InvalidChangeError as e:
                return _error(str(e))
            except FileNotFoundError:  # its structure vanished meanwhile
                return _error(f"The chat has no model version {structure.version!r}.")
            except what_if.VersionError as e:
                return _error(str(e))
            return {
                "result": render_created_version(
                    created.info, parent.solution.objective_value, created.warnings
                )
            }
        except Exception:
            logger.exception("The tool solve_with_changes failed")
            return _error(
                "The tool solve_with_changes failed unexpectedly; try another question."
            )

    async def compare_versions(a: str, b: str, offset: int = 0) -> ToolResult:
        """Compares two versions of the model, from `a` to `b`, as Markdown text.
        It never solves or changes them.

        The text names both versions and gives:
        - The objective of each version, how solving it ended, and the change
          from `a` to `b` (absolute and relative).
        - What differs in the data: the parameter entries whose value differs
          (or that only one version stores), and the variable instances whose
          bounds or fixing differ.
        - What differs in the solution: the variable values that changed
          (largest change first; tiny changes are left out) and the constraint
          instances that became binding in `b` or stopped being binding there.
          When a version has no solution (e.g. infeasible) the text says so and
          compares only the data.
        Each list shows at most 50 entries per call: when the text says a list
        is cut and gives the next page's offset, call again with it.

        Use it to explain what a change did (compare a version with its parent,
        as `list_versions` gives it) and for why-not questions: after
        `solve_with_changes` fixes the variable at the value the user asks
        about, compare its parent (`a`) with the new version (`b`) to show what
        that choice costs and what else changes.

        Args:
            a: The version to compare from, as `list_versions` gives it (e.g.
                "diet"). Always required: deduce it from the conversation, and
                when it is not clear, ask the user.
            b: The version to compare with, as `a` (e.g. "v1"); a different
                version from `a`.
            offset: Position of the first entry of every list to return, 0 for
                the first page.
        """
        page_offset = _integer(offset)
        if page_offset is None or page_offset < 0:
            return _error(f"offset must be an integer of at least 0, not {offset!r}.")
        for side, name in (("a", a), ("b", b)):
            if not isinstance(name, str) or not name.strip():
                return _error(
                    f"{side} must be the name of a model version, as list_versions "
                    f"gives it, not {name!r}: compare_versions needs both versions. "
                    "When the conversation does not make one clear, ask the user."
                )
        if a.strip() == b.strip():
            return _error(
                f"a and b are the same model version {a.strip()!r}: give two "
                "different versions to compare."
            )
        try:
            models: list[ModelStructure] = []
            names: list[str] = []
            for name in (a, b):
                structure = await asyncio.to_thread(_version_structure, versions, name)
                if isinstance(structure, dict):
                    return structure
                model = await asyncio.to_thread(structure.get)
                if isinstance(model, str):
                    return _error(model)
                models.append(model)
                names.append(structure.version)
            result = queries.compare_versions(
                models[0],
                models[1],
                a_name=names[0],
                b_name=names[1],
                offset=page_offset,
            )
            return {"result": render_query_result(result)}
        except Exception:
            logger.exception("The tool compare_versions failed")
            return _error(
                "The tool compare_versions failed unexpectedly; try another question."
            )

    return [
        list_versions,
        list_components,
        get_component,
        get_parameter_effects,
        check_scenarios,
        get_infeasibility_diagnosis,
        solve_with_changes,
        compare_versions,
    ]


_VERSIONS_UNREADABLE = (
    "The versions of the chat's model could not be read, so which version to "
    "read is not known."
)


_NAME_SHOWN = 80
"""Most characters of an unknown version name an error repeats."""


def _version_structure(
    versions: ChatVersions, version: object
) -> ChatStructure | ToolResult:
    """The structure of the version a tool was asked to read, or the error to
    answer: `version` empty means the chat's only version, and is an error when
    the chat has several (no silent default, S1)."""
    if not isinstance(version, str | None):
        return _error(
            f"version must be the name of a model version, as list_versions gives "
            f"it, not {version!r}."
        )
    wanted = (version or "").strip()
    if wanted:
        structure = versions.structure(wanted)
        if structure is not None:
            return structure
    try:
        names = versions.names()
    except (OSError, ValueError) as e:
        logger.warning("The versions of the chat could not be read: %s", e)
        return _error(_VERSIONS_UNREADABLE)
    if wanted:
        shown = wanted if len(wanted) <= _NAME_SHOWN else wanted[:_NAME_SHOWN] + "…"
        return _error(f"The chat has no model version {shown!r}.", names)
    if len(names) > 1:
        return _error(
            "The chat has several model versions: "
            f"{', '.join(f'`{name}`' for name in names)}. Give the one the "
            "question is about as `version`; when the conversation does not make "
            "it clear, ask the user which one."
        )
    structure = versions.structure(names[0])
    if structure is None:  # its version.json vanished meanwhile
        return _error(f"The chat has no model version {names[0]!r}.", names)
    return structure


async def _answer(
    versions: ChatVersions,
    version: object,
    tool: str,
    query: Callable[[ModelStructure], QueryResult],
) -> ToolResult:
    """What the tool answers: the query's result on `version` as Markdown,
    after the line naming that version, or an error message."""
    try:
        structure = await asyncio.to_thread(_version_structure, versions, version)
        if isinstance(structure, dict):
            return structure
        model = await asyncio.to_thread(structure.get)
        if isinstance(model, str):
            return _error(model)
        result = query(model)
        if isinstance(result, queries.QueryError):
            return {"result": render_error(result)}
        return {
            "result": render_read_version(structure.version)
            + render_query_result(result)
        }
    except Exception:
        logger.exception("The tool %s failed", tool)
        return _error(f"The tool {tool} failed unexpectedly; try another question.")


def _list_components(
    model: ModelStructure, kind: object, pattern: object, offset: object
) -> queries.ComponentList | queries.QueryError:
    if not isinstance(kind, str | None):
        return queries.QueryError(message=f"kind must be a text, not {kind!r}.")
    if not isinstance(pattern, str | None):
        return queries.QueryError(message=f"pattern must be a text, not {pattern!r}.")
    page_offset = _integer(offset)
    if page_offset is None:
        return queries.QueryError(message=f"offset must be an integer, not {offset!r}.")
    wanted_kind = (kind or "").strip().casefold() or None
    return queries.list_components(
        model,
        kind=wanted_kind,  # type: ignore[arg-type]  # list_components checks it
        pattern=pattern,
        offset=page_offset,
    )


def _get_component(
    model: ModelStructure,
    name: object,
    index: object,
    offset: object,
    sort_by: object = "",
    order: object = "",
) -> queries.ComponentValues | queries.QueryError:
    if not isinstance(name, str) or not name.strip():
        return queries.QueryError(
            message=f"name must be a component's name, not {name!r}."
        )
    page_offset = _integer(offset)
    if page_offset is None:
        return queries.QueryError(message=f"offset must be an integer, not {offset!r}.")
    index_filter = _index_filter(index)
    if isinstance(index_filter, queries.QueryError):
        return index_filter
    if not isinstance(sort_by, str | None):
        return queries.QueryError(message=f"sort_by must be a text, not {sort_by!r}.")
    if not isinstance(order, str | None):
        return queries.QueryError(message=f"order must be a text, not {order!r}.")
    return queries.get_component(
        model,
        name.strip(),
        index=index_filter,
        offset=page_offset,
        sort_by=_choice(sort_by) or None,  # type: ignore[arg-type]  # checked there
        order=_choice(order) or "ascending",  # type: ignore[arg-type]  # checked there
    )


def _get_parameter_effects(
    model: ModelStructure, name: object, index: object, offset: object
) -> queries.ParameterEffects | queries.QueryError:
    if not isinstance(name, str) or not name.strip():
        return queries.QueryError(
            message=f"name must be a parameter's name, not {name!r}."
        )
    page_offset = _integer(offset)
    if page_offset is None:
        return queries.QueryError(message=f"offset must be an integer, not {offset!r}.")
    labels = _index_filter(index)
    if isinstance(labels, queries.QueryError):
        return labels
    if labels is not None and any(label is None for label in labels):
        return queries.QueryError(
            message=(
                "index names one entry: give one label at every position, "
                f'without "*", not {index!r}.'
            )
        )
    return queries.get_parameter_effects(
        model,
        name.strip(),
        index=[label for label in labels or () if label is not None],
        offset=page_offset,
    )


def _check_scenarios(
    model: ModelStructure,
    changes: object,
    scenarios: object,
    seed: object,
    distribution: object,
    offset: object,
) -> queries.ScenarioCheck | queries.QueryError:
    if not isinstance(changes, list | tuple) or not changes:
        return queries.QueryError(
            message=(
                "changes must be a list of changes, each with parameter, index, "
                f"mode and numbers, not {changes!r}."
            )
        )
    parsed = []
    for number, change in enumerate(changes, start=1):
        one = _scenario_change(change, number)
        if isinstance(one, queries.QueryError):
            return one
        parsed.append(one)
    count = _integer(scenarios)
    if count is None:
        return queries.QueryError(
            message=f"scenarios must be an integer, not {scenarios!r}."
        )
    random_seed = _integer(seed)
    if random_seed is None:
        return queries.QueryError(message=f"seed must be an integer, not {seed!r}.")
    if not isinstance(distribution, str | None):
        return queries.QueryError(
            message=f"distribution must be a text, not {distribution!r}."
        )
    page_offset = _integer(offset)
    if page_offset is None:
        return queries.QueryError(message=f"offset must be an integer, not {offset!r}.")
    return queries.check_scenarios(
        model,
        parsed,
        scenarios=count,
        seed=random_seed,
        distribution=_choice(distribution) or "uniform",
        offset=page_offset,
    )


def _version_changes(changes: object) -> list[ModelChange] | ToolResult:
    """The changes an LLM wrote for solve_with_changes, as typed changes, or the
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


def _scenario_change(
    change: object, number: int
) -> queries.ParameterChange | queries.QueryError:
    """The change an LLM wrote, as the query takes it."""
    where = f"Change {number}"
    if not isinstance(change, dict):
        return queries.QueryError(
            message=(
                f"{where} must be an object with parameter, index, mode and "
                f"numbers, not {change!r}."
            )
        )
    unknown = sorted(map(str, set(change) - set(ScenarioChange.__annotations__)))
    if unknown:
        return queries.QueryError(
            message=(
                f"{where} has unknown fields: {', '.join(unknown)}. Fields: "
                "parameter, index, mode, numbers."
            )
        )
    name = change.get("parameter")
    if not isinstance(name, str) or not name.strip():
        return queries.QueryError(
            message=f"{where}: parameter must be a parameter's name, not {name!r}."
        )
    index = _index_filter(change.get("index"))
    if isinstance(index, queries.QueryError):
        return index.model_copy(update={"message": f"{where}: {index.message}"})
    mode = change.get("mode")
    if not isinstance(mode, str):
        return queries.QueryError(
            message=f"{where}: mode must be a text, not {mode!r}."
        )
    mode_name = _MODE_ALIASES.get(mode.strip(), _choice(mode))
    numbers = change.get("numbers")
    if isinstance(numbers, int | float | str) and not isinstance(numbers, bool):
        numbers = [numbers]
    if not isinstance(numbers, list | tuple):
        return queries.QueryError(
            message=f"{where}: numbers must be a list of numbers, not {numbers!r}."
        )
    values = [_number(n) for n in numbers]
    if any(value is None for value in values):
        return queries.QueryError(
            message=f"{where}: numbers must be a list of numbers, not {numbers!r}."
        )
    return queries.ParameterChange(
        parameter=name.strip(),
        index=index,
        mode=mode_name,
        numbers=[value for value in values if value is not None],
    )


def _number(value: object) -> float | None:
    """`value` as a number, also when an LLM wrote it as a text ("0.9"); None
    if it is not one."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _choice(text: str | None) -> str:
    """A choice an LLM wrote, as the query names it ("Reduced cost" is
    "reduced_cost"); empty for none."""
    return "_".join((text or "").replace("-", " ").casefold().split())


def _index_filter(
    index: object,
) -> list[Label | None] | None | queries.QueryError:
    """The index filter an LLM wrote, with "*" (or null) for any label; a single
    label counts as a one-position filter."""
    if index is None:
        return None
    if isinstance(index, str | int | float) and not isinstance(index, bool):
        index = [index]
    if not isinstance(index, list | tuple):
        return queries.QueryError(
            message=f'index must be a list of labels (e.g. ["a", "*"]), not {index!r}.'
        )
    labels: list[Label | None] = []
    for label in index:
        if label is None or label == ANY_LABEL:
            labels.append(None)
        elif isinstance(label, str | int | float) and not isinstance(label, bool):
            labels.append(label)
        else:
            return queries.QueryError(
                message=(
                    f"Each label of index must be a text or a number, not {label!r}."
                )
            )
    return labels


def _integer(value: object) -> int | None:
    """`value` as an integer, also when an LLM wrote it as 10.0 or "10"; None if it
    is not one."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    return None


def _error(message: str, similar_names: list[str] | None = None) -> ToolResult:
    return {
        "result": render_error(
            queries.QueryError(
                message=message, similar_names=tuple(similar_names or ())
            )
        )
    }
