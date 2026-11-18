import asyncio
import logging
import threading
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any, NotRequired, TypedDict

from optichat.backend.agents.root.render_queries import (
    QueryResult,
    render_diagnosis,
    render_error,
    render_query_result,
)
from optichat.modeling import queries
from optichat.modeling.diagnosis import Diagnosis
from optichat.modeling.persistence import load_diagnosis, load_structure
from optichat.modeling.solvers import Solver
from optichat.modeling.structure import Label, ModelStructure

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


def model_tools(
    structure: ChatStructure, solver: Solver
) -> list[Callable[..., Coroutine[Any, Any, ToolResult]]]:
    """The tools `list_components`, `get_component`, `get_parameter_effects`,
    `check_scenarios` and `get_infeasibility_diagnosis` over `structure`.

    `solver` is the solver of the run's message, kept for the tools that solve
    the model (none yet): each message brings its own, so it is never stored.
    """

    async def list_components(
        kind: str = "", pattern: str = "", offset: int = 0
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
        """
        return await _answer(
            structure,
            "list_components",
            lambda model: _list_components(model, kind, pattern, offset),
        )

    async def get_component(
        name: str,
        index: list[str] | None = None,
        offset: int = 0,
        sort_by: str = "",
        order: str = "",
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
        """
        return await _answer(
            structure,
            "get_component",
            lambda model: _get_component(model, name, index, offset, sort_by, order),
        )

    async def get_parameter_effects(
        name: str, index: list[str] | None = None, offset: int = 0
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
        """
        return await _answer(
            structure,
            "get_parameter_effects",
            lambda model: _get_parameter_effects(model, name, index, offset),
        )

    async def check_scenarios(
        changes: list[ScenarioChange],
        scenarios: int = queries.DEFAULT_SCENARIOS,
        seed: int = queries.DEFAULT_SEED,
        distribution: str = "uniform",
        offset: int = 0,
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
        """
        return await _answer(
            structure,
            "check_scenarios",
            lambda model: _check_scenarios(
                model, changes, scenarios, seed, distribution, offset
            ),
        )

    async def get_infeasibility_diagnosis(offset: int = 0) -> ToolResult:
        """Reads why the model is infeasible, as Markdown text, from the
        diagnosis computed when the model was loaded. It never solves the model
        again and never changes it.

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
        """
        page_offset = _integer(offset)
        if page_offset is None or page_offset < 0:
            return _error(f"offset must be an integer of at least 0, not {offset!r}.")
        try:
            model = await asyncio.to_thread(structure.get)
            if isinstance(model, str):
                return _error(model)
            diagnosis = None
            if model.solution.is_infeasible:
                diagnosis = await asyncio.to_thread(structure.get_diagnosis)
                if isinstance(diagnosis, str):
                    return _error(diagnosis)
            return {
                "result": render_diagnosis(
                    structure.version, model.solution.status, diagnosis, page_offset
                )
            }
        except Exception:
            logger.exception("The tool get_infeasibility_diagnosis failed")
            return _error(
                "The tool get_infeasibility_diagnosis failed unexpectedly; try "
                "another question."
            )

    return [
        list_components,
        get_component,
        get_parameter_effects,
        check_scenarios,
        get_infeasibility_diagnosis,
    ]


async def _answer(
    structure: ChatStructure,
    tool: str,
    query: Callable[[ModelStructure], QueryResult],
) -> ToolResult:
    """What the tool answers: the query's result as Markdown, or an error
    message."""
    try:
        model = await asyncio.to_thread(structure.get)
        if isinstance(model, str):
            return _error(model)
        return {"result": render_query_result(query(model))}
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


def _error(message: str) -> ToolResult:
    return {"result": render_error(queries.QueryError(message=message))}
