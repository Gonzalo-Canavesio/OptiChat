import asyncio
import logging
import threading
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any

from optichat.backend.agents.root.render_queries import (
    QueryResult,
    render_error,
    render_query_result,
)
from optichat.modeling import queries
from optichat.modeling.persistence import load_structure
from optichat.modeling.structure import Label, ModelStructure

logger = logging.getLogger(__name__)

ANY_LABEL = "*"
"""The label an LLM writes in an index filter for any label at that position."""

ToolResult = dict[str, str]
"""What a tool returns: {"result": <Markdown text>}."""


class ChatStructure:
    """The structure of one version of a chat's model, read from its
    structure.json the first time it is needed and then kept, so a run that asks
    nothing about the model does not read it."""

    def __init__(self, model_objects_dir: Path, version: str):
        self._model_objects_dir = model_objects_dir
        self._version = version
        self._lock = threading.Lock()
        self._loaded: ModelStructure | str | None = None

    def get(self) -> ModelStructure | str:
        """The structure, or why it could not be read."""
        with self._lock:
            if self._loaded is None:
                self._loaded = self._load_structure()
            return self._loaded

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
    structure: ChatStructure,
) -> list[Callable[..., Coroutine[Any, Any, ToolResult]]]:
    """The tools `list_components` and `get_component` over `structure`."""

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

    return [list_components, get_component]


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
