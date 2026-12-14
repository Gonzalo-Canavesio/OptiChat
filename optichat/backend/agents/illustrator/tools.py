from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from google.adk.tools.tool_context import ToolContext
from pydantic import ValidationError
from pydantic_core import ErrorDetails

from optichat.backend.agents.illustrator.model_description import (
    ComponentMeaning,
    ModelDescription,
    description_errors,
)
from optichat.backend.initialization import InitializedModel, uploaded_text
from optichat.modeling.core.structure import ModelStructure

SUBMIT_TOOL_NAME = "submit_description"
"""Name of the tool the illustrator submits its description with."""
MAX_FILE_CHARS = 20_000
"""Most characters `read_uploaded_file` shows in one call."""
PAPER_PREFIX = "paper/"
"""Prefix of the name `read_uploaded_file` reads the text paper by."""


class Submissions:
    """What the illustrator submitted in one run: the description accepted, if any,
    and the errors of the last rejected submission."""

    def __init__(self) -> None:
        self.accepted: ModelDescription | None = None
        self.errors: list[str] = []


def submit_description_tool(
    structure: ModelStructure, submissions: Submissions
) -> Callable[..., str]:
    """The tool the illustrator submits its description of a model of `structure`
    with; it records the accepted one in `submissions`."""

    def submit_description(
        title: str,
        narrative: str,
        components: list[ComponentMeaning],
        tool_context: ToolContext,
    ) -> str:
        """Submit the description of the model. It is checked against the model:
        if it is rejected, the reply lists the errors; fix them and submit the
        whole description again.

        Args:
            title: Chat title in the user's language: at most 6 words naming the
                problem the model solves, without quotes, trailing punctuation, or
                file or component names.
            narrative: The model for the agents that retell it to the user, in
                English: its problem, who uses it, its decisions, data, rules and
                objective. No solution, solution status or results.
            components: One entry per component, with its exact `name`, its
                `meaning` in English and the `phrases` a practitioner would use for
                it (in English, and also in the languages of the user's locale and of
                the model's documentation when they are not English). Every
                parameter, variable, constraint, named expression and the objective
                needs an entry; sets and aliases may have one.
        """

        def rejected(errors: list[str]) -> str:
            submissions.errors = errors
            return (
                "The description was rejected. Fix these errors and call "
                f"`{SUBMIT_TOOL_NAME}` again with the whole description:\n"
                + "\n".join(f"- {error}" for error in errors)
            )

        try:
            description = ModelDescription.model_validate(
                {"title": title, "narrative": narrative, "components": components}
            )
        except ValidationError as e:
            return rejected([_validation_error(error) for error in e.errors()])
        if errors := description_errors(description, structure):
            return rejected(errors)
        submissions.accepted = description
        # The run ends with the accepted description: nothing is left to say
        tool_context.actions.skip_summarization = True
        return "The description was accepted."

    return submit_description


@dataclass(frozen=True)
class LineWindow:
    """The lines `first` to `last` (1-based, inclusive) of a text of `total` lines,
    as shown in `text`. `cut_chars` > 0 when line `first` alone did not fit and
    `text` is only its beginning: how many of its characters are not shown."""

    text: str
    first: int
    last: int
    total: int
    cut_chars: int = 0


def line_window(
    text: str, start_line: int, max_lines: int | None, max_chars: int
) -> LineWindow:
    """The whole lines of `text` from `start_line` (1-based, at least 1) on, at most
    `max_lines` of them (all when None) and at most `max_chars` characters in total.
    When line `start_line` alone is longer than `max_chars`, only its first
    `max_chars` characters are shown. Lines are those of `str.splitlines`, with
    their line endings. `start_line` beyond the last line gives an empty window
    (`last` = `first` - 1)."""
    lines = text.splitlines(keepends=True)
    first = start_line
    shown: list[str] = []
    size = 0
    for line in lines[first - 1 :]:
        if (max_lines is not None and len(shown) >= max_lines) or (
            size + len(line) > max_chars
        ):
            break
        shown.append(line)
        size += len(line)
    if not shown and first <= len(lines):
        line = lines[first - 1]
        return LineWindow(
            line[:max_chars], first, first, len(lines), len(line) - max_chars
        )
    return LineWindow("".join(shown), first, first + len(shown) - 1, len(lines))


def paper_file_name(paper: Path) -> str:
    """The name `read_uploaded_file` reads the text paper `paper` by; its `/`
    keeps it apart from every uploaded file, which is read by its bare name."""
    return f"{PAPER_PREFIX}{paper.name}"


def read_uploaded_file_tool(
    model: InitializedModel, model_dir: Path, paper: Path | None = None
) -> Callable[[str, int, int], str]:
    """The tool the illustrator reads one of `model.uploaded_files` with, from
    `model_dir`, the folder they were saved in, and the text paper `paper` (in its
    own folder) by `paper_file_name(paper)`, when given. A PDF paper must not be
    given: it is sent whole and is not text."""
    # Every readable name and the (folder, file name) it is read from: nothing the
    # LLM writes is joined into a path
    readable = {f.name: (model_dir.resolve(), f.name) for f in model.uploaded_files}
    if paper is not None:
        readable[paper_file_name(paper)] = (paper.parent.resolve(), paper.name)

    def read_uploaded_file(name: str, start_line: int = 1, max_lines: int = 200) -> str:
        """Read a window of lines of one of the other files uploaded with the model,
        listed in the model description, or of the model paper when it was cut.
        Read only what you need to understand what the model's components mean:
        every call counts towards your limit of LLM calls.

        A call shows at most `max_lines` whole lines from `start_line` on, and at
        most 20,000 characters (a longer line is cut). The reply says which lines
        of how many it shows and how to go on (`[Next: start_line=N.]`) or that
        the file ended.

        Args:
            name: The file name, as listed in the model description (for the paper,
                the name given where it was cut, e.g. `paper/article.md`).
            start_line: First line to show, from 1.
            max_lines: Most lines to show, from 1. Start with a few (e.g. the first
                10 lines of a data file to see its columns) and read more only if
                you need them.
        """
        # ADK does not check argument types: the LLM may send any JSON value
        if not isinstance(name, str) or name not in readable:
            available = ", ".join(f"`{n}`" for n in readable)
            return f"There is no uploaded file named `{name}`. " + (
                f"The files you can read are: {available}."
                if readable
                else "No other files were uploaded with the model."
            )
        first, count = _whole_number(start_line), _whole_number(max_lines)
        if first is None or first < 1:
            return (
                f"start_line must be a whole number, 1 or more (it was {start_line!r})."
            )
        if count is None or count < 1:
            return (
                f"max_lines must be a whole number, 1 or more (it was {max_lines!r})."
            )
        folder, file_name = readable[name]
        path = (folder / file_name).resolve()
        if path.parent != folder or not path.is_file():
            return f"The uploaded file `{name}` cannot be read."
        text = uploaded_text(path)
        if text is None:
            return f"The uploaded file `{name}` is not text, so it cannot be read."
        if not text:
            return f"The uploaded file `{name}` is empty."
        window = line_window(text, first, count, MAX_FILE_CHARS)
        if window.last < window.first:
            return (
                f"`{name}` has {window.total:,} lines: start_line must be at most "
                f"{window.total:,} (it was {first:,})."
            )
        shown = window.text if window.text.endswith("\n") else window.text + "\n"
        reply = (
            f"Lines {window.first:,}-{window.last:,} of {window.total:,} of "
            f"`{name}`:\n\n{shown}\n"
        )
        if window.cut_chars:
            reply += (
                f"[Line {window.first:,} was cut: its other {window.cut_chars:,} "
                "characters are not shown.]\n"
            )
        if window.last < window.total:
            return reply + f"[Next: start_line={window.last + 1}.]"
        return reply + f"[End of `{name}`.]"

    return read_uploaded_file


def _validation_error(error: ErrorDetails) -> str:
    """One pydantic validation error as `field: message` (e.g.
    "components.2.meaning: Field required")."""
    location = ".".join(str(part) for part in error["loc"])
    return f"{location}: {error['msg']}" if location else error["msg"]


def _whole_number(value: object) -> int | None:
    """`value` as an int if it is a whole number (an int, a float such as 5.0 or a
    text such as "5"), None otherwise (a bool is not a number here)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().lstrip("+-").isdigit():
        return int(value.strip())
    return None
