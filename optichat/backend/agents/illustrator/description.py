from pathlib import Path

from google.adk.agents.invocation_context import LlmCallsLimitExceededError
from google.adk.agents.run_config import RunConfig
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from optichat.backend.agents.illustrator.agent import create_illustrator_agent
from optichat.backend.agents.illustrator.model_description import ModelDescription
from optichat.backend.agents.illustrator.render import render_model_for_illustrator
from optichat.backend.agents.illustrator.tools import (
    SUBMIT_TOOL_NAME,
    Submissions,
    line_window,
    paper_file_name,
)
from optichat.backend.config.constants import TEMPORARY_STATES
from optichat.backend.initialization import InitializedModel
from optichat.llm.catalog import accepts_pdf
from optichat.llm.credentials import get_llm_credential_by_label
from optichat.llm.models import ProfileConfig

MAX_LLM_CALLS = 20
"""Most LLM calls of one description run, so that an illustrator that keeps
submitting rejected descriptions (or reading files) ends with DescriptionError."""
MAX_PAPER_CHARS = 100_000
"""Most characters sent of a text paper (about 25,000 tokens), cut at a line
boundary; the illustrator reads the rest with `read_uploaded_file`. A PDF paper is
sent whole, as a document."""

_APP_NAME = "illustrator"
_USER_ID = "local"
# Papers in these formats are sent to the illustrator as text
_TEXT_PAPER_SUFFIXES = (".md", ".txt")


class DescriptionError(Exception):
    """The illustrator agent did not produce a usable description."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(f"The model description could not be generated: {reason}")


class PaperError(Exception):
    """The model paper cannot be given to the illustrator agent of a profile."""


def check_paper(paper_name: str, profile: ProfileConfig) -> None:
    """Raise PaperError if the illustrator of `profile` can't read the paper.

    Only PDF and text papers are accepted. A PDF paper is sent as is to the
    illustrator, so its model must accept PDFs; text papers are sent as text, which
    every model reads.
    """
    paper = Path(paper_name)
    if not _is_pdf(paper) and paper.suffix.lower() not in _TEXT_PAPER_SUFFIXES:
        raise PaperError("The model paper must be a .pdf, .md or .txt file.")
    if not _is_pdf(paper):
        return
    label = profile.illustrator_agent.credential_label
    credential = get_llm_credential_by_label(label)
    if credential is None:
        raise PaperError(
            f"The connection '{label}' of the profile '{profile.label}' is not "
            "configured."
        )
    model = profile.illustrator_agent.llm_model
    if model is None:
        raise PaperError(
            f"The profile '{profile.label}' has no illustrator model configured."
        )
    if not accepts_pdf(credential, model):
        raise PaperError(
            f"The illustrator model of the profile '{profile.label}' ({model}) does "
            "not accept PDF files. Upload the paper as a .md or .txt file, or use a "
            "profile whose illustrator model accepts PDFs."
        )


async def describe_model(
    profile: ProfileConfig,
    model: InitializedModel,
    model_dir: Path,
    paper: Path | None,
    locale: str | None,
) -> ModelDescription:
    """Run the illustrator of `profile` on `model` and return its description.

    `model_dir` is the directory of the model's uploaded files, `paper` the paper the
    user uploaded with it and `locale` the user's locale (e.g. "es-AR"), the
    language of the title (English when None). Raises DescriptionError if the
    illustrator ends without submitting a valid description, or has not submitted
    one within MAX_LLM_CALLS LLM calls.
    """
    submissions = Submissions()
    text_paper = paper if paper is not None and not _is_pdf(paper) else None
    agent = create_illustrator_agent(
        profile, model, model_dir, submissions, paper=text_paper
    )
    sessions = InMemorySessionService()
    session = await sessions.create_session(
        app_name=_APP_NAME, user_id=_USER_ID, state=dict(TEMPORARY_STATES)
    )
    runner = Runner(app_name=_APP_NAME, agent=agent, session_service=sessions)
    error = None
    try:
        async for event in runner.run_async(
            user_id=_USER_ID,
            session_id=session.id,
            new_message=_request(model, paper, locale),
            run_config=RunConfig(max_llm_calls=MAX_LLM_CALLS),
        ):
            error = event.error_message or error
    except LlmCallsLimitExceededError:
        if submissions.accepted is None:
            raise DescriptionError(
                f"the illustrator did not submit a valid description within "
                f"{MAX_LLM_CALLS} LLM calls."
                + (
                    " Errors of its last submission: " + " ".join(submissions.errors)
                    if submissions.errors
                    else ""
                )
            ) from None

    if submissions.accepted is not None:
        return submissions.accepted
    if submissions.errors:
        raise DescriptionError(
            "the illustrator did not fix the errors of its last submission: "
            + " ".join(submissions.errors)
        )
    if error:
        raise DescriptionError(error)
    raise DescriptionError("the illustrator ended without submitting a description.")


def _request(
    model: InitializedModel,
    paper: Path | None,
    locale: str | None,
) -> types.Content:
    language = (
        f"The user's locale is `{locale}`: write the title in its language, and the "
        "phrases also in it."
        if locale
        else "The user's locale is unknown: write the title in English."
    )
    text = (
        "Describe the following optimization model and submit the description "
        f"with `{SUBMIT_TOOL_NAME}`.\n\n{language}\n\n"
        + render_model_for_illustrator(model)
    )

    parts = []
    if paper is not None and _is_pdf(paper):
        text += "\n\nThe model paper provided by the user is attached."
        parts.append(
            types.Part(
                inline_data=types.Blob(
                    mime_type="application/pdf",
                    data=paper.read_bytes(),
                    display_name=paper.name,
                )
            )
        )
    elif paper is not None:
        text += f"\n\n## Model paper provided by the user ({paper.name})\n\n"
        text += _paper_text(paper)
    return types.Content(role="user", parts=[types.Part(text=text), *parts])


def _paper_text(paper: Path) -> str:
    """The text paper, cut at whole lines within MAX_PAPER_CHARS characters (a
    first line longer than that is cut by characters), with how much is left out
    and how to read it."""
    paper_text = paper.read_text(encoding="utf-8", errors="replace")
    window = line_window(paper_text, 1, None, MAX_PAPER_CHARS)
    if window.last == window.total and not window.cut_chars:
        return paper_text
    notice = "[The paper continues:"
    if window.cut_chars:
        notice += (
            f" the other {window.cut_chars:,} characters of line {window.first:,} "
            "are not shown."
        )
    left = window.total - window.last
    if left:
        notice += (
            f" {left:,} of its {window.total:,} lines "
            f"{'is' if left == 1 else 'are'} not shown. Read them with "
            f'`read_uploaded_file(name="{paper_file_name(paper)}", '
            f"start_line={window.last + 1})`."
        )
    shown = window.text if window.text.endswith("\n") else window.text + "\n"
    return f"{shown}\n{notice}]"


def _is_pdf(paper: Path) -> bool:
    return paper.suffix.lower() == ".pdf"
