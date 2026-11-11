"""Agent runs on a chat: the agents of each profile and the context they run in."""

import asyncio
import logging
from collections.abc import AsyncIterator, Generator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

from google.adk.agents import BaseAgent
from google.adk.events import Event
from google.adk.runners import Runner
from google.genai import types

from optichat.backend.agents.illustrator.model_description import ModelDescription
from optichat.backend.agents.root.agent import create_root_agent
from optichat.backend.agents.root.prompt import build_initial_summary_request
from optichat.backend.agents.root.tools import ChatStructure
from optichat.backend.chat_state import ChatState
from optichat.backend.chats import APP_NAME, USER_ID, ChatStore
from optichat.backend.config.repl import use_chat
from optichat.backend.config.solver import use_solver
from optichat.backend.config.workspace import use_workspace
from optichat.backend.initialization import InitializedModel
from optichat.backend.tools.timing_tracker import use_tracker
from optichat.llm.models import ProfileConfig
from optichat.modeling.solvers import Solver

logger = logging.getLogger(__name__)

# Runs of the same chat are serialized: they read and write the same session and
# REPL. Runs of different chats may overlap: each has its own solver, workspace,
# timing tracker and REPL (context variables), model files load in a child process
# (modeling/loading.py), and REPL runs capture their prints per run (config/repl.py).
# The process-wide state left is append-only or thread-safe: GAMSPy's
# Model._autogen_symbols is iterated over a copy (modeling/gamspy/language.py), Pyomo's
# TempfileManager is per thread. A chat's lock exists only while one of its runs
# holds or awaits it.
_chat_locks: dict[str, tuple[asyncio.Lock, int]] = {}


@asynccontextmanager
async def chat_lock(chat_id: str) -> AsyncIterator[None]:
    """Hold the chat's lock: wait for the chat's other runs to finish first."""
    lock, users = _chat_locks.get(chat_id, (asyncio.Lock(), 0))
    _chat_locks[chat_id] = (lock, users + 1)
    try:
        async with lock:
            yield
    finally:
        lock, users = _chat_locks[chat_id]
        if users == 1:
            del _chat_locks[chat_id]
        else:
            _chat_locks[chat_id] = (lock, users - 1)


class FirstMessageError(Exception):
    """The root agent did not write the first message of a chat."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(
            f"The first message of the chat could not be written: {reason}"
        )


class ReplyError(Exception):
    """The root agent did not answer a user's message."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(f"The message could not be answered: {reason}")


def get_root_agent(profile: ProfileConfig, structure: ChatStructure) -> BaseAgent:
    """The root agent of `profile`, with the tools that read `structure`, built for
    each run.

    Not cached: building it takes a fraction of a millisecond, and it reads the
    profile's connection (API key) then, so an edited connection applies to the
    next run.
    """
    return create_root_agent(profile, structure)


@contextmanager
def chat_context(chat_id: str, artifacts_dir: Path, solver: Solver) -> Generator[None]:
    """The chat's workspace, solver, timing tracker and REPL, for initialization and
    runs."""
    with (
        use_chat(chat_id),
        use_workspace(artifacts_dir),
        use_solver(solver),
        use_tracker(),
    ):
        yield


async def write_first_message(
    store: ChatStore,
    chat_id: str,
    profile: ProfileConfig,
    description: ModelDescription,
    model: InitializedModel,
    locale: str | None,
) -> None:
    """Have the root agent of `profile` write the first message of the chat, which
    introduces `model` in the language of `locale` (English when None).

    The request it answers is stored in the chat's session as a user message that
    the chat history hides (chats.is_initial_summary_request). Raises
    FirstMessageError if the run fails or ends without a message.
    """
    request = build_initial_summary_request(description, model, locale)
    failure = await _run_root_agent(store, chat_id, profile, request)
    if failure:
        raise FirstMessageError(failure)


async def answer_message(
    store: ChatStore, chat_id: str, profile: ProfileConfig, message: str
) -> None:
    """Have the root agent of `profile` answer the user's `message` in the chat.

    The run stores the message and the answer in the chat's session. Raises
    ReplyError if the run fails or ends without a message, including an answer cut
    by the profile's max_tokens; the user's message, and whatever the run stored
    before failing (e.g. only thoughts or the cut answer), stay in the session.
    """
    failure = await _run_root_agent(store, chat_id, profile, message)
    if failure:
        raise ReplyError(failure)


async def _run_root_agent(
    store: ChatStore, chat_id: str, profile: ProfileConfig, text: str
) -> str | None:
    """Run the root agent of `profile` on `text`, sent as a user message of the chat,
    after the chat's other runs.

    Returns why the run failed, or None when the root agent wrote a message. A run
    fails when it raises, when its last event reports an error (the model stopped
    for any reason but a normal end, max_tokens included, or returned nothing), or
    when it ends without visible text. An error the agent recovered from in a
    later event does not fail the run.

    The agent's tools read the structure of the chat's base version.
    """
    session = await store.get_session(chat_id)
    if session is None:
        return "the chat has no session"
    structure = ChatStructure(
        store.model_objects_dir(chat_id),
        ChatState.from_state(session.state).base_version,
    )
    runner = Runner(
        app_name=APP_NAME,
        agent=get_root_agent(profile, structure),
        session_service=store.sessions,
    )
    content = types.Content(role="user", parts=[types.Part(text=text)])
    error = None
    wrote = False
    async with chat_lock(chat_id):
        try:
            # run_async yields only the agent's events (not the user's message),
            # each one already stored in the session
            async for event in runner.run_async(
                user_id=USER_ID, session_id=chat_id, new_message=content
            ):
                # A streamed fragment is not stored; its complete event follows
                if event.partial:
                    continue
                error = _event_error(event)
                wrote = wrote or _has_visible_text(event)
        except Exception as e:
            # ADK already logs the exception with its traceback, without the chat
            failure = f"{type(e).__name__}: {e}"
            logger.warning("The root agent's run on chat %s: %s", chat_id, failure)
            return failure
    if error:
        logger.warning("The root agent's run on chat %s ended with: %s", chat_id, error)
        return error
    if not wrote:
        return "the root agent wrote no message"
    return None


def _event_error(event: Event) -> str | None:
    """The error an event reports (ADK sets a code and a message), or None."""
    if event.error_message:
        return event.error_message
    if event.error_code:
        # LiteLlm stores a FinishReason enum, whose str() is "FinishReason.SAFETY"
        return f"error {getattr(event.error_code, 'value', event.error_code)}"
    return None


def _has_visible_text(event: Event) -> bool:
    """Whether the event holds text the user sees: not blank, not a thought."""
    parts = event.content.parts if event.content and event.content.parts else []
    return any(part.text and part.text.strip() and not part.thought for part in parts)
