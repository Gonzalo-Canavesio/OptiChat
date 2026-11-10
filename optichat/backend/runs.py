"""Agent runs on a chat: the agents of each profile and the context they run in."""

import asyncio
from collections.abc import AsyncIterator, Generator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

from google.adk.agents import BaseAgent
from google.adk.runners import Runner
from google.genai import types

from optichat.backend import chats
from optichat.backend.agents.illustrator.model_description import ModelDescription
from optichat.backend.agents.root.agent import create_root_agent
from optichat.backend.agents.root.prompt import build_initial_summary_request
from optichat.backend.chats import ChatStore
from optichat.backend.config.repl import use_chat
from optichat.backend.config.solver import use_solver
from optichat.backend.config.workspace import use_workspace
from optichat.backend.initialization import InitializedModel
from optichat.backend.tools.timing_tracker import use_tracker
from optichat.llm.models import ProfileConfig
from optichat.modeling.solvers import Solver

# Runs of the same chat are serialized: they read and write the same session and
# REPL. Runs of different chats may overlap: each has its own solver, workspace,
# timing tracker and REPL (context variables), model files load in a child process
# (modeling/loading.py), and REPL runs capture their prints per run (config/repl.py).
# The process-wide state left is append-only or thread-safe: GAMSPy's
# Model._autogen_symbols is iterated over a copy (modeling/gamspy/language.py), Pyomo's
# TempfileManager is per thread, and the agent cache below is filled on the
# event loop. A chat's lock exists only while one of its runs holds or awaits it.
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


# The root agent is built once per profile settings, so editing a profile rebuilds
# it. It keeps nothing of a chat, so every chat of the profile shares it.
_root_agents: dict[str, BaseAgent] = {}


def get_root_agent(profile: ProfileConfig) -> BaseAgent:
    key = profile.model_dump_json()
    if key not in _root_agents:
        _root_agents[key] = create_root_agent(profile)
    return _root_agents[key]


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
    runner = Runner(
        app_name=chats.APP_NAME,
        agent=get_root_agent(profile),
        session_service=store.sessions,
    )
    request = build_initial_summary_request(description, model, locale)
    content = types.Content(role="user", parts=[types.Part(text=request)])
    error = None
    wrote = False
    async with chat_lock(chat_id):
        try:
            async for event in runner.run_async(
                user_id=chats.USER_ID, session_id=chat_id, new_message=content
            ):
                error = event.error_message or error
                if event.author == "user":
                    continue
                parts = event.content.parts if event.content else None
                wrote = wrote or any(
                    part.text and part.text.strip() and not part.thought
                    for part in parts or []
                )
        except Exception as e:
            raise FirstMessageError(f"{type(e).__name__}: {e}") from e
    if error:
        raise FirstMessageError(error)
    if not wrote:
        raise FirstMessageError("the root agent wrote no message")


async def run_agent(
    store: ChatStore,
    chat_id: str,
    message: str,
    profile: ProfileConfig,
    solver: Solver,
) -> None:
    """Send a user message to the chat's root agent and wait for its whole answer."""
    runner = Runner(
        app_name=chats.APP_NAME,
        agent=get_root_agent(profile),
        session_service=store.sessions,
    )
    content = types.Content(role="user", parts=[types.Part(text=message)])
    with chat_context(chat_id, store.artifacts_dir(chat_id), solver):
        async for _ in runner.run_async(
            user_id=chats.USER_ID, session_id=chat_id, new_message=content
        ):
            pass
