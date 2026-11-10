import asyncio
import os
import re
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from google.adk.events import Event
from google.adk.sessions import Session
from google.genai import types
from pydantic import BaseModel, field_validator

from optichat.backend.agents.illustrator.description import (
    DescriptionError,
    PaperError,
    check_paper,
    describe_model,
)
from optichat.backend.chat_state import ChatState
from optichat.backend.chats import (
    APP_NAME,
    ChatDetail,
    ChatStore,
    ChatSummary,
    FileNameError,
)
from optichat.backend.config.repl import discard_chat_repl
from optichat.backend.initialization import ModelLoadError, initialize_chat
from optichat.backend.runs import FirstMessageError, write_first_message
from optichat.llm.models import ProfileConfig
from optichat.llm.profiles import get_llm_profile_by_label
from optichat.modeling.loading import base_version
from optichat.modeling.solvers import Solver

ROOT = Path(__file__).resolve().parent.parent.parent

MAX_LOCALE_LENGTH = 35
"""Most characters of a locale (BCP 47 language tags are rarely longer)."""
_LOCALE_PATTERN = re.compile(r"[A-Za-z]{2,3}(-[A-Za-z0-9]{1,8})*")
"""A BCP 47-like language tag: a language and optional subtags (e.g. "es-AR")."""


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncGenerator[None]:
    data_dir = Path(os.getenv("OPTICHAT_DATA_DIR", ROOT / ".optichat"))
    app.state.store = ChatStore(data_dir)
    yield


app = FastAPI(title="OptiChat API", lifespan=_lifespan)


def _get_store(request: Request) -> ChatStore:
    return request.app.state.store


Store = Annotated[ChatStore, Depends(_get_store)]


@app.exception_handler(RequestValidationError)
async def _validation_error(
    request: Request, error: RequestValidationError
) -> JSONResponse:
    """Invalid requests are reported in one message, as the frontend shows it as is."""
    messages = []
    for e in error.errors():
        # A ValueError's own message, without the "Value error, " Pydantic adds
        cause = e.get("ctx", {}).get("error")
        message = str(cause) if isinstance(cause, ValueError) else e["msg"]
        # The location starts with where the field was sent (body, query...)
        field = ".".join(str(part) for part in e["loc"][1:])
        messages.append(f"{field}: {message}" if field else message)
    return JSONResponse(status_code=422, content={"detail": "; ".join(messages)})


@app.exception_handler(FileNameError)
@app.exception_handler(PaperError)
@app.exception_handler(ModelLoadError)
async def _client_error(request: Request, error: Exception) -> JSONResponse:
    """Errors caused by what the client sent, whose message says how to fix it."""
    return JSONResponse(status_code=422, content={"detail": str(error)})


@app.exception_handler(DescriptionError)
@app.exception_handler(FirstMessageError)
async def _llm_error(request: Request, error: Exception) -> JSONResponse:
    """The LLM, an upstream service, did not give a usable answer."""
    return JSONResponse(status_code=502, content={"detail": str(error)})


@app.exception_handler(Exception)
async def _unexpected_error(request: Request, error: Exception) -> JSONResponse:
    """Any other error, with its type and message, as the frontend shows it as is."""
    return JSONResponse(
        status_code=500, content={"detail": f"{type(error).__name__}: {error}"}
    )


class RunSettings(BaseModel):
    """The LLM profile and solver a run uses, chosen in the frontend."""

    profile_label: str
    solver: Solver


class MessageRequest(RunSettings):
    message: str


class ChatCreationForm(RunSettings):
    chat_name: str = ""
    model_file: UploadFile
    data_files: list[UploadFile] = []
    model_paper: UploadFile | None = None
    locale: str | None = None
    """The user's browser locale (e.g. "es-AR"), the language of the chat title."""

    @field_validator("chat_name")
    @classmethod
    def _single_line(cls, chat_name: str) -> str:
        """The name is shown in one line: whitespace runs become one space."""
        return " ".join(chat_name.split())

    @field_validator("locale")
    @classmethod
    def _language_tag(cls, locale: str | None) -> str | None:
        """A language tag such as "es-AR", stripped; None if it is empty."""
        if locale is None or not locale.strip():
            return None
        locale = locale.strip()
        if len(locale) > MAX_LOCALE_LENGTH or not _LOCALE_PATTERN.fullmatch(locale):
            raise ValueError(
                f"'{locale}' is not a valid locale: it must be a language tag such as "
                f"'en' or 'es-AR', of at most {MAX_LOCALE_LENGTH} characters."
            )
        return locale


def _get_profile(label: str) -> ProfileConfig:
    profile = get_llm_profile_by_label(label)
    if profile is None or not profile.enabled:
        raise HTTPException(422, f"LLM profile '{label}' not found or incomplete.")
    return profile


async def _get_session(store: ChatStore, chat_id: str) -> Session:
    session = await store.get_session(chat_id)
    if session is None:
        raise HTTPException(404, f"Chat '{chat_id}' not found.")
    return session


async def _new_chat_id(store: ChatStore) -> str:
    """A chat id that no chat uses."""
    while True:
        chat_id = uuid.uuid4().hex[:12]
        if not await store.chat_exists(chat_id):
            return chat_id


# TODO: remove once the root answers the user's messages (v1); its runs store their
# own messages
async def _add_toy_message(
    store: ChatStore, chat_id: str, role: str, text: str
) -> None:
    """Store a message in the chat's session, as an agent run stores its own."""
    is_user = role == "user"
    event = Event(
        invocation_id=Event.new_id(),
        author="user" if is_user else APP_NAME,
        content=types.Content(
            role="user" if is_user else "model", parts=[types.Part(text=text)]
        ),
    )
    await store.sessions.append_event(await _get_session(store, chat_id), event)


async def _chat_detail(store: ChatStore, chat_id: str) -> ChatDetail:
    return ChatDetail.from_session(await _get_session(store, chat_id))


@app.get("/chats")
async def list_chats(store: Store) -> list[ChatSummary]:
    return [ChatSummary.from_session(s) for s in await store.list_sessions()]


@app.get("/chats/{chat_id}", response_model_exclude_defaults=True)
async def get_chat(chat_id: str, store: Store) -> ChatDetail:
    return await _chat_detail(store, chat_id)


@app.post("/chats", response_model_exclude_defaults=True)
async def create_chat(
    form: Annotated[ChatCreationForm, Form()], store: Store
) -> ChatDetail:
    profile = _get_profile(form.profile_label)
    chat_id = await _new_chat_id(store)

    if form.model_paper:
        check_paper(form.model_paper.filename or "", profile)

    try:
        model_path = store.save_model(chat_id, form.model_file, form.data_files)
        paper_path = (
            store.save_paper(chat_id, form.model_paper) if form.model_paper else None
        )
        model_objects_dir = store.model_objects_dir(chat_id)
        # The diagnosis of an infeasible model is saved with the base version, for
        # the user's later questions; the first message does not use it
        model, _ = await asyncio.to_thread(
            initialize_chat, model_path, form.solver, model_objects_dir
        )
        version = base_version(model_path)
        description = await describe_model(
            profile,
            model,
            model_path.parent,
            paper_path,
            form.locale,
        )
        store.save_initialized_chat(chat_id, model, description)
        state = ChatState(
            chat_name=form.chat_name or description.title,
            base_version=version,
        )
        await store.create_session(chat_id, state)
        await write_first_message(
            store, chat_id, profile, description, model, form.locale
        )
    except Exception:
        await store.discard_chat(chat_id)
        discard_chat_repl(chat_id)
        raise

    return await _chat_detail(store, chat_id)


@app.post("/chats/{chat_id}/messages", response_model_exclude_defaults=True)
async def send_message(
    chat_id: str, request: MessageRequest, store: Store
) -> ChatDetail:
    await _get_session(store, chat_id)
    _get_profile(request.profile_label)
    # TODO: run the root agent instead of answering with a toy message
    await _add_toy_message(store, chat_id, "user", request.message)
    await _add_toy_message(
        store, chat_id, "assistant", f"Toy reply to: {request.message}"
    )
    return await _chat_detail(store, chat_id)
