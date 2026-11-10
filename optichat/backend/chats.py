import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import BinaryIO, Literal, Protocol, Self

from google.adk.sessions import DatabaseSessionService, Session
from pydantic import BaseModel, ValidationError

from optichat.backend.agents.illustrator.model_description import ModelDescription
from optichat.backend.agents.root.prompt import is_initial_summary_request
from optichat.backend.chat_state import ChatState
from optichat.backend.initialization import InitializedModel
from optichat.modeling.persistence import load_structure

APP_NAME = "backend"
USER_ID = "local"

_CHAT_FILE = "chat.json"
"""The chat's InitializedModel without its structure, which belongs to the model
version (persistence.save_structure)."""
_DESCRIPTION_FILE = "description.json"
"""The illustrator's ModelDescription of the chat's model."""


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    thought: str = ""


class ChatSummary(BaseModel):
    id: str
    name: str

    @classmethod
    def from_session(cls, session: Session) -> Self:
        return cls(id=session.id, name=ChatState.from_state(session.state).chat_name)


class ChatDetail(ChatSummary):
    messages: list[Message]

    @classmethod
    def from_session(cls, session: Session) -> Self:
        return cls(
            id=session.id,
            name=ChatState.from_state(session.state).chat_name,
            messages=_messages(session),
        )


class Upload(Protocol):
    """A named file to save, such as an HTTP upload (FastAPI's UploadFile) or an
    opened file paired with its name."""

    @property
    def filename(self) -> str | None: ...

    @property
    def file(self) -> BinaryIO: ...


class FileNameError(Exception):
    """The name of a file to save can't be used."""


class DuplicateFileNameError(FileNameError):
    """Two of the files to save in the same folder have the same name."""


def _upload_name(upload: Upload) -> str:
    """The name the upload is saved with, without any folder the client sent.

    Raises FileNameError if no file name is left: if the upload has none, or for
    "." or "..", which would point to a folder instead of a file.
    """
    if not upload.filename:
        raise FileNameError("A file to save has no name.")
    name = Path(upload.filename).name
    if name in ("", ".", ".."):
        raise FileNameError(f"The file name '{upload.filename}' is not valid.")
    return name


def _save_upload(upload: Upload, directory: Path) -> Path:
    path = directory / _upload_name(upload)
    directory.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as out:
        shutil.copyfileobj(upload.file, out)
    return path


class ChatStore:
    def __init__(self, data_dir: Path):
        data_dir.mkdir(parents=True, exist_ok=True)
        self.chats_dir = data_dir / "chats"
        self.sessions = DatabaseSessionService(
            db_url=f"sqlite+aiosqlite:///{data_dir / 'chats.db'}"
        )

    def _chat_dir(self, chat_id: str) -> Path:
        return self.chats_dir / chat_id

    def artifacts_dir(self, chat_id: str) -> Path:
        """Where the chat's runs write their files."""
        return self._chat_dir(chat_id) / "artifacts"

    def model_objects_dir(self, chat_id: str) -> Path:
        """Where the chat's model versions are saved (see persistence.py)."""
        return self.artifacts_dir(chat_id).resolve() / "model_objects"

    def save_initialized_chat(
        self, chat_id: str, model: InitializedModel, description: ModelDescription
    ) -> None:
        """Save the chat's initialized model, without its structure (saved with its
        version, see load_initialized_model), and its description."""
        chat_dir = self._chat_dir(chat_id)
        chat_dir.mkdir(parents=True, exist_ok=True)
        (chat_dir / _CHAT_FILE).write_text(
            model.model_dump_json(exclude={"structure"}), encoding="utf-8"
        )
        (chat_dir / _DESCRIPTION_FILE).write_text(
            description.model_dump_json(), encoding="utf-8"
        )

    def load_initialized_model(
        self, chat_id: str, base_version: str
    ) -> InitializedModel:
        """The chat's initialized model: its chat.json with the structure saved for
        `base_version` in the chat's model_objects directory.

        Raises FileNotFoundError if either file is missing and ValueError if either
        is not valid.
        """
        chat_file = self._chat_dir(chat_id) / _CHAT_FILE
        data = _read_json_object(chat_file)
        structure = load_structure(self.model_objects_dir(chat_id), base_version)
        try:
            return InitializedModel.model_validate({**data, "structure": structure})
        except ValidationError as e:
            raise ValueError(f"Invalid {chat_file}: {e}") from e

    def load_description(self, chat_id: str) -> ModelDescription:
        """The chat's model description.

        Raises FileNotFoundError if it was not saved and ValueError if it is not
        valid.
        """
        description_file = self._chat_dir(chat_id) / _DESCRIPTION_FILE
        try:
            return ModelDescription.model_validate_json(
                description_file.read_text(encoding="utf-8")
            )
        except ValueError as e:
            raise ValueError(f"Invalid {description_file}: {e}") from e

    def save_model(
        self, chat_id: str, model_file: Upload, data_files: Sequence[Upload]
    ) -> Path:
        """Save the model with its data files, in the folder it reads them from.

        Raises FileNameError, before saving anything, if a file name can't be used
        or two of the files have the same name, as one would overwrite the other.
        """
        names = [_upload_name(f) for f in (model_file, *data_files)]
        if len(set(names)) != len(names):
            raise DuplicateFileNameError(
                "The model and data files must all have different file names."
            )
        directory = self._chat_dir(chat_id) / "model"
        for data_file in data_files:
            _save_upload(data_file, directory)
        return _save_upload(model_file, directory)

    def save_paper(self, chat_id: str, upload: Upload) -> Path:
        return _save_upload(upload, self._chat_dir(chat_id) / "paper")

    async def get_session(self, chat_id: str) -> Session | None:
        return await self.sessions.get_session(
            app_name=APP_NAME, user_id=USER_ID, session_id=chat_id
        )

    async def chat_exists(self, chat_id: str) -> bool:
        """Whether a chat uses the id, even one still being created, which has its
        files but no session yet."""
        if self._chat_dir(chat_id).exists():
            return True
        return await self.get_session(chat_id) is not None

    async def list_sessions(self) -> list[Session]:
        """Every chat, the most recently updated first."""
        response = await self.sessions.list_sessions(app_name=APP_NAME, user_id=USER_ID)
        return sorted(response.sessions, key=lambda s: s.last_update_time, reverse=True)

    async def create_session(self, chat_id: str, state: ChatState) -> None:
        await self.sessions.create_session(
            app_name=APP_NAME,
            user_id=USER_ID,
            session_id=chat_id,
            state=state.to_state(),
        )

    async def discard_chat(self, chat_id: str) -> None:
        """Remove a chat that failed to be created: its session and its files."""
        if await self.get_session(chat_id) is not None:
            await self.sessions.delete_session(
                app_name=APP_NAME, user_id=USER_ID, session_id=chat_id
            )
        shutil.rmtree(self._chat_dir(chat_id), ignore_errors=True)


def _read_json_object(path: Path) -> dict:
    """The JSON object in the file; FileNotFoundError if it is missing, ValueError
    if it is not a JSON object."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid {path}: {e}") from e
    if not isinstance(data, dict):
        raise ValueError(f"Invalid {path}: it is not a JSON object")
    return data


def _messages(session: Session) -> list[Message]:
    """Rebuild the visible conversation from the stored ADK events."""
    messages: list[Message] = []
    current: Message | None = None
    current_invocation = None
    for event in session.events:
        parts = event.content.parts if event.content and event.content.parts else []
        if event.author == "user":
            text = "".join(p.text or "" for p in parts).strip()
            if text and not is_initial_summary_request(text):
                messages.append(Message(role="user", content=text))
            current = None
            continue
        for part in parts:
            if not part.text:
                continue
            if current is None or event.invocation_id != current_invocation:
                current = Message(role="assistant", content="")
                messages.append(current)
                current_invocation = event.invocation_id
            field = "thought" if part.thought else "content"
            previous = getattr(current, field)
            separator = "\n\n" if previous else ""
            setattr(current, field, previous + separator + part.text.strip())
    return [m for m in messages if m.content or m.thought]
