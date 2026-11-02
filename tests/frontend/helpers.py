import email
import email.policy
from collections.abc import Callable

import httpx
import streamlit as st
from streamlit.proto.Block_pb2 import Block
from streamlit.proto.Common_pb2 import FileURLs
from streamlit.runtime.uploaded_file_manager import UploadedFile, UploadedFileRec
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.element_tree import Button, Selectbox, TextInput

from optichat.llm.models import AgentConfig, LLMCredential, ProfileConfig

CREDENTIAL = LLMCredential(label="Mine", provider="OpenAI", api_key="sk-good")
LOCAL = LLMCredential(label="Local", provider="Ollama (Local)", api_key=None)
AGENT = AgentConfig(credential_label="Mine", llm_model="gpt-4o")
PROFILE = ProfileConfig(
    label="Profile",
    root_agent=AGENT,
    expert_agent=AGENT,
    illustrator_agent=AGENT,
    generator_agent=AGENT,
)
# Its root agent has no connection or model, so the profile can't be used.
INCOMPLETE_PROFILE = ProfileConfig(
    label="Profile Incomplete",
    root_agent=AgentConfig(credential_label="", llm_model=""),
    expert_agent=AGENT,
    illustrator_agent=AGENT,
    generator_agent=AGENT,
)


def run_app(app_function: Callable[[], None], **session: object) -> AppTest:
    """Run `app_function` as a Streamlit app, with `session` already in its state."""
    app = AppTest.from_function(app_function)
    for key, value in session.items():
        app.session_state[key] = value
    return app.run()


# Each click runs the app once, and once more when the form or dialog reruns it.
RERAN = 2


def count_run() -> None:
    """Count a run of the app, for click_counting_runs; call it in the app function."""
    st.session_state["runs"] = st.session_state.get("runs", 0) + 1


def click_counting_runs(app: AppTest, label: str) -> tuple[AppTest, int]:
    """Click the button with this label; returns the app and how many times it ran."""
    runs = app.session_state["runs"]
    button(app, label).click()
    app = app.run()
    return app, app.session_state["runs"] - runs


def button(app: AppTest, label: str) -> Button:
    return next(b for b in app.button if b.label == label)


def selectbox(app: AppTest, label: str) -> Selectbox:
    return next(s for s in app.selectbox if s.label == label)


def text_input(app: AppTest, label: str) -> TextInput:
    return next(t for t in app.text_input if t.label == label)


def successes(app: AppTest) -> list[str]:
    """The success messages queued for the page."""
    return [feedback.args[0] for feedback in app.session_state["feedback"]["page"]]


def dialogs(app: AppTest) -> list[Block.Dialog]:
    """The dialogs open in `app`."""
    return [dialog.proto.dialog for dialog in app.get("dialog")]


def uploaded_file(name: str, content: bytes, mime_type: str = "") -> UploadedFile:
    """A Streamlit upload; the type is empty when the browser doesn't send one."""
    record = UploadedFileRec(file_id=name, name=name, type=mime_type, data=content)
    return UploadedFile(record, FileURLs())


def multipart(request: httpx.Request) -> tuple[dict, list]:
    """The form fields of a multipart request as {name: value}, and its files as
    (name, filename, content type, content) in the order they were sent."""
    message = email.message_from_bytes(
        b"Content-Type: "
        + request.headers["content-type"].encode()
        + b"\r\n\r\n"
        + request.content,
        policy=email.policy.HTTP,
    )
    fields, files = {}, []
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if part.get_filename() is None:
            fields[name] = part.get_content()
        else:
            content = part.get_payload(decode=True)
            files.append((name, part.get_filename(), part.get_content_type(), content))
    return fields, files
