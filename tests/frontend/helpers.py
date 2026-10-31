import email
import email.policy
from collections.abc import Callable

import httpx
from streamlit.proto.Common_pb2 import FileURLs
from streamlit.runtime.uploaded_file_manager import UploadedFile, UploadedFileRec
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.element_tree import Button

from optichat.llm.models import AgentConfig, ProfileConfig

AGENT = AgentConfig(credential_label="Mine", llm_model="gpt-4o")
PROFILE = ProfileConfig(
    label="Profile",
    root_agent=AGENT,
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


def button(app: AppTest, label: str) -> Button:
    return next(b for b in app.button if b.label == label)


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
