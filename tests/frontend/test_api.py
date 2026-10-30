import email
import email.policy
import json

import httpx
import pytest
from streamlit.proto.Common_pb2 import FileURLs
from streamlit.runtime.uploaded_file_manager import UploadedFile, UploadedFileRec

from optichat.frontend import api
from optichat.frontend.api import (
    BackendError,
    create_chat,
    fetch_chat,
    fetch_chats,
    send_message,
)


@pytest.fixture
def backend(monkeypatch):
    """Route the client to a handler; returns the requests it received and the
    responses to give, keyed by "METHOD /path"."""
    requests: list[httpx.Request] = []
    responses: dict[str, httpx.Response | Exception] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        response = responses[f"{request.method} {request.url.path}"]
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(
        api,
        "_client",
        httpx.Client(base_url=api.API_BASE_URL, transport=httpx.MockTransport(handler)),
    )
    return requests, responses


def _upload(name: str, content: bytes, mime_type: str = "") -> UploadedFile:
    """A Streamlit upload; the type is empty when the browser doesn't send one."""
    record = UploadedFileRec(file_id=name, name=name, type=mime_type, data=content)
    return UploadedFile(record, FileURLs())


def _multipart(request: httpx.Request) -> tuple[dict, list]:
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


def test_fetch_chats_returns_the_backend_list(backend):
    _, responses = backend
    responses["GET /chats"] = httpx.Response(200, json=[{"id": "1", "name": "A"}])

    assert fetch_chats() == [{"id": "1", "name": "A"}]


def test_fetch_chat_returns_the_chat(backend):
    _, responses = backend
    responses["GET /chats/42"] = httpx.Response(
        200, json={"id": "42", "name": "Diet", "messages": []}
    )

    assert fetch_chat("42") == {"id": "42", "name": "Diet", "messages": []}


def test_fetch_chat_shows_the_backend_detail(backend):
    _, responses = backend
    responses["GET /chats/42"] = httpx.Response(404, json={"detail": "Not found"})

    with pytest.raises(BackendError, match="Not found"):
        fetch_chat("42")


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (httpx.Response(502, text="Bad gateway"), "Bad gateway"),
        (
            httpx.Response(500, text='[{"msg": "Internal error"}]'),
            '[{"msg": "Internal error"}]',
        ),
        (
            httpx.Response(422, text='{"detail": [{"msg": "Required"}]}'),
            '{"detail": [{"msg": "Required"}]}',
        ),
        (httpx.Response(500, text="x" * 1000), "x" * 300),
    ],
    ids=["not json", "not a dict", "detail not text", "long text"],
)
def test_error_without_a_text_detail_falls_back_to_the_response_text(
    backend, response, message
):
    _, responses = backend
    responses["POST /chats/7/messages"] = response

    with pytest.raises(BackendError) as error:
        send_message("7", "hi", "profile", "HiGHS")

    assert str(error.value) == message


def test_non_json_success_raises_backend_error(backend):
    _, responses = backend
    responses["POST /chats/7/messages"] = httpx.Response(200, text="<html>")

    with pytest.raises(BackendError, match="not valid JSON"):
        send_message("7", "hi", "profile", "HiGHS")


def test_unreachable_backend_raises_backend_error(backend):
    _, responses = backend
    responses["POST /chats/7/messages"] = httpx.ConnectError("refused")

    with pytest.raises(BackendError, match="Could not reach the backend"):
        send_message("7", "hi", "profile", "HiGHS")


def test_slow_backend_is_not_reported_as_unreachable(backend):
    _, responses = backend
    responses["POST /chats/7/messages"] = httpx.ReadTimeout("timed out")

    with pytest.raises(BackendError, match="took too long to answer"):
        send_message("7", "hi", "profile", "HiGHS")


def test_send_message_posts_json(backend):
    requests, responses = backend
    responses["POST /chats/7/messages"] = httpx.Response(200, json={"id": "7"})

    assert send_message("7", "hi", "profile", "HiGHS") == {"id": "7"}
    assert json.loads(requests[0].content) == {
        "message": "hi",
        "profile_label": "profile",
        "solver": "HiGHS",
    }


def test_create_chat_uploads_files_and_form_fields(backend):
    requests, responses = backend
    responses["POST /chats"] = httpx.Response(200, json={"id": "new"})

    result = create_chat(
        model_file=_upload("model.py", b"print(1)"),
        data_files=[
            _upload("data.csv", b"a,b", "text/csv"),
            _upload("extra.dat", b"1 2"),
        ],
        model_paper=_upload("paper.pdf", b"%PDF"),
        profile_label="profile",
        solver="HiGHS",
        chat_name="My chat",
    )

    assert result == {"id": "new"}
    fields, files = _multipart(requests[0])
    assert fields == {
        "profile_label": "profile",
        "solver": "HiGHS",
        "chat_name": "My chat",
    }
    assert files == [
        ("model_file", "model.py", "text/x-python", b"print(1)"),
        ("data_files", "data.csv", "text/csv", b"a,b"),
        ("data_files", "extra.dat", "application/octet-stream", b"1 2"),
        ("model_paper", "paper.pdf", "application/octet-stream", b"%PDF"),
    ]


def test_create_chat_without_data_or_paper_uploads_only_the_model(backend):
    requests, responses = backend
    responses["POST /chats"] = httpx.Response(200, json={"id": "new"})

    create_chat(
        model_file=_upload("model.py", b"print(1)"),
        data_files=None,
        model_paper=None,
        profile_label="profile",
        solver="HiGHS",
    )

    fields, files = _multipart(requests[0])
    assert fields["chat_name"] == ""
    assert files == [("model_file", "model.py", "text/x-python", b"print(1)")]


@pytest.mark.parametrize(
    ("route", "call"),
    [
        (
            "POST /chats",
            lambda: create_chat(_upload("model.py", b""), None, None, "p", "HiGHS"),
        ),
        ("POST /chats/7/messages", lambda: send_message("7", "hi", "p", "HiGHS")),
    ],
    ids=["create_chat", "send_message"],
)
def test_llm_calls_wait_minutes_for_the_answer(backend, route, call):
    requests, responses = backend
    responses[route] = httpx.Response(200, json={})

    call()

    assert requests[0].extensions["timeout"]["read"] >= 60
