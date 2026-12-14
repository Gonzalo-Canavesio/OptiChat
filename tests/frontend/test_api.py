import json

import httpx
import pytest

from optichat.frontend.api import (
    BackendError,
    create_chat,
    fetch_chat,
    fetch_chats,
    send_message,
)
from optichat.modeling.core.solvers import Solver
from tests.frontend.helpers import multipart, uploaded_file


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
        send_message("7", "hi", "profile", Solver.HIGHS)

    assert str(error.value) == message


def test_non_json_success_raises_backend_error(backend):
    _, responses = backend
    responses["POST /chats/7/messages"] = httpx.Response(200, text="<html>")

    with pytest.raises(BackendError, match="not valid JSON"):
        send_message("7", "hi", "profile", Solver.HIGHS)


def test_unreachable_backend_raises_backend_error(backend):
    _, responses = backend
    responses["POST /chats/7/messages"] = httpx.ConnectError("refused")

    with pytest.raises(BackendError, match="Could not reach the backend"):
        send_message("7", "hi", "profile", Solver.HIGHS)


def test_slow_backend_is_not_reported_as_unreachable(backend):
    _, responses = backend
    responses["POST /chats/7/messages"] = httpx.ReadTimeout("timed out")

    with pytest.raises(BackendError, match="took too long to answer"):
        send_message("7", "hi", "profile", Solver.HIGHS)


def test_send_message_posts_json(backend):
    requests, responses = backend
    responses["POST /chats/7/messages"] = httpx.Response(200, json={"id": "7"})

    assert send_message("7", "hi", "profile", Solver.HIGHS) == {"id": "7"}
    assert json.loads(requests[0].content) == {
        "message": "hi",
        "profile_label": "profile",
        "solver": "highs",
    }


def test_create_chat_uploads_files_and_form_fields(backend):
    requests, responses = backend
    responses["POST /chats"] = httpx.Response(200, json={"id": "new"})

    result = create_chat(
        model_file=uploaded_file("model.py", b"print(1)"),
        data_files=[
            uploaded_file("data.csv", b"a,b", "text/csv"),
            uploaded_file("extra.dat", b"1 2"),
        ],
        model_paper=uploaded_file("paper.pdf", b"%PDF"),
        profile_label="profile",
        solver=Solver.HIGHS,
        chat_name="My chat",
    )

    assert result == {"id": "new"}
    fields, files = multipart(requests[0])
    assert fields == {
        "profile_label": "profile",
        "solver": "highs",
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
        model_file=uploaded_file("model.py", b"print(1)"),
        data_files=None,
        model_paper=None,
        profile_label="profile",
        solver=Solver.HIGHS,
    )

    fields, files = multipart(requests[0])
    assert fields["chat_name"] == ""
    assert files == [("model_file", "model.py", "text/x-python", b"print(1)")]


def test_create_chat_sends_the_locale(backend):
    requests, responses = backend
    responses["POST /chats"] = httpx.Response(200, json={"id": "new"})

    create_chat(
        model_file=uploaded_file("model.py", b"print(1)"),
        data_files=None,
        model_paper=None,
        profile_label="profile",
        solver=Solver.HIGHS,
        locale="es-AR",
    )

    fields, _ = multipart(requests[0])
    assert fields == {
        "profile_label": "profile",
        "solver": "highs",
        "chat_name": "",
        "locale": "es-AR",
    }


@pytest.mark.parametrize(
    ("route", "call"),
    [
        (
            "POST /chats",
            lambda: create_chat(
                uploaded_file("model.py", b""), None, None, "p", Solver.HIGHS
            ),
        ),
        ("POST /chats/7/messages", lambda: send_message("7", "hi", "p", Solver.HIGHS)),
    ],
    ids=["create_chat", "send_message"],
)
def test_llm_calls_wait_minutes_for_the_answer(backend, route, call):
    requests, responses = backend
    responses[route] = httpx.Response(200, json={})

    call()

    assert requests[0].extensions["timeout"]["read"] >= 60
