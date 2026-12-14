import json

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from optichat.modeling.core.solvers import Solver
from tests.frontend.helpers import (
    PROFILE,
    button,
    dialogs,
    multipart,
    run_app,
    uploaded_file,
)

READY = {"profile_selectbox": PROFILE, "solver_selectbox": Solver.HIGHS}

DIET = {
    "id": "1",
    "name": "Diet",
    "messages": [
        {"role": "assistant", "content": "This model minimizes the diet cost."},
    ],
}
ANSWERED = {
    **DIET,
    "messages": [
        *DIET["messages"],
        {"role": "user", "content": "Solve it"},
        {"role": "assistant", "content": "The optimal cost is 15.", "thought": "Ran"},
    ],
}

NEW_CHAT_BUTTON = "New Chat"
CREATE_BUTTON = "Create"
NO_PROFILE = "Please select an LLM profile in the sidebar first."
NO_SOLVER = "Please select a solver in the sidebar first."
NO_MODEL_FILE = "Please upload a .py model file."


@pytest.fixture
def backend(backend):
    """A backend that creates the Diet chat and answers its prompt."""
    _, responses = backend
    responses["POST /chats"] = httpx.Response(200, json=DIET)
    responses["POST /chats/1/messages"] = httpx.Response(200, json=ANSWERED)
    return backend


def _chat_view_app():
    from optichat.frontend.components.chat import render_chat_view
    from optichat.frontend.state import state

    state.initialize()
    render_chat_view()


def _selection_app():
    import streamlit as st

    from optichat.frontend.components.chat import require_profile_and_solver
    from optichat.frontend.state import state

    state.initialize()
    st.session_state["selection"] = require_profile_and_solver()


def _dialog_app():
    from optichat.frontend.components.chat import render_create_chat_dialog
    from optichat.frontend.state import state
    from optichat.modeling.core.solvers import Solver
    from tests.frontend.helpers import PROFILE

    state.initialize()
    render_create_chat_dialog(PROFILE, Solver.HIGHS)


def _spanish_dialog_app():
    """The create dialog in a browser whose language is es-AR (AppTest has none)."""
    from unittest.mock import PropertyMock, patch

    import streamlit as st

    from optichat.frontend.components.chat import render_create_chat_dialog
    from optichat.frontend.state import state
    from optichat.modeling.core.solvers import Solver
    from tests.frontend.helpers import PROFILE

    state.initialize()
    with patch.object(
        type(st.context), "locale", new_callable=PropertyMock, return_value="es-AR"
    ):
        render_create_chat_dialog(PROFILE, Solver.HIGHS)


def _chat_input_app():
    from optichat.frontend.components.chat import _render_chat_input
    from optichat.frontend.state import state

    state.initialize()
    _render_chat_input()


def _uploader(app: AppTest, label: str):
    return next(u for u in app.file_uploader if u.label == label)


def _pending_chat(chat_name: str = "Diet") -> dict:
    return {
        "model_file": uploaded_file("diet.py", b"model = 1", "text/x-python"),
        "data_files": [uploaded_file("diet.json", b"{}", "application/json")],
        "model_paper": None,
        "profile_label": PROFILE.label,
        "solver": Solver.HIGHS,
        "chat_name": chat_name,
    }


def _messages(app: AppTest) -> list[tuple[str, str]]:
    return [(message.name, message.markdown[-1].value) for message in app.chat_message]


def _refocus_scripts(app: AppTest) -> list:
    """The scripts that give the focus back to the chat input."""
    return [
        html.proto
        for html in app.get("html")
        if "stChatInputTextArea" in html.proto.body
    ]


def _posts(requests: list[httpx.Request]) -> list[httpx.Request]:
    return [r for r in requests if r.method == "POST"]


@pytest.mark.parametrize(
    ("session", "errors"),
    [
        ({}, [NO_PROFILE, NO_SOLVER]),
        ({"profile_selectbox": PROFILE}, [NO_SOLVER]),
        ({"solver_selectbox": Solver.HIGHS}, [NO_PROFILE]),
    ],
)
def test_a_missing_profile_or_solver_is_reported(backend, session, errors):
    app = run_app(_selection_app, **session)

    assert not app.exception
    assert [e.value for e in app.error] == errors
    assert app.session_state["selection"] is None


def test_a_selected_profile_and_solver_are_returned(backend):
    app = run_app(_selection_app, **READY)

    assert not app.exception
    assert not app.error
    assert app.session_state["selection"] == (PROFILE, Solver.HIGHS)


def test_without_a_chat_a_placeholder_invites_to_start_one(backend):
    app = run_app(_chat_view_app)

    assert not app.exception
    assert app.markdown[0].value == "# No active conversation"
    assert button(app, NEW_CHAT_BUTTON)
    assert not app.chat_input
    assert app.session_state["main_view_id"] == "no_chat"


def test_a_new_chat_from_the_placeholder_needs_a_profile_and_a_solver(backend):
    app = run_app(_chat_view_app)

    button(app, NEW_CHAT_BUTTON).click()
    app = app.run()

    assert not app.exception
    assert [e.value for e in app.error] == [NO_PROFILE, NO_SOLVER]
    assert not dialogs(app)


def test_a_new_chat_from_the_placeholder_opens_the_create_dialog(backend):
    app = run_app(_chat_view_app, **READY)

    button(app, NEW_CHAT_BUTTON).click()
    app = app.run()

    assert not app.exception
    assert not app.error
    (dialog,) = dialogs(app)
    assert dialog.title == "Create New Chat"


def test_the_create_dialog_asks_for_the_model_its_data_a_name_and_a_paper(backend):
    app = run_app(_dialog_app)

    assert not app.exception
    model, data, paper = app.file_uploader
    assert model.label == "Model file (.py) (Required)"
    assert model.allowed_type == [".py"]
    assert not model.accept_multiple_files
    assert data.label == "Data files (Optional)"
    assert data.accept_multiple_files
    assert paper.label == "Model paper (Optional)"
    assert paper.allowed_type == [".pdf", ".md", ".txt"]
    assert [t.label for t in app.text_input] == ["Chat name (Optional)"]


def test_creating_a_chat_without_a_model_file_shows_an_error(backend):
    requests, _ = backend
    app = run_app(_dialog_app)

    button(app, CREATE_BUTTON).click()
    app = app.run()

    assert not app.exception
    assert [e.value for e in app.error] == [NO_MODEL_FILE]
    assert app.session_state["pending_chat"] is None
    assert not requests


def test_creating_a_chat_queues_it_with_the_files_and_the_trimmed_name(backend):
    requests, _ = backend
    app = run_app(_dialog_app)
    _uploader(app, "Model file (.py) (Required)").set_value(
        ("diet.py", b"model = 1", "text/x-python")
    )
    _uploader(app, "Data files (Optional)").set_value(
        [
            ("foods.json", b"{}", "application/json"),
            ("prices.csv", b"a,b", "text/csv"),
        ]
    )
    _uploader(app, "Model paper (Optional)").set_value(
        ("paper.md", b"# Diet", "text/markdown")
    )
    app.text_input[0].input("  My diet  ")

    button(app, CREATE_BUTTON).click()
    app = app.run()

    assert not app.exception
    assert not app.error
    pending = app.session_state["pending_chat"]
    assert pending["model_file"].name == "diet.py"
    assert pending["model_file"].getvalue() == b"model = 1"
    assert [f.name for f in pending["data_files"]] == ["foods.json", "prices.csv"]
    assert pending["model_paper"].name == "paper.md"
    assert pending["profile_label"] == PROFILE.label
    assert pending["solver"] is Solver.HIGHS
    assert pending["chat_name"] == "My diet"
    assert not requests


def test_creating_a_chat_with_only_the_model_leaves_the_rest_empty(backend):
    app = run_app(_dialog_app)
    _uploader(app, "Model file (.py) (Required)").set_value(
        ("diet.py", b"model = 1", "text/x-python")
    )

    button(app, CREATE_BUTTON).click()
    app = app.run()

    assert not app.exception
    pending = app.session_state["pending_chat"]
    assert not pending["data_files"]
    assert pending["model_paper"] is None
    assert pending["chat_name"] == ""


def test_creating_a_chat_queues_it_with_the_browser_locale(backend):
    requests, _ = backend
    app = run_app(_spanish_dialog_app)
    _uploader(app, "Model file (.py) (Required)").set_value(
        ("diet.py", b"model = 1", "text/x-python")
    )

    button(app, CREATE_BUTTON).click()
    app = app.run()

    assert not app.exception
    assert not app.error
    assert app.session_state["pending_chat"]["locale"] == "es-AR"
    assert not requests


def test_a_pending_chat_is_created_in_the_browser_locale(backend):
    requests, _ = backend

    app = run_app(_chat_view_app, pending_chat={**_pending_chat(), "locale": "es-AR"})

    assert not app.exception
    (request,) = _posts(requests)
    fields, _ = multipart(request)
    assert fields == {
        "profile_label": "Profile",
        "solver": "highs",
        "chat_name": "Diet",
        "locale": "es-AR",
    }


def test_a_pending_chat_is_created_and_opened(backend):
    requests, _ = backend

    app = run_app(_chat_view_app, pending_chat=_pending_chat())

    assert not app.exception
    (request,) = _posts(requests)
    assert request.url.path == "/chats"
    fields, files = multipart(request)
    assert fields == {
        "profile_label": "Profile",
        "solver": "highs",
        "chat_name": "Diet",
    }
    assert [(name, filename) for name, filename, *_ in files] == [
        ("model_file", "diet.py"),
        ("data_files", "diet.json"),
    ]
    assert app.session_state["pending_chat"] is None
    assert app.session_state["current_chat"] == DIET
    assert app.session_state["main_view_id"] == "chat_1"
    assert [s.value for s in app.subheader] == ["Diet"]


def test_a_pending_chat_that_fails_shows_an_error_on_the_placeholder(backend):
    _, responses = backend
    responses["POST /chats"] = httpx.Response(422, json={"detail": "Bad model"})

    app = run_app(_chat_view_app, pending_chat=_pending_chat())

    assert not app.exception
    assert app.session_state["pending_chat"] is None
    assert app.session_state["current_chat"] is None
    assert app.session_state["main_view_id"] == "no_chat"
    assert [e.value for e in app.error] == ["Failed to create chat: Bad model"]

    app = app.run()
    assert not app.error


def test_a_pending_chat_keeps_the_current_one_if_it_fails(backend):
    _, responses = backend
    responses["POST /chats"] = httpx.Response(500, json={"detail": "Crashed"})

    app = run_app(_chat_view_app, current_chat=DIET, pending_chat=_pending_chat())

    assert not app.exception
    assert app.session_state["current_chat"] == DIET
    assert app.session_state["main_view_id"] == "chat_1"
    assert [e.value for e in app.error] == ["Failed to create chat: Crashed"]


def test_an_active_chat_shows_its_name_and_messages(backend):
    app = run_app(_chat_view_app, current_chat=ANSWERED)

    assert not app.exception
    assert app.session_state["main_view_id"] == "chat_1"
    assert [s.value for s in app.subheader] == ["Diet"]
    assert _messages(app) == [
        ("assistant", "This model minimizes the diet cost."),
        ("user", "Solve it"),
        ("assistant", "The optimal cost is 15."),
    ]


def test_only_messages_with_a_thought_show_it_collapsed(backend):
    app = run_app(_chat_view_app, current_chat=ANSWERED)

    assert not app.exception
    assert [len(message.expander) for message in app.chat_message] == [0, 0, 1]
    (expander,) = app.expander
    assert expander.label == ":gray[Thoughts...]"
    assert not expander.proto.expanded
    assert expander.markdown[0].value == "Ran"


def test_a_chat_without_messages_shows_only_its_name(backend):
    app = run_app(_chat_view_app, current_chat={"id": "1", "name": "Diet"})

    assert not app.exception
    assert [s.value for s in app.subheader] == ["Diet"]
    assert not app.chat_message


def test_a_prompt_is_sent_and_the_answer_shown(backend):
    requests, _ = backend
    app = run_app(_chat_view_app, **READY, current_chat=DIET)

    app = app.chat_input[0].set_value("Solve it").run()

    assert not app.exception
    (request,) = _posts(requests)
    assert request.url.path == "/chats/1/messages"
    assert json.loads(request.content) == {
        "message": "Solve it",
        "profile_label": PROFILE.label,
        "solver": "highs",
    }
    assert app.session_state["pending_prompt"] is None
    assert app.session_state["current_chat"] == ANSWERED
    assert _messages(app)[-2:] == [
        ("user", "Solve it"),
        ("assistant", "The optimal cost is 15."),
    ]


def test_a_prompt_needs_a_profile_and_a_solver(backend):
    requests, _ = backend
    app = run_app(_chat_view_app, current_chat=DIET)

    app = app.chat_input[0].set_value("Solve it").run()

    assert not app.exception
    assert [e.value for e in app.error] == [NO_PROFILE, NO_SOLVER]
    assert app.session_state["pending_prompt"] is None
    assert app.session_state["current_chat"] == DIET
    assert not requests


def test_a_prompt_that_fails_keeps_the_chat_and_shows_an_error_once(backend):
    _, responses = backend
    responses["POST /chats/1/messages"] = httpx.Response(
        500, json={"detail": "The agent crashed"}
    )
    app = run_app(_chat_view_app, **READY, current_chat=DIET)

    app = app.chat_input[0].set_value("Solve it").run()

    assert not app.exception
    assert app.session_state["pending_prompt"] is None
    assert app.session_state["current_chat"] == DIET
    assert [e.value for e in app.error] == ["Failed to send message: The agent crashed"]
    assert _messages(app) == [("assistant", "This model minimizes the diet cost.")]

    app = app.run()
    assert not app.error


def test_a_pending_prompt_is_sent_with_the_profile_and_solver_it_was_queued_with(
    backend,
):
    requests, _ = backend
    queued = {"message": "Solve it", "profile_label": "Other", "solver": Solver.CBC}

    app = run_app(_chat_view_app, **READY, current_chat=DIET, pending_prompt=queued)

    assert not app.exception
    (request,) = _posts(requests)
    assert json.loads(request.content) == {**queued, "solver": "cbc"}
    assert app.session_state["pending_prompt"] is None
    assert app.session_state["current_chat"] == ANSWERED


def test_the_chat_input_asks_for_a_query_when_idle(backend):
    app = run_app(_chat_input_app)

    assert not app.exception
    (chat_input,) = app.chat_input
    assert chat_input.proto.placeholder == "Enter your query here..."
    assert not chat_input.proto.disabled


@pytest.mark.parametrize(
    "session",
    [
        {"pending_prompt": {"message": "Solve it"}},
        {"pending_chat": {"chat_name": "Diet"}},
    ],
)
def test_the_chat_input_is_disabled_while_waiting_for_a_response(backend, session):
    app = run_app(_chat_input_app, **session)

    assert not app.exception
    (chat_input,) = app.chat_input
    assert chat_input.proto.placeholder == "Waiting for the response..."
    assert chat_input.proto.disabled


@pytest.mark.parametrize("status", [200, 500])
def test_the_chat_input_gets_the_focus_back_once_a_prompt_is_answered(backend, status):
    _, responses = backend
    if status != 200:
        responses["POST /chats/1/messages"] = httpx.Response(
            status, json={"detail": "The agent crashed"}
        )
    app = run_app(_chat_view_app, **READY, current_chat=DIET)
    assert not _refocus_scripts(app)

    app = app.chat_input[0].set_value("Solve it").run()

    assert not app.exception
    (script,) = _refocus_scripts(app)
    assert script.unsafe_allow_javascript
    assert ".focus()" in script.body
    assert app.session_state["refocus_chat_input"] is False

    app = app.run()
    assert not _refocus_scripts(app)


def test_the_chat_input_gets_the_focus_back_once_a_chat_is_created(backend):
    app = run_app(_chat_view_app, pending_chat=_pending_chat())

    assert not app.exception
    assert app.session_state["current_chat"] == DIET
    (script,) = _refocus_scripts(app)
    assert script.unsafe_allow_javascript
    assert app.session_state["refocus_chat_input"] is False

    app = app.run()
    assert not _refocus_scripts(app)


def test_a_chat_that_fails_to_be_created_without_another_one_refocuses_nothing(
    backend,
):
    _, responses = backend
    responses["POST /chats"] = httpx.Response(422, json={"detail": "Bad model"})

    app = run_app(_chat_view_app, pending_chat=_pending_chat())

    assert not app.exception
    assert not app.chat_input
    assert not _refocus_scripts(app)
    assert app.session_state["refocus_chat_input"] is False


def test_a_chat_shown_without_a_response_does_not_take_the_focus(backend):
    app = run_app(_chat_view_app, current_chat=ANSWERED)

    assert not app.exception
    assert not _refocus_scripts(app)
