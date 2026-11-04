import httpx
import pytest
from streamlit.testing.v1 import AppTest

from optichat.llm import profiles
from optichat.llm.store import save_items
from optichat.modeling.solvers import Solver
from tests.frontend.helpers import (
    INCOMPLETE_PROFILE,
    PROFILE,
    button,
    dialogs,
    run_app,
)

DIET = {"id": "1", "name": "Diet"}
TRANSPORT = {"id": "2", "name": "Transport"}

PROFILE_SELECTBOX = "Select LLM Profile"
SOLVER_SELECTBOX = "Select Solver"
MANAGE_BUTTON = "Manage Connections & Profiles"
NEW_CHAT_BUTTON = "New Chat"
NO_PROFILE = "Please select an LLM profile in the sidebar first."
NO_SOLVER = "Please select a solver in the sidebar first."


@pytest.fixture
def backend(backend, llm_files):
    """Saved profiles and a backend with two chats."""
    save_items(
        profiles.PROFILES_FILE,
        "profiles",
        [PROFILE.model_dump(), INCOMPLETE_PROFILE.model_dump()],
    )
    _, responses = backend
    responses["GET /chats"] = httpx.Response(200, json=[DIET, TRANSPORT])
    return backend


def _sidebar_app():
    import streamlit as st

    from optichat.frontend.components.sidebar import render_sidebar
    from optichat.frontend.state import state

    state.initialize()
    with st.sidebar:
        render_sidebar()


def _chat_button(app: AppTest, chat_id: str):
    return app.button(key=f"chat_btn_{chat_id}")


def _chat_buttons(app: AppTest) -> list:
    return [b for b in app.sidebar.button if (b.key or "").startswith("chat_btn_")]


def _click_new_chat(app: AppTest) -> AppTest:
    button(app, NEW_CHAT_BUTTON).click()
    return app.run()


def test_the_selectboxes_start_empty_and_list_only_enabled_profiles(backend):
    app = run_app(_sidebar_app)

    assert not app.exception
    profile = app.selectbox(key="profile_selectbox")
    solver = app.selectbox(key="solver_selectbox")
    assert profile.label == PROFILE_SELECTBOX
    assert profile.options == [PROFILE.label]
    assert profile.value is None
    assert solver.label == SOLVER_SELECTBOX
    assert solver.value is None


def test_every_solver_is_offered_by_its_name(backend):
    app = run_app(_sidebar_app)

    assert not app.exception
    assert app.selectbox(key="solver_selectbox").options == [
        "CBC",
        "HiGHS",
        "Gurobi",
        "CPLEX",
        "SCIP",
    ]


def test_manage_connections_opens_the_settings_view(backend):
    app = run_app(_sidebar_app)

    button(app, MANAGE_BUTTON).click()
    app = app.run()

    assert not app.exception
    assert app.session_state["current_view"] == "settings"


@pytest.mark.parametrize(
    ("profile", "solver", "errors"),
    [
        (None, None, [NO_PROFILE, NO_SOLVER]),
        (PROFILE, None, [NO_SOLVER]),
        (None, Solver.HIGHS, [NO_PROFILE]),
    ],
)
def test_a_new_chat_needs_a_profile_and_a_solver(backend, profile, solver, errors):
    app = run_app(_sidebar_app)
    if profile is not None:
        app.selectbox(key="profile_selectbox").select(profile)
    if solver is not None:
        app.selectbox(key="solver_selectbox").select(solver)

    app = _click_new_chat(app)

    assert not app.exception
    assert [e.value for e in app.sidebar.error] == errors
    assert not dialogs(app)


def test_a_new_chat_with_a_profile_and_a_solver_opens_the_create_dialog(backend):
    app = run_app(_sidebar_app)
    app.selectbox(key="profile_selectbox").select(PROFILE)
    app.selectbox(key="solver_selectbox").select(Solver.HIGHS)

    app = _click_new_chat(app)

    assert not app.exception
    assert not app.error
    (dialog,) = dialogs(app)
    assert dialog.title == "Create New Chat"


def test_the_chats_from_the_backend_are_listed_in_order(backend):
    app = run_app(_sidebar_app)

    assert not app.exception
    assert [b.label for b in _chat_buttons(app)] == ["Diet", "Transport"]


def test_an_empty_chat_list_shows_no_chats_and_no_error(backend):
    _, responses = backend
    responses["GET /chats"] = httpx.Response(200, json=[])

    app = run_app(_sidebar_app)

    assert not app.exception
    assert not app.sidebar.error
    assert not _chat_buttons(app)


@pytest.mark.parametrize(
    ("current_chat", "types"),
    [
        (None, ["tertiary", "tertiary"]),
        (TRANSPORT, ["tertiary", "secondary"]),
    ],
)
def test_only_the_current_chat_is_highlighted(backend, current_chat, types):
    app = run_app(_sidebar_app, current_chat=current_chat)

    assert not app.exception
    assert [b.proto.type for b in _chat_buttons(app)] == types


def test_a_chat_list_that_fails_to_load_shows_an_error_and_no_chats(backend):
    _, responses = backend
    responses["GET /chats"] = httpx.Response(500, json={"detail": "Database down"})

    app = run_app(_sidebar_app)

    assert not app.exception
    assert [e.value for e in app.sidebar.error] == [
        "Couldn't load your chats: Database down"
    ]
    assert not _chat_buttons(app)


def test_clicking_a_chat_opens_it(backend):
    requests, responses = backend
    opened = {**DIET, "messages": [{"role": "user", "content": "Solve it"}]}
    responses["GET /chats/1"] = httpx.Response(200, json=opened)
    app = run_app(_sidebar_app)

    _chat_button(app, "1").click()
    app = app.run()

    assert not app.exception
    assert app.session_state["current_chat"] == opened
    assert [r.url.path for r in requests].count("/chats/1") == 1
    assert _chat_button(app, "1").proto.type == "secondary"


def test_a_chat_that_fails_to_open_keeps_the_current_one_and_shows_an_error(
    backend,
):
    _, responses = backend
    responses["GET /chats/2"] = httpx.Response(404, json={"detail": "Chat not found"})
    app = run_app(_sidebar_app, current_chat=DIET)

    _chat_button(app, "2").click()
    app = app.run()

    assert not app.exception
    assert app.session_state["current_chat"] == DIET
    assert [e.value for e in app.sidebar.error] == [
        "Couldn't open this chat: Chat not found"
    ]


def test_the_sidebar_is_locked_while_waiting_for_a_response(backend):
    app = run_app(_sidebar_app, pending_prompt={"message": "Solve it"})

    assert not app.exception
    assert all(s.disabled for s in app.sidebar.selectbox)
    assert app.sidebar.button
    assert all(b.disabled for b in app.sidebar.button)


def test_the_sidebar_is_unlocked_without_a_pending_response(backend):
    app = run_app(_sidebar_app)

    assert not app.exception
    assert not any(s.disabled for s in app.sidebar.selectbox)
    assert not any(b.disabled for b in app.sidebar.button)
