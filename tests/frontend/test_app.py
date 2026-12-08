from functools import partial
from pathlib import Path

import httpx
import pytest
import streamlit as st
from streamlit.proto.Block_pb2 import Block
from streamlit.testing.v1 import AppTest

from optichat.llm import credentials, profiles
from optichat.llm.store import save_items
from tests.frontend.helpers import CREDENTIAL, PROFILE, dialogs

APP = str(Path(__file__).parents[2] / "optichat" / "frontend" / "app.py")

FIRST_CONNECTION = "Add your first connection"
FIRST_PROFILE = "Configure your first LLM profile"


@pytest.fixture
def fresh_install(llm_files, backend):
    """No saved credentials or profiles, and a backend with no chats."""
    _, responses = backend
    responses["GET /chats"] = httpx.Response(200, json=[])


def _save_credential() -> None:
    save_items(credentials.CREDENTIALS_FILE, "credentials", [CREDENTIAL.model_dump()])


def _save_profile() -> None:
    save_items(profiles.PROFILES_FILE, "profiles", [PROFILE.model_dump()])


@pytest.fixture
def configured(fresh_install):
    """A saved connection and profile, so the app skips the first-run modals."""
    _save_credential()
    _save_profile()


def _run(view: str | None = None) -> AppTest:
    app = AppTest.from_file(APP)
    if view is not None:
        app.session_state["current_view"] = view
    return app.run()


def test_a_new_session_starts_on_the_chat_view(configured):
    app = _run()

    assert not app.exception
    assert app.session_state["current_view"] == "chat"
    assert app.sidebar.children
    assert app.session_state["main_view_id"] != "settings"


def test_the_settings_view_replaces_the_chat_and_its_sidebar(configured):
    app = _run("settings")

    assert not app.exception
    assert app.session_state["main_view_id"] == "settings"
    assert not app.sidebar.children


def test_leaving_the_settings_brings_the_chat_and_its_sidebar_back(configured):
    app = _run("settings")

    app.session_state["current_view"] = "chat"
    app = app.run()

    assert not app.exception
    assert app.session_state["main_view_id"] != "settings"
    assert app.sidebar.children


@pytest.mark.parametrize("view", ["chat", "settings"])
def test_without_connections_a_connection_is_required_first(fresh_install, view):
    app = _run(view)

    assert not app.exception
    (dialog,) = dialogs(app)
    assert dialog.title == FIRST_CONNECTION
    assert dialog.width == Block.Dialog.DialogWidth.SMALL
    assert not dialog.dismissible


def test_profiles_left_without_connections_still_ask_for_a_connection(
    fresh_install,
):
    _save_profile()

    app = _run()

    assert not app.exception
    assert [d.title for d in dialogs(app)] == [FIRST_CONNECTION]


@pytest.mark.parametrize("view", ["chat", "settings"])
def test_a_connection_without_profiles_requires_a_profile(fresh_install, view):
    _save_credential()

    app = _run(view)

    assert not app.exception
    (dialog,) = dialogs(app)
    assert dialog.title == FIRST_PROFILE
    assert dialog.width == Block.Dialog.DialogWidth.LARGE
    assert not dialog.dismissible


@pytest.mark.parametrize("view", ["chat", "settings"])
def test_a_configured_app_shows_no_first_run_modal(configured, view):
    app = _run(view)

    assert not app.exception
    assert dialogs(app) == []


def test_page_feedback_is_shown_once(configured):
    app = AppTest.from_file(APP)
    app.session_state["feedback"] = {
        "page": [partial(st.success, "Profile saved")],
        "sidebar": [],
        "chat": [],
    }

    app = app.run()
    assert [s.value for s in app.success] == ["Profile saved"]

    app = app.run()
    assert not app.success


@pytest.mark.parametrize(
    ("module", "file_attr", "key"),
    [
        (credentials, "CREDENTIALS_FILE", "credentials"),
        (profiles, "PROFILES_FILE", "profiles"),
    ],
    ids=["credentials", "profiles"],
)
@pytest.mark.parametrize("view", ["chat", "settings"])
def test_a_damaged_settings_file_is_reported_and_left_unchanged(
    configured, module, file_attr, key, view
):
    path: Path = getattr(module, file_attr)
    damaged = f"{key}: not a list\n"
    path.write_text(damaged, encoding="utf-8")

    app = _run(view)

    assert not app.exception
    assert [e.value for e in app.error] == [
        f"Couldn't load your saved settings: {path}: '{key}' must be a list. "
        "Fix that file or move it elsewhere, then reload the page."
    ]
    assert dialogs(app) == []
    assert not app.sidebar.children
    assert path.read_text(encoding="utf-8") == damaged


def test_an_invalid_saved_connection_is_reported_with_its_file(configured):
    path: Path = credentials.CREDENTIALS_FILE
    damaged = "credentials:\n- label: Mine\n  api_key: sk-1\n"
    path.write_text(damaged, encoding="utf-8")

    app = _run()

    assert not app.exception
    assert [e.value for e in app.error] == [
        f"Couldn't load your saved settings: {path}: item 1 under 'credentials' "
        "is invalid: provider: Field required. "
        "Fix that file or move it elsewhere, then reload the page."
    ]
    assert path.read_text(encoding="utf-8") == damaged


@pytest.mark.parametrize("label", ["null", "''", "'  '"], ids=["null", "empty", "blank"])
def test_a_saved_connection_without_label_is_reported_with_its_file(
    configured, label
):
    path: Path = credentials.CREDENTIALS_FILE
    damaged = (
        "credentials:\n"
        "- label: Mine\n  provider: OpenAI\n  api_key: sk-1\n"
        f"- label: {label}\n  provider: OpenAI\n  api_key: sk-2\n"
    )
    path.write_text(damaged, encoding="utf-8")

    app = _run()

    assert not app.exception
    assert [e.value for e in app.error] == [
        f"Couldn't load your saved settings: {path}: item 2 under 'credentials' "
        "has no label. "
        "Fix that file or move it elsewhere, then reload the page."
    ]
    assert path.read_text(encoding="utf-8") == damaged
