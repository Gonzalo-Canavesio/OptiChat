import inspect

import pytest
from streamlit.proto.Block_pb2 import Block
from streamlit.testing.v1 import AppTest

from optichat.frontend.components.settings import settings_view
from optichat.llm import credentials, profiles
from optichat.llm.models import LLMCredential
from optichat.llm.store import save_items
from tests.frontend.helpers import (
    CREDENTIAL,
    INCOMPLETE_PROFILE,
    PROFILE,
    button,
    dialogs,
    run_app,
)

LOCAL = LLMCredential(label="Local", provider="Ollama (Local)", api_key=None)

NEW_CONNECTION = "New Connection"
NEW_PROFILE = "New Profile"

FORMS = (
    "render_llm_credential_form",
    "render_delete_confirmation_llm_credential",
    "render_llm_profile_form",
    "render_delete_confirmation_llm_profile",
)


@pytest.fixture(autouse=True)
def forms(monkeypatch):
    """The forms the view opens are replaced by stubs; returns, for each form, the
    arguments of each call by parameter name, however they were passed."""
    calls: dict[str, list[dict]] = {name: [] for name in FORMS}

    def stub(name: str):
        signature = inspect.signature(getattr(settings_view, name))

        def form(*args, **kwargs):
            calls[name].append(signature.bind(*args, **kwargs).arguments)

        return form

    for name in FORMS:
        monkeypatch.setattr(settings_view, name, stub(name))
    return calls


@pytest.fixture
def saved(llm_files):
    """Two saved connections and two saved profiles."""
    save_items(
        credentials.CREDENTIALS_FILE,
        "credentials",
        [CREDENTIAL.model_dump(), LOCAL.model_dump()],
    )
    save_items(
        profiles.PROFILES_FILE,
        "profiles",
        [PROFILE.model_dump(), INCOMPLETE_PROFILE.model_dump()],
    )


def _settings_app():
    from optichat.frontend.components.settings.settings_view import (
        render_settings_view,
    )
    from optichat.frontend.state import state

    state.initialize()
    render_settings_view()


def _run(mode: str | None = None) -> AppTest:
    session = {"current_view": "settings"}
    if mode is not None:
        session["settings_mode"] = mode
    return run_app(_settings_app, **session)


def _items(app: AppTest) -> list[str]:
    return [m.value for m in app.markdown]


def _opened(forms: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """The forms that were called, with the arguments of each call."""
    return {name: calls for name, calls in forms.items() if calls}


def _reruns_on_dismiss(dialog: Block.Dialog) -> bool:
    """Streamlit sets a dialog's id only when it is opened with
    on_dismiss="rerun"."""
    return bool(dialog.id)


def _click(app: AppTest, key: str) -> AppTest:
    app.button(key=key).click()
    return app.run()


def test_the_view_starts_on_the_connections(saved):
    app = _run()

    assert not app.exception
    assert app.title[0].value == "Manage Connections & Profiles"
    assert app.segmented_control(key="settings_mode").value == "Connections"
    assert button(app, NEW_CONNECTION)
    assert not any(b.label == NEW_PROFILE for b in app.button)


def test_the_back_button_returns_to_the_chat(saved):
    app = _run()

    next(b for b in app.button if b.proto.help == "Back to Chat").click()
    app = app.run()

    assert not app.exception
    assert app.session_state["current_view"] == "chat"


def test_the_connections_are_listed_with_their_provider(saved):
    app = _run()

    assert not app.exception
    assert _items(app) == ["**Mine** (OpenAI)", "**Local** (Ollama (Local))"]
    for label in ("Mine", "Local"):
        assert app.button(key=f"edit_credential_btn_{label}")
        assert app.button(key=f"delete_credential_btn_{label}")


def test_without_connections_only_the_new_connection_button_is_shown(llm_files):
    app = _run()

    assert not app.exception
    assert not _items(app)
    assert button(app, NEW_CONNECTION)


def test_new_connection_opens_the_connection_form_in_a_dialog_that_reruns_on_dismiss(
    saved, forms
):
    app = _run()

    button(app, NEW_CONNECTION).click()
    app = app.run()

    assert not app.exception
    (dialog,) = dialogs(app)
    assert dialog.title == "Add New Connection"
    assert _reruns_on_dismiss(dialog)
    assert _opened(forms) == {"render_llm_credential_form": [{}]}


def test_editing_a_connection_opens_its_form_in_a_dialog_that_reruns_on_dismiss(
    saved, forms
):
    app = _click(_run(), "edit_credential_btn_Local")

    assert not app.exception
    (dialog,) = dialogs(app)
    assert dialog.title == "Edit Connection: Local"
    assert _reruns_on_dismiss(dialog)
    assert _opened(forms) == {
        "render_llm_credential_form": [{"existing_credential": LOCAL}]
    }


def test_deleting_a_connection_asks_to_confirm_its_deletion(saved, forms):
    app = _click(_run(), "delete_credential_btn_Mine")

    assert not app.exception
    assert _opened(forms) == {
        "render_delete_confirmation_llm_credential": [{"credential": CREDENTIAL}]
    }


def test_the_profiles_mode_lists_the_profiles_marking_the_incomplete_ones(saved):
    app = _run("LLM Profiles")

    assert not app.exception
    assert _items(app) == ["**Profile**", "**Profile Incomplete** (Incomplete)"]
    assert button(app, NEW_PROFILE)
    assert not any(b.label == NEW_CONNECTION for b in app.button)
    for label in ("Profile", "Profile Incomplete"):
        assert app.button(key=f"edit_profile_btn_{label}")
        assert app.button(key=f"delete_profile_btn_{label}")


def test_switching_the_mode_shows_the_profiles(saved):
    app = _run()

    app.segmented_control(key="settings_mode").set_value("LLM Profiles")
    app = app.run()

    assert not app.exception
    assert button(app, NEW_PROFILE)
    assert "**Profile**" in _items(app)


def test_without_profiles_only_the_new_profile_button_is_shown(llm_files):
    app = _run("LLM Profiles")

    assert not app.exception
    assert not _items(app)
    assert button(app, NEW_PROFILE)


def test_new_profile_opens_the_profile_form_in_a_dialog_that_reruns_on_dismiss(
    saved, forms
):
    app = _run("LLM Profiles")

    button(app, NEW_PROFILE).click()
    app = app.run()

    assert not app.exception
    (dialog,) = dialogs(app)
    assert dialog.title == "Add New LLM Profile"
    assert _reruns_on_dismiss(dialog)
    assert _opened(forms) == {"render_llm_profile_form": [{}]}


def test_editing_a_profile_opens_its_form_in_a_dialog_that_reruns_on_dismiss(
    saved, forms
):
    app = _click(_run("LLM Profiles"), "edit_profile_btn_Profile Incomplete")

    assert not app.exception
    (dialog,) = dialogs(app)
    assert dialog.title == "Edit LLM Profile: Profile Incomplete"
    assert _reruns_on_dismiss(dialog)
    assert _opened(forms) == {
        "render_llm_profile_form": [{"existing_profile": INCOMPLETE_PROFILE}]
    }


def test_deleting_a_profile_asks_to_confirm_its_deletion(saved, forms):
    app = _click(_run("LLM Profiles"), "delete_profile_btn_Profile")

    assert not app.exception
    assert _opened(forms) == {
        "render_delete_confirmation_llm_profile": [{"profile": PROFILE}]
    }
