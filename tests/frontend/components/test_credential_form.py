import pytest
from streamlit.testing.v1 import AppTest

from optichat.llm import credentials
from optichat.llm.credentials import get_llm_credentials
from optichat.llm.models import LLMCredential
from optichat.llm.providers.base import APIKeyRejectedError
from optichat.llm.providers.registry import get_available_provider_names
from optichat.llm.store import save_items
from tests.frontend.helpers import (
    CREDENTIAL,
    LOCAL,
    RERAN,
    click_counting_runs,
    dialogs,
    run_app,
    selectbox,
    successes,
    text_input,
)

LONG_KEY = LLMCredential(label="Long", provider="OpenAI", api_key="sk-0123456789abcdef")

PROVIDER = "LLM Provider (Required)"
API_KEY = "API Key (Required)"
LABEL = "Custom Label (Optional)"


@pytest.fixture(autouse=True)
def verified(monkeypatch, llm_files) -> list[LLMCredential]:
    """Connections are verified without reaching their provider, and all of them
    give an agent model; returns the connections verified."""
    calls: list[LLMCredential] = []

    def fetch(credential: LLMCredential) -> list[str]:
        calls.append(credential.model_copy())
        return ["gpt-4o"]

    monkeypatch.setattr(credentials, "fetch_agent_models", fetch)
    return calls


def _form_app():
    import streamlit as st

    from optichat.frontend.components.settings.credential_form import (
        render_llm_credential_form,
    )
    from optichat.frontend.state import state
    from tests.frontend.helpers import count_run

    state.initialize()
    count_run()
    render_llm_credential_form(st.session_state.get("existing_credential"))


def _delete_app():
    import streamlit as st

    from optichat.frontend.components.settings.credential_form import (
        render_delete_confirmation_llm_credential,
    )
    from optichat.frontend.state import state
    from tests.frontend.helpers import count_run

    state.initialize()
    count_run()
    render_delete_confirmation_llm_credential(st.session_state["credential"])


def _run_form(existing_credential: LLMCredential | None = None) -> AppTest:
    return run_app(_form_app, existing_credential=existing_credential)


def _has_field(app: AppTest, label: str) -> bool:
    return any(t.label == label for t in app.text_input)


def _choose(app: AppTest, provider: str) -> AppTest:
    selectbox(app, PROVIDER).select(provider)
    return app.run()


def test_a_new_connection_starts_with_no_provider_and_no_api_key_field():
    app = _run_form()

    assert not app.exception
    assert "Choose your LLM provider" in app.info[0].value
    provider = selectbox(app, PROVIDER)
    assert provider.options == get_available_provider_names()
    assert provider.value is None
    assert not provider.disabled
    assert not _has_field(app, API_KEY)
    assert text_input(app, LABEL).value == ""


def test_choosing_a_provider_that_needs_a_key_shows_an_empty_api_key_field():
    app = _choose(_run_form(), "OpenAI")

    assert not app.exception
    api_key = text_input(app, API_KEY)
    assert api_key.value == ""
    assert not api_key.disabled
    assert not app.caption


def test_choosing_a_provider_without_a_key_says_no_key_is_needed():
    app = _choose(_run_form(), "Ollama (Local)")

    assert not app.exception
    assert not _has_field(app, API_KEY)
    assert [c.value for c in app.caption] == ["No API key needed."]


def test_saving_without_a_provider_asks_for_it(verified):
    app, runs = click_counting_runs(_run_form(), "Save")

    assert not app.exception
    assert [e.value for e in app.error] == [
        "Please choose the LLM provider before saving."
    ]
    assert runs == 1
    assert verified == []
    assert get_llm_credentials() == []
    assert successes(app) == []


@pytest.mark.parametrize("api_key", ["", "   "])
def test_saving_without_an_api_key_asks_for_it(verified, api_key):
    app = _choose(_run_form(), "OpenAI")

    text_input(app, API_KEY).input(api_key)
    app, runs = click_counting_runs(app, "Save")

    assert not app.exception
    assert [e.value for e in app.error] == [
        "Please provide the API key for OpenAI before saving."
    ]
    assert runs == 1
    assert verified == []
    assert get_llm_credentials() == []


def test_saving_a_new_connection_trims_its_key_and_shows_the_label_it_was_saved_with(
    verified,
):
    app = _choose(_run_form(), "OpenAI")

    text_input(app, API_KEY).input("  sk-new  ")
    text_input(app, LABEL).input("  Work  ")
    app, runs = click_counting_runs(app, "Save")

    assert not app.exception
    assert not app.error
    assert [(c.provider, c.api_key) for c in verified] == [("OpenAI", "sk-new")]
    assert get_llm_credentials() == [
        LLMCredential(label="Work", provider="OpenAI", api_key="sk-new")
    ]
    assert successes(app) == ["Connection **Work** added successfully!"]
    assert runs == RERAN


@pytest.mark.parametrize("label", ["", "   "])
def test_a_new_connection_without_a_label_is_named_after_its_provider(label):
    app = _choose(_run_form(), "OpenAI")

    text_input(app, API_KEY).input("sk-new")
    text_input(app, LABEL).input(label)
    app, _ = click_counting_runs(app, "Save")

    assert not app.exception
    assert [c.label for c in get_llm_credentials()] == ["OpenAI"]
    assert successes(app) == ["Connection **OpenAI** added successfully!"]


def test_a_new_connection_to_a_provider_without_a_key_is_saved_without_one():
    app = _choose(_run_form(), "Ollama (Local)")

    app, runs = click_counting_runs(app, "Save")

    assert not app.exception
    assert get_llm_credentials() == [
        LLMCredential(label="Ollama (Local)", provider="Ollama (Local)", api_key=None)
    ]
    assert runs == RERAN


def test_a_connection_that_fails_verification_is_not_saved(monkeypatch):
    def reject(credential: LLMCredential) -> list[str]:
        raise APIKeyRejectedError("OpenAI rejected the API key.")

    monkeypatch.setattr(credentials, "fetch_agent_models", reject)
    app = _choose(_run_form(), "OpenAI")

    text_input(app, API_KEY).input("sk-bad")
    app, runs = click_counting_runs(app, "Save")

    assert not app.exception
    assert [e.value for e in app.error] == [
        "The connection was not saved. OpenAI rejected the API key."
    ]
    assert runs == 1
    assert get_llm_credentials() == []
    assert successes(app) == []


def test_editing_a_connection_only_lets_its_label_change():
    app = _run_form(CREDENTIAL)

    assert not app.exception
    assert "not its provider or API key" in app.info[0].value
    provider = selectbox(app, PROVIDER)
    assert provider.value == "OpenAI"
    assert provider.disabled
    api_key = text_input(app, API_KEY)
    assert api_key.disabled
    label = text_input(app, LABEL)
    assert label.value == "Mine"
    assert not label.disabled


@pytest.mark.parametrize(
    ("credential", "shown"),
    [(LONG_KEY, "sk-01...bcdef"), (CREDENTIAL, "sk-good")],
    ids=["long key", "short key"],
)
def test_editing_a_connection_masks_its_api_key_unless_it_is_short(credential, shown):
    app = _run_form(credential)

    assert not app.exception
    assert text_input(app, API_KEY).value == shown


def test_editing_a_connection_whose_provider_is_no_longer_offered_shows_no_provider():
    app = _run_form(LLMCredential(label="Old", provider="Google Gemini", api_key="k"))

    assert not app.exception
    assert selectbox(app, PROVIDER).value is None
    assert not _has_field(app, API_KEY)
    assert not app.caption
    assert text_input(app, LABEL).value == "Old"


def test_saving_an_edited_connection_whose_provider_is_no_longer_offered_renames_it(
    verified,
):
    old = LLMCredential(label="Old", provider="Google Gemini", api_key="k")
    save_items(credentials.CREDENTIALS_FILE, "credentials", [old.model_dump()])
    app = _run_form(old)

    text_input(app, LABEL).input("Renamed")
    app, runs = click_counting_runs(app, "Save")

    assert not app.exception
    assert not app.error
    assert get_llm_credentials() == [old.model_copy(update={"label": "Renamed"})]
    assert verified == []
    assert successes(app) == [
        "Connection **Renamed** (before **Old**) updated successfully!"
    ]
    assert runs == RERAN


def test_saving_an_edited_connection_renames_it_keeping_its_key_unverified(verified):
    # A long key, so the field shows it masked and saving it would change the key.
    save_items(credentials.CREDENTIALS_FILE, "credentials", [LONG_KEY.model_dump()])
    app = _run_form(LONG_KEY)

    text_input(app, LABEL).input("Work")
    app, runs = click_counting_runs(app, "Save")

    assert not app.exception
    assert not app.error
    assert get_llm_credentials() == [LONG_KEY.model_copy(update={"label": "Work"})]
    assert verified == []
    assert successes(app) == [
        "Connection **Work** (before **Long**) updated successfully!"
    ]
    assert runs == RERAN


def test_renaming_a_connection_to_a_label_in_use_shows_the_label_it_was_saved_with(
    saved,
):
    app = _run_form(CREDENTIAL)

    text_input(app, LABEL).input("Local")
    app, runs = click_counting_runs(app, "Save")

    assert not app.exception
    assert not app.error
    assert get_llm_credentials() == [
        CREDENTIAL.model_copy(update={"label": "Local (2)"}),
        LOCAL,
    ]
    assert successes(app) == [
        "Connection **Local (2)** (before **Mine**) updated successfully!"
    ]
    assert runs == RERAN


def test_renaming_a_connection_that_no_longer_exists_says_so():
    app = _run_form(CREDENTIAL)

    text_input(app, LABEL).input("Work")
    app, runs = click_counting_runs(app, "Save")

    assert not app.exception
    assert [e.value for e in app.error] == ["Connection **Mine** no longer exists."]
    assert get_llm_credentials() == []
    assert successes(app) == []
    assert runs == 1


def _run_delete(credential: LLMCredential) -> AppTest:
    return run_app(_delete_app, credential=credential)


def test_deleting_a_connection_lists_the_profiles_using_it(saved):
    app = _run_delete(CREDENTIAL)

    assert not app.exception
    (dialog,) = dialogs(app)
    assert dialog.title == "Confirm Deletion Connection"
    assert [w.value for w in app.warning] == [
        "Are you sure you want to delete **Mine**? This action cannot be undone."
    ]
    assert [m.value for m in app.markdown] == [
        "The following LLM profiles are using this connection and "
        "will be affected by this deletion:",
        "- **Profile**",
        "- **Profile Incomplete**",
    ]


def test_deleting_a_connection_that_no_profile_uses_says_so(saved):
    app = _run_delete(LOCAL)

    assert not app.exception
    assert [m.value for m in app.markdown] == [
        "No LLM profiles are currently using this connection."
    ]


def test_cancelling_the_deletion_keeps_the_connection(saved):
    app, runs = click_counting_runs(_run_delete(CREDENTIAL), "Cancel")

    assert not app.exception
    assert get_llm_credentials() == [CREDENTIAL, LOCAL]
    assert successes(app) == []
    assert runs == RERAN


def test_confirming_the_deletion_deletes_the_connection(saved):
    app, runs = click_counting_runs(_run_delete(CREDENTIAL), "Delete")

    assert not app.exception
    assert get_llm_credentials() == [LOCAL]
    assert successes(app) == ["Connection **Mine** deleted successfully!"]
    assert runs == RERAN


def test_deleting_a_connection_that_no_longer_exists_says_so():
    app, runs = click_counting_runs(_run_delete(CREDENTIAL), "Delete")

    assert not app.exception
    assert [e.value for e in app.error] == ["Connection **Mine** no longer exists."]
    assert get_llm_credentials() == []
    assert successes(app) == []
    assert runs == 1
