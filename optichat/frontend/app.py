import streamlit as st

from optichat.frontend.components.chat import render_chat_view
from optichat.frontend.components.settings.credential_form import (
    render_llm_credential_form,
)
from optichat.frontend.components.settings.profile_form import render_llm_profile_form
from optichat.frontend.components.settings.settings_view import render_settings_view
from optichat.frontend.components.sidebar import render_sidebar
from optichat.frontend.state import (
    configure_page,
    main_view_container,
    show_feedback,
    state,
)
from optichat.llm.credentials import get_llm_credentials
from optichat.llm.profiles import get_llm_profiles


def _settings_files_are_readable() -> bool:
    try:
        get_llm_credentials()
        get_llm_profiles()
    except ValueError as e:
        st.error(
            f"Couldn't load your saved settings: {e}. "
            "Fix that file or move it elsewhere, then reload the page."
        )
        return False
    return True


def run_interface() -> None:
    configure_page()
    if not _settings_files_are_readable():
        return
    show_feedback("page")

    if state.current_view == "settings":
        with main_view_container("settings"):
            render_settings_view()
    else:
        with st.sidebar:
            render_sidebar()
        render_chat_view()

    if not get_llm_credentials():
        st.dialog(title="Add your first connection", dismissible=False)(
            render_llm_credential_form
        )()
    elif not get_llm_profiles():
        st.dialog(
            title="Configure your first LLM profile",
            width="large",
            dismissible=False,
        )(render_llm_profile_form)()


if __name__ == "__main__":
    run_interface()
