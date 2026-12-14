from functools import partial

import streamlit as st
from streamlit.runtime.uploaded_file_manager import UploadedFile

from optichat.frontend.api import BackendError, create_chat, send_message
from optichat.frontend.state import (
    ChatInfo,
    ChatMessage,
    PendingChat,
    PendingPrompt,
    main_view_container,
    queue_feedback,
    show_feedback,
    state,
)
from optichat.llm.models import ProfileConfig
from optichat.modeling.core.solvers import Solver

# The browser takes the focus away from the chat input while it is disabled waiting
# for a response, and does not give it back when it is enabled again. This script,
# rendered once after the response, waits for the input to be enabled and focuses
# it, unless the user put the focus somewhere else in the meantime.
# `stChatInputTextArea` is the test id Streamlit gives the textarea of st.chat_input.
_REFOCUS_CHAT_INPUT_SCRIPT = """<script>
(() => {
  const deadline = Date.now() + 2000;
  const refocus = () => {
    const input = document.querySelector('[data-testid="stChatInputTextArea"]');
    if (input && !input.disabled) {
      const active = document.activeElement;
      if (active === null || active === document.body) input.focus();
    } else if (Date.now() < deadline) {
      setTimeout(refocus, 50);
    }
  };
  refocus();
})();
</script>"""


def require_profile_and_solver() -> tuple[ProfileConfig, Solver] | None:
    profile, solver = state.selected_profile, state.selected_solver
    if profile is None:
        st.error("Please select an LLM profile in the sidebar first.")
    if solver is None:
        st.error("Please select a solver in the sidebar first.")
    if profile is None or solver is None:
        return None
    return profile, solver


def _queue_chat_creation(
    model_file: UploadedFile | None,
    data_files: list[UploadedFile] | None,
    model_paper: UploadedFile | None,
    profile: ProfileConfig,
    solver: Solver,
    chat_name: str,
) -> bool:
    if model_file is None:
        st.error("Please upload a .py model file.")
        return False

    state.pending_chat = PendingChat(
        model_file=model_file,
        data_files=data_files,
        model_paper=model_paper,
        profile_label=profile.label,
        solver=solver,
        chat_name=chat_name.strip(),
        locale=st.context.locale,
    )
    return True


def _create_pending_chat(pending: PendingChat) -> None:
    st.subheader(pending["chat_name"] or "New chat")

    try:
        with st.chat_message("assistant"):
            with st.spinner(
                "Loading the model and describing it, this may take a while..."
            ):
                state.current_chat = create_chat(**pending)
    except BackendError as e:
        queue_feedback(partial(st.error, f"Failed to create chat: {e}"), "chat")
    finally:
        state.pending_chat = None
        state.refocus_chat_input = True
    st.rerun()


@st.dialog("Create New Chat", width="medium")
def render_create_chat_dialog(profile: ProfileConfig, solver: Solver) -> None:
    with st.form("create_chat_dialog_form", border=False):
        model_file = st.file_uploader(
            "Model file (.py) (Required)",
            type=["py"],
            help="A Pyomo, GAMSPy or AMPL (amplpy) model. The modeling language "
            "is detected automatically.",
        )
        data_files = st.file_uploader(
            "Data files (Optional)",
            accept_multiple_files=True,
            help="Files the model reads, in any format. They are placed next to the "
            "model file, so open them with a relative path (e.g. "
            '`open("my_data.json")`).',
        )
        chat_name = st.text_input(
            "Chat name (Optional)",
            help="Leave empty to name the chat after the problem the model solves.",
        )
        model_paper = st.file_uploader(
            "Model paper (Optional)",
            type=["pdf", "md", "txt"],
            help="Upload a file describing your model. "
            "This can help the LLM understand your model better.",
        )
        submitted = st.form_submit_button("Create", type="primary", width="stretch")

    if submitted:
        if _queue_chat_creation(
            model_file=model_file,
            data_files=data_files,
            model_paper=model_paper,
            profile=profile,
            solver=solver,
            chat_name=chat_name,
        ):
            st.rerun()


def _render_empty_chat_placeholder() -> None:
    st.markdown("# No active conversation")
    st.write(":gray[Start a new chat to begin analyzing an optimization model.]")
    show_feedback("chat")
    if st.button("New Chat", icon=":material/add:", type="primary"):
        if selection := require_profile_and_solver():
            render_create_chat_dialog(*selection)


def _render_chat_message(message: ChatMessage) -> None:
    with st.chat_message(message["role"]):
        thought = message.get("thought")
        if thought:
            with st.expander(":gray[Thoughts...]", expanded=False):
                st.markdown(thought)
        st.markdown(message["content"])


def _send_pending_prompt(chat: ChatInfo, pending: PendingPrompt) -> None:
    with st.chat_message("user"):
        st.markdown(pending["message"])

    try:
        with st.chat_message("assistant"):
            with st.spinner("Analyzing your query, this may take a while..."):
                state.current_chat = send_message(chat_id=chat["id"], **pending)
    except BackendError as e:
        queue_feedback(partial(st.error, f"Failed to send message: {e}"), "chat")
    finally:
        state.pending_prompt = None
        state.refocus_chat_input = True
    st.rerun()


def _refocus_chat_input() -> None:
    if state.refocus_chat_input:
        st.html(_REFOCUS_CHAT_INPUT_SCRIPT, unsafe_allow_javascript=True)
        state.refocus_chat_input = False


def _render_active_chat(chat: ChatInfo, prompt: str | None) -> None:
    st.subheader(chat["name"])
    for msg in chat.get("messages", []):
        _render_chat_message(msg)

    show_feedback("chat")

    if state.pending_prompt is not None:
        _send_pending_prompt(chat, state.pending_prompt)
    elif prompt and (selection := require_profile_and_solver()):
        profile, solver = selection
        state.pending_prompt = PendingPrompt(
            message=prompt, profile_label=profile.label, solver=solver
        )
        st.rerun()


def _render_chat_input() -> str | None:
    return st.chat_input(
        "Waiting for the response..."
        if state.is_waiting_response
        else "Enter your query here...",
        disabled=state.is_waiting_response,
    )


def render_chat_view() -> None:
    if state.pending_chat is not None:
        _render_chat_input()
        with main_view_container("pending_chat"):
            _create_pending_chat(state.pending_chat)
    elif (chat := state.current_chat) is not None:
        prompt = _render_chat_input()
        with main_view_container(f"chat_{chat['id']}"):
            _render_active_chat(chat, prompt)
            _refocus_chat_input()
    else:
        state.refocus_chat_input = False
        with main_view_container("no_chat"):
            _render_empty_chat_placeholder()
