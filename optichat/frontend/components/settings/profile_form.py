from typing import NamedTuple

import streamlit as st

from optichat.frontend.state import queue_success
from optichat.llm.catalog import fetch_agent_models, reasoning_efforts
from optichat.llm.credentials import get_llm_credentials
from optichat.llm.models import (
    AgentConfig,
    LLMCredential,
    ProfileConfig,
    ReasoningEffort,
)
from optichat.llm.profiles import (
    add_llm_profile,
    remove_llm_profile,
    update_llm_profile,
)
from optichat.llm.providers.base import ProviderVerificationError

AGENTS = {
    "root_agent": "Root Agent",
    "modeler_agent": "Modeler Agent",
    "illustrator_agent": "Illustrator Agent",
}

AGENT_HELP = {
    "root_agent": (
        "Chats with you: answers your questions about the model and its solutions, "
        "and asks the Modeler Agent for every change to the model."
    ),
    "modeler_agent": (
        "Changes the model when you ask what-if or why-not questions: writes the "
        "code, tries it and solves the new version. Choose a model that is good at "
        "writing code."
    ),
    "illustrator_agent": (
        "Reads the model, and its paper if you upload one, when you create a chat, "
        "and writes the title and the description of the model the other agents "
        "use. To upload PDF papers, choose a model that reads PDFs."
    ),
}


class _AgentSelection(NamedTuple):
    agent_label: str | None  # None when one selection is shared by every agent
    credential: LLMCredential | None
    model: str | None
    max_tokens: int | None = None
    reasoning_effort: ReasoningEffort | None = None


def _get_credential_index(
    credentials: list[LLMCredential], credential_label: str | None
) -> int | None:
    for i, c in enumerate(credentials):
        if c.label == credential_label:
            return i
    return None


def _model_options(credential: LLMCredential | None) -> list[str]:
    """The models `credential` offers the agents, warning in the form if none."""
    if not credential:
        return []
    try:
        models = fetch_agent_models(credential)
    except ProviderVerificationError as e:
        st.warning(f"No models to choose from for **{credential.label}**. {e}")
        return []
    if not models:
        st.warning(
            f"No models to choose from for **{credential.label}**. This connection "
            "has no chat models that support tool calling, which the agents need."
        )
    return models


def _index_of(models: list[str], model: str | None) -> int | None:
    return models.index(model) if model in models else None


def _infer_profile_mode(existing_profile: ProfileConfig | None) -> str:
    if existing_profile is None:
        return "Simple"
    agents = [getattr(existing_profile, key) for key in AGENTS]
    is_simple = all(
        a.credential_label == agents[0].credential_label
        and a.llm_model == agents[0].llm_model
        and a.max_tokens is None
        and a.reasoning_effort is None
        for a in agents
    )
    return "Simple" if is_simple else "Advanced"


def _render_connection_and_model_fields(
    agent_label: str | None, existing_agent: AgentConfig | None
) -> _AgentSelection:
    credentials = get_llm_credentials()
    initial_credential_idx = (
        _get_credential_index(credentials, existing_agent.credential_label)
        if existing_agent
        else None
    )

    if agent_label is None:
        credential_label = "Connection (Required)"
        credential_help = "Choose the connection the agents will use."
        credential_key = "simple_credential_selectbox"
        model_label = "Select LLM model for the agents (Required)"
        model_help = "Choose the LLM model for the agents."
        model_key = "simple_model_selectbox"
    else:
        credential_label = f"Connection for {agent_label} (Required)"
        credential_help = f"Choose the connection the {agent_label} will use."
        credential_key = f"{agent_label}_credential_selectbox"
        model_label = f"Select LLM model for {agent_label} (Required)"
        model_help = f"Choose the LLM model for the {agent_label}."
        model_key = f"{agent_label}_model_selectbox"

    selected_credential = st.selectbox(
        credential_label,
        options=credentials,
        format_func=lambda c: f"{c.label} ({c.provider})",
        index=initial_credential_idx,
        help=credential_help,
        key=credential_key,
    )

    models = _model_options(selected_credential)
    initial_model = (
        existing_agent.llm_model
        if existing_agent
        and selected_credential
        and selected_credential.label == existing_agent.credential_label
        else None
    )
    selected_model = st.selectbox(
        model_label,
        options=models,
        index=_index_of(models, initial_model),
        help=model_help,
        key=model_key,
    )

    return _AgentSelection(agent_label, selected_credential, selected_model)


def _render_simple_mode_fields(
    existing_profile: ProfileConfig | None,
) -> _AgentSelection:
    existing_agent = (
        existing_profile.root_agent
        if existing_profile is not None
        and _infer_profile_mode(existing_profile) == "Simple"
        else None
    )
    return _render_connection_and_model_fields(None, existing_agent)


def _render_advanced_mode_agent_fields(
    agent_label: str, existing_agent: AgentConfig | None
) -> _AgentSelection:
    selection = _render_connection_and_model_fields(agent_label, existing_agent)
    selected_reasoning_effort = _render_reasoning_effort_field(
        selection, existing_agent
    )
    selected_max_tokens = st.number_input(
        f"Set max tokens for {agent_label} (Optional)",
        min_value=1,
        value=existing_agent.max_tokens if existing_agent else None,
        step=1,
        help=f"Set the maximum number of tokens for the {agent_label}.",
        key=f"{agent_label}_max_tokens_input",
    )

    return selection._replace(
        max_tokens=selected_max_tokens,
        reasoning_effort=selected_reasoning_effort,
    )


def _render_reasoning_effort_field(
    selection: _AgentSelection, existing_agent: AgentConfig | None
) -> ReasoningEffort | None:
    if not selection.credential or not selection.model:
        return None
    levels = reasoning_efforts(selection.credential, selection.model)
    if not levels:
        return None
    options: list[ReasoningEffort | None] = [None, *levels]
    saved = existing_agent.reasoning_effort if existing_agent else None
    return st.selectbox(
        f"Set reasoning effort for {selection.agent_label} (Optional)",
        options=options,
        format_func=lambda effort: effort or "Default",
        index=options.index(saved) if saved in options else 0,
        help=(
            f"Ask the {selection.agent_label}'s model to reason before answering. "
        ),
        key=f"{selection.agent_label}_reasoning_effort_selectbox",
    )


def _render_advanced_mode_fields(
    existing_profile: ProfileConfig | None,
) -> dict[str, _AgentSelection]:
    columns = st.columns(len(AGENTS), gap="large")
    selections: dict[str, _AgentSelection] = {}

    for column, (key, agent_label) in zip(columns, AGENTS.items(), strict=True):
        existing_agent = getattr(existing_profile, key) if existing_profile else None
        with column:
            st.subheader(f'"{agent_label}" configuration', help=AGENT_HELP[key])
            selections[key] = _render_advanced_mode_agent_fields(
                agent_label, existing_agent
            )

    return selections


def _build_profile(
    profile_label: str, selections: dict[str, _AgentSelection]
) -> ProfileConfig | None:
    agents: dict[str, AgentConfig] = {}
    for key, selection in selections.items():
        if not selection.credential or not selection.model:
            for_agent = f" for {selection.agent_label}" if selection.agent_label else ""
            st.error(
                f"Please provide both the connection and model{for_agent} "
                "before saving."
            )
            return None
        agents[key] = AgentConfig(
            credential_label=selection.credential.label,
            llm_model=selection.model,
            max_tokens=selection.max_tokens,
            reasoning_effort=selection.reasoning_effort,
        )
    return ProfileConfig(label=profile_label, **agents)


def _save_profile_and_notify(
    existing_profile: ProfileConfig | None,
    new_profile: ProfileConfig,
) -> None:
    if existing_profile:
        update_llm_profile(existing_profile, new_profile)
        queue_success(
            f"LLM profile **{new_profile.label}** "
            f"(before **{existing_profile.label}**) updated successfully!"
        )
    else:
        add_llm_profile(new_profile)
        queue_success(f"LLM profile **{new_profile.label}** added successfully!")


def _handle_form_submission_llm_profile(
    selections: dict[str, _AgentSelection],
    existing_profile: ProfileConfig | None,
    profile_label: str,
) -> bool:
    if not profile_label:
        st.error("Please provide a label for your LLM profile before saving.")
        return False

    profile = _build_profile(profile_label, selections)
    if not profile:
        return False

    _save_profile_and_notify(existing_profile, profile)
    return True


def render_llm_profile_form(
    existing_profile: ProfileConfig | None = None,
) -> None:
    mode = st.segmented_control(
        "Select Mode",
        ["Simple", "Advanced"],
        default=_infer_profile_mode(existing_profile),
        key="profile_mode",
        required=True,
        width="stretch",
    )
    selections = (
        dict.fromkeys(AGENTS, _render_simple_mode_fields(existing_profile))
        if mode == "Simple"
        else _render_advanced_mode_fields(existing_profile)
    )

    with st.form("llm_profile_form", border=False):
        profile_label = st.text_input(
            "Profile Label (Required)",
            help="Provide a label for your LLM profile configuration.",
            value=existing_profile.label if existing_profile else "",
        )
        if st.form_submit_button("Save", type="primary", width="stretch"):
            if _handle_form_submission_llm_profile(
                selections, existing_profile, profile_label
            ):
                st.rerun()


@st.dialog("Confirm Deletion LLM Profile")
def render_delete_confirmation_llm_profile(profile: ProfileConfig) -> None:
    st.warning(
        f"Are you sure you want to delete **{profile.label}**? "
        "This action cannot be undone."
    )
    col_cancel, col_confirm = st.columns(2)

    with col_cancel:
        if st.button("Cancel", width="stretch"):
            st.rerun()

    with col_confirm:
        if st.button("Delete", type="primary", width="stretch"):
            remove_llm_profile(profile)
            queue_success(f"LLM profile **{profile.label}** deleted successfully!")
            st.rerun()
