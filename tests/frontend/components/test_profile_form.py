from collections.abc import Iterator

import pytest
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.element_tree import ButtonGroup, NumberInput

from optichat.llm import catalog as llm_catalog
from optichat.llm.models import AgentConfig, ProfileConfig
from optichat.llm.profiles import get_llm_profiles
from optichat.llm.providers.base import ProviderModel, ProviderUnavailableError
from optichat.llm.providers.litellm_map import litellm_reasoning_efforts
from tests.frontend.helpers import (
    AGENT,
    CREDENTIAL,
    INCOMPLETE_PROFILE,
    LOCAL,
    PROFILE,
    RERAN,
    click_counting_runs,
    dialogs,
    run_app,
    selectbox,
    successes,
    text_input,
)

AGENTS = ("Root Agent", "Modeler Agent", "Illustrator Agent")
AGENT_KEYS = ("root_agent", "modeler_agent", "illustrator_agent")

CONNECTION = "Connection (Required)"
MODEL = "Select LLM model for the agents (Required)"
LABEL = "Profile Label (Required)"


def _connection(agent: str) -> str:
    return f"Connection for {agent} (Required)"


def _model(agent: str) -> str:
    return f"Select LLM model for {agent} (Required)"


def _max_tokens(agent: str) -> str:
    return f"Set max tokens for {agent} (Optional)"


def _reasoning(agent: str) -> str:
    return f"Set reasoning effort for {agent} (Optional)"


def _profile(label: str = "Profile", **agents: AgentConfig) -> ProfileConfig:
    """A profile whose agents are AGENT unless given by their key."""
    return ProfileConfig(label=label, **{key: AGENT for key in AGENT_KEYS} | agents)


@pytest.fixture(autouse=True)
def catalog(monkeypatch, saved) -> Iterator[dict[str, list[str] | Exception]]:
    """The models each saved connection offers the agents, by connection label,
    without reaching its provider; an exception given instead is raised.

    Each model accepts tools and the reasoning efforts LiteLLM's map knows for it,
    as the provider listing would say."""
    models: dict[str, list[str] | Exception] = {
        "Mine": ["gpt-4o", "gpt-4o-mini"],
        "Local": ["llama3"],
    }
    labels = {CREDENTIAL.provider: "Mine", LOCAL.provider: "Local"}

    def fetch(provider: str, api_key: str | None) -> list[ProviderModel]:
        offered = models[labels[provider]]
        if isinstance(offered, Exception):
            raise offered
        return [
            ProviderModel(model, True, litellm_reasoning_efforts(model))
            for model in offered
        ]

    monkeypatch.setattr(llm_catalog, "fetch_provider_models", fetch)
    llm_catalog._cached_models.cache_clear()
    yield models
    llm_catalog._cached_models.cache_clear()


def _form_app():
    import streamlit as st

    from optichat.frontend.components.settings.profile_form import (
        render_llm_profile_form,
    )
    from optichat.frontend.state import state
    from tests.frontend.helpers import count_run

    state.initialize()
    count_run()
    render_llm_profile_form(st.session_state.get("existing_profile"))


def _closable_form_app():
    import streamlit as st

    from optichat.frontend.components.settings.profile_form import (
        render_llm_profile_form,
    )
    from optichat.frontend.state import state

    state.initialize()
    if st.session_state["form_open"]:
        render_llm_profile_form(st.session_state["existing_profile"])


def _delete_app():
    import streamlit as st

    from optichat.frontend.components.settings.profile_form import (
        render_delete_confirmation_llm_profile,
    )
    from optichat.frontend.state import state
    from tests.frontend.helpers import count_run

    state.initialize()
    count_run()
    render_delete_confirmation_llm_profile(st.session_state["profile"])


def _run_form(existing_profile: ProfileConfig | None = None) -> AppTest:
    return run_app(_form_app, existing_profile=existing_profile)


def _mode(app: AppTest) -> ButtonGroup:
    (mode,) = app.segmented_control
    return mode


def _number(app: AppTest, label: str) -> NumberInput:
    return next(n for n in app.number_input if n.label == label)


def _switch(app: AppTest, mode: str) -> AppTest:
    _mode(app).set_value(mode)
    return app.run()


def _choose(app: AppTest, label: str, value: object) -> AppTest:
    selectbox(app, label).select(value)
    return app.run()


def test_a_new_profile_starts_in_simple_mode_with_nothing_chosen():
    app = _run_form()

    assert not app.exception
    assert _mode(app).value == "Simple"
    connection = selectbox(app, CONNECTION)
    assert connection.options == ["Mine (OpenAI)", "Local (Ollama (Local))"]
    assert connection.value is None
    model = selectbox(app, MODEL)
    assert model.options == []
    assert model.value is None
    assert not app.number_input
    assert text_input(app, LABEL).value == ""


def test_choosing_a_connection_offers_its_models_without_choosing_one():
    app = _choose(_run_form(), CONNECTION, LOCAL)

    assert not app.exception
    assert not app.warning
    model = selectbox(app, MODEL)
    assert model.options == ["llama3"]
    assert model.value is None


def test_a_connection_that_fails_verification_offers_no_models(catalog):
    catalog["Mine"] = ProviderUnavailableError("OpenAI could not be reached.")

    app = _choose(_run_form(), CONNECTION, CREDENTIAL)

    assert not app.exception
    assert [w.value for w in app.warning] == [
        "No models to choose from for **Mine**. OpenAI could not be reached."
    ]
    assert selectbox(app, MODEL).options == []


def test_a_connection_without_tool_calling_models_says_why_none_are_offered(catalog):
    catalog["Local"] = []

    app = _choose(_run_form(), CONNECTION, LOCAL)

    assert not app.exception
    assert [w.value for w in app.warning] == [
        "No models to choose from for **Local**. This connection has no chat models "
        "that support tool calling, which the agents need."
    ]
    assert selectbox(app, MODEL).options == []


def test_the_advanced_mode_tells_what_each_agent_does_next_to_its_name():
    app = _switch(_run_form(), "Advanced")

    assert not app.exception
    assert [s.proto.help for s in app.subheader] == [
        "Chats with you: answers your questions about the model and its solutions, "
        "and asks the Modeler Agent for every change to the model.",
        "Changes the model when you ask what-if or why-not questions: writes the "
        "code, tries it and solves the new version. Choose a model that is good at "
        "writing code.",
        "Reads the model, and its paper if you upload one, when you create a chat, "
        "and writes the title and the description of the model the other agents "
        "use. To upload PDF papers, choose a model that reads PDFs.",
    ]


def test_the_advanced_mode_shows_the_fields_of_each_agent_empty():
    app = _switch(_run_form(), "Advanced")

    assert not app.exception
    assert [[s.value for s in column.subheader] for column in app.columns] == [
        ['"Root Agent" configuration'],
        ['"Modeler Agent" configuration'],
        ['"Illustrator Agent" configuration'],
    ]
    assert [s.label for s in app.selectbox] == [
        label for agent in AGENTS for label in (_connection(agent), _model(agent))
    ]
    assert all(s.value is None for s in app.selectbox)
    assert [n.label for n in app.number_input] == [
        _max_tokens(agent) for agent in AGENTS
    ]
    assert all(n.value is None for n in app.number_input)


def test_editing_a_profile_whose_agents_share_a_model_opens_it_in_simple_mode():
    app = _run_form(PROFILE)

    assert not app.exception
    assert _mode(app).value == "Simple"
    assert selectbox(app, CONNECTION).value == CREDENTIAL
    model = selectbox(app, MODEL)
    assert model.options == ["gpt-4o", "gpt-4o-mini"]
    assert model.value == "gpt-4o"
    assert text_input(app, LABEL).value == "Profile"


@pytest.mark.parametrize(
    "agent",
    [
        AGENT.model_copy(update={"credential_label": "Local"}),
        AGENT.model_copy(update={"llm_model": "gpt-4o-mini"}),
        AGENT.model_copy(update={"max_tokens": 100}),
        AGENT.model_copy(update={"reasoning_effort": "medium"}),
    ],
    ids=[
        "another connection",
        "another model",
        "max tokens",
        "a reasoning effort",
    ],
)
def test_editing_a_profile_with_an_agent_set_apart_opens_it_in_advanced_mode(agent):
    app = _run_form(_profile(modeler_agent=agent))

    assert not app.exception
    assert _mode(app).value == "Advanced"


def test_editing_a_profile_in_advanced_mode_shows_the_settings_of_each_agent(catalog):
    catalog["Mine"] = ["gpt-4o", "gpt-4o-mini", "gpt-5"]
    profile = _profile(
        root_agent=AgentConfig(
            credential_label="Mine",
            llm_model="gpt-5",
            max_tokens=500,
            reasoning_effort="high",
        ),
        illustrator_agent=AgentConfig(credential_label="Local", llm_model="llama3"),
    )

    app = _run_form(profile)

    assert not app.exception
    assert [
        (
            selectbox(app, _connection(agent)).value,
            selectbox(app, _model(agent)).value,
            _number(app, _max_tokens(agent)).value,
        )
        for agent in AGENTS
    ] == [
        (CREDENTIAL, "gpt-5", 500),
        (CREDENTIAL, "gpt-4o", None),
        (LOCAL, "llama3", None),
    ]

    assert _reasoning_selectboxes(app) == [_reasoning("Root Agent")]
    assert selectbox(app, _reasoning("Root Agent")).value == "high"


def _reasoning_selectboxes(app: AppTest) -> list[str]:
    return [s.label for s in app.selectbox if s.label.startswith("Set reasoning")]


def test_the_reasoning_effort_is_offered_only_with_the_levels_the_model_accepts(
    catalog,
):
    catalog["Mine"] = ["gpt-4o", "gpt-5", "o3-mini"]
    app = _choose(_switch(_run_form(), "Advanced"), _connection("Root Agent"), LOCAL)
    app = _choose(app, _model("Root Agent"), "llama3")
    assert _reasoning_selectboxes(app) == []

    app = _choose(app, _connection("Root Agent"), CREDENTIAL)
    app = _choose(app, _model("Root Agent"), "gpt-4o")
    assert not app.exception
    assert _reasoning_selectboxes(app) == []

    app = _choose(app, _model("Root Agent"), "gpt-5")
    assert not app.exception
    assert _reasoning_selectboxes(app) == [_reasoning("Root Agent")]
    reasoning = selectbox(app, _reasoning("Root Agent"))
    assert reasoning.options == ["Default", "minimal", "low", "medium", "high"]
    assert reasoning.value is None

    app = _choose(app, _model("Root Agent"), "o3-mini")
    assert not app.exception
    assert selectbox(app, _reasoning("Root Agent")).options == [
        "Default",
        "low",
        "medium",
        "high",
    ]


def test_the_simple_mode_never_offers_a_reasoning_effort(catalog):
    catalog["Mine"] = ["gpt-5"]
    app = _choose(_run_form(), CONNECTION, CREDENTIAL)
    app = _choose(app, MODEL, "gpt-5")

    assert not app.exception
    assert _reasoning_selectboxes(app) == []


def test_a_saved_effort_the_newly_chosen_model_does_not_accept_falls_back_to_default(
    catalog,
):
    catalog["Mine"] = ["gpt-4o", "gpt-5", "o3-mini"]
    minimal = AGENT.model_copy(
        update={"llm_model": "gpt-5", "reasoning_effort": "minimal"}
    )
    app = _run_form(_profile(root_agent=minimal))
    assert selectbox(app, _reasoning("Root Agent")).value == "minimal"

    app = _choose(app, _model("Root Agent"), "o3-mini")
    app, runs = click_counting_runs(app, "Save")

    assert not app.exception
    assert not app.error
    assert get_llm_profiles()[0] == _profile(
        root_agent=AGENT.model_copy(update={"llm_model": "o3-mini"})
    )
    assert runs == RERAN


def test_a_saved_effort_a_profile_model_does_not_accept_is_shown_as_default(catalog):
    catalog["Mine"] = ["gpt-4o", "o3-mini"]
    minimal = AGENT.model_copy(
        update={"llm_model": "o3-mini", "reasoning_effort": "minimal"}
    )

    app = _run_form(_profile(root_agent=minimal))

    assert not app.exception
    assert selectbox(app, _reasoning("Root Agent")).value is None


def test_an_agent_whose_model_no_longer_reasons_is_saved_without_an_effort(catalog):
    catalog["Mine"] = ["gpt-4o", "gpt-5"]
    high = AGENT.model_copy(update={"llm_model": "gpt-5", "reasoning_effort": "high"})
    app = _run_form(_profile(root_agent=high))

    app = _choose(app, _model("Root Agent"), "gpt-4o")
    assert _reasoning_selectboxes(app) == []
    app, runs = click_counting_runs(app, "Save")

    assert not app.exception
    assert not app.error
    assert get_llm_profiles() == [_profile(), INCOMPLETE_PROFILE]
    assert successes(app) == [
        "LLM profile **Profile** (before **Profile**) updated successfully!"
    ]
    assert runs == RERAN


def test_in_advanced_mode_only_the_agent_whose_connection_fails_warns(catalog):
    catalog["Local"] = ProviderUnavailableError("Ollama could not be reached.")
    local = AgentConfig(credential_label="Local", llm_model="llama3")

    app = _run_form(_profile(illustrator_agent=local))

    assert not app.exception
    assert [[w.value for w in column.warning] for column in app.columns] == [
        [],
        [],
        ["No models to choose from for **Local**. Ollama could not be reached."],
    ]
    assert selectbox(app, _model("Illustrator Agent")).options == []
    assert selectbox(app, _model("Modeler Agent")).options == [
        "gpt-4o",
        "gpt-4o-mini",
    ]


def test_editing_a_profile_with_an_agent_without_a_connection_leaves_it_empty():
    app = _run_form(INCOMPLETE_PROFILE)

    assert not app.exception
    assert _mode(app).value == "Advanced"
    assert selectbox(app, _connection("Root Agent")).value is None
    assert selectbox(app, _model("Root Agent")).value is None
    assert selectbox(app, _connection("Modeler Agent")).value == CREDENTIAL
    assert selectbox(app, _model("Modeler Agent")).value == "gpt-4o"


def test_editing_a_profile_whose_connection_was_deleted_shows_no_connection_or_model():
    # Deleting a connection empties the agents that used it.
    deleted = AgentConfig(credential_label="", llm_model="")

    app = _run_form(_profile(**dict.fromkeys(AGENT_KEYS, deleted)))

    assert not app.exception
    assert _mode(app).value == "Simple"
    assert selectbox(app, CONNECTION).value is None
    model = selectbox(app, MODEL)
    assert model.options == []
    assert model.value is None


def test_editing_a_profile_whose_model_is_no_longer_offered_shows_no_model():
    retired = AGENT.model_copy(update={"llm_model": "gpt-3.5-turbo"})

    app = _run_form(_profile(**dict.fromkeys(AGENT_KEYS, retired)))

    assert not app.exception
    assert selectbox(app, CONNECTION).value == CREDENTIAL
    model = selectbox(app, MODEL)
    assert model.options == ["gpt-4o", "gpt-4o-mini"]
    assert model.value is None


def test_switching_an_edited_profile_to_another_connection_does_not_choose_its_model(
    catalog,
):
    catalog["Local"] = ["llama3", "gpt-4o"]
    app = _choose(_run_form(PROFILE), MODEL, "gpt-4o-mini")

    app = _choose(app, CONNECTION, LOCAL)

    assert not app.exception
    model = selectbox(app, MODEL)
    assert model.options == ["llama3", "gpt-4o"]
    assert model.value is None


def test_switching_a_simple_profile_to_advanced_mode_shows_its_model_for_every_agent():
    app = _switch(_run_form(PROFILE), "Advanced")

    assert not app.exception
    for agent in AGENTS:
        assert selectbox(app, _connection(agent)).value == CREDENTIAL
        assert selectbox(app, _model(agent)).value == "gpt-4o"
        assert _number(app, _max_tokens(agent)).value is None


def test_switching_an_advanced_profile_to_simple_mode_chooses_nothing():
    local = AgentConfig(credential_label="Local", llm_model="llama3")

    app = _switch(_run_form(_profile(modeler_agent=local)), "Simple")

    assert not app.exception
    assert selectbox(app, CONNECTION).value is None
    assert selectbox(app, MODEL).value is None
    assert text_input(app, LABEL).value == "Profile"


def test_reopening_a_closed_form_forgets_what_was_changed_in_it():
    app = run_app(_closable_form_app, form_open=True, existing_profile=PROFILE)
    app = _choose(_switch(app, "Advanced"), _model("Root Agent"), "gpt-4o-mini")

    app.session_state["form_open"] = False
    app = app.run()
    app.session_state["form_open"] = True
    app = app.run()

    assert not app.exception
    assert _mode(app).value == "Simple"
    assert selectbox(app, MODEL).value == "gpt-4o"
    app = _switch(app, "Advanced")
    assert selectbox(app, _model("Root Agent")).value == "gpt-4o"


def test_saving_without_a_label_asks_for_it():
    app = _choose(_run_form(), CONNECTION, CREDENTIAL)
    app = _choose(app, MODEL, "gpt-4o")

    app, runs = click_counting_runs(app, "Save")

    assert not app.exception
    assert [e.value for e in app.error] == [
        "Please provide a label for your LLM profile before saving."
    ]
    assert runs == 1
    assert get_llm_profiles() == [PROFILE, INCOMPLETE_PROFILE]
    assert successes(app) == []


@pytest.mark.parametrize("choose_connection", [False, True], ids=["none", "no model"])
def test_saving_in_simple_mode_without_a_connection_and_model_asks_for_them(
    choose_connection,
):
    app = _run_form()
    if choose_connection:
        app = _choose(app, CONNECTION, CREDENTIAL)

    text_input(app, LABEL).input("New")
    app, runs = click_counting_runs(app, "Save")

    assert not app.exception
    assert [e.value for e in app.error] == [
        "Please provide both the connection and model before saving."
    ]
    assert runs == 1
    assert get_llm_profiles() == [PROFILE, INCOMPLETE_PROFILE]
    assert successes(app) == []


def test_saving_a_new_profile_in_simple_mode_gives_every_agent_its_model():
    app = _choose(_run_form(), CONNECTION, LOCAL)
    app = _choose(app, MODEL, "llama3")

    text_input(app, LABEL).input("New")
    app, runs = click_counting_runs(app, "Save")

    assert not app.exception
    assert not app.error
    local = AgentConfig(credential_label="Local", llm_model="llama3")
    assert get_llm_profiles() == [
        PROFILE,
        INCOMPLETE_PROFILE,
        _profile("New", **dict.fromkeys(AGENT_KEYS, local)),
    ]
    assert successes(app) == ["LLM profile **New** added successfully!"]
    assert runs == RERAN


def test_saving_a_new_profile_in_advanced_mode_keeps_the_settings_of_each_agent(
    catalog,
):
    catalog["Mine"] = ["gpt-4o", "gpt-5"]
    app = _switch(_run_form(), "Advanced")
    for agent in AGENTS:
        app = _choose(app, _connection(agent), CREDENTIAL)
        app = _choose(app, _model(agent), "gpt-4o")
    app = _choose(app, _connection("Modeler Agent"), LOCAL)
    app = _choose(app, _model("Modeler Agent"), "llama3")
    app = _choose(app, _model("Root Agent"), "gpt-5")
    _number(app, _max_tokens("Illustrator Agent")).set_value(2000)
    app = _choose(app, _reasoning("Root Agent"), "medium")

    text_input(app, LABEL).input("New")
    app, runs = click_counting_runs(app, "Save")

    assert not app.exception
    assert not app.error
    assert get_llm_profiles()[-1] == _profile(
        "New",
        root_agent=AGENT.model_copy(
            update={
                "llm_model": "gpt-5",
                "reasoning_effort": "medium",
            }
        ),
        modeler_agent=AgentConfig(credential_label="Local", llm_model="llama3"),
        illustrator_agent=AGENT.model_copy(update={"max_tokens": 2000}),
    )
    assert successes(app) == ["LLM profile **New** added successfully!"]
    assert runs == RERAN


def test_saving_in_advanced_mode_names_the_first_agent_missing_its_model():
    app = _switch(_run_form(), "Advanced")
    for agent in ("Root Agent", "Illustrator Agent"):
        app = _choose(app, _connection(agent), CREDENTIAL)
        app = _choose(app, _model(agent), "gpt-4o")
    app = _choose(app, _connection("Modeler Agent"), CREDENTIAL)

    text_input(app, LABEL).input("New")
    app, runs = click_counting_runs(app, "Save")

    assert not app.exception
    assert [e.value for e in app.error] == [
        "Please provide both the connection and model for Modeler Agent before saving."
    ]
    assert runs == 1
    assert get_llm_profiles() == [PROFILE, INCOMPLETE_PROFILE]


def test_a_new_profile_with_a_label_in_use_shows_the_label_it_was_saved_with():
    app = _choose(_run_form(), CONNECTION, CREDENTIAL)
    app = _choose(app, MODEL, "gpt-4o")

    text_input(app, LABEL).input("Profile")
    app, _ = click_counting_runs(app, "Save")

    assert not app.exception
    assert get_llm_profiles() == [PROFILE, INCOMPLETE_PROFILE, _profile("Profile (2)")]
    assert successes(app) == ["LLM profile **Profile (2)** added successfully!"]


def test_saving_an_edited_profile_replaces_it_where_it_was():
    app = _choose(_run_form(PROFILE), MODEL, "gpt-4o-mini")

    text_input(app, LABEL).input("Renamed")
    app, runs = click_counting_runs(app, "Save")

    assert not app.exception
    assert not app.error
    mini = AGENT.model_copy(update={"llm_model": "gpt-4o-mini"})
    assert get_llm_profiles() == [
        _profile("Renamed", **dict.fromkeys(AGENT_KEYS, mini)),
        INCOMPLETE_PROFILE,
    ]
    assert successes(app) == [
        "LLM profile **Renamed** (before **Profile**) updated successfully!"
    ]
    assert runs == RERAN


def test_completing_an_incomplete_profile_makes_it_usable():
    app = _run_form(INCOMPLETE_PROFILE)
    app = _choose(app, _connection("Root Agent"), CREDENTIAL)
    app = _choose(app, _model("Root Agent"), "gpt-4o")

    app, runs = click_counting_runs(app, "Save")

    assert not app.exception
    assert not app.error
    assert get_llm_profiles() == [PROFILE, _profile("Profile Incomplete")]
    assert get_llm_profiles()[1].enabled
    assert successes(app) == [
        "LLM profile **Profile Incomplete** (before **Profile Incomplete**) "
        "updated successfully!"
    ]
    assert runs == RERAN


def test_renaming_a_profile_to_a_label_in_use_shows_the_label_it_was_saved_with():
    app = _run_form(PROFILE)

    text_input(app, LABEL).input("Profile Incomplete")
    app, _ = click_counting_runs(app, "Save")

    assert not app.exception
    assert get_llm_profiles() == [
        _profile("Profile Incomplete (2)"),
        INCOMPLETE_PROFILE,
    ]
    assert successes(app) == [
        "LLM profile **Profile Incomplete (2)** (before **Profile**) "
        "updated successfully!"
    ]


def _run_delete(profile: ProfileConfig) -> AppTest:
    return run_app(_delete_app, profile=profile)


def test_deleting_a_profile_asks_for_confirmation():
    app = _run_delete(PROFILE)

    assert not app.exception
    (dialog,) = dialogs(app)
    assert dialog.title == "Confirm Deletion LLM Profile"
    assert [w.value for w in app.warning] == [
        "Are you sure you want to delete **Profile**? This action cannot be undone."
    ]


def test_cancelling_the_deletion_keeps_the_profile():
    app, runs = click_counting_runs(_run_delete(PROFILE), "Cancel")

    assert not app.exception
    assert get_llm_profiles() == [PROFILE, INCOMPLETE_PROFILE]
    assert successes(app) == []
    assert runs == RERAN


def test_confirming_the_deletion_deletes_the_profile():
    app, runs = click_counting_runs(_run_delete(PROFILE), "Delete")

    assert not app.exception
    assert get_llm_profiles() == [INCOMPLETE_PROFILE]
    assert successes(app) == ["LLM profile **Profile** deleted successfully!"]
    assert runs == RERAN
