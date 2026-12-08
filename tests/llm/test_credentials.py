from pathlib import Path

import pytest

from optichat.llm import credentials, profiles
from optichat.llm.credentials import (
    CredentialNotFoundError,
    NoAgentModelsError,
    add_llm_credential,
    get_llm_credential_by_label,
    get_llm_credentials,
    remove_llm_credential,
    rename_llm_credential,
)
from optichat.llm.models import AgentConfig, LLMCredential, ProfileConfig
from optichat.llm.profiles import get_llm_profiles
from optichat.llm.providers.base import ProviderVerificationError
from optichat.llm.store import save_items
from tests.llm.helpers import make_agent, make_profile

FIRST = LLMCredential(label="Mine", provider="OpenAI", api_key="sk-1")
SECOND = LLMCredential(label="Mine (2)", provider="OpenAI", api_key="sk-2")

# Profile "A" uses both credentials, profile "B" only SECOND.
USES_BOTH = make_profile(
    "A", root_agent="Mine", modeler_agent="Mine (2)", illustrator_agent="Mine"
)
USES_SECOND = make_profile(
    "B", root_agent="Mine (2)", modeler_agent="Mine (2)", illustrator_agent="Mine (2)"
)
# USES_BOTH once FIRST is removed: the agents that used it are cleared.
CLEARED = AgentConfig(credential_label="", llm_model="")
USES_BOTH_CLEARED = ProfileConfig(
    label="A",
    root_agent=CLEARED,
    modeler_agent=make_agent("Mine (2)"),
    illustrator_agent=CLEARED,
)

pytestmark = pytest.mark.usefixtures("llm_files")


@pytest.fixture
def agent_models(monkeypatch) -> list[str]:
    """The agent models every credential gives access to; empty it to give none."""
    models = ["gpt-5"]
    monkeypatch.setattr(credentials, "fetch_agent_models", lambda credential: models)
    return models


def _save(*saved: LLMCredential) -> None:
    save_items(
        credentials.CREDENTIALS_FILE, "credentials", [c.model_dump() for c in saved]
    )


def _save_profiles(*saved: ProfileConfig) -> None:
    save_items(profiles.PROFILES_FILE, "profiles", [p.model_dump() for p in saved])


def test_no_credentials_file_means_no_credentials():
    assert get_llm_credentials() == []
    assert not credentials.CREDENTIALS_FILE.exists()


def test_saved_credentials_are_read_back_in_order():
    _save(FIRST, SECOND)

    assert get_llm_credentials() == [FIRST, SECOND]


@pytest.mark.parametrize("label", [None, "", "   "])
def test_a_saved_credential_without_a_label_is_rejected(label):
    _save(FIRST, LLMCredential(label=label, provider="OpenAI", api_key="sk-0"))

    with pytest.raises(ValueError) as error:
        get_llm_credentials()

    assert str(error.value) == (
        f"{credentials.CREDENTIALS_FILE}: item 2 under 'credentials' has no label"
    )


@pytest.mark.parametrize(
    "change",
    [
        lambda: add_llm_credential(
            LLMCredential(label="Work", provider="OpenAI", api_key="sk-3")
        ),
        lambda: rename_llm_credential(FIRST, "Work"),
        lambda: remove_llm_credential(FIRST),
    ],
    ids=["add", "rename", "remove"],
)
def test_a_change_to_a_file_with_an_unlabeled_credential_is_rejected_and_keeps_it(
    agent_models, change
):
    _save(FIRST, LLMCredential(label="", provider="OpenAI", api_key="sk-0"))
    before = credentials.CREDENTIALS_FILE.read_text()

    with pytest.raises(ValueError) as error:
        change()

    assert str(error.value) == (
        f"{credentials.CREDENTIALS_FILE}: item 2 under 'credentials' has no label"
    )
    assert credentials.CREDENTIALS_FILE.read_text() == before


def test_a_credential_is_found_by_its_label():
    _save(FIRST, SECOND)

    assert get_llm_credential_by_label("Mine (2)") == SECOND


@pytest.mark.parametrize("label", ["Other", None])
def test_an_unknown_label_finds_no_credential(label):
    _save(FIRST, SECOND)

    assert get_llm_credential_by_label(label) is None


def test_adding_a_working_credential_saves_it(agent_models):
    new = LLMCredential(label="  Work  ", provider="OpenAI", api_key="sk-3")

    add_llm_credential(new)

    assert new.label == "Work"
    assert get_llm_credentials() == [new]


def test_an_added_credential_with_a_taken_label_gets_a_suffix(agent_models):
    _save(FIRST, SECOND)
    new = LLMCredential(label="Mine", provider="OpenAI", api_key="sk-3")

    add_llm_credential(new)

    assert new.label == "Mine (3)"
    assert get_llm_credentials() == [FIRST, SECOND, new]


@pytest.mark.parametrize("label", [None, "", "  "])
def test_an_added_credential_without_a_label_is_named_after_its_provider(
    agent_models, label
):
    existing = LLMCredential(label="OpenAI", provider="OpenAI", api_key="sk-0")
    _save(existing)
    new = LLMCredential(label=label, provider="OpenAI", api_key="sk-3")

    add_llm_credential(new)

    assert new.label == "OpenAI (2)"
    assert get_llm_credentials() == [existing, new]


def test_a_keyless_credential_is_saved_without_a_key(agent_models):
    new = LLMCredential(provider="Ollama (Local)", api_key=None)

    add_llm_credential(new)

    (saved,) = get_llm_credentials()
    assert (saved.label, saved.provider, saved.api_key) == (
        "Ollama (Local)",
        "Ollama (Local)",
        None,
    )


def test_a_credential_without_agent_models_is_not_saved(agent_models):
    agent_models.clear()
    _save(FIRST)
    new = LLMCredential(label="Work", provider="OpenAI", api_key="sk-3")

    with pytest.raises(NoAgentModelsError) as error:
        add_llm_credential(new)

    assert str(error.value) == (
        "None of the OpenAI models you have access to can run the agents, "
        "which need chat models that support tool calling."
    )
    assert isinstance(error.value, ProviderVerificationError)
    assert new.label == "Work"
    assert get_llm_credentials() == [FIRST]


def test_a_credential_the_provider_rejects_is_not_saved(monkeypatch):
    def reject(credential):
        raise ProviderVerificationError("The API key was rejected.")

    monkeypatch.setattr(credentials, "fetch_agent_models", reject)
    _save(FIRST)
    new = LLMCredential(label="Work", provider="OpenAI", api_key="bad")

    with pytest.raises(ProviderVerificationError, match="The API key was rejected."):
        add_llm_credential(new)

    assert new.label == "Work"
    assert get_llm_credentials() == [FIRST]


def test_renaming_a_credential_does_not_count_its_own_label_as_taken():
    _save(FIRST, SECOND)

    renamed = rename_llm_credential(SECOND, "Mine")

    assert renamed == SECOND
    assert get_llm_credentials() == [FIRST, SECOND]


@pytest.mark.parametrize("new_label", [None, "", "   "])
def test_clearing_a_credential_label_names_it_after_its_provider(new_label):
    taken = LLMCredential(label="OpenAI", provider="OpenAI", api_key="sk-0")
    _save(taken, FIRST)

    renamed = rename_llm_credential(FIRST, new_label)

    assert renamed == FIRST.model_copy(update={"label": "OpenAI (2)"})
    assert get_llm_credentials() == [taken, renamed]


def test_renaming_changes_only_the_saved_label_in_place():
    _save(FIRST, SECOND)
    stale = FIRST.model_copy(update={"api_key": "sk-stale"})

    renamed = rename_llm_credential(stale, "  Work  ")

    assert renamed == FIRST.model_copy(update={"label": "Work"})
    assert get_llm_credentials() == [renamed, SECOND]


def test_renaming_a_credential_updates_the_profiles_that_use_it():
    _save(FIRST, SECOND)
    _save_profiles(USES_BOTH, USES_SECOND)

    renamed = rename_llm_credential(FIRST, "Work")

    assert get_llm_credentials() == [renamed, SECOND]
    assert get_llm_profiles() == [
        make_profile(
            "A", root_agent="Work", modeler_agent="Mine (2)", illustrator_agent="Work"
        ),
        USES_SECOND,
    ]


def test_renaming_to_a_taken_label_gives_the_profiles_the_suffixed_label():
    _save(FIRST, SECOND)
    _save_profiles(
        make_profile(
            "A", root_agent="Mine", modeler_agent="Mine", illustrator_agent="Mine"
        )
    )

    renamed = rename_llm_credential(FIRST, "Mine (2)")

    suffixed = "Mine (2) (2)"
    assert renamed.label == suffixed
    assert get_llm_credentials() == [renamed, SECOND]
    assert get_llm_profiles() == [
        make_profile(
            "A", root_agent=suffixed, modeler_agent=suffixed, illustrator_agent=suffixed
        )
    ]


@pytest.mark.parametrize("label", [None, "", "   "])
def test_renaming_a_credential_without_a_label_is_rejected(label):
    _save(FIRST)
    _save_profiles(
        make_profile(
            "A", root_agent="Mine", modeler_agent="Mine", illustrator_agent="Mine"
        )
    )
    existing = LLMCredential(label=label, provider="OpenAI", api_key="sk-1")

    with pytest.raises(ValueError, match="^Existing credential must have a label.$"):
        rename_llm_credential(existing, "Work")

    assert get_llm_credentials() == [FIRST]
    assert get_llm_profiles() == [
        make_profile(
            "A", root_agent="Mine", modeler_agent="Mine", illustrator_agent="Mine"
        )
    ]


def test_renaming_an_unknown_credential_is_rejected_and_changes_nothing():
    _save(FIRST)
    _save_profiles(
        make_profile(
            "A", root_agent="Other", modeler_agent="Mine", illustrator_agent="Other"
        )
    )
    unknown = LLMCredential(label="Other", provider="OpenAI", api_key="sk-9")

    with pytest.raises(CredentialNotFoundError) as error:
        rename_llm_credential(unknown, "Work")

    assert str(error.value) == "No saved credential is labeled 'Other'."
    assert isinstance(error.value, ValueError)
    assert get_llm_credentials() == [FIRST]
    assert get_llm_profiles() == [
        make_profile(
            "A", root_agent="Other", modeler_agent="Mine", illustrator_agent="Other"
        )
    ]


def test_removing_a_credential_deletes_it_and_clears_the_profiles_using_it():
    _save(FIRST, SECOND)
    _save_profiles(USES_BOTH, USES_SECOND)

    remove_llm_credential(FIRST)

    assert get_llm_credentials() == [SECOND]
    assert get_llm_profiles() == [USES_BOTH_CLEARED, USES_SECOND]


def test_removing_a_credential_finds_it_by_its_label_even_with_stale_content():
    _save(FIRST, SECOND)

    remove_llm_credential(FIRST.model_copy(update={"api_key": "sk-stale"}))

    assert get_llm_credentials() == [SECOND]


def test_removing_an_unknown_credential_is_rejected_and_changes_nothing():
    _save(FIRST)
    _save_profiles(
        make_profile(
            "A", root_agent="Other", modeler_agent="Mine", illustrator_agent="Other"
        )
    )
    unknown = LLMCredential(label="Other", provider="OpenAI", api_key="sk-9")

    with pytest.raises(
        CredentialNotFoundError, match="^No saved credential is labeled 'Other'.$"
    ):
        remove_llm_credential(unknown)

    assert get_llm_credentials() == [FIRST]
    assert get_llm_profiles() == [
        make_profile(
            "A", root_agent="Other", modeler_agent="Mine", illustrator_agent="Other"
        )
    ]


@pytest.mark.parametrize(
    "change",
    [
        lambda: rename_llm_credential(FIRST, "Work"),
        lambda: remove_llm_credential(FIRST),
    ],
    ids=["rename", "remove"],
)
def test_a_change_with_an_invalid_profiles_file_is_rejected_and_keeps_both_files(
    change,
):
    _save(FIRST)
    profiles.PROFILES_FILE.write_text("other: []\n")
    credentials_before = credentials.CREDENTIALS_FILE.read_text()

    with pytest.raises(ValueError) as error:
        change()

    assert str(error.value) == f"{profiles.PROFILES_FILE} has no 'profiles' key"
    assert credentials.CREDENTIALS_FILE.read_text() == credentials_before
    assert profiles.PROFILES_FILE.read_text() == "other: []\n"


@pytest.mark.parametrize(
    "change",
    [
        lambda: rename_llm_credential(FIRST, "Work"),
        lambda: remove_llm_credential(FIRST),
    ],
    ids=["rename", "remove"],
)
def test_a_change_without_profiles_does_not_create_the_profiles_file(change):
    _save(FIRST)

    change()

    assert not profiles.PROFILES_FILE.exists()


def _fail_saving(module, path: Path, monkeypatch) -> None:
    """Make `module` fail with OSError when it saves `path`."""
    real_save_items = module.save_items

    def save_items(target, key, items):
        if target == path:
            raise OSError("disk full")
        real_save_items(target, key, items)

    monkeypatch.setattr(module, "save_items", save_items)


def test_a_rename_whose_profiles_cannot_be_saved_restores_the_credentials(
    monkeypatch,
):
    _save(FIRST, SECOND)
    _save_profiles(USES_BOTH)
    credentials_before = credentials.CREDENTIALS_FILE.read_text()
    profiles_before = profiles.PROFILES_FILE.read_text()
    _fail_saving(profiles, profiles.PROFILES_FILE, monkeypatch)

    with pytest.raises(OSError, match="^disk full$"):
        rename_llm_credential(FIRST, "Work")

    assert credentials.CREDENTIALS_FILE.read_text() == credentials_before
    assert profiles.PROFILES_FILE.read_text() == profiles_before


def test_a_rename_whose_credentials_cannot_be_saved_leaves_the_profiles_unchanged(
    monkeypatch,
):
    _save(FIRST, SECOND)
    _save_profiles(USES_BOTH)
    credentials_before = credentials.CREDENTIALS_FILE.read_text()
    profiles_before = profiles.PROFILES_FILE.read_text()
    _fail_saving(credentials, credentials.CREDENTIALS_FILE, monkeypatch)

    with pytest.raises(OSError, match="^disk full$"):
        rename_llm_credential(FIRST, "Work")

    assert credentials.CREDENTIALS_FILE.read_text() == credentials_before
    assert profiles.PROFILES_FILE.read_text() == profiles_before


def test_a_removal_whose_credentials_cannot_be_saved_leaves_no_profile_using_it(
    monkeypatch,
):
    _save(FIRST, SECOND)
    _save_profiles(USES_BOTH)
    credentials_before = credentials.CREDENTIALS_FILE.read_text()
    _fail_saving(credentials, credentials.CREDENTIALS_FILE, monkeypatch)

    with pytest.raises(OSError, match="^disk full$"):
        remove_llm_credential(FIRST)

    assert credentials.CREDENTIALS_FILE.read_text() == credentials_before
    assert get_llm_profiles() == [USES_BOTH_CLEARED]


def test_a_removal_whose_profiles_cannot_be_saved_keeps_the_credential(monkeypatch):
    _save(FIRST, SECOND)
    _save_profiles(USES_BOTH)
    credentials_before = credentials.CREDENTIALS_FILE.read_text()
    profiles_before = profiles.PROFILES_FILE.read_text()
    _fail_saving(profiles, profiles.PROFILES_FILE, monkeypatch)

    with pytest.raises(OSError, match="^disk full$"):
        remove_llm_credential(FIRST)

    assert credentials.CREDENTIALS_FILE.read_text() == credentials_before
    assert profiles.PROFILES_FILE.read_text() == profiles_before


@pytest.mark.parametrize("label", [None, "", "   "])
def test_removing_a_credential_without_a_label_is_rejected(label):
    _save(FIRST)
    _save_profiles(
        make_profile(
            "A", root_agent="Mine", modeler_agent="Mine", illustrator_agent="Mine"
        )
    )
    existing = LLMCredential(label=label, provider="OpenAI", api_key="sk-1")

    with pytest.raises(ValueError, match="^Existing credential must have a label.$"):
        remove_llm_credential(existing)

    assert get_llm_credentials() == [FIRST]
    assert get_llm_profiles() == [
        make_profile(
            "A", root_agent="Mine", modeler_agent="Mine", illustrator_agent="Mine"
        )
    ]
