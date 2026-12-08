import pytest

from optichat.llm.models import LLMCredential, ProfileConfig
from optichat.llm.profiles import (
    add_llm_profile,
    get_llm_profile_by_label,
    get_llm_profiles,
    get_llm_profiles_using_credential,
    remove_credential_from_profiles,
    remove_llm_profile,
    update_credential_label_in_profiles,
    update_llm_profile,
)
from tests.llm.helpers import AGENT_FIELDS, make_agent, make_profile

pytestmark = pytest.mark.usefixtures("llm_files")


def _credential(label: str) -> LLMCredential:
    return LLMCredential(label=label, provider="OpenAI", api_key="sk-1")


def _labels() -> list[str]:
    return [p.label for p in get_llm_profiles()]


def _stored(label: str) -> ProfileConfig:
    """Return the saved profile with `label`, failing the test when it is missing."""
    profile = get_llm_profile_by_label(label)
    assert profile is not None, f"no profile labelled {label!r}"
    return profile


def test_there_are_no_profiles_before_the_file_exists(llm_files):
    assert get_llm_profiles() == []
    assert not llm_files.profiles.exists()


def test_added_profiles_are_returned_in_insertion_order():
    first = make_profile("First")
    second = make_profile(
        "Second", root_agent=make_agent("Other", "claude", max_tokens=100)
    )
    add_llm_profile(first)
    add_llm_profile(second)

    assert get_llm_profiles() == [first, second]


def test_a_profile_is_found_by_its_label():
    add_llm_profile(make_profile("First"))
    second = make_profile("Second", root_agent=make_agent("Other"))
    add_llm_profile(second)

    assert get_llm_profile_by_label("Second") == second


def test_an_unknown_label_finds_no_profile():
    add_llm_profile(make_profile("First"))

    assert get_llm_profile_by_label("Missing") is None


def test_a_taken_label_gets_a_numbered_suffix():
    add_llm_profile(make_profile("Mine"))
    profile = make_profile("Mine")
    add_llm_profile(profile)

    assert profile.label == "Mine (2)"
    assert _labels() == ["Mine", "Mine (2)"]


def test_updating_a_profile_replaces_it_in_place():
    add_llm_profile(make_profile("First"))
    add_llm_profile(make_profile("Second"))
    add_llm_profile(make_profile("Third"))
    existing = _stored("Second")
    updated = make_profile(
        "Second", root_agent=make_agent("Other", "claude", reasoning_effort="high")
    )

    update_llm_profile(existing, updated)

    assert _labels() == ["First", "Second", "Third"]
    assert get_llm_profile_by_label("Second") == updated
    assert get_llm_profile_by_label("First") == make_profile("First")
    assert get_llm_profile_by_label("Third") == make_profile("Third")


def test_updating_a_profile_finds_it_by_label_even_with_stale_content():
    add_llm_profile(make_profile("First"))
    stale = make_profile("First", root_agent=make_agent("Different"))
    updated = make_profile("First", root_agent=make_agent("Other", "claude"))

    update_llm_profile(stale, updated)

    assert get_llm_profiles() == [updated]


def test_renaming_a_profile_to_a_free_label_uses_that_label():
    add_llm_profile(make_profile("Old"))
    existing = _stored("Old")
    updated = existing.model_copy(update={"label": " New "})

    update_llm_profile(existing, updated)

    assert updated.label == "New"
    assert _labels() == ["New"]


def test_renaming_a_profile_to_a_taken_label_gets_a_numbered_suffix():
    add_llm_profile(make_profile("First"))
    add_llm_profile(make_profile("Second"))
    existing = _stored("Second")
    updated = existing.model_copy(update={"label": "First"})

    update_llm_profile(existing, updated)

    assert updated.label == "First (2)"
    assert _labels() == ["First", "First (2)"]


def test_renaming_a_profile_does_not_count_its_own_label_as_taken():
    add_llm_profile(make_profile("First"))
    add_llm_profile(make_profile("First (2)"))
    existing = _stored("First (2)")
    updated = existing.model_copy(update={"label": "First"})

    update_llm_profile(existing, updated)

    assert updated.label == "First (2)"
    assert _labels() == ["First", "First (2)"]


def test_updating_an_unknown_profile_changes_nothing():
    add_llm_profile(make_profile("First"))
    before = get_llm_profiles()

    update_llm_profile(make_profile("Missing"), make_profile("Replacement"))

    assert get_llm_profiles() == before


def test_removing_a_profile_keeps_the_others():
    add_llm_profile(make_profile("First"))
    add_llm_profile(make_profile("Second"))
    add_llm_profile(make_profile("Third"))

    remove_llm_profile(_stored("Second"))

    assert _labels() == ["First", "Third"]


def test_removing_a_profile_finds_it_by_label_even_with_stale_content():
    add_llm_profile(make_profile("First"))
    add_llm_profile(make_profile("Second"))

    remove_llm_profile(make_profile("First", root_agent=make_agent("Different")))

    assert _labels() == ["Second"]


def test_removing_an_unknown_profile_changes_nothing():
    add_llm_profile(make_profile("First"))
    before = get_llm_profiles()

    remove_llm_profile(make_profile("Missing"))

    assert get_llm_profiles() == before


# update_credential_label_in_profiles


def test_renaming_a_credential_updates_every_agent_that_uses_it():
    add_llm_profile(make_profile("All"))
    add_llm_profile(make_profile("Mixed", modeler_agent=make_agent("Other")))

    update_credential_label_in_profiles("Mine", "Renamed")

    every = _stored("All")
    mixed = _stored("Mixed")
    assert all(getattr(every, f).credential_label == "Renamed" for f in AGENT_FIELDS)
    assert mixed.root_agent.credential_label == "Renamed"
    assert mixed.modeler_agent.credential_label == "Other"
    assert mixed.illustrator_agent.credential_label == "Renamed"


def test_renaming_a_credential_keeps_the_rest_of_the_agent():
    add_llm_profile(
        make_profile("P", root_agent=make_agent(max_tokens=50, reasoning_effort="low"))
    )

    update_credential_label_in_profiles("Mine", "Renamed")

    root = _stored("P").root_agent
    assert root == make_agent("Renamed", max_tokens=50, reasoning_effort="low")


def test_renaming_an_unused_credential_changes_nothing():
    add_llm_profile(make_profile("P", modeler_agent=make_agent("Other")))
    before = get_llm_profiles()

    update_credential_label_in_profiles("Unused", "Renamed")

    assert get_llm_profiles() == before


def test_renaming_a_credential_without_profiles_does_not_create_the_file(
    llm_files,
):
    update_credential_label_in_profiles("Mine", "Renamed")

    assert not llm_files.profiles.exists()


def test_removing_a_credential_clears_label_and_model_of_its_agents():
    add_llm_profile(
        make_profile(
            "P",
            root_agent=make_agent(max_tokens=50, reasoning_effort="low"),
            modeler_agent=make_agent("Other", "claude"),
        )
    )
    add_llm_profile(make_profile("Q"))

    remove_credential_from_profiles("Mine")

    assert _labels() == ["P", "Q"]
    profile = _stored("P")
    assert profile.root_agent == make_agent(
        "", "", max_tokens=50, reasoning_effort="low"
    )
    assert profile.modeler_agent == make_agent("Other", "claude")
    assert profile.illustrator_agent == make_agent("", "")


def test_removing_an_unused_credential_changes_nothing():
    add_llm_profile(make_profile("P", modeler_agent=make_agent("Other")))
    before = get_llm_profiles()

    remove_credential_from_profiles("Unused")

    assert get_llm_profiles() == before


def test_removing_a_credential_without_profiles_does_not_create_the_file(
    llm_files,
):
    remove_credential_from_profiles("Mine")

    assert not llm_files.profiles.exists()


def test_profiles_using_a_credential_in_any_agent_are_returned():
    root = make_profile(
        "Root", root_agent=make_agent("Target"), modeler_agent=make_agent("Other")
    )
    modeler = make_profile("Modeler", modeler_agent=make_agent("Target"))
    illustrator = make_profile("Illustrator", illustrator_agent=make_agent("Target"))
    unused = make_profile("None", root_agent=make_agent("Other"))
    for profile in (root, unused, modeler, illustrator):
        add_llm_profile(profile)

    using = get_llm_profiles_using_credential(_credential("Target"))

    assert using == [root, modeler, illustrator]


def test_no_profiles_use_an_unknown_credential():
    add_llm_profile(make_profile("P"))

    assert get_llm_profiles_using_credential(_credential("Unknown")) == []
