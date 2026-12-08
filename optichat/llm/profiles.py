from optichat.llm.models import LLMCredential, ProfileConfig
from optichat.llm.store import (
    PROFILES_FILE,
    generate_valid_label,
    load_models,
    save_items,
)

_AGENT_FIELDS = ("root_agent", "modeler_agent", "illustrator_agent")


def _get_llm_profiles_from_file() -> list[ProfileConfig]:
    return load_models(PROFILES_FILE, "profiles", ProfileConfig)


def _save_configured_llm_profiles_to_file(profiles: list[ProfileConfig]):
    save_items(PROFILES_FILE, "profiles", [p.model_dump() for p in profiles])


def save_llm_profiles(profiles: list[ProfileConfig]):
    """Replace the saved profiles with `profiles`."""
    _save_configured_llm_profiles_to_file(profiles)


def relabel_credential_in_profiles(
    profiles: list[ProfileConfig], old_label: str, new_label: str
) -> bool:
    """Point the agents in `profiles` that use `old_label` to `new_label`, in
    memory only. Return whether any agent changed.
    """
    changed = False
    for profile in profiles:
        for field in _AGENT_FIELDS:
            agent = getattr(profile, field)
            if agent.credential_label == old_label:
                agent.credential_label = new_label
                changed = True
    return changed


def clear_credential_in_profiles(
    profiles: list[ProfileConfig], credential_label: str
) -> bool:
    """Clear the credential and model of the agents in `profiles` that use
    `credential_label`, in memory only. Return whether any agent changed.
    """
    changed = False
    for profile in profiles:
        for field in _AGENT_FIELDS:
            agent = getattr(profile, field)
            if agent.credential_label == credential_label:
                agent.credential_label = ""
                agent.llm_model = ""
                changed = True
    return changed


def update_credential_label_in_profiles(old_label: str, new_label: str):
    profiles = _get_llm_profiles_from_file()
    if relabel_credential_in_profiles(profiles, old_label, new_label):
        _save_configured_llm_profiles_to_file(profiles)


def remove_credential_from_profiles(credential_label: str):
    profiles = _get_llm_profiles_from_file()
    if clear_credential_in_profiles(profiles, credential_label):
        _save_configured_llm_profiles_to_file(profiles)


def get_llm_profiles() -> list[ProfileConfig]:
    return _get_llm_profiles_from_file()


def get_llm_profile_by_label(label: str) -> ProfileConfig | None:
    return next((p for p in _get_llm_profiles_from_file() if p.label == label), None)


def _get_valid_label_for_profile(
    profile: ProfileConfig, own_label: str | None = None
) -> str:
    existing_labels = {p.label for p in _get_llm_profiles_from_file()}
    return generate_valid_label(profile.label, existing_labels, own_label)


def add_llm_profile(profile: ProfileConfig):
    profile.label = _get_valid_label_for_profile(profile)

    profiles = _get_llm_profiles_from_file()
    profiles.append(profile)

    _save_configured_llm_profiles_to_file(profiles)


def update_llm_profile(existing_profile: ProfileConfig, updated_profile: ProfileConfig):
    updated_profile.label = _get_valid_label_for_profile(
        updated_profile, own_label=existing_profile.label
    )

    profiles = _get_llm_profiles_from_file()
    for i, profile in enumerate(profiles):
        if profile.label == existing_profile.label:
            profiles[i] = updated_profile
            break

    _save_configured_llm_profiles_to_file(profiles)


def remove_llm_profile(profile: ProfileConfig):
    profiles = _get_llm_profiles_from_file()
    profiles = [p for p in profiles if p.label != profile.label]

    _save_configured_llm_profiles_to_file(profiles)


def get_llm_profiles_using_credential(
    credential: LLMCredential,
) -> list[ProfileConfig]:
    return [
        profile
        for profile in _get_llm_profiles_from_file()
        if any(
            getattr(profile, f).credential_label == credential.label
            for f in _AGENT_FIELDS
        )
    ]
