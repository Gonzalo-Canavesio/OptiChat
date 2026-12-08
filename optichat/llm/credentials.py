from typing import TypeGuard

from optichat.llm.catalog import fetch_agent_models
from optichat.llm.models import LLMCredential
from optichat.llm.profiles import (
    clear_credential_in_profiles,
    get_llm_profiles,
    relabel_credential_in_profiles,
    save_llm_profiles,
)
from optichat.llm.providers.base import ProviderVerificationError
from optichat.llm.store import (
    CREDENTIALS_FILE,
    generate_valid_label,
    load_models,
    save_items,
)


class NoAgentModelsError(ProviderVerificationError):
    """Access works, but none of the models it gives can run the agents."""


class CredentialNotFoundError(ValueError):
    """No saved credential has the label of the credential to change."""


def _has_label(label: str | None) -> TypeGuard[str]:
    """Return whether `label` is a usable label: not None, empty or only spaces."""
    return bool((label or "").strip())


def _get_llm_credentials_from_file() -> list[LLMCredential]:
    credentials = load_models(CREDENTIALS_FILE, "credentials", LLMCredential)
    for number, credential in enumerate(credentials, start=1):
        if not _has_label(credential.label):
            raise ValueError(
                f"{CREDENTIALS_FILE}: item {number} under 'credentials' has no label"
            )
    return credentials


def _save_llm_credentials_to_file(credentials: list[LLMCredential]):
    save_items(CREDENTIALS_FILE, "credentials", [c.model_dump() for c in credentials])


def _get_valid_label_for_credential(
    credential: LLMCredential, own_label: str | None = None
) -> str:
    """Return the credential's label, or its provider when it has none, made unique.

    A label already used by another saved credential gets a numeric suffix, e.g.
    "OpenAI (2)"; `own_label`, the label of the credential being renamed, is free.
    """
    credentials = _get_llm_credentials_from_file()
    existing_labels = {c.label for c in credentials if c.label is not None}
    base_label = (credential.label or "").strip() or credential.provider
    return generate_valid_label(base_label, existing_labels, own_label)


def get_llm_credentials() -> list[LLMCredential]:
    return _get_llm_credentials_from_file()


def get_llm_credential_by_label(label: str | None) -> LLMCredential | None:
    """Return the saved credential with this label, or None if there is none."""
    return next(
        (c for c in _get_llm_credentials_from_file() if c.label == label),
        None,
    )


def add_llm_credential(credential: LLMCredential):
    """Save `credential` if it works and gives access to an agent model.

    Raises ProviderVerificationError otherwise (NoAgentModelsError when it works
    but none of its models can run the agents), saving nothing.
    """
    if not fetch_agent_models(credential):
        raise NoAgentModelsError(
            f"None of the {credential.provider} models you have access to can run "
            "the agents, which need chat models that support tool calling."
        )
    credential.label = _get_valid_label_for_credential(credential)

    credentials = _get_llm_credentials_from_file()
    credentials.append(credential)

    _save_llm_credentials_to_file(credentials)


def _find_saved(
    credentials: list[LLMCredential], credential: LLMCredential
) -> tuple[int, str]:
    """Return where the credential labeled like `credential` is in `credentials`,
    and that label.

    Raises ValueError when `credential` has no label, and CredentialNotFoundError
    when no credential in `credentials` has its label.
    """
    label = credential.label
    if not _has_label(label):
        raise ValueError("Existing credential must have a label.")
    for index, saved in enumerate(credentials):
        if saved.label == label:
            return index, label
    raise CredentialNotFoundError(
        f"No saved credential is labeled '{credential.label}'."
    )


def rename_llm_credential(
    credential: LLMCredential, new_label: str | None
) -> LLMCredential:
    """Give the saved credential labeled like `credential` the label `new_label`,
    and point the profiles using it to the new label.
    """
    credentials = _get_llm_credentials_from_file()
    index, old_label = _find_saved(credentials, credential)
    profiles = get_llm_profiles()

    renamed = credentials[index].model_copy(update={"label": new_label})
    renamed.label = _get_valid_label_for_credential(renamed, own_label=old_label)
    updated = list(credentials)
    updated[index] = renamed
    profiles_changed = relabel_credential_in_profiles(
        profiles, old_label, renamed.label
    )

    _save_llm_credentials_to_file(updated)
    if profiles_changed:
        try:
            save_llm_profiles(profiles)
        except BaseException:
            _save_llm_credentials_to_file(credentials)
            raise
    return renamed


def remove_llm_credential(credential: LLMCredential):
    """Delete the saved credential labeled like `credential` and clear it and its
    model from the profiles using it.
    """
    credentials = _get_llm_credentials_from_file()
    index, label = _find_saved(credentials, credential)
    profiles = get_llm_profiles()

    if clear_credential_in_profiles(profiles, label):
        save_llm_profiles(profiles)
    del credentials[index]
    _save_llm_credentials_to_file(credentials)
