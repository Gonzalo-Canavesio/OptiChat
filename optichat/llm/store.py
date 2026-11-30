import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
CREDENTIALS_FILE = ROOT / ".llm_credentials.yaml"
PROFILES_FILE = ROOT / ".llm_profiles.yaml"


def generate_valid_label(base_label: str, existing_labels: set[str]) -> str:
    base_label = base_label.strip()
    final_label = base_label
    counter = 2

    while final_label in existing_labels:
        final_label = f"{base_label} ({counter})"
        counter += 1

    return final_label


def load_items(path: Path, key: str) -> list[dict]:
    if not path.is_file():
        return []

    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if not isinstance(data, dict):
        return []

    items = data.get(key, [])

    if not isinstance(items, list):
        return []

    return items


def save_items(path: Path, key: str, items: list[dict]) -> None:
    """Write `items` under `key` to `path`, readable and writable only by its
    owner (0600), also when the file already existed with another mode: the
    credentials file holds API keys."""
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(descriptor, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as file:
        yaml.safe_dump({key: items}, file)
