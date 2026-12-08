import os
import tempfile
from pathlib import Path

import yaml
from pydantic import BaseModel, ValidationError

ROOT = Path(__file__).resolve().parent.parent.parent
CREDENTIALS_FILE = ROOT / ".llm_credentials.yaml"
PROFILES_FILE = ROOT / ".llm_profiles.yaml"


def generate_valid_label(
    base_label: str, existing_labels: set[str], own_label: str | None = None
) -> str:
    base_label = base_label.strip()
    taken = existing_labels - {own_label}
    final_label = base_label
    counter = 2

    while final_label in taken:
        final_label = f"{base_label} ({counter})"
        counter += 1

    return final_label


def _load_items(path: Path, key: str) -> list[dict]:
    if not path.exists():
        return []
    if not path.is_file():
        raise ValueError(f"{path} is not a file")

    try:
        with path.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file)
    except yaml.YAMLError as e:
        raise ValueError(f"{path} is not valid YAML: {e}") from e

    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping")
    if key not in data:
        raise ValueError(f"{path} has no '{key}' key")

    items = data[key]
    if not isinstance(items, list):
        raise ValueError(f"{path}: '{key}' must be a list")
    if not all(isinstance(item, dict) for item in items):
        raise ValueError(f"{path}: every item under '{key}' must be a mapping")

    return items


def load_models[M: BaseModel](path: Path, key: str, model: type[M]) -> list[M]:
    """Return the items under `key` in `path` as `model` instances, or [] when
    `path` does not exist yet.

    Raises ValueError, naming the file, the item (counted from 1) and its invalid
    fields, when an item does not fit `model`.
    """
    models = []
    for number, item in enumerate(_load_items(path, key), start=1):
        try:
            models.append(model.model_validate(item))
        except ValidationError as e:
            problems = "; ".join(_describe(error) for error in e.errors())
            raise ValueError(
                f"{path}: item {number} under '{key}' is invalid: {problems}"
            ) from e
    return models


def _describe(error) -> str:
    field = ".".join(str(part) for part in error["loc"])
    return f"{field}: {error['msg']}" if field else error["msg"]


def save_items(path: Path, key: str, items: list[dict]) -> None:
    """Write `items` under `key` to `path`, readable and writable
    only by its owner (0600)
    """
    descriptor, temp_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            yaml.safe_dump({key: items}, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise
