import json
from pathlib import Path
from typing import Any

from optichat.modeling.diagnosis import Diagnosis
from optichat.modeling.registry import get_language
from optichat.modeling.solving import SolvedModel
from optichat.modeling.structure import ModelStructure

_LANGUAGE_FILE = "language.json"
"""The file, in a saved version's directory, that names the model's language."""
_STRUCTURE_FILE = "structure.json"
"""The file, in a saved version's directory, that holds the model's structure."""
_DIAGNOSIS_FILE = "diagnosis.json"
"""The file, in a saved version's directory, that holds the infeasibility diagnosis
of the model, when it has one."""


def save(solved: SolvedModel, directory: Path, version: str) -> Path:
    """Save the solved model in <directory>/<version>/ and return that directory.

    The directory is created if it is missing; saving the same version again
    overwrites its files.
    """
    version_dir = _version_dir(directory, version)
    version_dir.mkdir(parents=True, exist_ok=True)
    solved.language.save(solved.model, version_dir)
    (version_dir / _LANGUAGE_FILE).write_text(
        json.dumps({"modeling_language": solved.language.name}), encoding="utf-8"
    )
    return version_dir


def restore_model(directory: Path, version: str) -> Any:
    """The model `save` saved in <directory>/<version>/.

    Raise FileNotFoundError if that version was never saved there, and
    ValueError if its language.json is not valid or names no registered
    language.
    """
    version_dir = _version_dir(directory, version)
    language_file = version_dir / _LANGUAGE_FILE
    if not language_file.is_file():
        raise FileNotFoundError(
            f"No saved model for version '{version}': {language_file} does not exist"
        )
    try:
        name = json.loads(language_file.read_text(encoding="utf-8"))[
            "modeling_language"
        ]
        language = get_language(name)
    except (ValueError, KeyError, TypeError) as e:
        raise ValueError(f"Invalid {language_file}: {e}") from e
    return language.restore(version_dir)


def save_structure(directory: Path, version: str, structure: ModelStructure) -> None:
    """Save the structure of a model version in <directory>/<version>/structure.json.

    The version directory is created if it is missing; saving the structure of the
    same version again overwrites it.
    """
    version_dir = _version_dir(directory, version)
    version_dir.mkdir(parents=True, exist_ok=True)
    (version_dir / _STRUCTURE_FILE).write_text(
        structure.model_dump_json(), encoding="utf-8"
    )


def load_structure(directory: Path, version: str) -> ModelStructure:
    """The structure `save_structure` saved for <directory>/<version>.

    Raise FileNotFoundError if no structure was saved for that version, and
    ValueError if its structure.json is not a valid structure.
    """
    structure_file = _version_dir(directory, version) / _STRUCTURE_FILE
    if not structure_file.is_file():
        raise FileNotFoundError(
            f"No saved structure for version '{version}': {structure_file} does not "
            "exist"
        )
    try:
        return ModelStructure.model_validate_json(
            structure_file.read_text(encoding="utf-8")
        )
    except ValueError as e:
        raise ValueError(f"Invalid {structure_file}: {e}") from e


def save_diagnosis(directory: Path, version: str, diagnosis: Diagnosis) -> None:
    """Save the infeasibility diagnosis of a model version in
    <directory>/<version>/diagnosis.json.

    The version directory is created if it is missing; saving the diagnosis of the
    same version again overwrites it.
    """
    version_dir = _version_dir(directory, version)
    version_dir.mkdir(parents=True, exist_ok=True)
    (version_dir / _DIAGNOSIS_FILE).write_text(
        diagnosis.model_dump_json(), encoding="utf-8"
    )


def load_diagnosis(directory: Path, version: str) -> Diagnosis | None:
    """The diagnosis `save_diagnosis` saved for <directory>/<version>, None if none
    was saved (the model was not found infeasible).

    Raise ValueError if its diagnosis.json is not a valid diagnosis.
    """
    diagnosis_file = _version_dir(directory, version) / _DIAGNOSIS_FILE
    if not diagnosis_file.is_file():
        return None
    try:
        return Diagnosis.model_validate_json(diagnosis_file.read_text(encoding="utf-8"))
    except ValueError as e:
        raise ValueError(f"Invalid {diagnosis_file}: {e}") from e


def _version_dir(directory: Path, version: str) -> Path:
    """<directory>/<version>; ValueError if `version` is not a plain directory name."""
    if version in ("", ".", "..") or "/" in version or "\\" in version:
        raise ValueError(
            f"Invalid model version name {version!r}: it must be a plain directory "
            "name, without '/' or '\\'."
        )
    version_dir = Path(directory) / version
    # A symlink planted at <directory>/<version> would lead outside it
    if not version_dir.resolve().is_relative_to(Path(directory).resolve()):
        raise ValueError(
            f"The version directory {version_dir} leads outside {directory}."
        )
    return version_dir
