import json
import os
import tempfile
from pathlib import Path
from typing import Any

from optichat.modeling.diagnosis import Diagnosis
from optichat.modeling.registry import get_language
from optichat.modeling.solving import SolvedModel
from optichat.modeling.structure import ModelStructure
from optichat.modeling.versions import RELAXATION_FILE, Relaxation, VersionInfo

_LANGUAGE_FILE = "language.json"
"""The file, in a saved version's directory, that names the model's language."""
_STRUCTURE_FILE = "structure.json"
"""The file, in a saved version's directory, that holds the model's structure."""
_DIAGNOSIS_FILE = "diagnosis.json"
"""The file, in a saved version's directory, that holds the infeasibility diagnosis
of the model, when it has one."""
_VERSION_FILE = "version.json"
"""The file, in a saved version's directory, that holds its VersionInfo. It is the
last file written for a version: a version is listed only once it exists."""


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


def load_relaxation(directory: Path, version: str) -> Relaxation | None:
    """The relaxation the language's `save` wrote for <directory>/<version>
    (versions.save_relaxation), None if it has none (no relaxed constraint).

    Raise ValueError if its relaxation.json is not a valid Relaxation.
    """
    relaxation_file = _version_dir(directory, version) / RELAXATION_FILE
    if not relaxation_file.is_file():
        return None
    try:
        return Relaxation.model_validate_json(
            relaxation_file.read_text(encoding="utf-8")
        )
    except ValueError as e:
        raise ValueError(f"Invalid {relaxation_file}: {e}") from e


def save_version_info(directory: Path, info: VersionInfo) -> None:
    """Save the info of a version in <directory>/<info.name>/version.json.

    The version directory is created if it is missing; saving the info of the same
    version again overwrites it. The file is replaced at once, so a reader never
    sees it partly written. Raise ValueError, writing nothing, if `info.name` is not
    a valid version name.
    """
    version_dir = _version_dir(directory, info.name)
    version_dir.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        dir=version_dir, prefix=f".{_VERSION_FILE}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as temp_file:
            temp_file.write(info.model_dump_json())
        os.chmod(temp_name, 0o644)  # mkstemp makes it 0o600; match the other files
        os.replace(temp_name, version_dir / _VERSION_FILE)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


def load_version_info(directory: Path, version: str) -> VersionInfo:
    """The info `save_version_info` saved for <directory>/<version>.

    Raise FileNotFoundError if no info was saved for that version, and ValueError
    if its version.json is not a valid VersionInfo or names another version.
    """
    version_file = _version_dir(directory, version) / _VERSION_FILE
    if not version_file.is_file():
        raise FileNotFoundError(
            f"No version info for version '{version}': {version_file} does not exist"
        )
    try:
        info = VersionInfo.model_validate_json(version_file.read_text(encoding="utf-8"))
    except ValueError as e:
        raise ValueError(f"Invalid {version_file}: {e}") from e
    if info.name != version:
        raise ValueError(
            f"Invalid {version_file}: it names the version '{info.name}', not "
            f"'{version}'"
        )
    return info


def list_versions(directory: Path) -> list[VersionInfo]:
    """The info of every version saved in <directory>, oldest first (by creation
    time, then name); [] if <directory> does not exist.

    A version directory without version.json (still being created, or whose
    creation failed) is not listed. Raise ValueError if a version.json is invalid.
    """
    directory = Path(directory)
    if not directory.is_dir():
        return []
    versions = [
        load_version_info(directory, entry.name)
        for entry in directory.iterdir()
        if entry.is_dir() and (entry / _VERSION_FILE).is_file()
    ]
    return sorted(versions, key=lambda info: (info.created_at, info.name))


def new_version(directory: Path) -> str:
    """Create the directory of a new version in <directory> and return its name:
    the first of v1, v2, ... not already taken by a file or directory there.

    <directory> is created if it is missing. Each name is claimed by creating its
    directory, which fails if it already exists, so callers at the same time (in
    threads or processes) never get the same name. The new version is listed only
    once its version.json is saved, which must be the last file written for it.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    number = 1
    while True:
        name = f"v{number}"
        try:
            _version_dir(directory, name).mkdir(exist_ok=False)
        except FileExistsError:
            number += 1
            continue
        return name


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
