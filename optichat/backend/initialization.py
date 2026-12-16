"""Chat initialization: what is known about a chat's model once it is loaded
(`InitializedModel`) and how it is obtained (`initialize_chat`)."""

from pathlib import Path
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from optichat.modeling.core.diagnosis import Diagnosis
from optichat.modeling.core.solvers import Solver
from optichat.modeling.core.structure import ModelStructure
from optichat.modeling.languages.registry import get_language, language_names
from optichat.modeling.lifecycle.loading import ModelFileError, load_model_file


def _registered_language(name: str) -> str:
    """The name, if registry.LANGUAGES, the languages OptiChat supports, has it."""
    return get_language(name).name  # raises ValueError if it is not registered


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class UploadedFile(_Frozen):
    """A file uploaded with the model, which the illustrator can ask to read."""

    name: str = Field(min_length=1)
    """File name, without any folder."""
    size_bytes: int = Field(ge=0)
    line_count: int | None = Field(ge=0)
    """Its number of lines, None if it is not text the illustrator can read"""


def uploaded_text(path: Path) -> str | None:
    """The text of an uploaded file, None if it is not text: not valid UTF-8, or it
    has a NUL character (a binary file)."""
    try:
        text = path.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        return None
    return None if "\x00" in text else text


class InitializedModel(_Frozen):
    modeling_language: Annotated[str, AfterValidator(_registered_language)]
    """Name of the modeling language it is written in (e.g. "Pyomo", "AMPL"), one
    of those in registry.LANGUAGES."""
    source_code: str
    """The model file as the user uploaded it."""
    uploaded_files: tuple[UploadedFile, ...] = ()
    """The other files uploaded with it (data, helper modules...), without their
    content"""
    structure: ModelStructure
    """Its components and solution, as its modeling language extracted them."""


class ModelLoadError(Exception):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(
            f"The model could not be loaded ({reason}). Check that the .py file "
            f"defines a {language_names()} model and that every data file it reads "
            "was uploaded."
        )


def initialize_chat(
    model_path: Path, solver: Solver, model_objects_dir: Path
) -> tuple[InitializedModel, Diagnosis | None]:
    """Load, solve and save the chat's model and return what is known about it (its
    language, source code, the files uploaded with it and its structure) and its
    infeasibility diagnosis, None if the model is not infeasible.

    Raises ModelLoadError if the model cannot be loaded.
    """
    uploaded_files = _uploaded_files(model_path)
    source_code = model_path.read_text(encoding="utf-8", errors="replace")
    try:
        loaded = load_model_file(str(model_path), solver, model_objects_dir)
    except ModelFileError as e:
        raise ModelLoadError(str(e)) from e
    model = InitializedModel(
        modeling_language=loaded.modeling_language,
        source_code=source_code,
        uploaded_files=uploaded_files,
        structure=loaded.structure,
    )
    return model, loaded.diagnosis


def _uploaded_files(model_path: Path) -> tuple[UploadedFile, ...]:
    """The regular files next to the model, other than the model, sorted by name."""
    return tuple(
        _uploaded_file(path)
        for path in sorted(model_path.parent.iterdir(), key=lambda p: p.name)
        if path.is_file() and path.name != model_path.name
    )


def _uploaded_file(path: Path) -> UploadedFile:
    text = uploaded_text(path)
    return UploadedFile(
        name=path.name,
        size_bytes=path.stat().st_size,
        line_count=None if text is None else len(text.splitlines()),
    )
