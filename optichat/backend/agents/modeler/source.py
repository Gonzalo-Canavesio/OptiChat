"""The source of the model a chat loaded, as the modeler's instruction shows it
(S15): the files the chat loaded, each labeled with its name, within
MAX_SOURCE_CHARS characters."""

import codecs
import logging
from pathlib import Path

from optichat.backend.agents.modeler.prompt import MAX_SOURCE_CHARS, SOURCE_HEADER

logger = logging.getLogger(__name__)

_CODE_SUFFIXES = (".mod", ".run", ".gms", ".inc")
"""Model code other than the .py model file (e.g. AMPL's .mod and .run files),
shown after it and before the data files."""


def model_source(model_dir: Path | None, base_version: str = "") -> str:
    """The section of the modeler's instruction that shows the files in
    `model_dir`, the files the chat loaded: the .py model file first, then the
    other model code (.mod, .run...), then the data files, each labeled with its
    name, after SOURCE_HEADER naming `base_version`, the version they are.
    Files that are not text are left out. The files shown take at most
    MAX_SOURCE_CHARS characters: the file that reaches the cap is cut there, and
    those after it are only named, each with a note.

    Empty when there is nothing to show: no directory, no text file in it, or
    it cannot be read; the modeler then works without it.
    """
    if model_dir is None:
        return ""
    try:
        paths = sorted(
            (p for p in model_dir.iterdir() if p.is_file()), key=_display_order
        )
    except OSError:
        return ""
    left = MAX_SOURCE_CHARS
    shown: list[str] = []
    for path in paths:
        if left <= 0:
            if _is_text(path):
                shown.append(
                    f"File {path.name}: not shown, the source shown is capped at "
                    f"{MAX_SOURCE_CHARS} characters.\n"
                )
            continue
        text = _read_text(path, left + 1)
        if text is None:
            continue
        if len(text) > left:
            text = (
                f"{text[:left]}\n[truncated: the source shown is capped at "
                f"{MAX_SOURCE_CHARS} characters; read the rest of the model with "
                "list_components and get_component]\n"
            )
            left = 0
        else:
            left -= len(text)
        shown.append(f"File {path.name}:\n{text}")
    if not shown:
        return ""
    return SOURCE_HEADER.format(version=base_version) + "\n".join(shown)


def _display_order(path: Path) -> tuple[int, str]:
    suffix = path.suffix.lower()
    rank = 0 if suffix == ".py" else 1 if suffix in _CODE_SUFFIXES else 2
    return rank, path.name


def _read_text(path: Path, chars: int) -> str | None:
    """At most the first `chars` characters of the file, None if it is not
    text (not valid UTF-8, or it has a NUL character) or cannot be read."""
    try:
        with path.open("rb") as file:
            data = file.read(chars * 4)  # a UTF-8 character takes at most 4 bytes
    except OSError:
        logger.warning("Could not read the model file %s", path)
        return None
    try:
        text = codecs.getincrementaldecoder("utf-8")().decode(data, final=False)
    except UnicodeDecodeError:
        return None
    return None if "\x00" in text else text[:chars]


def _is_text(path: Path) -> bool:
    return _read_text(path, 1024) is not None
