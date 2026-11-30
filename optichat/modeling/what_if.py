"""Creating a model version from another one and typed changes, the same for every
modeling language (odd/tasks/what-if-versions.md, T4 and T5: S4, S5, S7).

The parent version is restored with its language's `restore`, the changes are
applied with its `apply_changes`, and the result is solved and saved with the same
steps as a loaded model file (loading.save_solved_version). How a language gets a
complete model back lives only in its `save`/`restore`: Pyomo restores its pickled
model; GAMSPy runs its model file again and reapplies every change since the base
version.
"""

import json
import os
import shutil
import traceback
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from optichat.modeling.changes import (
    CODE_FILE_NAME,
    InvalidChangeError,
    ModelChange,
    change_warnings,
    validate_changes,
)
from optichat.modeling.diagnosis import Diagnosis
from optichat.modeling.loading import (
    LOAD_WAIT_SECONDS,
    SavedVersion,
    run_in_child,
    save_solved_version,
)
from optichat.modeling.persistence import (
    load_relaxation,
    load_structure,
    new_version,
    restore_model,
)
from optichat.modeling.registry import language_of
from optichat.modeling.solvers import Solver
from optichat.modeling.solving import solve
from optichat.modeling.structure import ModelStructure
from optichat.modeling.versions import Relaxation, VersionInfo

VERSION_WAIT_SECONDS: float = LOAD_WAIT_SECONDS
"""How long create_version waits for its child: the same limits as loading a model
file (LOAD_TIMEOUT_SECONDS to restore, change, solve and save, plus the time of
an infeasibility diagnosis and its margin)."""


class VersionError(Exception):
    """A new version could not be created after it was named (its solve failed,
    took too long or its process died); the message describes why, for the user.
    The failed version is removed, so it is never listed."""


@dataclass(frozen=True)
class CreatedVersion:
    """What create_version saved about the new version."""

    info: VersionInfo
    """Its version.json: its name, parent, the changes that created it (as
    validate_changes normalized them), status and objective."""
    structure: ModelStructure
    """Its content, independent of its modeling language."""
    diagnosis: Diagnosis | None
    """Why it is infeasible; None if solving did not find it infeasible."""
    warnings: tuple[str, ...]
    """Changes that applied without the effect they ask for (change_warnings)."""
    relaxation: Relaxation | None = None
    """What its relaxed constraints did (its relaxation.json); None if it has
    none."""


def create_version(
    directory: Path,
    parent: str,
    changes: Sequence[ModelChange],
    solver: Solver,
) -> CreatedVersion:
    """Create a new version in <directory> from the version `parent` and `changes`,
    applied in order, solved with `solver`, and return what is known about it.

    The changes are validated against the parent's structure before anything is
    written. The new version gets the next free name (new_version), and is
    restored, changed, solved and saved in a child process (the model may run user
    code) within VERSION_WAIT_SECONDS; its version.json is written last, so it is
    listed only once complete.

    Raise FileNotFoundError if `parent` has no saved structure and
    InvalidChangeError if a change cannot apply, writing nothing in both cases
    (a change only the restored model can tell is invalid raises it from the
    child, after removing the new directory); raise VersionError if creating it
    fails after it was named, removing its directory.
    """
    directory = Path(directory).resolve()
    structure = load_structure(directory, parent)
    changes = validate_changes(structure, changes)
    warnings = change_warnings(structure, changes)
    name = new_version(directory)
    try:
        saved = run_in_child(
            _create_version_in_process,
            (directory, parent, name, changes, solver),
            process_name=f"optichat-version-{name}",
            wait_seconds=VERSION_WAIT_SECONDS,
            describe=partial(_describe_error, parent=parent),
            label=_failure_label(parent),
            timeout_text="the changed model was not solved and saved",
            process_text="the version process",
            error=_child_error,
        )
    except BaseException:
        # Only the directory new_version just created for this call
        shutil.rmtree(directory / name, ignore_errors=True)
        raise
    return CreatedVersion(
        info=saved.info,
        structure=saved.structure,
        diagnosis=saved.diagnosis,
        warnings=warnings,
        relaxation=load_relaxation(directory, name),
    )


def _create_version_in_process(
    directory: Path,
    parent: str,
    name: str,
    changes: tuple[ModelChange, ...],
    solver: Solver,
) -> SavedVersion:
    """What create_version does in its child: restore `parent`, apply `changes`,
    solve and save it as the version `name`. Restoring may run user code, so only
    the child calls it.

    It works from the new version's directory, so whatever a code change's code
    writes with a relative path stays in the version it creates (a language
    whose restore runs its model file comes back to it before applying
    changes)."""
    os.chdir(directory / name)
    model = restore_model(directory, parent)
    model = language_of(model).apply_changes(model, changes)
    solved = solve(model, solver)
    return save_solved_version(
        solved, solver, directory, name, parent=parent, changes=changes
    )


def _failure_label(parent: str) -> str:
    return f"Could not create a new version of '{parent}'"


_INVALID_CHANGE = "\x00InvalidChangeError\x00"
"""Starts the description of an InvalidChangeError the child raised (a change
only the model itself can tell is invalid, e.g. a GAMS instance a condition
leaves out), followed by its position, entry and reason as JSON."""


def _describe_error(error: Exception, parent: str) -> str:
    """'Could not create a new version of '<parent>': Type: message', with
    "the change's code, line N: " before 'Type' and only the message's last
    line when a code change's code raised it (at its line N); for an
    InvalidChangeError, what _child_error rebuilds it from."""
    if isinstance(error, InvalidChangeError):
        return _INVALID_CHANGE + json.dumps([error.position, error.entry, error.reason])
    lines = [
        frame.lineno
        for frame in traceback.extract_tb(error.__traceback__)
        if frame.filename == CODE_FILE_NAME
    ]
    if not lines:
        return f"{_failure_label(parent)}: {type(error).__name__}: {error}"
    # Only the message's last line: the rest may quote the code, which the chat
    # never shows (design §3)
    text = str(error).strip().splitlines()
    last = text[-1].strip() if text else ""
    return (
        f"{_failure_label(parent)}: the change's code, line {lines[-1]}: "
        f"{type(error).__name__}: {last}"
    )


def _child_error(description: str) -> Exception:
    """The error create_version raises for a child's failure `description`:
    the InvalidChangeError the child raised, so the user gets the same message
    as for one validate_changes rejects, or else a VersionError."""
    if description.startswith(_INVALID_CHANGE):
        position, entry, reason = json.loads(description[len(_INVALID_CHANGE) :])
        return InvalidChangeError(position, entry, reason)
    return VersionError(description)
