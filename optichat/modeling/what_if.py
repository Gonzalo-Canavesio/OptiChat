"""Creating a model version from another one and typed changes, the same for every
modeling language (odd/tasks/what-if-versions.md, T4 and T5: S4, S5, S7).

The parent version is restored with its language's `restore`, the changes are
applied with its `apply_changes`, and the result is solved and saved with the same
steps as a loaded model file (loading.save_solved_version). How a language gets a
complete model back lives only in its `save`/`restore`: Pyomo restores its pickled
model; GAMSPy runs its model file again and reapplies every change since the base
version.
"""

import contextlib
import io
import json
import os
import shutil
import tempfile
import traceback
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from optichat.modeling.changes import (
    CODE_FILE_NAME,
    CodeChange,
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
    The failed version is removed, so it is never listed.

    `raised_in_child` tells the failures the child itself raised (restoring,
    changing, solving or saving the model failed, e.g. a code change's code
    raised or built a model the solve rejects) from those it did not (it took
    too long or its process died)."""

    def __init__(self, message: str, *, raised_in_child: bool = False) -> None:
        super().__init__(message)
        self.raised_in_child = raised_in_child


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


MAX_TRIAL_OUTPUT = 8000
"""Most characters of a trial's prints try_code returns: the last ones, after a
note saying how many were cut before them."""


@dataclass(frozen=True)
class TriedCode:
    """What a code trial (try_code) did on its scratch copy."""

    output: str
    """What the code printed, its last MAX_TRIAL_OUTPUT characters at most."""
    structure: ModelStructure | None
    """The solved scratch model's content (its solution included); None when the
    trial did not solve it or its code raised."""
    error: str | None
    """Why the code failed (its line and error), None when it ran."""


def try_code(
    directory: Path,
    parent: str,
    code: str,
    solver: Solver,
    *,
    solve: bool = True,
) -> TriedCode:
    """Run `code` on a scratch copy of the version `parent` in <directory>, as a
    code change would (with `model` and the language's names), solve it with
    `solver` unless `solve` is False, and return its prints, the solved
    structure and its error; nothing is saved and no version is created
    (odd/tasks/modeler-repl-variants.md, S2).

    It runs in a child process from a temporary directory, removed afterwards,
    so whatever the code writes is gone. Raise FileNotFoundError if `parent`
    has no saved structure, InvalidChangeError if the code cannot be a code
    change (e.g. too long), and VersionError if the child takes too long, dies,
    or cannot restore the version; an error of the code itself, or of solving
    what it built, comes back in the result with the prints before it.
    """
    directory = Path(directory).resolve()
    structure = load_structure(directory, parent)
    (change,) = validate_changes(
        structure, [CodeChange(description="trial", code=code)]
    )
    scratch = Path(tempfile.mkdtemp(prefix="optichat-trial-"))
    try:
        return run_in_child(
            _try_code_in_process,
            (directory, parent, scratch, change, solver, solve),
            process_name=f"optichat-trial-{parent}",
            wait_seconds=VERSION_WAIT_SECONDS,
            describe=partial(_describe_error, parent=parent),
            label=_trial_label(parent),
            timeout_text="the trial did not finish",
            process_text="the trial process",
            error=_child_error,
        )
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _try_code_in_process(
    directory: Path,
    parent: str,
    scratch: Path,
    change: ModelChange,
    solver: Solver,
    do_solve: bool,
) -> TriedCode:
    """What try_code does in its child: restore `parent`, then, capturing what
    it prints, apply the code `change` and solve the result if `do_solve`."""
    os.chdir(scratch)
    model = restore_model(directory, parent)
    printed = io.StringIO()
    structure = None
    error = None
    with contextlib.redirect_stdout(printed):
        try:
            model = language_of(model).apply_changes(model, (change,))
            if do_solve:
                structure = solve(model, solver).structure()
        except Exception as e:
            error = _raised_description(e, parent, label=_trial_label(parent))
    return TriedCode(_last_output(printed.getvalue()), structure, error)


def _trial_label(parent: str) -> str:
    return f"The trial on '{parent}' failed"


def _last_output(text: str) -> str:
    """`text`, or its last MAX_TRIAL_OUTPUT characters after a note."""
    if len(text) <= MAX_TRIAL_OUTPUT:
        return text
    cut = len(text) - MAX_TRIAL_OUTPUT
    return f"[the first {cut} characters of the output are cut]\n" + text[cut:]


_INVALID_CHANGE = "\x00InvalidChangeError\x00"
"""Starts the description of an InvalidChangeError the child raised (a change
only the model itself can tell is invalid, e.g. a GAMS instance a condition
leaves out), followed by its position, entry and reason as JSON."""


def _describe_error(error: Exception, parent: str) -> str:
    """'Could not create a new version of '<parent>': Type: message', with
    "the change's code, line N: " before 'Type' and only the message's last
    line when a code change's code raised it (at its line N), after
    _RAISED_IN_CHILD; for an InvalidChangeError, what _child_error rebuilds it
    from."""
    if isinstance(error, InvalidChangeError):
        return _INVALID_CHANGE + json.dumps([error.position, error.entry, error.reason])
    return _RAISED_IN_CHILD + _raised_description(error, parent)


def _raised_description(
    error: Exception, parent: str, label: str | None = None
) -> str:
    label = label or _failure_label(parent)
    lines = [
        frame.lineno
        for frame in traceback.extract_tb(error.__traceback__)
        if frame.filename == CODE_FILE_NAME
    ]
    if not lines:
        return f"{label}: {type(error).__name__}: {error}"
    # Only the message's last line: the rest may quote the code, which the chat
    # never shows (design §3)
    text = str(error).strip().splitlines()
    last = text[-1].strip() if text else ""
    return (
        f"{label}: the change's code, line {lines[-1]}: "
        f"{type(error).__name__}: {last}"
    )


_RAISED_IN_CHILD = "\x00raised\x00"
"""Starts the description of any other error the child raised, so it is told
apart from a timeout or a dead process (run_in_child's own descriptions)."""


def _child_error(description: str) -> Exception:
    """The error create_version raises for a child's failure `description`:
    the InvalidChangeError the child raised, so the user gets the same message
    as for one validate_changes rejects, or else a VersionError, which tells
    whether the child raised it."""
    if description.startswith(_INVALID_CHANGE):
        position, entry, reason = json.loads(description[len(_INVALID_CHANGE) :])
        return InvalidChangeError(position, entry, reason)
    if description.startswith(_RAISED_IN_CHILD):
        return VersionError(description[len(_RAISED_IN_CHILD) :], raised_in_child=True)
    return VersionError(description)
