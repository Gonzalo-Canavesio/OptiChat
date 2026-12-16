import os
import pickle
import subprocess
import sys
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from multiprocessing.connection import Connection
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from typing import Any

from optichat.modeling.core.diagnosis import (
    DIAGNOSIS_TIME_LIMIT_SECONDS,
    Diagnosis,
    diagnose,
    failed_diagnosis,
)
from optichat.modeling.core.solvers import Solver
from optichat.modeling.core.structure import ModelStructure
from optichat.modeling.core.termination import is_infeasible
from optichat.modeling.execution.changes import CodeChange
from optichat.modeling.execution.child import child_environment, kill_tree
from optichat.modeling.execution.model_file import run_model_file
from optichat.modeling.languages.base import ModelingLanguage
from optichat.modeling.languages.registry import find_model
from optichat.modeling.lifecycle.persistence import (
    save,
    save_diagnosis,
    save_structure,
    save_version_info,
)
from optichat.modeling.lifecycle.solving import SolvedModel, solve
from optichat.modeling.lifecycle.version_info import VersionInfo

LOAD_TIMEOUT_SECONDS: float = 120
"""How long loading, solving and saving one model file may take."""

_DIAGNOSIS_MARGIN_SECONDS: float = 10
"""Extra wait for a diagnosis: a solver may overrun its time limit a little, and
the diagnosis is saved after its time limit."""

LOAD_WAIT_SECONDS = (
    LOAD_TIMEOUT_SECONDS + DIAGNOSIS_TIME_LIMIT_SECONDS + _DIAGNOSIS_MARGIN_SECONDS
)
"""How long the parent waits for the loading child: loading, solving and saving,
plus the infeasibility diagnosis of an infeasible model."""

_EXIT_GRACE_SECONDS = 5
"""How long the child may take to exit after sending its result."""


class ModelFileError(Exception):
    """A model file could not be loaded; the message describes why, for the user."""


@dataclass(frozen=True)
class LoadedModel:
    """What the loading child sends back about a model it loaded, solved and saved."""

    modeling_language: str
    """The name of the language it is written in (ModelingLanguage.name)."""
    structure: ModelStructure
    """Its content, independent of its modeling language."""
    diagnosis: Diagnosis | None
    """Why it is infeasible; None if solving did not find it infeasible."""


def base_version(model_path: str | Path) -> str:
    """The version a model file is saved as when it is loaded: its file name
    without extension (e.g. "diet" for "model/diet.py")."""
    return os.path.splitext(os.path.basename(model_path))[0]


def describe_load_error(error: Exception, model_path: str) -> str:
    """'<file>, line N: Type: message', with the model's own line if it raised."""
    if isinstance(error, ModelFileError):
        return str(error)
    model_file = os.path.abspath(model_path)
    frames = [
        f
        for f in traceback.extract_tb(error.__traceback__)
        if os.path.abspath(f.filename) == model_file
    ]
    where = os.path.basename(model_path)
    if frames:
        where += f", line {frames[-1].lineno}"
    return f"{where}: {type(error).__name__}: {error}"


def load_model_file(
    model_path: str,
    solver: Solver,
    directory: Path,
) -> LoadedModel:
    """Load the model file in a child process, solve it with `solver`, save it, its
    structure, its diagnosis if it is infeasible, and its version.json (the base
    version, without parent) in <directory>/<base_version(model_path)>/ and return
    what is known about it (see LoadedModel).

    Raises ModelFileError if the file fails, does not finish within
    LOAD_WAIT_SECONDS or its process dies. A failed diagnosis is not a failure
    of the load.
    """
    model_path = os.path.abspath(model_path)
    name = os.path.basename(model_path)
    return run_in_child(
        _load_model_file_in_process,
        (model_path, solver, Path(directory).resolve()),
        process_name=f"optichat-load-{name}",
        wait_seconds=LOAD_WAIT_SECONDS,
        describe=partial(describe_load_error, model_path=model_path),
        label=name,
        timeout_text="the model did not load",
        process_text="the model process",
        error=ModelFileError,
    )


def run_in_child[T](
    function: Callable[..., T],
    args: tuple[Any, ...],
    *,
    process_name: str,
    wait_seconds: float,
    describe: Callable[[Exception], str],
    label: str,
    timeout_text: str,
    process_text: str,
    error: Callable[[str], Exception],
) -> T:
    """Run `function(*args)` in a new process and return its result.

    `function`, `args`, `describe` and the result must be picklable. Raise
    `error(message)`, with a message for the user, if `function` raises (the
    message is `describe` of what it raised), does not finish within
    `wait_seconds` ("<label>: TimeoutError: <timeout_text> within N seconds"), or
    its process dies ("<label>: RuntimeError: <process_text> exited with code
    N"). The process never outlives this call, nor (on Linux) does any process it
    started (child.kill_tree). It stays in this process's group, so a Ctrl+C
    reaches it as before, and on Linux it dies with this process. It starts from
    a clean explicit environment (child.child_environment), so the server's API
    keys and tokens never reach it, not even in its initial environment block.
    """
    read_descriptor, write_descriptor = os.pipe()
    receiver = Connection(read_descriptor, writable=False)
    try:
        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                _BOOTSTRAP,
                str(write_descriptor),
                str(os.getpid()),
                process_name,
            ],
            stdin=subprocess.PIPE,
            pass_fds=(write_descriptor,),
            env=child_environment(os.environ),
        )
    except BaseException:
        receiver.close()
        raise
    finally:
        os.close(write_descriptor)
    try:
        _send_job(process, function, args, describe)
        if not receiver.poll(wait_seconds):
            raise error(
                f"{label}: TimeoutError: {timeout_text} within {wait_seconds:g} seconds"
            )
        try:
            result = receiver.recv()
        except EOFError:
            _end(process, grace_seconds=_EXIT_GRACE_SECONDS)
            raise error(
                f"{label}: RuntimeError: {process_text} exited with code "
                f"{process.returncode}"
            ) from None
        # The child closes its end when it is done (EOF), then exits
        receiver.poll(_EXIT_GRACE_SECONDS)
        _end(process, grace_seconds=_EXIT_GRACE_SECONDS)
    finally:
        _end(process, grace_seconds=0)
        receiver.close()

    if result[0] == "error":
        _, description, details = result
        raise error(description)
    _, value = result
    return value


_BOOTSTRAP = (
    "import pickle, sys\n"
    "sys.path[:] = pickle.load(sys.stdin.buffer)\n"
    "from optichat.modeling.execution.child import main\n"
    "main(sys.stdin.buffer, int(sys.argv[1]), int(sys.argv[2]))\n"
)
"""The program of a run_in_child process: take this process's sys.path, then
run optichat.modeling.execution.child.main. Its arguments are the descriptor of
the result pipe, the pid of this process and the process name (only shown by
ps)."""


def _send_job(
    process: subprocess.Popen[bytes],
    function: Callable[..., Any],
    args: tuple[Any, ...],
    describe: Callable[[Exception], str],
) -> None:
    """Write to the child's standard input this process's sys.path, then the
    pickled (function, args, describe). A child that dies before reading them is
    reported by run_in_child as a process that exited."""
    job = bytes(ForkingPickler.dumps((function, args, describe)))
    assert process.stdin is not None
    try:
        pickle.dump(list(sys.path), process.stdin)
        pickle.dump(job, process.stdin)
        process.stdin.close()
    except BrokenPipeError:
        pass


def _end(process: subprocess.Popen[bytes], *, grace_seconds: float) -> None:
    """Let the child exit by itself within `grace_seconds` (so its exit code is
    its own), then kill it with every process it started (child.kill_tree) and
    reap it. The tree is killed before the child is reaped, so its pid cannot
    belong to another process yet."""
    if process.returncode is not None:
        return
    try:
        process.wait(grace_seconds)
        return
    except subprocess.TimeoutExpired:
        pass
    kill_tree(process.pid, include_root=True)
    process.wait()


def _load_model_file_in_process(
    model_path: str, solver: Solver, directory: Path
) -> LoadedModel:
    """What load_model_file does, in this process: run the model file, solve it,
    save it as the base version (save_solved_version) in
    <directory>/<base_version(model_path)>/, and return what is known about it.
    Changes the process (see _run_model_file), so only the loading child calls
    it."""
    _, model = _run_model_file(model_path)
    solved = solve(model, solver)
    saved = save_solved_version(
        solved, solver, directory, base_version(model_path), parent=None, change=None
    )
    return LoadedModel(
        modeling_language=solved.language.name,
        structure=saved.structure,
        diagnosis=saved.diagnosis,
    )


@dataclass(frozen=True)
class SavedVersion:
    """What save_solved_version saved about one version."""

    info: VersionInfo
    """Its version.json."""
    structure: ModelStructure
    """Its content, independent of its modeling language."""
    diagnosis: Diagnosis | None
    """Why it is infeasible; None if solving did not find it infeasible."""


def save_solved_version(
    solved: SolvedModel,
    solver: Solver,
    directory: Path,
    version: str,
    parent: str | None,
    change: CodeChange | None,
) -> SavedVersion:
    """Save a model just solved with `solver` as <directory>/<version>/: the model
    and its structure, its diagnosis (with `solver`) if it is infeasible, and last
    its version.json, created now from `parent` with `change`, so the version is
    listed only once complete. The same steps for a loaded model file (the base
    version) and for a version created from another (what_if.create_version)."""
    structure = solved.structure()
    save(solved, directory, version)
    save_structure(directory, version, structure)
    diagnosis = None
    if is_infeasible(solved.termination_condition):
        diagnosis = _diagnose(solved, solver)
        save_diagnosis(directory, version, diagnosis)
    info = VersionInfo(
        name=version,
        parent=parent,
        created_at=datetime.now(UTC),
        status=structure.solution.status,
        objective_value=structure.solution.objective_value,
        change=change,
    )
    save_version_info(directory, info)
    return SavedVersion(info=info, structure=structure, diagnosis=diagnosis)


def _diagnose(solved: SolvedModel, solver: Solver) -> Diagnosis:
    """The infeasibility diagnosis of the solved model, with `solver` (and its IIS
    when `solver` is Gurobi); any error makes it a "failed" diagnosis."""
    language, model = solved.language, solved.model
    iis = partial(language.gurobi_iis, model) if solver is Solver.GUROBI else None
    try:
        return diagnose(lambda: language.elastic_model(model, solver), iis=iis)
    except Exception as e:
        return failed_diagnosis(f"{type(e).__name__}: {e}")


def _run_model_file(model_path: Path | str) -> tuple[ModelingLanguage[Any], Any]:
    """Run the model file from its own directory and return its language and model.

    It changes the process (see model_file.run_model_file), so it must run in its
    own process (the loading child). Raises ValueError if the file is not a .py
    file or does not define exactly one model, and whatever the file itself raises.
    """
    return find_model(run_model_file(model_path))
