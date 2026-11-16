import importlib.util
import multiprocessing
import os
import sys
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

from optichat.modeling.base import ModelingLanguage
from optichat.modeling.changes import ModelChange
from optichat.modeling.diagnosis import (
    DIAGNOSIS_TIME_LIMIT_SECONDS,
    Diagnosis,
    diagnose,
    failed_diagnosis,
)
from optichat.modeling.persistence import (
    save,
    save_diagnosis,
    save_structure,
    save_version_info,
)
from optichat.modeling.registry import find_model
from optichat.modeling.solvers import Solver
from optichat.modeling.solving import SolvedModel, solve
from optichat.modeling.structure import ModelStructure
from optichat.modeling.termination import is_infeasible
from optichat.modeling.versions import VersionInfo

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
    info: dict[str, Any]
    """Its info, in the models_dictionary format (SolvedModel.extract). Legacy:
    see the `extract` docstring in modeling/base.py."""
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
    """Run `function(*args)` in a new spawned process and return its result.

    `function`, `args`, `describe` and the result must be picklable. Raise
    `error(message)`, with a message for the user, if `function` raises (the
    message is `describe` of what it raised), does not finish within
    `wait_seconds` ("<label>: TimeoutError: <timeout_text> within N seconds"), or
    its process dies ("<label>: RuntimeError: <process_text> exited with code
    N"). The process never outlives this call.
    """
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(
        target=_child_main,
        args=(sender, function, args, describe),
        name=process_name,
    )
    process.start()
    sender.close()
    try:
        if not receiver.poll(wait_seconds):
            raise error(
                f"{label}: TimeoutError: {timeout_text} within {wait_seconds:g} seconds"
            )
        try:
            result = receiver.recv()
        except EOFError:
            process.join(_EXIT_GRACE_SECONDS)
            raise error(
                f"{label}: RuntimeError: {process_text} exited with code "
                f"{process.exitcode}"
            ) from None
        process.join(_EXIT_GRACE_SECONDS)
    finally:
        if process.is_alive():
            process.kill()
            process.join()
        receiver.close()

    if result[0] == "error":
        _, description, details = result
        raise error(description)
    _, value = result
    return value


def _child_main(
    sender: Connection,
    function: Callable[..., Any],
    args: tuple[Any, ...],
    describe: Callable[[Exception], str],
) -> None:
    """Entry point of a run_in_child process: send ("ok", function(*args)) or
    ("error", description, traceback)."""
    try:
        try:
            sender.send(("ok", function(*args)))
        except Exception as e:
            sender.send(("error", describe(e), traceback.format_exc()))
    finally:
        sender.close()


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
    info = solved.extract()
    saved = save_solved_version(
        solved, solver, directory, base_version(model_path), parent=None, changes=()
    )
    return LoadedModel(
        modeling_language=solved.language.name,
        info=info,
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
    changes: Sequence[ModelChange],
) -> SavedVersion:
    """Save a model just solved with `solver` as <directory>/<version>/: the model
    and its structure, its diagnosis (with `solver`) if it is infeasible, and last
    its version.json, created now from `parent` with `changes`, so the version is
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
        changes=tuple(changes),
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

    It changes the process's cwd, sys.path and sys.modules, so it must run in its
    own process (the loading child). Raises ValueError if the file is not a .py
    file or does not define exactly one model, and whatever the file itself raises.
    """
    model_path = os.path.abspath(model_path)
    if not model_path.endswith(".py"):
        raise ValueError(
            "Unsupported model file format: "
            f"{os.path.basename(model_path)}. Must be .py"
        )

    base_dir = os.path.dirname(model_path)
    os.chdir(base_dir)
    sys.path.insert(0, base_dir)

    # IMPORTANT: do NOT register the model module in sys.modules before pickling.
    # If cloudpickle sees the module in sys.modules it stores a lightweight
    # reference ("module: loaded_model, fn: supply_rule") instead of the actual
    # bytecode, which can't be loaded by another process. Kept out of sys.modules,
    # the functions are pickled by value, so the .pkl is self-contained and loads
    # without the .py file.
    spec = importlib.util.spec_from_file_location("loaded_model", model_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load {os.path.basename(model_path)} as a module.")
    module = importlib.util.module_from_spec(spec)
    modules_before = set(sys.modules)
    spec.loader.exec_module(module)
    # Helper modules the model imported from its directory are pickled by value too
    for name in set(sys.modules) - modules_before:
        module_file = getattr(sys.modules[name], "__file__", None) or ""
        if os.path.abspath(module_file).startswith(base_dir + os.sep):
            del sys.modules[name]

    return find_model(module)
