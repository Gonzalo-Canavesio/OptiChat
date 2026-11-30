import json
import os
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

import gamspy as gp
from pydantic import TypeAdapter

from optichat.modeling.base import ModelingLanguage
from optichat.modeling.changes import ModelChange
from optichat.modeling.diagnosis import ElasticModel, IisMember
from optichat.modeling.gamspy.changes import apply_changes as apply_model_changes
from optichat.modeling.gamspy.changes import relaxation
from optichat.modeling.gamspy.diagnosis import elastic_model, gurobi_iis
from optichat.modeling.gamspy.solver import solve_gamspy_model
from optichat.modeling.gamspy.structure import model_structure
from optichat.modeling.model_file import run_model_file
from optichat.modeling.solvers import Solver
from optichat.modeling.structure import ModelStructure
from optichat.modeling.termination import TerminationCondition
from optichat.modeling.versions import save_relaxation

_REPLAY_FILE = "gamspy.json"
"""The file, in a saved version's directory, with what `restore` replays:
"model_file" (the path of the model file it was loaded from, relative to that
directory, so a chat's directory can move with its uploads), "model_name" and
"changes" (every change applied since it was loaded, in order).

A restored GAMSPy container (gp.deserialize) solves, but its equations come back
as text, so its structure and diagnosis cannot be extracted
(odd/tasks/what-if-versions.md, L3): the model is rebuilt from its file instead."""

_MODEL_FILE = "_optichat_model_file"
"""The attribute of a gp.Model found in a model file (GAMSPy.find_model) holding
that file's absolute Path."""

_CHANGES = "_optichat_changes"
"""The attribute of a gp.Model holding every change GAMSPy.apply_changes applied
to it, in order, as a tuple."""

_CHANGES_ADAPTER = TypeAdapter(tuple[ModelChange, ...])


class _SnapshotIteratedSet(set):
    """A set iterated over a copy of itself, so one thread can iterate it while
    another adds to it."""

    def __iter__(self):
        return iter(set.copy(self))


def _share_autogen_symbols_between_threads() -> None:
    """Model._autogen_symbols is shared by every gp.Model of the process, and runs
    of different chats build models in their REPL threads at the same time (which
    adds to it) while GAMSPy may be iterating it in another one (e.g. toLatex)."""
    symbols = gp.Model._autogen_symbols
    if not isinstance(symbols, _SnapshotIteratedSet):
        gp.Model._autogen_symbols = _SnapshotIteratedSet(symbols)


_share_autogen_symbols_between_threads()


class GAMSPy(ModelingLanguage[gp.Model]):
    name = "GAMSPy"

    def find_model(self, module: ModuleType) -> gp.Model | None:
        """The model `module` defines (see ModelingLanguage.find_model), which
        remembers the file `module` was run from, so `save` can replay it."""
        model = super().find_model(module)
        if model is not None and getattr(module, "__file__", None):
            setattr(model, _MODEL_FILE, Path(module.__file__).resolve())  # type: ignore[arg-type]
        return model

    def solve(
        self, model: gp.Model, solver: Solver, time_limit: float | None = None
    ) -> TerminationCondition:
        return solve_gamspy_model(model, solver, time_limit=time_limit)

    def structure(
        self, model: gp.Model, termination_condition: TerminationCondition
    ) -> ModelStructure:
        return model_structure(model, termination_condition)

    def apply_changes(
        self, model: gp.Model, changes: Sequence[ModelChange]
    ) -> gp.Model:
        """Apply `changes` (see gamspy/changes.py) and add them to the ones the
        model remembers, which `save` keeps for `restore` to replay; return the
        model to use from then on (a new gp.Model after deactivating a whole
        equation), which remembers them."""
        applied = apply_model_changes(model, changes)
        setattr(applied, _CHANGES, (*getattr(model, _CHANGES, ()), *changes))
        return applied

    def save(self, model: gp.Model, directory: Path) -> None:
        """Write <directory>/gamspy.json: the model file the model was found in,
        its name and every change applied to it since, which is all `restore`
        replays. The model file and the data files it reads from its directory
        are not copied: a chat keeps its uploaded files for its whole life.
        With relaxed equations, also what they did in its last solve
        (versions.save_relaxation).

        Raise ValueError if the model was not found in a model file (find_model).
        """
        model_file = getattr(model, _MODEL_FILE, None)
        if model_file is None:
            raise ValueError(
                f"The GAMSPy model '{model.name}' was not loaded from a model file, "
                "so it cannot be saved."
            )
        directory = Path(directory).resolve()
        replay = {
            "model_file": os.path.relpath(model_file, directory),
            "model_name": model.name,
            "changes": _CHANGES_ADAPTER.dump_python(
                getattr(model, _CHANGES, ()), mode="json"
            ),
        }
        (directory / _REPLAY_FILE).write_text(json.dumps(replay), encoding="utf-8")
        relaxed = relaxation(model)
        if relaxed is not None:
            save_relaxation(directory, relaxed)

    def restore(self, directory: Path) -> gp.Model:
        """The model `save` wrote into `directory`, not solved: its model file run
        again from its own directory (run_model_file, which runs user code and
        changes the process, so only a child process may call it) and its changes
        applied again, in order, from the directory the caller works in (a code
        change's code runs again too). Nothing is written into `directory`.

        Raise FileNotFoundError if the model file no longer exists and ValueError
        if gamspy.json is not valid (e.g. a version saved before T5, as a
        serialized container) or the file no longer defines that model.
        """
        directory = Path(directory).resolve()
        replay_file = directory / _REPLAY_FILE
        try:
            replay = json.loads(replay_file.read_text(encoding="utf-8"))
        except ValueError as e:
            raise ValueError(f"Invalid {replay_file}: {type(e).__name__}: {e}") from e
        if isinstance(replay, dict) and "autogen_symbols" in replay:
            raise ValueError(
                f"{replay_file} is from a GAMSPy version saved before versions "
                "re-ran the model file, so it cannot be restored; load the model "
                "file again."
            )
        try:
            model_file = (directory / replay["model_file"]).resolve()
            model_name = replay["model_name"]
            changes = _CHANGES_ADAPTER.validate_python(replay["changes"])
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"Invalid {replay_file}: {type(e).__name__}: {e}") from e
        if not model_file.is_file():
            raise FileNotFoundError(
                f"The model file {model_file} no longer exists, and a GAMSPy "
                "version is restored by running it again."
            )
        cwd = os.getcwd()
        model = self.find_model(run_model_file(model_file))
        # The changes run from the caller's directory, as when they were made
        # (what_if: the new version's), not from the model file's
        os.chdir(cwd)
        if model is None or model.name != model_name:
            raise ValueError(
                f"The model file {model_file} no longer defines the GAMSPy model "
                f"'{model_name}'."
            )
        return self.apply_changes(model, changes)

    def elastic_model(self, model: gp.Model, solver: Solver) -> ElasticModel:
        return elastic_model(model, solver)

    def gurobi_iis(
        self, model: gp.Model, time_limit: float
    ) -> tuple[IisMember, ...] | None:
        return gurobi_iis(model, time_limit)
