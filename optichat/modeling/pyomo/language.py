from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cloudpickle
import pyomo.environ as pyo

from optichat.modeling.base import ModelingLanguage
from optichat.modeling.changes import ModelChange
from optichat.modeling.diagnosis import ElasticModel, IisMember
from optichat.modeling.pyomo import diagnosis, duals
from optichat.modeling.pyomo.changes import apply_changes as apply_model_changes
from optichat.modeling.pyomo.extractor import extract_model_info
from optichat.modeling.pyomo.solver import make_solver, to_termination_condition
from optichat.modeling.pyomo.structure import model_structure
from optichat.modeling.solvers import Solver
from optichat.modeling.structure import ModelStructure
from optichat.modeling.termination import TerminationCondition, has_solution

_MODEL_FILE = "model.pkl"
"""The file, in a saved version's directory, that holds the pickled model."""


class Pyomo(ModelingLanguage[pyo.ConcreteModel]):
    name = "Pyomo"

    def solve(
        self, model: pyo.ConcreteModel, solver: Solver, time_limit: float | None = None
    ) -> TerminationCondition:
        reads_duals = duals.prepare(model, solver)
        pyomo_solver = make_solver(solver, time_limit=time_limit)
        results = pyomo_solver.solve(model, tee=False)
        condition = to_termination_condition(
            results.solver.termination_condition, solver
        )
        if reads_duals:
            duals.collect(model, solver, pyomo_solver, has_solution(condition))
        return condition

    def extract(
        self, model: pyo.ConcreteModel, termination_condition: TerminationCondition
    ) -> dict[str, Any]:
        return extract_model_info(model, termination_condition)

    def structure(
        self, model: pyo.ConcreteModel, termination_condition: TerminationCondition
    ) -> ModelStructure:
        return model_structure(model, termination_condition)

    def apply_changes(
        self, model: pyo.ConcreteModel, changes: Sequence[ModelChange]
    ) -> None:
        apply_model_changes(model, changes)

    def save(self, model: pyo.ConcreteModel, directory: Path) -> None:
        """Pickle the model (cloudpickle) to <directory>/model.pkl."""
        with open(Path(directory) / _MODEL_FILE, mode="wb") as file:
            cloudpickle.dump(model, file)

    def restore(self, directory: Path) -> pyo.ConcreteModel:
        """The model `save` pickled, without the dual and reduced cost suffixes of
        its last solve."""
        with open(Path(directory) / _MODEL_FILE, mode="rb") as file:
            model = cloudpickle.load(file)
        # Suffixes left from an earlier solve would interfere with the
        # constraints added to the restored model
        duals.remove_suffixes(model)
        return model

    def elastic_model(self, model: pyo.ConcreteModel, solver: Solver) -> ElasticModel:
        return diagnosis.elastic_model(model, solver)

    def gurobi_iis(
        self, model: pyo.ConcreteModel, time_limit: float
    ) -> tuple[IisMember, ...] | None:
        return diagnosis.gurobi_iis(model, time_limit)
