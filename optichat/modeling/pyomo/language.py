from pathlib import Path
from typing import Any

import cloudpickle
import pyomo.environ as pyo

from optichat.modeling.base import ModelingLanguage
from optichat.modeling.diagnosis import ElasticModel, IisMember
from optichat.modeling.pyomo import diagnosis
from optichat.modeling.pyomo.extractor import extract_model_info
from optichat.modeling.pyomo.solver import make_solver, to_termination_condition
from optichat.modeling.pyomo.structure import model_structure
from optichat.modeling.solvers import Solver
from optichat.modeling.structure import ModelStructure
from optichat.modeling.termination import TerminationCondition

_MODEL_FILE = "model.pkl"
"""The file, in a saved version's directory, that holds the pickled model."""


class Pyomo(ModelingLanguage[pyo.ConcreteModel]):
    name = "Pyomo"

    def solve(
        self, model: pyo.ConcreteModel, solver: Solver, time_limit: float | None = None
    ) -> TerminationCondition:
        results = make_solver(solver, time_limit=time_limit).solve(model, tee=False)
        return to_termination_condition(results.solver.termination_condition, solver)

    def extract(
        self, model: pyo.ConcreteModel, termination_condition: TerminationCondition
    ) -> dict[str, Any]:
        return extract_model_info(model, termination_condition)

    def structure(
        self, model: pyo.ConcreteModel, termination_condition: TerminationCondition
    ) -> ModelStructure:
        return model_structure(model, termination_condition)

    def save(self, model: pyo.ConcreteModel, directory: Path) -> None:
        """Pickle the model (cloudpickle) to <directory>/model.pkl."""
        with open(Path(directory) / _MODEL_FILE, mode="wb") as file:
            cloudpickle.dump(model, file)

    def restore(self, directory: Path) -> pyo.ConcreteModel:
        """The model `save` pickled, without the dual suffix of its last solve."""
        with open(Path(directory) / _MODEL_FILE, mode="rb") as file:
            model = cloudpickle.load(file)
        # A dual suffix left from an earlier solve would interfere with the
        # constraints added to the restored model
        if hasattr(model, "dual"):
            model.del_component(model.dual)
        return model

    def elastic_model(self, model: pyo.ConcreteModel, solver: Solver) -> ElasticModel:
        return diagnosis.elastic_model(model, solver)

    def gurobi_iis(
        self, model: pyo.ConcreteModel, time_limit: float
    ) -> tuple[IisMember, ...] | None:
        return diagnosis.gurobi_iis(model, time_limit)
