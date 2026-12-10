from collections.abc import Sequence
from pathlib import Path

import cloudpickle
import pyomo.environ as pyo

from optichat.modeling.base import ModelingLanguage
from optichat.modeling.changes import ModelChange
from optichat.modeling.diagnosis import ElasticModel, IisMember
from optichat.modeling.pyomo import diagnosis, duals
from optichat.modeling.pyomo.changes import apply_changes as apply_model_changes
from optichat.modeling.pyomo.solver import make_solver, results_termination_condition
from optichat.modeling.pyomo.structure import model_structure
from optichat.modeling.solvers import Solver
from optichat.modeling.structure import ModelStructure
from optichat.modeling.termination import (
    TerminationCondition,
    has_solution,
    stopped_by_limit,
)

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
        condition = results_termination_condition(results, solver)
        if reads_duals:
            # a solve cut short has no duals, even with a solution
            has_duals = has_solution(condition) and not stopped_by_limit(condition)
            duals.collect(model, solver, pyomo_solver, has_duals)
        return condition

    def structure(
        self, model: pyo.ConcreteModel, termination_condition: TerminationCondition
    ) -> ModelStructure:
        return model_structure(model, termination_condition)

    def apply_changes(
        self, model: pyo.ConcreteModel, changes: Sequence[ModelChange]
    ) -> pyo.ConcreteModel:
        return apply_model_changes(model, changes)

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
