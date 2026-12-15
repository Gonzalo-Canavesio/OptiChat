from pathlib import Path

import amplpy

from optichat.modeling.core.diagnosis import ElasticModel, IisMember
from optichat.modeling.core.solvers import Solver
from optichat.modeling.core.structure import ModelStructure
from optichat.modeling.core.termination import TerminationCondition
from optichat.modeling.execution.changes import CodeChange
from optichat.modeling.languages.ampl import diagnosis, persistence
from optichat.modeling.languages.ampl.changes import apply_change as apply_model_change
from optichat.modeling.languages.ampl.solver import solve_ampl_model
from optichat.modeling.languages.ampl.structure import model_structure
from optichat.modeling.languages.base import ModelingLanguage


class AMPL(ModelingLanguage[amplpy.AMPL]):
    """AMPL models, through amplpy: a model file creates an amplpy.AMPL object and
    reads its model and data into it."""

    name = "AMPL"

    def solve(
        self, model: amplpy.AMPL, solver: Solver, time_limit: float | None = None
    ) -> TerminationCondition:
        return solve_ampl_model(model, solver, time_limit=time_limit)

    def structure(
        self, model: amplpy.AMPL, termination_condition: TerminationCondition
    ) -> ModelStructure:
        return model_structure(model, termination_condition)

    def apply_change(self, model: amplpy.AMPL, change: CodeChange) -> amplpy.AMPL:
        return apply_model_change(model, change)

    def save(self, model: amplpy.AMPL, directory: Path) -> None:
        """Save the model (persistence.save)."""
        persistence.save(model, directory)

    def restore(self, directory: Path) -> amplpy.AMPL:
        return persistence.restore(directory)

    def elastic_model(self, model: amplpy.AMPL, solver: Solver) -> ElasticModel:
        return diagnosis.elastic_model(model, solver)

    def gurobi_iis(
        self, model: amplpy.AMPL, time_limit: float
    ) -> tuple[IisMember, ...] | None:
        return diagnosis.gurobi_iis(model, time_limit)
