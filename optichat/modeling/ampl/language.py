from collections.abc import Sequence
from pathlib import Path

import amplpy

from optichat.modeling.ampl import diagnosis, persistence
from optichat.modeling.ampl.changes import apply_changes as apply_model_changes
from optichat.modeling.ampl.changes import relaxation
from optichat.modeling.ampl.solver import solve_ampl_model
from optichat.modeling.ampl.structure import model_structure
from optichat.modeling.base import ModelingLanguage
from optichat.modeling.changes import ModelChange
from optichat.modeling.diagnosis import ElasticModel, IisMember
from optichat.modeling.solvers import Solver
from optichat.modeling.structure import ModelStructure
from optichat.modeling.termination import TerminationCondition
from optichat.modeling.versions import save_relaxation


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

    def apply_changes(
        self, model: amplpy.AMPL, changes: Sequence[ModelChange]
    ) -> amplpy.AMPL:
        apply_model_changes(model, changes)
        return model

    def save(self, model: amplpy.AMPL, directory: Path) -> None:
        """Save the model (persistence.save), and what its relaxed constraints
        did (versions.save_relaxation) if it has any."""
        persistence.save(model, directory)
        relaxed = relaxation(model)
        if relaxed is not None:
            save_relaxation(directory, relaxed)

    def restore(self, directory: Path) -> amplpy.AMPL:
        return persistence.restore(directory)

    def elastic_model(self, model: amplpy.AMPL, solver: Solver) -> ElasticModel:
        return diagnosis.elastic_model(model, solver)

    def gurobi_iis(
        self, model: amplpy.AMPL, time_limit: float
    ) -> tuple[IisMember, ...] | None:
        return diagnosis.gurobi_iis(model, time_limit)
