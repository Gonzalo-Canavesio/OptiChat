from dataclasses import dataclass
from typing import Any

from optichat.modeling.core.solvers import Solver
from optichat.modeling.core.structure import ModelStructure
from optichat.modeling.core.termination import TerminationCondition
from optichat.modeling.languages.base import ModelingLanguage
from optichat.modeling.languages.registry import language_of


@dataclass(frozen=True)
class SolvedModel:
    """A model just solved, with its language and how solving it ended."""

    language: ModelingLanguage[Any]
    """The language the model is written in."""
    model: Any
    """The solved model, an instance of the language's model_class."""
    termination_condition: TerminationCondition
    """How solving it ended."""

    def structure(self) -> ModelStructure:
        """The model's content, independent of its language
        (ModelingLanguage.structure)."""
        return self.language.structure(self.model, self.termination_condition)


def solve(model: Any, solver: Solver, time_limit: float | None = None) -> SolvedModel:
    """Solve the model with `solver`, in the language it is written in.

    Raise ValueError if no registered language handles the model, and
    RuntimeError, with a user-facing message, if the solver can't be used or fails
    (ModelingLanguage.solve).
    """
    language = language_of(model)
    termination_condition = language.solve(model, solver, time_limit=time_limit)
    return SolvedModel(language, model, termination_condition)
