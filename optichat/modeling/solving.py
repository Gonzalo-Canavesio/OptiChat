from dataclasses import dataclass
from typing import Any

from optichat.modeling.base import ModelingLanguage
from optichat.modeling.registry import language_of
from optichat.modeling.solvers import Solver
from optichat.modeling.structure import ModelStructure
from optichat.modeling.termination import TerminationCondition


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

    def extract(self) -> dict[str, Any]:
        """The model's info in the models_dictionary format
        (ModelingLanguage.extract).

        Legacy: only the old backend reads this format; see the `extract`
        docstring in base.py for when it goes away.
        """
        return self.language.extract(self.model, self.termination_condition)


def solve(model: Any, solver: Solver, time_limit: float | None = None) -> SolvedModel:
    """Solve the model with `solver`, in the language it is written in.

    Raise ValueError if no registered language handles the model, and
    RuntimeError, with a user-facing message, if the solver can't be used or fails
    (ModelingLanguage.solve).
    """
    language = language_of(model)
    termination_condition = language.solve(model, solver, time_limit=time_limit)
    return SolvedModel(language, model, termination_condition)
