"""ModelStructure of a solved AMPL model (T3 of odd/tasks/ampl-language.md)."""

from amplpy import AMPL

from optichat.modeling.structure import ModelStructure
from optichat.modeling.termination import TerminationCondition


def model_structure(
    model: AMPL, termination_condition: TerminationCondition
) -> ModelStructure:
    raise NotImplementedError("AMPL structure is not implemented yet.")
