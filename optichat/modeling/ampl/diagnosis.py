"""Infeasibility diagnosis of AMPL models (T5 of odd/tasks/ampl-language.md)."""

from amplpy import AMPL

from optichat.modeling.diagnosis import ElasticModel, IisMember
from optichat.modeling.solvers import Solver


def elastic_model(model: AMPL, solver: Solver) -> ElasticModel:
    raise NotImplementedError("AMPL elastic models are not implemented yet.")


def gurobi_iis(model: AMPL, time_limit: float) -> tuple[IisMember, ...] | None:
    raise NotImplementedError("AMPL IIS is not implemented yet.")
