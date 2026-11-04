from enum import StrEnum


class Solver(StrEnum):
    CBC = "cbc", "CBC"
    HIGHS = "highs", "HiGHS"
    GUROBI = "gurobi", "Gurobi"
    CPLEX = "cplex", "CPLEX"
    SCIP = "scip", "SCIP"

    _value_: str
    display_name: str

    def __new__(cls, label: str, display_name: str) -> "Solver":
        member = str.__new__(cls, label)
        member._value_ = label
        member.display_name = display_name
        return member
