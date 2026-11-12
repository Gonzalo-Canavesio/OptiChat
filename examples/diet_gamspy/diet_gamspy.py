"""The diet problem of examples/diet, written in GAMSPy: the same data, objective
and constraints, so both give the same solution, duals and reduced costs."""

import json

from gamspy import (
    Container,
    Equation,
    Model,
    Parameter,
    Problem,
    Sense,
    Set,
    Sum,
    Variable,
)

with open("diet_gamspy_data.json") as data_file:
    data = json.load(data_file)

nutrient_requirements = data["nutrient_requirements"]
nutritive_values = data["nutritive_values"]

m = Container()

# Sets
n = Set(m, name="n", records=list(nutrient_requirements), description="nutrients")
f = Set(m, name="f", records=list(nutritive_values), description="foods")

# Parameters
b = Parameter(
    m,
    name="b",
    domain=n,
    records=list(nutrient_requirements.items()),
    description="required daily allowances of nutrients",
)
a = Parameter(
    m,
    name="a",
    domain=[f, n],
    records=[
        (food, nutrient, value)
        for food, nutrients in nutritive_values.items()
        for nutrient, value in nutrients.items()
    ],
    description="nutritive value of foods (per dollar spent)",
)

# Variables
x = Variable(
    m,
    name="x",
    domain=f,
    type="positive",
    description="dollars of food f to be purchased daily (dollars)",
)
# GAMS optimizes only a free variable, so its lower bound is set apart
cost = Variable(m, name="cost", type="free", description="total food bill (dollars)")
cost.lo[...] = 0

# Constraints
nb = Equation(m, name="nb", domain=n, description="nutrient balance (units)")
nb[n] = Sum(f, a[f, n] * x[f]) >= b[n]

cb = Equation(m, name="cb", description="cost balance   (dollars)")
cb[...] = cost == Sum(f, x[f])

# Objective
diet = Model(
    m,
    name="diet",
    equations=[nb, cb],
    problem=Problem.LP,
    sense=Sense.MIN,
    objective=cost,
)
