"""The diet problem of examples/diet, written in AMPL (diet.mod) and loaded with
amplpy: the same data, objective and constraints, so both give the same solution,
duals and reduced costs.

An OptiChat model file creates one amplpy.AMPL object and reads the model and its
data into it. It does not solve the model: OptiChat solves it with the solver
chosen in the chat."""

import json

from amplpy import AMPL

with open("diet_ampl_data.json") as data_file:
    data = json.load(data_file)

nutrient_requirements = data["nutrient_requirements"]
nutritive_values = data["nutritive_values"]

ampl = AMPL()
ampl.read("diet.mod")

ampl.set["n"] = list(nutrient_requirements)
ampl.set["f"] = list(nutritive_values)
ampl.param["b"] = nutrient_requirements
ampl.param["a"] = {
    (food, nutrient): value
    for food, nutrients in nutritive_values.items()
    for nutrient, value in nutrients.items()
}
