# The diet problem of examples/diet, written in AMPL: the same data, objective
# and constraints, so both give the same solution, duals and reduced costs.
set n;  # nutrients
set f;  # foods

param b {n};      # required daily allowances of nutrients
param a {f, n};   # nutritive value of foods (per dollar spent)

var x {f} >= 0;   # dollars of food f to be purchased daily (dollars)
var cost >= 0;    # total food bill (dollars)

minimize obj: cost;  # objective function

subject to nb {j in n}: sum {i in f} a[i, j] * x[i] >= b[j];  # nutrient balance (units)
subject to cb: cost = sum {i in f} x[i];                       # cost balance (dollars)
