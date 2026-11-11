import pyomo.environ as pe
from pyomo.core.expr.visitor import identify_mutable_parameters, identify_variables


def extract_model_param(model, termination_condition):
    """
    Extract (mutable) parameters from a Pyomo model.
    Information includes name, component_type, value, TODO:is_RHS?
    """
    param_info = {}
    for param in model.component_objects(pe.Param, active=True):
        if param.mutable:
            for idx in param:
                try:
                    param[idx].value
                except Exception as e:
                    raise ValueError(
                        f"Error accessing value of parameter {pe.name(param)} "
                        f"with index {idx}: {e}"
                    )
                param_info[pe.name(param[idx])] = {
                    "component_type": "parameter",
                    "value": param[idx].value,
                }
    return param_info


def extract_model_var(model, termination_condition):
    """
    Extract variables from a Pyomo model.
    Information includes name, component_type, solution.
    """
    var_info = {}
    for var in model.component_objects(pe.Var, active=True):
        for idx in var:
            if str(termination_condition) == "optimal":
                solution = var[idx].value
            else:
                solution = "unknown"
            var_info[pe.name(var[idx])] = {
                "component_type": "variable",
                "solution": solution,
            }
    return var_info


def extract_model_constraint(model, termination_condition):
    """
    Extract constraints from a Pyomo model.
    Information includes name, component_type, expression, dual, is_binding
    """
    eps = 1e-5
    constraint_info = {}
    for constraint in model.component_objects(pe.Constraint, active=True):
        for idx in constraint:
            try:
                constraint[idx].expr
            except Exception as e:
                raise ValueError(
                    f"Error accessing expression of constraint "
                    f"{pe.name(constraint)} with index {idx}: {e}"
                )

            if str(termination_condition) == "optimal":
                try:
                    if (
                        abs(constraint[idx].lslack()) < eps
                        or abs(constraint[idx].uslack()) < eps
                    ):
                        is_binding = True
                    else:
                        is_binding = False
                except (ValueError, TypeError):
                    # This happens if variables in the constraint expression
                    # have no value
                    is_binding = "unknown"
            else:
                is_binding = "unknown"

            if hasattr(model, "dual"):
                dual = model.dual.get(constraint[idx], "unknown")
            else:
                dual = "unknown"
            constraint_info[pe.name(constraint[idx])] = {
                "component_type": "constraint",
                "expression": str(constraint[idx].expr),
                "is_binding": is_binding,
                "dual": dual,
            }
    return constraint_info


def extract_model_objective(model, termination_condition):
    """
    Extract objectives from a Pyomo model.
    Information includes name, component_type, sense (min/max), value, sol_status,
    params_in (parameter names used), and vars_in (variable names used).
    The full symbolic expression is omitted to keep output compact.
    """
    objective_info = {}
    objectives = list(model.component_objects(pe.Objective, active=True))
    if len(objectives) > 1:
        raise ValueError("The model has multiple objectives, which is not supported.")
    else:
        obj = objectives[0]
        if obj.sense == pe.minimize:
            obj_sense = "MINIMIZE"
        elif obj.sense == pe.maximize:
            obj_sense = "MAXIMIZE"
        else:
            raise ValueError(
                f"Unknown objective sense {obj.sense} for objective {pe.name(obj)}"
            )

        params_in = set()
        vars_in = set()
        for obj_idx in obj:
            try:
                obj_i = obj[obj_idx]
                for p in identify_mutable_parameters(obj_i.expr):
                    params_in.add(p.name.split("[")[0])
                for v in identify_variables(obj_i.expr):
                    vars_in.add(v.name.split("[")[0])
            except Exception:
                pass

        # Build compact expression: show first term to reveal the structure,
        # then ellipsis with total term count. Mutable parameters appear by name
        # (e.g. cost[chicken]) rather than numeric value, so the pattern is readable.
        try:
            full_expr_str = str(obj.expr)
            if " + " in full_expr_str:
                first_plus = full_expr_str.find(" + ")
                first_term = full_expr_str[:first_plus]
                n_terms = full_expr_str.count(" + ") + 1
                compact_expr = f"{first_term} + ... ({n_terms} terms)"
            else:
                compact_expr = full_expr_str
        except Exception:
            compact_expr = "(expression unavailable)"

        objective_info["obj"] = {
            "component_type": "objective",
            "sense": obj_sense,
            "expression": compact_expr,
            "sol_status": str(termination_condition),
            "value": pe.value(obj)
            if str(termination_condition) == "optimal"
            else "unknown",
            "params_in": sorted(list(params_in)),
            "vars_in": sorted(list(vars_in)),
        }
    return objective_info


def extract_model_set(model):
    """
    Extract sets from a Pyomo model.
    Information includes component_type, members (list of set elements), and doc string.
    """
    set_info = {}
    for s in model.component_objects(pe.Set, active=True):
        try:
            members = sorted(list(s), key=lambda x: str(x))
        except Exception:
            members = []
        doc = getattr(s, "doc", None) or ""
        set_info[s.name] = {
            "component_type": "set",
            "members": members,
            "doc": doc,
        }
    return set_info


def extract_model_info(model, termination_condition="unknown"):
    # sets
    set_info = extract_model_set(model)
    # parameters
    param_info = extract_model_param(model, termination_condition)
    # variables
    var_info = extract_model_var(model, termination_condition)
    # constraints
    constraint_info = extract_model_constraint(model, termination_condition)
    # objective
    objective_info = extract_model_objective(model, termination_condition)
    # combine all info
    info = {**set_info, **param_info, **var_info, **constraint_info, **objective_info}
    return info
