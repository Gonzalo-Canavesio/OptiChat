import pyomo.environ as pe


def extract_expressions_from_lp(lp_local_file_path: str):
    """
    Process the .lp file given by lp_local_file_path,
    get all expressions (constraints and objective) from the LP file.
    
    **This function works for modelling languages that load and write .lp files, 
    not very applicable to Pyomo (as far as I know)
    Therefore this is NOT USED for now.**

    Args:
    lp_local_file_path(str): path to the local LP file

    Returns:
    dict: {name: {'expression': expression, 'component_type': "objective" or "constraint"}}.
    """
    info = {}
    with open(lp_local_file_path, 'r') as f:
        lp_content = f.read()
    obj_keywords_to_check = ["Minimize", "Maximize"]
    existing_obj_keywords = [k for k in obj_keywords_to_check if k in lp_content]
    if len(existing_obj_keywords) > 1:
        raise ValueError(f"The LP file contains both {obj_keywords_to_check} sections.")
    elif len(existing_obj_keywords) == 1:
        obj_keyword = existing_obj_keywords[0]
    else:
        raise ValueError(f"The LP file does not contain any of {obj_keywords_to_check} section.")
    if "Subject To" not in lp_content:
        raise ValueError("The LP file does not contain 'Subject To' section.")

    objective_start = lp_content.find(obj_keyword)
    objective_end = lp_content.find("Subject To")
    objective_section = lp_content[objective_start:objective_end].strip()
    # Parse the objective expression
    lines = objective_section.split('\n')
    objective_expr = obj_keyword
    for line in lines:
        line = line.strip()
        if line and not line.startswith('\\'):  # Skip comment lines
            if ":" in line:
                # Remove the objective name part (e.g., "__OBJ__:")
                expr_part = line[line.find(":") + 1:].strip()
                if expr_part:
                    objective_expr += " " + expr_part
            elif line.startswith(('+', '-')) or any(char.isdigit() for char in line):
                # This is a continuation line with coefficients and variables
                objective_expr += " " + line
    # TODO: address the special characters parsed by .lp file (check .lp file's parser and parse it back)
    parsed_objective_expr = objective_expr.replace("@2D", "-")
    info["obj"] = {"expression": parsed_objective_expr.strip(), "component_type": "objective"}

    # Extract constraint expressions
    sections = lp_content.split("Subject To")[1]
    # TODO: currently NOT handle constraints in "Bounds", "General", "Binary", "End" sections
    next_sections = ["Bounds", "General", "Binary", "End"]
    for section in next_sections:
        if section in sections:
            constraints_section = sections.split(section)[0]
            break
    else:
        constraints_section = sections
    lines = constraints_section.strip().split('\n')
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        # Check if this line starts with a constraint name followed by a colon
        if ":" in line:
            constraint_name = line.split(":")[0].strip()
            # Extract the expression part (after the colon)
            expression = line[line.find(":") + 1:].strip()
            # Continue reading lines until the next constraint or end of section is found
            j = i + 1
            while j < len(lines) and ":" not in lines[j] and lines[j].strip():
                expression += " " + lines[j].strip()
                j += 1
            # TODO: address the special characters parsed by .lp file
            parsed_constraint_name = constraint_name.replace("@2D", "-")
            parsed_constraint_expr = expression.replace("@2D", "-")
            info[parsed_constraint_name] = {"expression": parsed_constraint_expr.strip(),
                                            "component_type": "constraint"}
            # update i to j to skip the lines that have been processed
            i = j - 1
        i += 1
    return info


def auto_extract_function_docs(module_path: str, compact: bool = False) -> str:
    """
    Automatically extracts function documentation from docstrings
    for all functions in the specified module path.
    Returns formatted strings that can be directly used in prompts.

    Args:
        module_path (str): Path to the module to extract docs
                           (e.g., 'optichat.backend.tools.shortcut_functions').
        compact (bool): If True, return only the first line of each docstring
                        (function name + one-liner). Default False returns full docs.

    Returns:
        str: Formatted documentation strings extracted from docstrings.
    """
    try:
        # Import the module dynamically
        import importlib
        module = importlib.import_module(module_path)
        import inspect
        docs = []
        for name, obj in inspect.getmembers(module, inspect.isfunction):
            # Skip private functions and utility functions
            if name.startswith("_") or name in ["auto_extract_function_docs"]:
                continue
            # Skip functions not defined in the target module
            if obj.__module__ != module.__name__:
                continue
            # Get docstrings
            docstring = inspect.getdoc(obj)
            if docstring:
                if compact:
                    first_line = docstring.splitlines()[0].strip()
                    docs.append(f"{name}: {first_line}")
                else:
                    docs.append(docstring)
        return "\n".join(docs)
    except ImportError as e:
        return f"Error importing module {module_path}: {e}"
    

def unique_component_name(model: pe.ConcreteModel, base: str) -> str:
    """
    Brief: Generate a unique component name under the model.

    Operations:
      1) If 'base' exists, append _2, _3, ... until unique
    Returns:
      str
    """
    if not hasattr(model, base):
        return base
    k = 2
    while hasattr(model, f"{base}_{k}"):
        k += 1
    return f"{base}_{k}"

