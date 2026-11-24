"""Saving, restoring and copying an AMPL model (T4 of odd/tasks/ampl-language.md,
S5).

An amplpy.AMPL object cannot be pickled, but AMPL can dump its whole state as
AMPL statements: its `snapshot` command writes the model (the declarations in
force, so the variables apply_changes redeclared and the parameters it added),
the options (solver options included), the current problem and environment, the
data (sets and parameters, `let` values included, and the variables' current
values), the objective, the fixed variables, the dropped constraints and the
last solve's result. Running those statements in a new AMPL gives the same
model, so a restore runs no user code (unlike GAMSPy's, which runs the model
file again) and works from the saved file alone, even after the model file is
gone; and copy_model works in the same process.

Probes (AMPL 2026, amplpy 0.18.1, 2026-11-23) found that survive the round trip:
the model, set and parameter data, entries set with `let`, the
redeclarations and parameters of changed bounds, option values (e.g.
highs_options), suffix values, variable values and per-instance fixes. Not kept:
a parameter's default is only an expression, so its entries without a value keep
following it, as in the original; the last solve's result comes back as
solve_result "solved" but solve_result_num -1, and duals are not kept, so the
restored model must be solved again before its structure is extracted (as
GAMSPy's). One defect is worked around: `snapshot` writes the fixed instances of
some variables as `fix <variable>;`, fixing all of them, so its fixes section is
replaced by one `fix` per fixed instance (_fixes).

AMPL's presolve runs whenever the problem is generated, also to read the
`status` suffix _fixes needs, and on a model it finds infeasible it raises
(e.g. "constraint ... cannot hold") instead. So the snapshot is taken with
`option presolve 0`, the model's own value is put back after, and the snapshot
ends by setting it, so that a restored or copied model has it too.
"""

from pathlib import Path

from amplpy import AMPL

SNAPSHOT_FILE = "ampl.run"
"""The file, in a saved version's directory, with the AMPL statements that
rebuild the model (snapshot)."""

_FIXES_START = "###fixes-start\n"
_FIXES_END = "###fixes-end"


def snapshot(model: AMPL) -> str:
    """AMPL statements that rebuild `model`, with its changes, in a new AMPL."""
    presolve = model.get_option("presolve")
    model.option["presolve"] = 0
    try:
        text = model.get_output("snapshot;")
        start = text.find(_FIXES_START)
        end = text.find(_FIXES_END, start)
        if start < 0 or end < 0:
            raise RuntimeError("AMPL's snapshot of the model has no fixes section.")
        fixes = _fixes(model)
    finally:
        model.option["presolve"] = presolve
    return (
        text[: start + len(_FIXES_START)]
        + fixes
        + text[end:]
        + f"\noption presolve {_literal(str(presolve))};\n"
    )


def save(model: AMPL, directory: Path) -> None:
    """Write <directory>/ampl.run, the model's snapshot, overwriting an earlier
    one."""
    (Path(directory) / SNAPSHOT_FILE).write_text(snapshot(model), encoding="utf-8")


def restore(directory: Path) -> AMPL:
    """A new AMPL running the snapshot `save` wrote into `directory`: the saved
    model, with its changes, ready to be changed and solved again. It runs no
    user code and writes nothing.

    Raise FileNotFoundError if `directory` has no snapshot and ValueError if AMPL
    rejects it.
    """
    snapshot_file = Path(directory) / SNAPSHOT_FILE
    if not snapshot_file.is_file():
        raise FileNotFoundError(f"No saved AMPL model: {snapshot_file} does not exist")
    try:
        return _load(snapshot_file.read_text(encoding="utf-8"))
    except ValueError as e:
        raise ValueError(f"Invalid {snapshot_file}: {e}") from e


def copy_model(model: AMPL) -> AMPL:
    """A new, independent AMPL with the same model, data, options, fixes and
    changes as `model`, which is left as it is (its snapshot, see the module
    docstring: the copy is not solved)."""
    return _load(snapshot(model))


def _load(statements: str) -> AMPL:
    model = AMPL()
    try:
        model.eval(statements)
    except Exception as e:  # amplpy raises several kinds
        model.close()
        raise ValueError(f"AMPL could not rebuild the model: {e}") from e
    return model


def _fixes(model: AMPL) -> str:
    """A `fix` statement for each fixed variable instance of `model`; the
    snapshot sets their values before."""
    statements = []
    for name, variable in model.get_variables():
        for row in variable.get_values(["status"]).to_list():
            *index, status = row if isinstance(row, tuple) else (row,)
            if status == "fix":
                statements.append(f"fix {name}{_subscript(index)};\n")
    return "".join(statements)


def _subscript(index: list) -> str:
    return f"[{', '.join(_literal(label) for label in index)}]" if index else ""


def _literal(label: object) -> str:
    """`label` as an AMPL literal."""
    if isinstance(label, str):
        return "'" + label.replace("'", "''") + "'"
    if isinstance(label, float) and label.is_integer():
        return str(int(label))
    return repr(label)
