"""The child process of run_in_child (optichat/modeling/loading.py).

The child runs model files and code changes written by an LLM, so it starts from
a clean explicit environment (child_environment) instead of the server's, in its
own session and process group, which run_in_child kills as a whole.
"""

import os
import pickle
import sys
import traceback
from collections.abc import Mapping
from multiprocessing.connection import Connection
from typing import BinaryIO

KEPT_VARIABLES = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "TERM",
        "TZ",
        "LANG",
        "LANGUAGE",
        "TMPDIR",
        "TEMP",
        "TMP",
        "LD_LIBRARY_PATH",
        "DYLD_LIBRARY_PATH",
        "PYTHONPATH",
        "VIRTUAL_ENV",
        "GRB_LICENSE_FILE",
        "GUROBI_HOME",
    }
)
"""The environment variables the child keeps: what Python, the locale and the
solvers need to run and to find their licences."""

KEPT_PREFIXES = ("LC_", "GAMS", "AMPL")
"""Prefixes of the other variables the child keeps (locale, GAMS/GAMSPy and AMPL
installation and licence settings)."""

SECRET_MARKERS = ("SECRET", "TOKEN", "PASSWORD", "PASSWD", "CREDENTIAL", "API_KEY")
"""A kept variable whose name contains one of these is left out anyway. Gurobi
Web License Service variables (GRB_WLS*) are never kept: put them in a gurobi.lic
file (GRB_LICENSE_FILE or ~/gurobi.lic) instead."""


def child_environment(environ: Mapping[str, str]) -> dict[str, str]:
    """The environment of a run_in_child process: the variables of `environ`
    that KEPT_VARIABLES or KEPT_PREFIXES keep, without any whose name looks like a
    secret (SECRET_MARKERS)."""
    return {
        name: value
        for name, value in environ.items()
        if (name in KEPT_VARIABLES or name.startswith(KEPT_PREFIXES))
        and not any(marker in name.upper() for marker in SECRET_MARKERS)
    }


def main(stdin: BinaryIO, result_descriptor: int) -> None:
    """Run the job run_in_child sent on `stdin` and send its outcome on
    `result_descriptor`: ("ok", function(*args)) or ("error", description,
    traceback). The bootstrap already set sys.path; `stdin` still holds the
    pickled (function, args, describe)."""
    os.set_inheritable(result_descriptor, False)
    function, args, describe = pickle.loads(pickle.load(stdin))
    _detach_stdin()
    sender = Connection(result_descriptor, readable=False)
    try:
        try:
            sender.send(("ok", function(*args)))
        except Exception as e:
            sender.send(("error", describe(e), traceback.format_exc()))
    finally:
        sender.close()


def _detach_stdin() -> None:
    """Give the job /dev/null as its standard input instead of run_in_child's
    pipe."""
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.close(null)
    sys.stdin = open(0, closefd=False)  # noqa: SIM115
