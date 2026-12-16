"""The child process of run_in_child (optichat/modeling/lifecycle/loading.py).

The child runs model files and code changes written by an LLM, so it starts from
a clean explicit environment (child_environment) instead of the server's. It
stays in the server's process group, so a Ctrl+C or a closed terminal reaches
it, and on Linux it dies with the server (PR_SET_PDEATHSIG) and adopts every
process it starts that loses its parent (PR_SET_CHILD_SUBREAPER), so that
kill_tree finds them all, even in another session.
"""

import ctypes
import os
import pickle
import signal
import sys
import traceback
from collections.abc import Mapping
from multiprocessing.connection import Connection
from typing import BinaryIO

KEPT_VARIABLES = frozenset(
    {
        "XDG_DATA_HOME",
        "XDG_CONFIG_HOME",
        "XDG_CACHE_HOME",
        "XDG_RUNTIME_DIR",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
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
    secret (looks_secret)."""
    return {
        name: value
        for name, value in environ.items()
        if (name in KEPT_VARIABLES or name.startswith(KEPT_PREFIXES))
        and not looks_secret(name)
    }


def looks_secret(name: str) -> bool:
    """Whether the environment variable `name` looks like it holds a secret: it
    contains one of SECRET_MARKERS, in any case. The one rule for both lines of
    defense: child_environment and changes.run_code."""
    return any(marker in name.upper() for marker in SECRET_MARKERS)


def main(stdin: BinaryIO, result_descriptor: int, parent: int) -> None:
    """Run the job run_in_child sent on `stdin` and send its outcome on
    `result_descriptor`: ("ok", function(*args)) or ("error", description,
    traceback). The bootstrap already set sys.path; `stdin` still holds the
    pickled (function, args, describe). `parent` is the pid of the server.

    Every process the job started is killed before the result pipe closes, so
    when run_in_child sees it close none of them is left, however the job ended
    (a result, an exception, or sys.exit). A KeyboardInterrupt ends the process
    with exit code 1, as the multiprocessing launcher did (CPython's own
    handling would end it by SIGINT, code -2)."""
    try:
        _main(stdin, result_descriptor, parent)
    except KeyboardInterrupt:
        traceback.print_exc()
        sys.exit(1)


def _main(stdin: BinaryIO, result_descriptor: int, parent: int) -> None:
    """What main does, without its KeyboardInterrupt handling."""
    _prctl(_PR_SET_PDEATHSIG, signal.SIGKILL)
    if os.getppid() != parent:  # the server died before PR_SET_PDEATHSIG
        os._exit(1)
    _prctl(_PR_SET_CHILD_SUBREAPER, 1)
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
        kill_tree(os.getpid(), include_root=False)
        sender.close()


def kill_tree(root: int, *, include_root: bool) -> None:
    """Kill with SIGKILL every descendant of `root` (and `root` itself when
    `include_root`). They are stopped first (SIGSTOP), until no new one
    appears, so none can start another meanwhile. Descendants are found on
    Linux only (/proc/<pid>/task/<tid>/children); elsewhere only `root` is
    killed. Processes that no longer exist or that this process may not signal
    are skipped."""
    if include_root:
        _signal(root, signal.SIGSTOP)
    stopped: set[int] = set()
    while new := _descendants(root) - stopped:
        for pid in new:
            _signal(pid, signal.SIGSTOP)
        stopped |= new
    for pid in stopped:
        _signal(pid, signal.SIGKILL)
    if include_root:
        _signal(root, signal.SIGKILL)


def _descendants(root: int) -> set[int]:
    """The pids of every descendant of `root` that /proc lists now."""
    found: set[int] = set()
    pending = [root]
    while pending:
        pid = pending.pop()
        try:
            tasks = os.listdir(f"/proc/{pid}/task")
        except OSError:
            continue
        for task in tasks:
            try:
                with open(f"/proc/{pid}/task/{task}/children") as file:
                    children = {int(child) for child in file.read().split()}
            except OSError:
                continue
            for child in children - found:
                found.add(child)
                pending.append(child)
    return found


def _signal(pid: int, number: int) -> None:
    try:
        os.kill(pid, number)
    except (ProcessLookupError, PermissionError):
        pass


_PR_SET_PDEATHSIG = 1
_PR_SET_CHILD_SUBREAPER = 36
"""prctl options (linux/prctl.h)."""


def _prctl(option: int, value: int) -> None:
    """prctl(option, value) on Linux; nothing elsewhere."""
    if sys.platform.startswith("linux"):
        ctypes.CDLL(None, use_errno=True).prctl(option, value, 0, 0, 0)


def _detach_stdin() -> None:
    """Give the job /dev/null as its standard input instead of run_in_child's
    pipe."""
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.close(null)
    sys.stdin = open(0, closefd=False)  # noqa: SIM115
