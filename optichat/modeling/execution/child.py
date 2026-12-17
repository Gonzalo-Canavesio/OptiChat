import ctypes
import os
import pickle
import signal
import sys
import traceback
from collections.abc import Mapping
from multiprocessing.connection import Connection
from typing import BinaryIO, NoReturn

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

KEPT_PREFIXES = ("LC_", "GAMS", "AMPL")

SECRET_MARKERS = ("SECRET", "TOKEN", "PASSWORD", "PASSWD", "CREDENTIAL", "API_KEY")


def child_environment(environ: Mapping[str, str]) -> dict[str, str]:
    """The environment of a run_in_child process"""
    return {
        name: value
        for name, value in environ.items()
        if (name in KEPT_VARIABLES or name.startswith(KEPT_PREFIXES))
        and not looks_secret(name)
    }


def looks_secret(name: str) -> bool:
    return any(marker in name.upper() for marker in SECRET_MARKERS)


def main(stdin: BinaryIO, result_descriptor: int, parent: int) -> None:
    """Run the job sent by run_in_child on `stdin` and send its outcome on
    `result_descriptor`: ("ok", result) or ("error", description, traceback).
    `parent` is the server's pid. This process ends as the job ends.

    Whether the job returns, raises, exits or dies, every process it started
    is killed (on Linux) before this process ends."""
    try:
        _main(stdin, result_descriptor, parent)
    except KeyboardInterrupt:
        traceback.print_exc()
        sys.exit(1)


def _main(stdin: BinaryIO, result_descriptor: int, parent: int) -> None:
    _die_with(parent)
    _prctl(_PR_SET_CHILD_SUBREAPER, 1)
    os.set_inheritable(result_descriptor, False)
    job = pickle.load(stdin)
    _detach_stdin()
    if not sys.platform.startswith("linux"):
        # Without PR_SET_PDEATHSIG a separate job process could outlive this one
        _run_job(job, result_descriptor)
        return
    # The job runs in its own process, so a job that dies abruptly cannot take
    # with it the process that cleans up after it
    interrupt_handler = signal.signal(signal.SIGINT, signal.SIG_IGN)
    supervisor = os.getpid()
    if (job_pid := os.fork()) != 0:
        os.close(result_descriptor)
        _supervise(job_pid)
    signal.signal(signal.SIGINT, interrupt_handler)
    _die_with(supervisor)
    _prctl(_PR_SET_CHILD_SUBREAPER, 1)
    _run_job(job, result_descriptor)


def _run_job(job: bytes, result_descriptor: int) -> None:
    function, args, describe = pickle.loads(job)
    sender = Connection(result_descriptor, readable=False)
    try:
        try:
            sender.send(("ok", function(*args)))
        except Exception as e:
            sender.send(("error", describe(e), traceback.format_exc()))
    finally:
        sender.close()


def _supervise(job_pid: int) -> NoReturn:
    """Wait for the job process, kill every process left, then end as the job
    process ended."""
    _, status = os.waitpid(job_pid, 0)
    kill_tree(os.getpid(), include_root=False)
    code = os.waitstatus_to_exitcode(status)
    if code < 0:
        import resource  # POSIX only

        # No core dump of this process: the job already dumped one
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        _prctl(_PR_SET_DUMPABLE, 0)
        if -code != signal.SIGKILL:
            signal.signal(-code, signal.SIG_DFL)
        os.kill(os.getpid(), -code)
    os._exit(code if code >= 0 else 128 - code)


def _die_with(parent: int) -> None:
    """Be killed when `parent` dies (on Linux); exit now if it already did."""
    _prctl(_PR_SET_PDEATHSIG, signal.SIGKILL)
    if os.getppid() != parent:
        os._exit(1)


def kill_tree(root: int, *, include_root: bool) -> None:
    """Kill every descendant of `root`, and `root` itself when `include_root`.
    Descendants are only found on Linux; elsewhere only `root` is killed.
    Processes that are gone or may not be signaled are skipped."""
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
_PR_SET_DUMPABLE = 4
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
