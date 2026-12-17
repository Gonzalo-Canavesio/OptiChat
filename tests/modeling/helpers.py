"""Helpers for the tests that run jobs in child processes (child.main and
run_in_child). Jobs are pickled by reference, so the ones shared live here,
where a child process can import them."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from optichat.modeling.execution import child

linux_only = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="needs /proc and prctl (Linux)"
)

WAIT_SECONDS = 30.0
"""How long a test waits for a child before it fails."""


def state(pid: int) -> str | None:
    """The state of `pid` in /proc (R, S, T, Z...); None if it is not listed."""
    try:
        status = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return status.rsplit(")", 1)[1].split()[0]


def gone(pid: int, seconds: float = 10.0) -> bool:
    """True if `pid` no longer runs (absent or a zombie) within `seconds`."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if state(pid) in (None, "Z", "X"):
            return True
        time.sleep(0.02)
    return False


def alive(pid: int) -> bool:
    return state(pid) not in (None, "Z", "X")


def write_at_once(path: str, text: str) -> None:
    """Write `text` to `path` at once, so a reader never sees it half written."""
    Path(f"{path}.tmp").write_text(text)
    os.replace(f"{path}.tmp", path)


def read_pid(path: Path, seconds: float = WAIT_SECONDS) -> int:
    deadline = time.monotonic() + seconds
    while not path.exists():
        assert time.monotonic() < deadline, f"{path} was never written"
        time.sleep(0.02)
    return int(path.read_text())


def describe_error(error: Exception) -> str:
    return f"described {type(error).__name__}: {error}"


def raise_value_error(message: str) -> None:
    raise ValueError(message)


def os_exit(code: int) -> None:
    os._exit(code)


def die_by(number: int) -> None:
    child._prctl(child._PR_SET_DUMPABLE, 0)  # no core dump
    if number != signal.SIGKILL:
        # SIGINT raises KeyboardInterrupt and SIGPIPE is ignored otherwise
        signal.signal(number, signal.SIG_DFL)
    os.kill(os.getpid(), number)
    time.sleep(WAIT_SECONDS)


def hang(pid_file: str) -> None:
    write_at_once(pid_file, str(os.getpid()))
    time.sleep(WAIT_SECONDS * 2)


def start_grandchild(pid_file: str, *, new_session: bool = False) -> int:
    grandchild = subprocess.Popen(["sleep", "60"], start_new_session=new_session)
    write_at_once(pid_file, str(grandchild.pid))
    return grandchild.pid
