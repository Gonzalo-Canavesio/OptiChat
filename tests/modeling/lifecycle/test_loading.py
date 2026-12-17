import os
import pickle
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from optichat.modeling.lifecycle.loading import run_in_child
from tests.modeling.helpers import (
    WAIT_SECONDS,
    alive,
    describe_error,
    die_by,
    gone,
    linux_only,
    os_exit,
    raise_value_error,
    read_pid,
    start_grandchild,
    state,
)


def _keyboard_interrupt() -> None:
    raise KeyboardInterrupt


def _environment() -> tuple[dict[str, str], bytes]:
    return dict(os.environ), Path("/proc/self/environ").read_bytes()


def _echo(i: int) -> tuple[int, bytes]:
    return i, bytes([i]) * 1_000_000


def _start_grandchild_and_return_once_it_sleeps(pid_file: str) -> int:
    """Return once the grandchild runs `sleep` and sleeps (S), so it stays in S
    until it is killed."""
    pid = start_grandchild(pid_file)
    deadline = time.monotonic() + WAIT_SECONDS
    while not (
        Path(f"/proc/{pid}/comm").read_text().strip() == "sleep" and state(pid) == "S"
    ):
        assert time.monotonic() < deadline, "the grandchild never slept"
        time.sleep(0.01)
    return pid


def _start_grandchild_in_its_own_session_and_return(pid_file: str) -> int:
    return start_grandchild(pid_file, new_session=True)


def _start_grandchild_and_exit(pid_file: str) -> None:
    start_grandchild(pid_file)
    os._exit(4)


def _start_grandchild_and_hang(pid_file: str) -> None:
    start_grandchild(pid_file)
    time.sleep(WAIT_SECONDS * 2)


def _start_grandchild_in_its_own_session_and_hang(pid_file: str) -> None:
    """Its grandchild is out of the server's group, so a Ctrl+C does not reach
    it."""
    start_grandchild(pid_file, new_session=True)
    time.sleep(WAIT_SECONDS * 2)


def _grandchild_alive_after(seconds: float) -> bool:
    grandchild = subprocess.Popen(["sleep", "60"])
    time.sleep(seconds)
    return grandchild.poll() is None


class ChildFailedError(Exception):
    pass


def _run(function: Any, *args: Any, wait_seconds: float = WAIT_SECONDS) -> Any:
    return run_in_child(
        function,
        args,
        process_name="optichat-test",
        wait_seconds=wait_seconds,
        describe=describe_error,
        label="test",
        timeout_text="the test child did not finish",
        process_text="the test process",
        error=ChildFailedError,
    )


SECRETS = {
    "OPENAI_API_KEY": "secret-openai",
    "AWS_SECRET_ACCESS_KEY": "secret-aws",
    "GITHUB_TOKEN": "secret-token",
    "LITELLM_MASTER_KEY": "secret-litellm",
    "GRB_WLSSECRET": "secret-gurobi",
    "GOOGLE_APPLICATION_CREDENTIALS": "/secret/google.json",
    "OPTICHAT_TEST_ANY": "secret-any",
}


@linux_only
def test_the_child_sees_no_secret_in_its_environment_or_in_proc(monkeypatch):
    for name, value in SECRETS.items():
        monkeypatch.setenv(name, value)

    environment, proc_environ = _run(_environment)

    for name, value in SECRETS.items():
        assert name not in environment
        assert value.encode() not in proc_environ
    # The parent keeps its own environment
    assert os.environ["AWS_SECRET_ACCESS_KEY"] == "secret-aws"


@linux_only
def test_the_child_keeps_what_solvers_and_python_need(monkeypatch):
    kept = {
        "LC_ALL": "C.UTF-8",
        "GRB_LICENSE_FILE": "/opt/gurobi/gurobi.lic",
        "GAMSPY_GAMS_SYSDIR": "/opt/gams",
        "AMPL_LICFILE": "/opt/ampl/ampl.lic",
        "XDG_DATA_HOME": "/home/someone/.local/share",
        "SSL_CERT_FILE": "/etc/ssl/certs/ca.pem",
    }
    for name, value in kept.items():
        monkeypatch.setenv(name, value)

    environment, _ = _run(_environment)

    for name in ("PATH", "HOME", *kept):
        assert environment[name] == os.environ[name]


def test_a_result_comes_back():
    assert _run(partial(sum, [1, 2, 3])) == 6


def test_an_exception_becomes_the_error_with_its_description():
    with pytest.raises(ChildFailedError, match=r"^described ValueError: boom$"):
        _run(raise_value_error, "boom")


def test_a_process_that_dies_reports_its_exit_code():
    with pytest.raises(
        ChildFailedError,
        match=r"^test: RuntimeError: the test process exited with code 3$",
    ):
        _run(os_exit, 3)


@linux_only
@pytest.mark.parametrize("number", [signal.SIGKILL, signal.SIGTERM])
def test_a_child_killed_by_a_signal_reports_its_negative_code(number):
    with pytest.raises(
        ChildFailedError,
        match=rf"^test: RuntimeError: the test process exited with code -{number:d}$",
    ):
        _run(die_by, number)


def test_an_interrupted_child_reports_code_1():
    with pytest.raises(
        ChildFailedError,
        match=r"^test: RuntimeError: the test process exited with code 1$",
    ):
        _run(_keyboard_interrupt)


def test_a_child_that_takes_too_long_times_out():
    with pytest.raises(
        ChildFailedError,
        match=r"^test: TimeoutError: the test child did not finish within 1 seconds$",
    ):
        _run(time.sleep, 30, wait_seconds=1)


@linux_only
def test_a_grandchild_is_killed_by_the_time_run_in_child_returns(tmp_path):
    """SIGKILL wakes a sleeping process at once, so a grandchild still sleeping
    when run_in_child returns was not killed before it returned."""
    pid = _run(_start_grandchild_and_return_once_it_sleeps, str(tmp_path / "pid"))

    assert state(pid) != "S"
    assert gone(pid)


@linux_only
def test_a_grandchild_in_its_own_session_does_not_outlive_the_child(tmp_path):
    pid = _run(_start_grandchild_in_its_own_session_and_return, str(tmp_path / "pid"))

    assert gone(pid)


@linux_only
def test_a_grandchild_does_not_outlive_a_child_that_dies_abruptly(tmp_path):
    pid_file = tmp_path / "pid"

    with pytest.raises(ChildFailedError, match=r"exited with code 4$"):
        _run(_start_grandchild_and_exit, str(pid_file))

    assert gone(read_pid(pid_file))


@linux_only
def test_a_grandchild_does_not_outlive_the_timeout(tmp_path):
    pid_file = tmp_path / "pid"

    with pytest.raises(ChildFailedError, match="within 10 seconds"):
        _run(_start_grandchild_and_hang, str(pid_file), wait_seconds=10)

    assert gone(read_pid(pid_file))


@linux_only
def test_a_timeout_does_not_kill_another_childs_grandchild(tmp_path):
    with ThreadPoolExecutor(2) as pool:
        ok = pool.submit(_run, _grandchild_alive_after, 6.0)
        bad = pool.submit(
            _run, _start_grandchild_and_hang, str(tmp_path / "pid"), wait_seconds=3
        )
        with pytest.raises(ChildFailedError, match="within 3 seconds"):
            bad.result()
        assert ok.result() is True


@linux_only
def test_concurrent_children_each_get_their_own_result():
    before = len(os.listdir("/proc/self/fd"))
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda i: _run(_echo, i), range(16)))
    assert results == [(i, bytes([i]) * 1_000_000) for i in range(16)]
    assert len(os.listdir("/proc/self/fd")) <= before + 1


_SERVER = (
    "import importlib, pickle, sys, threading, time\n"
    "sys.path[:] = pickle.load(sys.stdin.buffer)\n"
    "from tests.modeling.helpers import hang\n"
    "tests = importlib.import_module(sys.argv[1])\n"
    "threading.Thread(\n"
    "    target=tests._run, args=(hang, sys.argv[2]),\n"
    "    kwargs={'wait_seconds': 60}, daemon=True).start()\n"
    "while True:\n"
    "    time.sleep(0.2)\n"
)
"""A stand-in for the server: it runs, through run_in_child, a job that writes
its pid and hangs, and waits."""


@linux_only
@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGHUP, signal.SIGKILL])
def test_the_child_dies_with_the_server(tmp_path, number):
    """Ctrl+C or closing the terminal (the server's group), or the server killed."""
    pid_file = tmp_path / "job.pid"
    server = subprocess.Popen(
        [sys.executable, "-c", _SERVER, _run.__module__, str(pid_file)],
        stdin=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        assert server.stdin is not None
        pickle.dump(list(sys.path), server.stdin)
        server.stdin.close()
        job = read_pid(pid_file)

        if number == signal.SIGKILL:
            os.kill(server.pid, number)
        else:
            os.killpg(server.pid, number)

        assert gone(job)
    finally:
        try:
            os.killpg(server.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        server.wait()


_SERVER_THAT_WAITS = (
    "import importlib, pickle, signal, sys, threading\n"
    "sys.path[:] = pickle.load(sys.stdin.buffer)\n"
    "tests = importlib.import_module(sys.argv[1])\n"
    "def run():\n"
    "    try:\n"
    "        tests._run(tests._start_grandchild_in_its_own_session_and_hang,\n"
    "                   sys.argv[2], wait_seconds=60)\n"
    "    except tests.ChildFailedError:\n"
    "        pass\n"
    "signal.signal(signal.SIGINT, lambda *_: None)\n"
    "worker = threading.Thread(target=run)\n"
    "worker.start()\n"
    "worker.join()\n"
)
"""A stand-in for the server as it runs: a Ctrl+C does not end it at once, it
waits for the thread that called run_in_child (as uvicorn waits for the threads
of asyncio.to_thread). The job starts a grandchild in its own session and
hangs."""


@linux_only
def test_ctrl_c_kills_a_grandchild_in_its_own_session_when_the_server_waits(
    tmp_path,
):
    """The Ctrl+C ends the job, and the grandchild it does not reach is killed
    before run_in_child returns."""
    pid_file = tmp_path / "grandchild.pid"
    server = subprocess.Popen(
        [sys.executable, "-c", _SERVER_THAT_WAITS, _run.__module__, str(pid_file)],
        stdin=subprocess.PIPE,
        start_new_session=True,
    )
    grandchild = None
    try:
        assert server.stdin is not None
        pickle.dump(list(sys.path), server.stdin)
        server.stdin.close()
        grandchild = read_pid(pid_file)

        os.killpg(server.pid, signal.SIGINT)

        assert server.wait(WAIT_SECONDS) == 0
        assert gone(grandchild)
    finally:
        try:
            os.killpg(server.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        server.wait()
        if grandchild is not None and alive(grandchild):
            os.kill(grandchild, signal.SIGKILL)  # its own session, not the group
