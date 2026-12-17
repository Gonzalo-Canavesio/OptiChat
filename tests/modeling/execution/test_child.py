import os
import pickle
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from multiprocessing.connection import Connection
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from types import FunctionType, MappingProxyType, ModuleType
from typing import Any

import pytest

from optichat.modeling.execution import child
from optichat.modeling.execution.child import (
    KEPT_VARIABLES,
    child_environment,
    kill_tree,
    looks_secret,
)
from tests.modeling.helpers import (
    WAIT_SECONDS,
    describe_error,
    die_by,
    gone,
    hang,
    linux_only,
    os_exit,
    raise_value_error,
    read_pid,
    start_grandchild,
    state,
    write_at_once,
)

MISSING_PID = 2**31 - 1
"""A pid no process has (above any pid_max)."""


_BOOTSTRAP = (
    "import pickle, sys\n"
    "sys.path[:] = pickle.load(sys.stdin.buffer)\n"
    "from optichat.modeling.execution.child import main\n"
    "if sys.argv[3]:\n"
    "    sys.platform = sys.argv[3]\n"
    "main(sys.stdin.buffer, int(sys.argv[1]), int(sys.argv[2]))\n"
)
"""Like run_in_child's bootstrap, with a third argument that, when not empty,
replaces sys.platform before main runs."""


@dataclass
class Child:
    """A process running child.main, and the end of its result pipe."""

    process: subprocess.Popen[bytes]
    receiver: Connection

    def messages(self) -> list[Any]:
        """Everything the child sends until it closes the result pipe."""
        received = []
        while True:
            assert self.receiver.poll(WAIT_SECONDS), "the result pipe stayed open"
            try:
                received.append(self.receiver.recv())
            except EOFError:
                return received

    def exit_code(self) -> int:
        return self.process.wait(WAIT_SECONDS)

    def close(self) -> None:
        if self.process.poll() is None:
            kill_tree(self.process.pid, include_root=True)
            self.process.wait()
        self.receiver.close()


def _start(
    function: Any,
    *args: Any,
    describe: Any = str,
    parent: int | None = None,
    platform: str = "",
    stdin_tail: bytes = b"",
    new_session: bool = False,
) -> Child:
    """Start child.main with the job (function, args, describe), sent as
    run_in_child sends it, followed by `stdin_tail`. `parent` is the server pid
    main is given (this process by default)."""
    read_descriptor, write_descriptor = os.pipe()
    receiver = Connection(read_descriptor, writable=False)
    try:
        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                _BOOTSTRAP,
                str(write_descriptor),
                str(os.getpid() if parent is None else parent),
                platform,
            ],
            stdin=subprocess.PIPE,
            pass_fds=(write_descriptor,),
            start_new_session=new_session,
        )
    finally:
        os.close(write_descriptor)
    assert process.stdin is not None
    try:
        pickle.dump(list(sys.path), process.stdin)
        pickle.dump(
            bytes(ForkingPickler.dumps((function, args, describe))), process.stdin
        )
        process.stdin.write(stdin_tail)
        process.stdin.close()
    except BrokenPipeError:
        pass
    return Child(process, receiver)


@pytest.fixture
def start():
    """_start, and every child started is killed with its processes at the end."""
    started: list[Child] = []

    def start_child(*args: Any, **kwargs: Any) -> Child:
        started.append(_start(*args, **kwargs))
        return started[-1]

    yield start_child
    for each in started:
        each.close()


def _fail_to_describe(error: Exception) -> str:
    raise RuntimeError("describe failed")


def _add(a: int, b: int) -> int:
    return a + b


def _sys_exit(code: int) -> None:
    sys.exit(code)


def _identity() -> tuple[int, int]:
    return os.getpid(), os.getppid()


def _unpicklable_result() -> threading.Lock:
    return threading.Lock()


def _not_in_the_child(module_name: str, function: Any) -> Any:
    """A copy of `function` pickled as a function of `module_name`, a module
    only this process has (the caller puts it in sys.modules), so the child
    cannot load it."""
    copy = FunctionType(function.__code__, function.__globals__, function.__name__)
    copy.__module__ = module_name
    copy.__qualname__ = function.__qualname__
    return copy


def _read_stdin() -> tuple[str, bytes, str, int, bool]:
    return (
        sys.stdin.read(),
        os.read(0, 100),
        os.readlink("/proc/self/fd/0"),
        sys.stdin.fileno(),
        sys.stdin.closed,
    )


def _result_pipe_is_inheritable() -> bool:
    return os.get_inheritable(int(sys.argv[1]))


def _mark(path: str) -> None:
    write_at_once(path, "ran")


def _start_grandchild_in_its_own_session_and_die(pid_file: str) -> None:
    start_grandchild(pid_file, new_session=True)
    os.kill(os.getpid(), signal.SIGKILL)


def _orphan_grandchild(pid_file: str) -> int:
    """Start a process in its own session through one that exits at once, so the
    job (a subreaper) adopts it. The orphan does not keep the middle's captured
    output open, or reading it would wait for the orphan."""
    middle = subprocess.run(
        [
            sys.executable,
            "-c",
            "import subprocess\n"
            "p = subprocess.Popen(\n"
            "    ['sleep', '60'], start_new_session=True,\n"
            "    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
            "print(p.pid)",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    pid = int(middle.stdout)
    write_at_once(pid_file, str(pid))
    return pid


def _orphan_grandchild_and_return(pid_file: str) -> tuple[int, int, int]:
    """The orphan's pid, its parent's pid, and the job's pid."""
    pid = _orphan_grandchild(pid_file)
    stat = Path(f"/proc/{pid}/stat").read_text()
    return pid, int(stat.rsplit(")", 1)[1].split()[1]), os.getpid()


def test_every_kept_variable_is_kept_with_its_value():
    environ = {name: f"value of {name}" for name in KEPT_VARIABLES}

    assert child_environment(environ) == environ


@pytest.mark.parametrize(
    "name",
    [
        "LC_ALL",
        "LC_NUMERIC",
        "GAMS_SYSDIR",
        "GAMSPY_LICENSE",
        "AMPL_LICFILE",
        "AMPLKEY",
    ],
)
def test_variables_with_a_kept_prefix_are_kept(name):
    assert child_environment({name: "x"}) == {name: "x"}


@pytest.mark.parametrize(
    "name",
    [
        "OPENAI_API_KEY",
        "DATABASE_URL",
        "GRB_WLSACCESSID",
        "PYTHONSTARTUP",
        "path",
        "lc_all",
        "MY_GAMS_DIR",
        "XLC_ALL",
        "",
    ],
)
def test_other_variables_are_left_out(name):
    """Names are compared as they are: a lower-case PATH, or a kept prefix that
    is not at the start, is not kept."""
    assert child_environment({name: "x"}) == {}


@pytest.mark.parametrize(
    "name",
    ["GAMS_TOKEN", "AMPL_PASSWORD", "LC_SECRET", "AMPL_API_KEY", "GAMS_credential"],
)
def test_a_kept_variable_that_looks_secret_is_left_out(name):
    assert child_environment({name: "x"}) == {}


def test_only_the_kept_variables_of_a_mixed_environment_remain():
    environ = {
        "PATH": "/usr/bin",
        "HOME": "/home/user",
        "LC_CTYPE": "C.UTF-8",
        "OPENAI_API_KEY": "sk-secret",
        "GAMS_LICENSE_TOKEN": "secret",
        "EDITOR": "vim",
    }

    assert child_environment(environ) == {
        "PATH": "/usr/bin",
        "HOME": "/home/user",
        "LC_CTYPE": "C.UTF-8",
    }


def test_child_environment_takes_any_mapping_and_does_not_change_it():
    environ = {"PATH": "/bin", "OPENAI_API_KEY": "sk"}
    frozen = MappingProxyType(environ)

    result = child_environment(frozen)

    assert result == {"PATH": "/bin"}
    assert environ == {"PATH": "/bin", "OPENAI_API_KEY": "sk"}
    result["HOME"] = "/home"
    assert "HOME" not in environ


def test_an_empty_environment_gives_an_empty_one():
    assert child_environment({}) == {}


@pytest.mark.parametrize(
    "name",
    [
        "API_KEY",
        "OPENAI_API_KEY",
        "github_token",
        "Db_Password",
        "MYSQL_PASSWD",
        "AWS_SECRET_ACCESS_KEY",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "GRB_WLSSECRET",
    ],
)
def test_names_with_a_secret_marker_in_any_case_look_secret(name):
    assert looks_secret(name)


@pytest.mark.parametrize(
    "name", ["PATH", "HOME", "APIKEY", "PASS", "KEY", "TOKE", "CREDS", ""]
)
def test_names_without_a_secret_marker_do_not_look_secret(name):
    assert not looks_secret(name)


@linux_only
def test_a_result_is_sent_as_ok_and_the_child_exits_with_0(start):
    running = start(_add, 2, 3)

    assert running.messages() == [("ok", 5)]
    assert running.exit_code() == 0


@linux_only
def test_an_exception_is_sent_as_its_description_and_its_traceback(start):
    running = start(raise_value_error, "boom", describe=describe_error)

    [(kind, description, details)] = running.messages()

    assert (kind, description) == ("error", "described ValueError: boom")
    assert details.startswith("Traceback (most recent call last):")
    assert details.rstrip().endswith("ValueError: boom")
    assert "raise_value_error" in details
    assert running.exit_code() == 0


@linux_only
@pytest.mark.parametrize("ending", [_sys_exit, os_exit])
@pytest.mark.parametrize("code", [0, 3])
def test_a_job_that_exits_sends_nothing_and_its_code_is_the_childs(start, ending, code):
    running = start(ending, code)

    assert running.messages() == []
    assert running.exit_code() == code


@linux_only
def test_a_result_that_cannot_be_pickled_is_sent_as_an_error(start):
    running = start(_unpicklable_result, describe=describe_error)

    [(kind, description, details)] = running.messages()

    assert (kind, description) == (
        "error",
        "described TypeError: cannot pickle '_thread.lock' object",
    )
    assert details.rstrip().endswith("TypeError: cannot pickle '_thread.lock' object")
    assert running.exit_code() == 0


@linux_only
def test_a_describe_that_raises_sends_nothing_and_the_child_exits_with_1(start):
    running = start(raise_value_error, "boom", describe=_fail_to_describe)

    assert running.messages() == []
    assert running.exit_code() == 1


@linux_only
def test_a_job_the_child_cannot_load_does_not_run_and_the_child_exits_with_1(
    start, tmp_path, monkeypatch
):
    marker = tmp_path / "ran"
    module = ModuleType("only_in_the_server")
    job = _not_in_the_child(module.__name__, _mark)
    setattr(module, job.__name__, job)
    monkeypatch.setitem(sys.modules, module.__name__, module)

    running = start(job, str(marker))

    assert running.messages() == []
    assert running.exit_code() == 1
    assert not marker.exists()


@linux_only
@pytest.mark.parametrize(
    "number",
    [signal.SIGTERM, signal.SIGKILL, signal.SIGSEGV, signal.SIGINT, signal.SIGPIPE],
)
def test_a_job_killed_by_a_signal_ends_the_child_by_the_same_signal(start, number):
    """Also for the signals the supervisor ignores (SIGINT, and SIGPIPE as
    Python does)."""
    running = start(die_by, number)

    assert running.messages() == []
    assert running.exit_code() == -number


@linux_only
def test_ctrl_c_ends_the_child_with_code_1(start, tmp_path):
    """A Ctrl+C reaches the whole process group: the job ends by
    KeyboardInterrupt, the supervisor ignores it and ends as the job did."""
    pid_file = tmp_path / "job.pid"
    running = start(hang, str(pid_file), new_session=True)
    read_pid(pid_file)

    os.killpg(running.process.pid, signal.SIGINT)

    assert running.messages() == []
    assert running.exit_code() == 1


@linux_only
def test_the_supervisor_ignores_sigint(start, tmp_path):
    """After a SIGINT the supervisor still waits for the job and ends as it did."""
    pid_file = tmp_path / "job.pid"
    running = start(hang, str(pid_file))
    job = read_pid(pid_file)

    os.kill(running.process.pid, signal.SIGINT)
    os.kill(job, signal.SIGTERM)

    assert running.messages() == []
    assert running.exit_code() == -signal.SIGTERM


@linux_only
def test_the_child_exits_with_1_without_running_the_job_if_the_server_is_gone(
    start, tmp_path
):
    marker = tmp_path / "ran"
    running = start(_mark, str(marker), parent=MISSING_PID)

    assert running.messages() == []
    assert running.exit_code() == 1
    assert not marker.exists()


@linux_only
def test_the_job_runs_in_a_child_of_the_supervisor(start):
    running = start(_identity)

    [(_, (job, job_parent))] = running.messages()

    assert job != running.process.pid
    assert job_parent == running.process.pid


@linux_only
def test_the_job_reads_dev_null_instead_of_what_follows_the_job(start):
    running = start(_read_stdin, stdin_tail=b"not for the job")

    assert running.messages() == [("ok", ("", b"", os.devnull, 0, False))]


@linux_only
def test_the_result_pipe_is_not_inherited_by_what_the_job_starts(start):
    running = start(_result_pipe_is_inheritable)

    assert running.messages() == [("ok", False)]


@linux_only
def test_killing_the_supervisor_kills_the_job(start, tmp_path):
    pid_file = tmp_path / "job.pid"
    running = start(hang, str(pid_file))
    job = read_pid(pid_file)

    os.kill(running.process.pid, signal.SIGKILL)

    assert running.exit_code() == -signal.SIGKILL
    assert gone(job)


@linux_only
def test_a_grandchild_in_its_own_session_is_killed_when_the_job_dies(start, tmp_path):
    pid_file = tmp_path / "pid"
    running = start(_start_grandchild_in_its_own_session_and_die, str(pid_file))

    assert running.messages() == []
    assert running.exit_code() == -signal.SIGKILL
    assert gone(read_pid(pid_file))


@linux_only
def test_an_orphan_the_job_adopted_is_killed_when_the_job_returns(start, tmp_path):
    running = start(_orphan_grandchild_and_return, str(tmp_path / "pid"))

    [(_, (orphan, orphan_parent, job))] = running.messages()

    assert orphan_parent == job
    assert gone(orphan)


@linux_only
def test_elsewhere_the_job_runs_in_the_child_itself(start):
    running = start(os.getpid, platform="darwin")

    assert running.messages() == [("ok", running.process.pid)]
    assert running.exit_code() == 0


@linux_only
def test_elsewhere_an_exception_is_sent_as_its_description(start):
    running = start(int, "not a number", platform="darwin")

    [(kind, description, details)] = running.messages()

    assert kind == "error"
    assert description == "invalid literal for int() with base 10: 'not a number'"
    assert "ValueError" in details
    assert running.exit_code() == 0


@linux_only
def test_elsewhere_a_job_that_exits_gives_its_code(start):
    running = start(sys.exit, 4, platform="darwin")

    assert running.messages() == []
    assert running.exit_code() == 4


_TREE = (
    "import subprocess, sys, time\n"
    "middle = subprocess.Popen(\n"
    "    [sys.executable, '-c',\n"
    "     'import subprocess, time\\n'\n"
    '     \'leaf = subprocess.Popen(["sleep", "60"])\\n\'\n'
    "     'print(leaf.pid, flush=True)\\n'\n"
    "     'time.sleep(60)\\n'],\n"
    "    stdout=subprocess.PIPE, text=True)\n"
    "leaf = middle.stdout.readline().strip()\n"
    "print(middle.pid, leaf, flush=True)\n"
    "time.sleep(60)\n"
)
"""A root process with a child (middle) that has a child (leaf); prints the pids
of middle and leaf."""

_TREE_FROM_A_THREAD = (
    "import subprocess, threading, time\n"
    "def spawn():\n"
    "    leaf = subprocess.Popen(['sleep', '60'])\n"
    "    print(leaf.pid, flush=True)\n"
    "    time.sleep(60)\n"
    "threading.Thread(target=spawn, daemon=True).start()\n"
    "time.sleep(60)\n"
)
"""A root process whose child is started by another thread than the main one."""

_SPAWNER = (
    "import os, sys, time\n"
    "while True:\n"
    "    pid = os.fork()\n"
    "    if pid == 0:\n"
    "        if os.fork() == 0:\n"
    "            time.sleep(60)\n"
    "        time.sleep(60)\n"
    "        os._exit(0)\n"
    "    with open(sys.argv[1], 'a') as file:\n"
    "        file.write(f'{pid}\\n')\n"
    "    time.sleep(0.005)\n"
)
"""A root process that keeps starting children, each with a child of its own,
and appends their pids to the file named by its argument."""


@dataclass
class Tree:
    root: subprocess.Popen[str]
    pids: list[int]
    """The pids the root printed."""


@pytest.fixture
def make_tree():
    started: list[subprocess.Popen[str]] = []

    def make(script: str) -> Tree:
        root = subprocess.Popen(
            [sys.executable, "-c", script], stdout=subprocess.PIPE, text=True
        )
        started.append(root)
        assert root.stdout is not None
        return Tree(root, [int(pid) for pid in root.stdout.readline().split()])

    yield make
    for root in started:
        if root.poll() is None:
            kill_tree(root.pid, include_root=True)
            root.wait()


@linux_only
def test_descendants_are_the_children_and_their_children(make_tree):
    tree = make_tree(_TREE)

    assert child._descendants(tree.root.pid) == set(tree.pids)


@linux_only
def test_descendants_include_children_of_other_threads(make_tree):
    tree = make_tree(_TREE_FROM_A_THREAD)

    assert child._descendants(tree.root.pid) == set(tree.pids)


@linux_only
def test_descendants_skip_a_thread_that_ends_while_they_are_looked_for(
    make_tree, monkeypatch
):
    """A thread /proc listed may be gone when its children are read."""
    tree = make_tree(_TREE)
    listdir = os.listdir
    monkeypatch.setattr(
        child.os, "listdir", lambda path: [str(MISSING_PID), *listdir(path)]
    )

    assert child._descendants(tree.root.pid) == set(tree.pids)


@linux_only
def test_a_process_without_children_has_no_descendants():
    process = subprocess.Popen(["sleep", "60"])
    try:
        assert child._descendants(process.pid) == set()
    finally:
        process.kill()
        process.wait()


@linux_only
def test_kill_tree_kills_the_descendants_and_leaves_the_root_running(make_tree):
    tree = make_tree(_TREE)

    kill_tree(tree.root.pid, include_root=False)

    assert all(gone(pid) for pid in tree.pids)
    assert state(tree.root.pid) in ("R", "S")
    assert tree.root.poll() is None


@linux_only
def test_kill_tree_with_the_root_kills_it_too(make_tree):
    tree = make_tree(_TREE)

    kill_tree(tree.root.pid, include_root=True)

    assert tree.root.wait(WAIT_SECONDS) == -signal.SIGKILL
    assert all(gone(pid) for pid in tree.pids)


@linux_only
def test_kill_tree_leaves_no_process_a_spawner_starts_meanwhile(tmp_path):
    pids_file = tmp_path / "pids"
    spawner = subprocess.Popen([sys.executable, "-c", _SPAWNER, str(pids_file)])
    try:
        deadline = time.monotonic() + WAIT_SECONDS
        while not pids_file.exists() or len(pids_file.read_text().split()) < 20:
            assert time.monotonic() < deadline, "the spawner started too few"
            time.sleep(0.02)
        descendants = child._descendants(spawner.pid)

        kill_tree(spawner.pid, include_root=True)

        assert spawner.wait(WAIT_SECONDS) == -signal.SIGKILL
        recorded = {int(pid) for pid in pids_file.read_text().split()}
        assert all(gone(pid) for pid in recorded | descendants)
    finally:
        if spawner.poll() is None:
            kill_tree(spawner.pid, include_root=True)
            spawner.wait()


@pytest.mark.parametrize("include_root", [False, True])
def test_kill_tree_of_a_missing_process_does_nothing(include_root):
    kill_tree(MISSING_PID, include_root=include_root)


def test_kill_tree_without_descendants_signals_only_the_root(monkeypatch):
    """Where no descendant is found (as elsewhere than Linux), only the root is
    stopped and then killed."""
    sent: list[tuple[int, int]] = []
    monkeypatch.setattr(child, "_descendants", lambda root: set())
    monkeypatch.setattr(
        child.os, "kill", lambda pid, number: sent.append((pid, number))
    )

    kill_tree(1234, include_root=True)

    assert sent == [(1234, signal.SIGSTOP), (1234, signal.SIGKILL)]


def test_kill_tree_stops_every_descendant_before_killing_any(monkeypatch):
    """New descendants are looked for until none appears, and only then are they
    killed, the root last."""
    found = iter([{10, 11}, {10, 11, 12}, {10, 11, 12}])
    sent: list[tuple[int, int]] = []
    monkeypatch.setattr(child, "_descendants", lambda root: next(found))
    monkeypatch.setattr(
        child.os, "kill", lambda pid, number: sent.append((pid, number))
    )

    kill_tree(1, include_root=True)

    assert sent[0] == (1, signal.SIGSTOP)
    assert sorted(sent[1:4]) == [
        (10, signal.SIGSTOP),
        (11, signal.SIGSTOP),
        (12, signal.SIGSTOP),
    ]
    assert sorted(sent[4:7]) == [
        (10, signal.SIGKILL),
        (11, signal.SIGKILL),
        (12, signal.SIGKILL),
    ]
    assert sent[7:] == [(1, signal.SIGKILL)]


@pytest.mark.parametrize("error", [ProcessLookupError, PermissionError])
def test_signal_skips_a_process_that_is_gone_or_may_not_be_signaled(monkeypatch, error):
    def kill(pid: int, number: int) -> None:
        raise error

    monkeypatch.setattr(child.os, "kill", kill)

    child._signal(1234, signal.SIGKILL)


def test_signal_lets_other_errors_through(monkeypatch):
    def kill(pid: int, number: int) -> None:
        raise OSError("other")

    monkeypatch.setattr(child.os, "kill", kill)

    with pytest.raises(OSError, match="other"):
        child._signal(1234, signal.SIGKILL)


def test_prctl_does_nothing_elsewhere_than_linux(monkeypatch):
    def fail(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("prctl was called")

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(child.ctypes, "CDLL", fail)

    child._prctl(child._PR_SET_CHILD_SUBREAPER, 1)
