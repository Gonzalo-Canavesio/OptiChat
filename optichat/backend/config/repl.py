"""The Python REPL of each chat, where the generator runs its code."""

import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from io import StringIO
from typing import Any, TextIO

from langchain_experimental.utilities import PythonREPL

_chat_id: ContextVar[str | None] = ContextVar("optichat_chat_id", default=None)


class _RunStdout:
    """sys.stdout while REPL runs are active: what a run prints goes to that run's
    buffer, everything else to the stdout it replaced."""

    def __init__(self, target: TextIO) -> None:
        self.target = target

    def _stream(self) -> TextIO:
        buffer = _run_buffer.get()
        return self.target if buffer is None else buffer

    def write(self, text: str) -> int:
        return self._stream().write(text)

    def writelines(self, lines: Any) -> None:
        self._stream().writelines(lines)

    def flush(self) -> None:
        self._stream().flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.target, name)


_run_buffer: ContextVar[StringIO | None] = ContextVar(
    "optichat_repl_run_buffer", default=None
)
_stdout_lock = threading.Lock()
_active_runs = 0
_proxy: _RunStdout | None = None


@contextmanager
def _capture_stdout() -> Iterator[StringIO]:
    """Capture what the current thread prints, without taking other threads'
    prints, even when other REPL runs capture theirs at the same time. The proxy
    is installed by the first active run and removed by the last one."""
    global _active_runs, _proxy
    with _stdout_lock:
        if _active_runs == 0 or sys.stdout is not _proxy:
            _proxy = _RunStdout(sys.stdout)
            sys.stdout = _proxy
        _active_runs += 1
    buffer = StringIO()
    token = _run_buffer.set(buffer)
    try:
        yield buffer
    finally:
        _run_buffer.reset(token)
        with _stdout_lock:
            _active_runs -= 1
            if _active_runs == 0 and _proxy is not None:
                if sys.stdout is _proxy:
                    sys.stdout = _proxy.target
                _proxy = None


class ChatREPL(PythonREPL):
    """A PythonREPL whose runs capture their own prints instead of swapping the
    process's sys.stdout (PythonREPL.worker), so runs of several chats can run in
    threads at the same time."""

    def run(self, command: str, timeout: int | None = None) -> str:
        """Run the command and return what it printed, or repr() of the exception
        it raised, like PythonREPL.run without a timeout."""
        if timeout is not None:
            return super().run(command, timeout)
        with _capture_stdout() as output:
            try:
                exec(self.sanitize_input(command), self.globals, self.locals)
            except Exception as e:
                return repr(e)
        return output.getvalue()


_repls: dict[str, ChatREPL] = {}


@contextmanager
def use_chat(chat_id: str) -> Iterator[None]:
    """Make the enclosed run use the REPL of the chat."""
    token = _chat_id.set(chat_id)
    try:
        yield
    finally:
        _chat_id.reset(token)


def chat_repl() -> ChatREPL:
    """The REPL of the chat of the current run, created on its first use."""
    chat_id = _chat_id.get()
    if chat_id is None:
        raise LookupError("The REPL is only available inside a chat run.")
    if chat_id not in _repls:
        _repls[chat_id] = ChatREPL()
    return _repls[chat_id]


def discard_chat_repl(chat_id: str) -> None:
    _repls.pop(chat_id, None)
