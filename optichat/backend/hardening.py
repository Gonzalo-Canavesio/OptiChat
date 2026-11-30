"""Process-wide protections of the OptiChat server.

The server holds the LLM API keys in memory (and in its environment when the
user exports them), and its children run code written by an LLM as the same
user. protect_server_process keeps them from reading the server's memory and
environment, and keeps other users from reading the stored credentials.
"""

import ctypes
import sys

from optichat.llm.store import CREDENTIALS_FILE

_PR_SET_DUMPABLE = 4
"""prctl option (linux/prctl.h) that sets whether the process is dumpable."""


def protect_server_process() -> None:
    """Make this process non-dumpable on Linux (no core dumps; processes of the
    same user can neither attach to it nor read its memory or its
    /proc/<pid>/environ), and make the credentials file (CREDENTIALS_FILE), when
    it exists, readable and writable only by its owner (0600)."""
    _make_undumpable()
    if CREDENTIALS_FILE.is_file():
        CREDENTIALS_FILE.chmod(0o600)


def _make_undumpable() -> None:
    """prctl(PR_SET_DUMPABLE, 0) on Linux; nothing elsewhere. Raise OSError if it
    fails."""
    if not sys.platform.startswith("linux"):
        return
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(_PR_SET_DUMPABLE, 0, 0, 0, 0) != 0:
        errno = ctypes.get_errno()
        raise OSError(errno, "prctl(PR_SET_DUMPABLE, 0) failed")
