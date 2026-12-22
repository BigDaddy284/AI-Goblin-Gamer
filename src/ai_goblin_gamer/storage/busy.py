"""Files another program, or another thread of ours, has open for a moment (T-797).

Windows refuses to read, replace or even look at such a file ("access is denied"). It passes,
so it is waited for, and it never means that the file is not there.
"""

from __future__ import annotations

import os
import stat
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

__all__ = ["is_there", "patiently"]

TRIES = 40
PAUSE = 0.05  # seconds: about two in all

T = TypeVar("T")


def patiently(
    work: Callable[[], T], *, tries: int = TRIES, sleep: Callable[[float], None] = time.sleep
) -> T:
    """What ``work`` gives, tried again while the file it needs is busy; the last refusal if
    it stays so. Any other error is raised at once. Never on the window's thread."""
    for _ in range(tries - 1):
        try:
            return work()
        except PermissionError:
            sleep(PAUSE)
    return work()


def is_there(path: Path) -> bool:
    """Whether ``path`` is a file, one that is busy included (``Path.is_file`` says no to it,
    or raises, by the version of Python)."""
    try:
        return stat.S_ISREG(os.stat(path).st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        return True
