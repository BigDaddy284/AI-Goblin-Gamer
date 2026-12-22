"""How much of the computer's memory is free (T-793), so that the farm does not open more
copies of the game than the computer has room for."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

__all__ = ["free_memory"]


class _Status(ctypes.Structure):
    """Windows' MEMORYSTATUSEX."""

    _fields_ = (
        ("length", ctypes.c_uint32),
        ("load", ctypes.c_uint32),
        ("total", ctypes.c_uint64),
        ("free", ctypes.c_uint64),
        ("total_page", ctypes.c_uint64),
        ("free_page", ctypes.c_uint64),
        ("total_virtual", ctypes.c_uint64),
        ("free_virtual", ctypes.c_uint64),
        ("free_extended", ctypes.c_uint64),
    )


def free_memory() -> int | None:
    """Bytes of memory free for programs; None where the computer does not say."""
    if sys.platform == "win32":
        status = _Status()
        status.length = ctypes.sizeof(_Status)
        asked = getattr(ctypes, "windll").kernel32.GlobalMemoryStatusEx  # noqa: B009
        return int(status.free) if asked(ctypes.byref(status)) else None
    try:
        lines = Path("/proc/meminfo").read_text(encoding="ascii").splitlines()
        return next(int(line.split()[1]) * 1024 for line in lines if line.startswith("MemAvail"))
    except (OSError, ValueError, IndexError, StopIteration):
        return None
