"""Full speed for practice on Windows, and what the log says of the PC's speed (T-819).

Windows may give a program whose window can't be seen, or that runs at low priority, a slower
processor and coarser timers, unless the program says that it wants full speed (Windows'
"Quality of Service", ``SetProcessInformation``). Practice runs just like that: hidden, below
the user's own programs, for a night at a time. ``full_speed`` says so to Windows. It changes
nothing about who goes first: the copies still give way to the user.

``pc_note`` puts in words how fast the processor ran since the last note and how long ago the
PC was last used, so that a slow night can be explained from the log. Both ask only Windows on
this PC, do nothing elsewhere, and never raise.
"""

from __future__ import annotations

import contextlib
import ctypes
import sys
import threading
from typing import Any

__all__ = ["full_speed", "idle_seconds", "in_words", "pc_note"]

ON_WINDOWS = sys.platform == "win32"

_SET_INFORMATION = 0x0200  # PROCESS_SET_INFORMATION: the only right asked for
_POWER_THROTTLING = 4  # ProcessPowerThrottling
_SPEED, _TIMERS = 0x1, 0x4  # EXECUTION_SPEED, IGNORE_TIMER_RESOLUTION (Windows 11)

_COUNTER = r"\Processor Information(_Total)\% Processor Performance"
_DOUBLE_PAST_100 = 0x0200 | 0x8000  # PDH_FMT_DOUBLE | PDH_FMT_NOCAP100
_CLOCK = 1 << 32  # Windows' millisecond clock starts again after this many (49.7 days)


class _Throttling(ctypes.Structure):
    _fields_ = (
        ("version", ctypes.c_uint32),
        ("settles", ctypes.c_uint32),  # what the program decides itself, not Windows
        ("slowed", ctypes.c_uint32),  # which of those are to be slowed down
    )


class _LastInput(ctypes.Structure):
    _fields_ = (("size", ctypes.c_uint32), ("time", ctypes.c_uint32))


class _Value(ctypes.Structure):
    _fields_ = (("status", ctypes.c_uint32), ("value", ctypes.c_double))


def _library(name: str) -> Any:
    """One of Windows' own libraries, apart from anyone else's use of it."""
    return getattr(ctypes, "WinDLL")(name)  # noqa: B009 - not there off Windows


def _kernel() -> Any:
    kernel = _library("kernel32")
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.OpenProcess.argtypes = (ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32)
    kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
    kernel.SetProcessInformation.argtypes = (
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint32,
    )
    return kernel


def full_speed(pid: int | None = None, *, kernel: Any = None) -> bool:
    """Tell Windows not to slow down this program, or the one with this process id; whether
    Windows agreed."""
    if kernel is None and not ON_WINDOWS:
        return False
    try:
        kernel = _kernel() if kernel is None else kernel
        if pid is None:
            return _ask(kernel, kernel.GetCurrentProcess())
        handle = kernel.OpenProcess(_SET_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            return _ask(kernel, handle)
        finally:
            kernel.CloseHandle(handle)
    except (OSError, AttributeError):  # refused, or a Windows without the call
        return False


def _ask(kernel: Any, handle: Any) -> bool:
    for settles in (_SPEED | _TIMERS, _SPEED):  # Windows 10 knows only the speed
        what = _Throttling(1, settles, 0)
        size = ctypes.sizeof(what)
        if kernel.SetProcessInformation(handle, _POWER_THROTTLING, ctypes.byref(what), size):
            return True
    return False


class _Processor:
    """Windows' count of how fast the processor ran, as a share of its rated speed (above 100
    when it boosts), over the time between two readings."""

    def __init__(self) -> None:
        self._pdh = _library("pdh")
        self._query, self._counter = ctypes.c_void_p(), ctypes.c_void_p()
        self._pdh.PdhAddEnglishCounterW.argtypes = (
            ctypes.c_void_p,
            ctypes.c_wchar_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
        )
        self._pdh.PdhCollectQueryData.argtypes = (ctypes.c_void_p,)
        self._pdh.PdhGetFormattedCounterValue.argtypes = (
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
        )
        if self._pdh.PdhOpenQueryW(None, None, ctypes.byref(self._query)):
            raise OSError("Windows' counters can't be opened")
        if self._pdh.PdhAddEnglishCounterW(self._query, _COUNTER, 0, ctypes.byref(self._counter)):
            raise OSError("Windows has no such counter")

    def read(self) -> float | None:
        if self._pdh.PdhCollectQueryData(self._query):
            return None
        now = _Value()
        kind = _DOUBLE_PAST_100
        if self._pdh.PdhGetFormattedCounterValue(self._counter, kind, None, ctypes.byref(now)):
            return None  # the first reading: there is nothing to compare it with
        return float(now.value)


_READER: _Processor | None = None
_READING = threading.Lock()


def _processor() -> float | None:
    global _READER  # noqa: PLW0603 - one count, read again and again
    with _READING:
        if _READER is None:
            _READER = _Processor()
        return _READER.read()


def idle_seconds(now: int, last: int) -> float:
    """The seconds between two readings of Windows' clock, which may have started again."""
    return ((now - last) % _CLOCK) / 1000


def _idle() -> float | None:
    last = _LastInput()
    last.size = ctypes.sizeof(last)
    if not _library("user32").GetLastInputInfo(ctypes.byref(last)):
        return None
    clock = _library("kernel32").GetTickCount
    clock.restype = ctypes.c_uint32
    return idle_seconds(clock(), last.time)


def in_words(percent: float | None, idle: float | None) -> str:
    """The note for these readings; nothing where Windows told nothing."""
    parts = []
    if percent:
        parts.append(f"the processor ran at {percent:.0f}% of its rated speed")
    if idle is not None:
        minutes = int(idle // 60)
        ago = f"{minutes} minute{'' if minutes == 1 else 's'} ago" if minutes else "just now"
        parts.append(f"last used {ago}")
    return f"This PC: {'; '.join(parts)}." if parts else ""


def pc_note() -> str:
    """How fast the processor ran since the last note, and when the PC was last used."""
    if not ON_WINDOWS:
        return ""
    percent = idle = None
    with contextlib.suppress(Exception):  # a note is a nicety: never a reason to stop
        percent = _processor()
    with contextlib.suppress(Exception):  # a note is a nicety: never a reason to stop
        idle = _idle()
    return in_words(percent, idle)
