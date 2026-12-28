"""Full speed for practice on Windows, and what the log says of the PC's speed (T-819).

Windows may give a program whose window can't be seen, or that runs at low priority, a slower
processor and coarser timers, unless the program says that it wants full speed (Windows'
"Quality of Service", ``SetProcessInformation``). Its documentation promises the slower
processor on battery only, so on a desktop this is a precaution, not a known cure. Practice
runs just like that: hidden, below the user's own programs, for a night at a time.
``full_speed`` says so to Windows. It changes nothing about who goes first: the copies still
give way to the user.

``pc_note`` puts in words how fast and how busy the processor was since the last note, and how
long ago the PC was last used, so that a slow night can be explained from the log. Both ask
only Windows on this PC, do nothing elsewhere, and never raise.
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import sys
import threading
from typing import Any

__all__ = ["full_speed", "idle_seconds", "in_words", "pc_note"]

_LOG = logging.getLogger(__name__)

ON_WINDOWS = sys.platform == "win32"

_SET_INFORMATION = 0x0200  # PROCESS_SET_INFORMATION: the only right asked for
_POWER_THROTTLING = 4  # ProcessPowerThrottling
_SPEED, _TIMERS = 0x1, 0x4  # EXECUTION_SPEED, IGNORE_TIMER_RESOLUTION (Windows 11)

# Of all processors together: how fast they ran, as a share of the rated speed (above 100 when
# they boost), and how much of the time they were busy, with anyone's work.
_COUNTERS = (
    r"\Processor Information(_Total)\% Processor Performance",
    r"\Processor Information(_Total)\% Processor Time",
)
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
    """Ask Windows not to slow down this program, or the one with this process id; whether
    Windows accepted. A refusal is written in the log."""
    if kernel is None and not ON_WINDOWS:
        return False
    accepted = False
    with contextlib.suppress(Exception):  # a Windows without the call, for one
        accepted = _request(pid, kernel)
    if not accepted:
        which = "the app" if pid is None else f"a practice copy (program {pid})"
        _LOG.info("Windows did not accept the request not to slow %s down.", which)
    return accepted


def _request(pid: int | None, kernel: Any) -> bool:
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


def _ask(kernel: Any, handle: Any) -> bool:
    for settles in (_SPEED | _TIMERS, _SPEED):  # Windows 10 knows only the speed
        what = _Throttling(1, settles, 0)
        size = ctypes.sizeof(what)
        if kernel.SetProcessInformation(handle, _POWER_THROTTLING, ctypes.byref(what), size):
            return True
    return False


class _Processor:
    """Windows' counts of the processor's work, over the time between two readings."""

    def __init__(self) -> None:
        self._pdh = pdh = _library("pdh")
        pointer = ctypes.c_void_p
        pdh.PdhAddEnglishCounterW.argtypes = (pointer, ctypes.c_wchar_p, ctypes.c_size_t, pointer)
        pdh.PdhCollectQueryData.argtypes = (pointer,)
        pdh.PdhCloseQuery.argtypes = (pointer,)
        pdh.PdhGetFormattedCounterValue.argtypes = (pointer, ctypes.c_uint32, pointer, pointer)
        self._query = pointer()
        self._counters = [pointer() for _ in _COUNTERS]
        if pdh.PdhOpenQueryW(None, None, ctypes.byref(self._query)):
            raise OSError("Windows' counters can't be opened")
        for path, counter in zip(_COUNTERS, self._counters, strict=True):
            if pdh.PdhAddEnglishCounterW(self._query, path, 0, ctypes.byref(counter)):
                pdh.PdhCloseQuery(self._query)
                raise OSError(f"Windows has no counter {path}")

    def read(self) -> tuple[float | None, float | None]:
        """How fast and how busy since the last reading, in percent; nothing the first time."""
        if self._pdh.PdhCollectQueryData(self._query):
            return None, None
        fast, busy = (self._value(counter) for counter in self._counters)
        return fast, busy

    def _value(self, counter: ctypes.c_void_p) -> float | None:
        now = _Value()
        kind = _DOUBLE_PAST_100
        if self._pdh.PdhGetFormattedCounterValue(counter, kind, None, ctypes.byref(now)):
            return None
        return float(now.value)


_READER: _Processor | None = None
_BROKEN = False  # the counters can't be had on this PC: not tried again and again
_READING = threading.Lock()


def _processor() -> tuple[float | None, float | None]:
    global _READER, _BROKEN  # noqa: PLW0603 - one count, read again and again
    with _READING:
        if _READER is None:
            if _BROKEN:
                return None, None
            _BROKEN = True
            _READER = _Processor()
            _BROKEN = False
        return _READER.read()


def idle_seconds(now: int, last: int) -> float:
    """The seconds between two readings of Windows' clock, which may have started again. A
    last use a little ahead of the clock (Windows allows it) is now."""
    apart = (now - last) % _CLOCK
    return 0.0 if apart > _CLOCK // 2 else apart / 1000


def _idle() -> float | None:
    last = _LastInput()
    last.size = ctypes.sizeof(last)
    if not _library("user32").GetLastInputInfo(ctypes.byref(last)):
        return None
    clock = _library("kernel32").GetTickCount
    clock.restype = ctypes.c_uint32
    return idle_seconds(clock(), last.time)


def in_words(fast: float | None, busy: float | None, idle: float | None) -> str:
    """The note for these readings; nothing where Windows told nothing."""
    parts = []
    if fast:
        also = "" if busy is None else f" and was {busy:.0f}% busy"
        parts.append(f"the processor ran at {fast:.0f}% of its rated speed{also}")
    if idle is not None:
        minutes = int(idle // 60)
        ago = f"{minutes} minute{'' if minutes == 1 else 's'} ago" if minutes else "just now"
        parts.append(f"the PC was last used {ago}")
    said = "; ".join(parts)
    return f"{said[0].upper()}{said[1:]}." if said else ""


def pc_note() -> str:
    """How fast and how busy the processor was since the last note, and when the PC was last
    used."""
    if not ON_WINDOWS:
        return ""
    fast = busy = idle = None
    with contextlib.suppress(Exception):  # a note is a nicety: never a reason to stop
        fast, busy = _processor()
    with contextlib.suppress(Exception):
        idle = _idle()
    return in_words(fast, busy, idle)
