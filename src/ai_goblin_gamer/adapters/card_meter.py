"""How busy the graphics card is (T-853), as its driver says: NVIDIA's own library (NVML), which
comes with the driver. Nothing is installed, started or connected to for it. Where there is no
such card, or it does not say, there is no reading.

It counts all that the card does, for whichever program. (The Task Manager shows the drawing
first, and what is computed on the card under a heading of its own.)
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import sys
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Any

__all__ = ["CardLoad", "CardMeter", "driver_says", "load_driver"]

EVERY = 0.5  # seconds from one reading to the next
AGAIN = 60.0  # seconds until the driver is asked again after it failed
LATEST = 20  # readings taken together: a look at the card's work comes and goes
Says = Callable[[], tuple[int, int | None]]  # how busy, in percent, and how hot


@dataclass(frozen=True)
class CardLoad:
    busy: int  # percent of the time, lately
    degrees: int | None

    def __str__(self) -> str:
        hot = "" if self.degrees is None else f", at {self.degrees} °C"
        return f"The graphics card is {self.busy}% busy{hot}."


class _Rates(ctypes.Structure):
    _fields_ = (("card", ctypes.c_uint), ("memory", ctypes.c_uint))


class _Memory(ctypes.Structure):
    _fields_ = (
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    )


def load_driver() -> Any:
    """NVIDIA's library from where its driver puts it, or None."""
    if sys.platform == "win32":
        name = str(Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32" / "nvml.dll")
    else:
        name = "libnvidia-ml.so.1"
    try:
        return ctypes.CDLL(name)
    except OSError:
        return None


def driver_says(driver: Any) -> Says | None:
    """What asks the driver about the card with the most memory; None if it can't be asked."""
    if driver is None:
        return None

    def asked(name: str, *given: Any) -> bool:
        return bool(getattr(driver, name)(*given) == 0)

    count = ctypes.c_uint()
    if not asked("nvmlInit_v2") or not asked("nvmlDeviceGetCount_v2", ctypes.byref(count)):
        return None
    cards = []
    for index in range(count.value):
        card, memory = ctypes.c_void_p(), _Memory()
        if asked("nvmlDeviceGetHandleByIndex_v2", index, ctypes.byref(card)):
            asked("nvmlDeviceGetMemoryInfo", card, ctypes.byref(memory))
            cards.append((memory.total, index, card))
    if not cards:
        return None
    card = max(cards)[2]

    def says() -> tuple[int, int | None]:
        rates, degrees = _Rates(), ctypes.c_uint()
        if not asked("nvmlDeviceGetUtilizationRates", card, ctypes.byref(rates)):
            raise OSError("the card does not say how busy it is")
        hot = asked("nvmlDeviceGetTemperature", card, 0, ctypes.byref(degrees))
        return rates.card, degrees.value if hot else None

    try:
        says()
    except OSError:
        return None
    return says


class CardMeter:
    """Reads the card on a thread of its own, from when it is first asked, as a driver may take
    its time. ``find`` gives what asks the card, or None."""

    def __init__(
        self,
        find: Callable[[], Says | None] = lambda: driver_says(load_driver()),
        *,
        every: float = EVERY,
        latest: int = LATEST,
        again: float = AGAIN,
    ) -> None:
        self._find, self._every, self._again = find, every, again
        self._lately: deque[tuple[int, int | None]] = deque(maxlen=latest)
        self._ended = threading.Event()
        self._thread: threading.Thread | None = None

    def read(self) -> CardLoad | None:
        """How busy the card was lately; None until there is a reading, and where there is none."""
        if self._thread is None and not self._ended.is_set():
            self._thread = threading.Thread(target=self._run, name="card meter", daemon=True)
            self._thread.start()
        lately = tuple(self._lately)
        if not lately:
            return None
        return CardLoad(round(fmean(busy for busy, _ in lately)), lately[-1][1])

    def _run(self) -> None:
        while not self._ended.is_set():
            with contextlib.suppress(Exception):  # a reading is a nicety: never a reason to stop
                says = self._find()
                if says is None:
                    return
                while not self._ended.wait(self._every):
                    self._lately.append(says())
                return
            self._lately.clear()  # the PC slept, or the driver was begun anew
            self._ended.wait(self._again)

    def close(self) -> None:
        self._ended.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
