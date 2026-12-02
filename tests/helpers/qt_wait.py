"""Waiting in tests while the window handles its events (the lab plays on its own thread)."""

from __future__ import annotations

import time
from collections.abc import Callable

from PySide6.QtWidgets import QApplication

WAIT_S = 30.0


def wait_until(qapp: QApplication, done: Callable[[], bool], timeout: float = WAIT_S) -> None:
    """Let the window handle its events until ``done()``; fail after ``timeout`` seconds."""
    end = time.monotonic() + timeout
    while not done():
        assert time.monotonic() < end, "timed out"
        qapp.processEvents()
        time.sleep(0.002)
