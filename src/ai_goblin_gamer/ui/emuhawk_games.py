"""Starting EmuHawk for the learn-then-play window (T-767): the one the user watches, and the
practice copies, which are started with their windows hidden.

Each EmuHawk is told to dial a port of its own on this machine, to run the bridge script and
to open the game file (its location is handed over; the file is not opened here). A program
this module started is ended when its copy is made again, when the copies are closed, or when
everything is closed.
"""

from __future__ import annotations

import contextlib
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.adapters.bizhawk import BizHawkAdapter
from ai_goblin_gamer.core import AdapterError, GoblinError
from ai_goblin_gamer.ui.emuhawk import Launcher, Starter, command, write_script

__all__ = ["EmuHawkGames", "hidden_window"]

ON_WINDOWS = sys.platform == "win32"
BELOW_NORMAL = 0x4000  # Windows' BELOW_NORMAL_PRIORITY_CLASS: copies give way to the user
SHOWN = -1  # the place of the EmuHawk the user watches, beside copies 0, 1, 2...
_HIDDEN: Any = None


def hidden_window() -> Any:
    """What tells Windows to start a program with its window hidden; None elsewhere."""
    global _HIDDEN  # noqa: PLW0603 - made once
    if sys.platform == "win32" and _HIDDEN is None:
        info = subprocess.STARTUPINFO()
        info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        info.wShowWindow = 0  # SW_HIDE
        _HIDDEN = info
    return _HIDDEN


class EmuHawkGames:
    def __init__(
        self,
        launcher: Launcher,
        *,
        starter: Starter = subprocess.Popen,
        accept_timeout: float = 90.0,
        reply_timeout: float = 30.0,
    ) -> None:
        self._launcher = launcher
        self._starter = starter
        self._accept_timeout, self._reply_timeout = accept_timeout, reply_timeout
        self._programs: dict[int, tuple[Any, BizHawkAdapter]] = {}
        self._lock = threading.Lock()

    def open_game(self, path: Path) -> EmulatorAdapter:
        """Start the EmuHawk the user watches with ``path`` and connect to it."""
        return self._start(path, SHOWN, hidden=False)

    def make_copy(self, path: Path, index: int) -> EmulatorAdapter:
        """Start practice copy ``index`` out of sight and connect to it."""
        return self._start(path, index, hidden=True)

    def _start(self, path: Path, place: int, *, hidden: bool) -> EmulatorAdapter:
        self._end(place)
        exe = self._launcher.exe()
        if exe is None:
            raise AdapterError("EmuHawk has not been chosen")
        adapter = BizHawkAdapter(
            port=0, accept_timeout=self._accept_timeout, reply_timeout=self._reply_timeout
        )
        options: dict[str, Any] = {"cwd": str(exe.parent)}
        if hidden and hidden_window() is not None:
            options["startupinfo"] = hidden_window()
        if hidden and ON_WINDOWS:
            options["creationflags"] = BELOW_NORMAL
        try:
            port = adapter.start_listening()
            line = command(exe, port, write_script(self._launcher.folder), path)
            program = self._starter(line, **options)
        except OSError as exc:
            adapter.close()
            raise AdapterError(f"EmuHawk could not be started: {exc}") from exc
        with self._lock:
            self._programs[place] = (program, adapter)
        try:
            adapter.connect()
        except GoblinError:
            self._end(place)
            raise
        return adapter

    def _end(self, place: int) -> None:
        with self._lock:
            program, adapter = self._programs.pop(place, (None, None))
        if adapter is not None:
            with contextlib.suppress(GoblinError):
                if adapter.is_connected:
                    adapter.disconnect()
            adapter.close()  # the listening socket too
        if program is not None and program.poll() is None:
            with contextlib.suppress(OSError):
                program.terminate()

    def close_copy(self, index: int) -> None:
        """End practice copy ``index`` and its program, if it is there."""
        if index != SHOWN:
            self._end(index)

    def close_copies(self) -> None:
        for place in [p for p in list(self._programs) if p != SHOWN]:
            self._end(place)

    def close_all(self) -> None:
        for place in list(self._programs):
            self._end(place)
