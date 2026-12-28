"""Starting EmuHawk for the learn-then-play window (T-767): the one the user watches, and the
practice copies, which are started with their windows hidden.

Each EmuHawk is told to dial a port of its own on this machine, to run the bridge script and
to open the game file (its location is handed over; the file is not opened here). A program
this module started is ended when its copy is made again, when the copies are closed, or when
everything is closed.
"""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.adapters.bizhawk import BizHawkAdapter
from ai_goblin_gamer.adapters.pc_speed import full_speed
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


COPIES_CONFIG = "copies_config.ini"
_DEAF = {"AcceptBackgroundInput": False, "AcceptBackgroundInputControllerOnly": False}


def copies_config(exe: Path, folder: Path) -> Path | None:
    """A config file for the practice copies, in the app's own folder: the user's EmuHawk
    settings (the same cores, so the starting point loads), except that a copy never takes
    keys or a controller while another window is in front. The user's own file is only read.
    None if their file can't be understood: the copies then share it as before."""
    theirs = exe.parent / "config.ini"
    settings: dict[str, Any] = {}
    if theirs.is_file():
        try:
            read = json.loads(theirs.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return None
        if not isinstance(read, dict):
            return None
        settings = read
    try:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / COPIES_CONFIG
        path.write_text(json.dumps({**settings, **_DEAF}), encoding="utf-8")
    except OSError:
        return None
    return path


def hide_windows(pid: int) -> int:
    """Hide every window of the program ``pid`` (Windows only); how many were hidden. A
    copy's own window starts hidden, but the windows it opens afterwards (its Lua Console)
    do not."""
    if not ON_WINDOWS:
        return 0
    import ctypes  # noqa: PLC0415 - Windows only
    from ctypes import wintypes  # noqa: PLC0415

    user32 = getattr(ctypes, "windll").user32  # noqa: B009 - not there off Windows
    callback = getattr(ctypes, "WINFUNCTYPE")(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)  # noqa: B009
    hidden = 0

    def each(window: Any, _unused: Any) -> bool:
        nonlocal hidden
        owner = wintypes.DWORD()
        user32.GetWindowThreadProcessId(window, ctypes.byref(owner))
        if owner.value == pid and user32.IsWindowVisible(window):
            user32.ShowWindow(window, 0)  # SW_HIDE
            hidden += 1
        return True

    user32.EnumWindows(callback(each), 0)
    return hidden


class EmuHawkGames:
    def __init__(
        self,
        launcher: Launcher,
        *,
        starter: Starter = subprocess.Popen,
        accept_timeout: float = 90.0,
        reply_timeout: float = 30.0,
        hide: Callable[[int], object] = hide_windows,
        quicken: Callable[[int], object] = full_speed,
    ) -> None:
        self._hide, self._quicken = hide, quicken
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
            config = copies_config(exe, self._launcher.folder) if hidden else None
            if config is not None:
                line.insert(len(line) - 1, f"--config={config}")  # the game stays last
            program = self._starter(line, **options)
        except OSError as exc:
            adapter.close()
            raise AdapterError(f"EmuHawk could not be started: {exc}") from exc
        with self._lock:
            self._programs[place] = (program, adapter)
        if hidden:
            with contextlib.suppress(Exception):  # slower without it, but it practises
                self._quicken(program.pid)
        try:
            adapter.connect()
        except GoblinError:
            self._end(place)
            raise
        if hidden:
            with contextlib.suppress(Exception):  # hiding is a nicety: never a reason to stop
                self._hide(program.pid)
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
