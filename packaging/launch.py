"""Entry point for the packaged Windows build: with no options it opens the window.

The app is built as a console program so that ``--self-check`` and the BizHawk check can print
in a command prompt. Double-clicked, Windows gives it a console window of its own, which would
stay open beside the app; so when the window is opened and the console belongs to the app
alone, the app lets go of it (it closes) and keeps what it would have printed in ``app.log``
beside its data folder. Started from a command prompt, it shares that prompt's console and
keeps printing there.
"""

from __future__ import annotations

import ctypes
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol, TextIO

LOG = "app.log"
LOG_LIMIT = 1_000_000  # bytes: a longer log is started afresh


class Console(Protocol):
    def processes(self) -> int:
        """How many processes are attached to this console (0 when there is none)."""

    def free(self) -> bool:
        """Let go of the console; when no process is left on it, Windows closes it."""


class WindowsConsole:
    """Windows' own console functions."""

    _kernel: Any

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise OSError("only Windows has this console")
        self._kernel = ctypes.WinDLL("kernel32", use_last_error=True)

    def processes(self) -> int:
        ids = (ctypes.c_uint32 * 4)()
        return int(self._kernel.GetConsoleProcessList(ids, 4))

    def free(self) -> bool:
        return bool(self._kernel.FreeConsole())


def this_console() -> Console | None:
    return WindowsConsole() if sys.platform == "win32" else None


def opens_window(args: Sequence[str]) -> bool:
    return list(args) in ([], ["--window"])


def open_log(path: Path) -> TextIO:
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = not path.is_file() or path.stat().st_size > LOG_LIMIT
    return path.open("w" if fresh else "a", encoding="utf-8", buffering=1)


def let_go_of_console(
    args: Sequence[str], console: Console | None, log: Path, version: str
) -> TextIO | None:
    """When the window opens on a console of its own, keep output in ``log`` and let go of the
    console. Returns the log it now writes to, or None when nothing was changed."""
    if console is None or not opens_window(args) or console.processes() != 1:
        return None
    try:
        stream = open_log(log)
    except OSError:
        return None  # keep the console rather than lose what the app says
    stream.write(f"--- AI Goblin Gamer {version} started {datetime.now():%Y-%m-%d %H:%M:%S}\n")
    sys.stdout = sys.stderr = stream
    console.free()
    return stream


def run(argv: Sequence[str]) -> int:
    from ai_goblin_gamer import __version__  # noqa: PLC0415
    from ai_goblin_gamer.cli import main  # noqa: PLC0415
    from ai_goblin_gamer.storage import default_folder  # noqa: PLC0415

    args = list(argv) or ["--window"]
    let_go_of_console(args, this_console(), default_folder().parent / LOG, __version__)
    return main(args)


if __name__ == "__main__":
    sys.exit(run(sys.argv[1:]))
