"""Starting EmuHawk for the user (T-625b).

The app only ever starts the EmuHawk program the user pointed at (or one found in a usual
folder), with the socket settings and this version's bridge script on its command line. It
never opens a game: the user does that in EmuHawk.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ai_goblin_gamer.adapters.bizhawk import bridge_script
from ai_goblin_gamer.core import GoblinError, InvalidValueError

EXE_NAME = "EmuHawk.exe"
REMEMBERED = "emuhawk_path.txt"
SCRIPT_NAME = "goblin_bridge.lua"
HOST = "127.0.0.1"

Starter = Callable[..., Any]  # subprocess.Popen, or a stand-in


class LaunchError(GoblinError):
    """EmuHawk couldn't be started."""


def is_emuhawk(path: Path) -> bool:
    """Is this a file called EmuHawk.exe? Nothing else is ever remembered or started."""
    return path.name.casefold() == EXE_NAME.casefold() and path.is_file()


def remembered(folder: Path) -> Path | None:
    """The EmuHawk program remembered in ``folder``, if it is still there."""
    try:
        text = (folder / REMEMBERED).read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None
    path = Path(text) if text else None
    return path if path is not None and is_emuhawk(path) else None


def remember(folder: Path, exe: Path) -> None:
    if not is_emuhawk(exe):
        raise LaunchError(f"{exe} isn't a file called {EXE_NAME}")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / REMEMBERED).write_text(str(exe) + "\n", encoding="utf-8")


def usual_places(env: Mapping[str, str], home: Path) -> list[Path]:
    """Where EmuHawk.exe is commonly unpacked, most likely first (existing or not)."""
    roots = [
        *(Path(env[name]) for name in ("ProgramFiles", "ProgramFiles(x86)") if env.get(name)),
        Path("C:/"),
        home,
        home / "Desktop",
        home / "Downloads",
        home / "Documents",
    ]
    places = [root / "BizHawk" / EXE_NAME for root in roots]
    for root in roots:
        try:
            folders = sorted(p for p in root.glob("BizHawk*") if p.is_dir())
        except OSError:
            continue
        places.extend(folder / EXE_NAME for folder in folders)
    return list(dict.fromkeys(places))


def find(
    folder: Path, env: Mapping[str, str] | None = None, home: Path | None = None
) -> Path | None:
    """The remembered EmuHawk, else the first found in a usual place."""
    kept = remembered(folder)
    if kept is not None:
        return kept
    places = usual_places(os.environ if env is None else env, Path.home() if home is None else home)
    return next((place for place in places if is_emuhawk(place)), None)


def write_script(folder: Path) -> Path:
    """This version's bridge script as a file EmuHawk can load; rewritten every time."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / SCRIPT_NAME
    path.write_text(bridge_script(), encoding="utf-8", newline="\n")
    return path


def command(exe: Path, port: int, script: Path) -> list[str]:
    if isinstance(port, bool) or not isinstance(port, int) or not 0 < port < 65536:
        raise InvalidValueError(f"port must be 1-65535, got {port!r}")
    return [str(exe), f"--socket_ip={HOST}", f"--socket_port={port}", f"--lua={script}"]


def start(exe: Path, port: int, folder: Path, starter: Starter = subprocess.Popen) -> Sequence[str]:
    """Start that EmuHawk, told to dial this app and run the bridge script. No game is passed.

    Returns the command line used. Raises ``LaunchError`` if it can't be started.
    """
    if not is_emuhawk(exe):
        raise LaunchError(f"{exe} isn't a file called {EXE_NAME}")
    try:
        line = command(exe, port, write_script(folder))
        starter(line, cwd=str(exe.parent))
    except OSError as exc:
        raise LaunchError(f"couldn't start {exe}: {exc}") from exc
    return line


@dataclass
class Launcher:
    """Finds or asks for EmuHawk, remembers the answer, and starts it."""

    folder: Path  # where the answer and the bridge script are kept
    choose: Callable[[], Path | None]  # asks the user for EmuHawk.exe; None if they cancel
    starter: Starter = subprocess.Popen
    env: Mapping[str, str] | None = None
    home: Path | None = None

    def exe(self, *, ask: bool = False) -> Path | None:
        """The EmuHawk to start: the one found, else (or with ``ask``) the one the user
        picks, which is then remembered. None if they cancel."""
        found = None if ask else find(self.folder, self.env, self.home)
        if found is None:
            found = self.choose()
            if found is None:
                return None
            remember(self.folder, found)
        return found

    def launch(self, port: int) -> Path | None:
        """Start EmuHawk dialling ``port``. The program started, or None if none was chosen."""
        exe = self.exe()
        if exe is None:
            return None
        start(exe, port, self.folder, self.starter)
        return exe
