"""Starting EmuHawk for the user (T-625b).

The app only ever starts the EmuHawk program the user pointed at (or one found in a usual
folder), with the socket settings and this version's bridge script on its command line. It
never opens a game: the user does that in EmuHawk, unless the user has picked the game file
in the app (T-707a). Then the app hands EmuHawk the file's location as text on its command
line, and EmuHawk opens it. The app itself never opens, reads, hashes, copies or changes the
game file (CLAUDE.md section 5): it only keeps its location, and checks that a file is there.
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
GAME_REMEMBERED = "game_path.txt"
MOST_HELPERS = 16  # the most EmuHawks ``Launcher.launch_several`` starts at once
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


def remember_game(folder: Path, game: Path) -> None:
    """Keep the game file's location in ``folder``. Only the text of the path is written;
    the game file itself is never opened."""
    if not isinstance(game, Path):
        raise InvalidValueError(f"game must be a Path, got {game!r}")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / GAME_REMEMBERED).write_text(str(game) + "\n", encoding="utf-8")


def remembered_game(folder: Path) -> Path | None:
    """The game file's location kept in ``folder``, if a file is still there.

    Whether it is there is asked of the file system (``Path.is_file``) only; the game file
    is never opened or read."""
    try:
        text = (folder / GAME_REMEMBERED).read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None
    path = Path(text) if text else None
    return path if path is not None and path.is_file() else None


def forget_game(folder: Path) -> None:
    """Drop the kept game location; harmless if none is kept."""
    (folder / GAME_REMEMBERED).unlink(missing_ok=True)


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


def _check_port(port: object) -> None:
    if isinstance(port, bool) or not isinstance(port, int) or not 0 < port < 65536:
        raise InvalidValueError(f"port must be 1-65535, got {port!r}")


def command(exe: Path, port: int, script: Path, game: Path | None = None) -> list[str]:
    """EmuHawk's command line: dial this app on ``port``, run ``script``, and, if given, open
    ``game``. Nothing on the disk is looked at.

    How EmuHawk takes a game (T-707a, step 2): BizHawk's own argument parser,
    src/BizHawk.Client.Common/ArgParser.cs (TASEmulators/BizHawk, master at 9add62f, and
    tag 2.10 alike), declares the game as the positional argument "rom": "path; if
    specified, the file will be loaded the same way as it would be from `File` >
    `Open...`; this argument can and should be given LAST despite what it says at the top
    of --help". At tag 2.9.1 every argument that isn't an option is taken as the game
    (``cmdRom = arg``). So the game's location goes last, whole, as one argument.
    """
    _check_port(port)
    line = [str(exe), f"--socket_ip={HOST}", f"--socket_port={port}", f"--lua={script}"]
    if game is not None:
        if not isinstance(game, Path):
            raise InvalidValueError(f"game must be a Path, got {game!r}")
        line.append(str(game))
    return line


def start(
    exe: Path,
    port: int,
    folder: Path,
    starter: Starter = subprocess.Popen,
    *,
    game: Path | None = None,
) -> Sequence[str]:
    """Start that EmuHawk, told to dial this app and run the bridge script, and to open
    ``game`` if one is given (its location is passed; the file is never opened here).

    Returns the command line used. Raises ``LaunchError`` if it can't be started.
    """
    if not is_emuhawk(exe):
        raise LaunchError(f"{exe} isn't a file called {EXE_NAME}")
    try:
        line = command(exe, port, write_script(folder), game)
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
    choose_game: Callable[[], Path | None] | None = None  # asks for the game file; None: cancel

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

    def game(self, *, ask: bool = False) -> Path | None:
        """The game file to hand to EmuHawk: the remembered one, else (or with ``ask``) the
        one the user picks, which is then remembered. None if they cancel or there is no
        way to ask. Only the location is handled; the file is never opened."""
        found = None if ask else remembered_game(self.folder)
        if found is None:
            if self.choose_game is None:
                return None
            found = self.choose_game()
            if found is None:
                return None
            remember_game(self.folder, found)
        return found

    def launch_several(self, ports: Sequence[int], *, game: Path) -> Path | None:
        """Start one EmuHawk for each port, each dialling its own port, running the bridge
        script and told to open ``game``. The program started, or None if none was chosen
        (and then nothing is started).

        The ports must be different, 1 to 65535, at least one and at most ``MOST_HELPERS``;
        otherwise ``InvalidValueError`` and nothing is started. If one can't be started,
        ``LaunchError`` says how many were started before it; those are left running.
        """
        ports = list(ports)
        if not 1 <= len(ports) <= MOST_HELPERS:
            raise InvalidValueError(f"between 1 and {MOST_HELPERS} ports, got {len(ports)}")
        for port in ports:
            _check_port(port)
        if len(set(ports)) != len(ports):
            raise InvalidValueError(f"each EmuHawk needs a port of its own, got {ports!r}")
        if not isinstance(game, Path):
            raise InvalidValueError(f"game must be a Path, got {game!r}")
        exe = self.exe()
        if exe is None:
            return None
        for started, port in enumerate(ports):
            try:
                start(exe, port, self.folder, self.starter, game=game)
            except LaunchError as exc:
                raise LaunchError(
                    f"{started} of {len(ports)} EmuHawks started before this one failed: {exc}"
                ) from exc
        return exe
