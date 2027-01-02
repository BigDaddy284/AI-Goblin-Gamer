"""A run as a movie file of EmuHawk's own (.bk2), for the user to keep, rename and play back
there whenever they like, without the lab (T-858).

A movie is a zip: what it is for, every frame's buttons as a line of text, and the moment it
begins at. That moment is the user's starting point as EmuHawk wrote it. Its parts go into the
movie as they are: nothing here looks at what they say, but for the version of EmuHawk.
"""

from __future__ import annotations

import contextlib
import json
import zipfile
import zlib
from collections.abc import Sequence
from pathlib import Path

from ai_goblin_gamer.core import AdapterError, Button, GameId, InvalidValueError

__all__ = ["preferred_core", "save_movie"]

VERSION = "BizVersion.txt"
# What a movie takes of the starting point: how it was written, the settings that the game must
# run with, and the moment itself, whose name ends as EmuHawk packed it. Not the picture.
TAKEN = ("BizState", "BizVersion", "SyncSettings", "Core")


def preferred_core(exe: Path, system: str) -> str:
    """The engine that the user's EmuHawk plays this console with, by its own name for it. Their
    settings are only read. Empty if they do not say: EmuHawk then asks the user."""
    try:
        settings = json.loads((exe.parent / "config.ini").read_text(encoding="utf-8-sig"))
        core = settings["PreferredCores"][system]
    except (OSError, ValueError, KeyError, TypeError):
        return ""
    return core if isinstance(core, str) else ""


def save_movie(
    to: Path,
    start: Path,
    game: GameId,
    buttons: Sequence[Button],
    moves: Sequence[frozenset[Button]],
    hold: int,
    core: str = "",
) -> None:
    """Write the movie ``to``: from ``start`` on, each of ``moves`` held for ``hold`` frames.
    ``buttons``: all of the pad's."""
    names = [button.name for button in buttons]
    if not names or any(mark in name for name in names for mark in "|#\n"):
        raise InvalidValueError("a movie needs the names of the pad's buttons")
    if isinstance(hold, bool) or not isinstance(hold, int) or hold < 1:
        raise InvalidValueError("hold must be a whole number of at least 1")
    lines = {}
    for move in set(moves):
        held = {button.name for button in move}
        if not held <= set(names):
            raise InvalidValueError("the run presses a button that this pad has not")
        # Any mark but a dot is a button held; EmuHawk reads them in the order of the names.
        lines[move] = "|" + "".join(n.split()[-1][0] if n in held else "." for n in names) + "|\n"
    temp = to.with_name(to.name + ".tmp")
    try:
        with zipfile.ZipFile(start) as begun:
            parts = [name for name in begun.namelist() if name.startswith(TAKEN)]
            if VERSION not in parts or not any(name.startswith("Core") for name in parts):
                raise AdapterError("the starting point is not one that EmuHawk saved")
            version = begun.read(VERSION).decode("utf-8", "replace").strip()
            header = {
                "MovieVersion": "BizHawk v2.0.0",
                "Author": "AI Goblin Gamer",
                "emuVersion": version,
                "OriginalEmuVersion": version,
                "Platform": game.system,
                "GameName": to.stem,  # what EmuHawk lists the movie by
                game.algorithm.upper(): game.digest.upper(),
                "Core": core,
                "rerecordCount": "0",
                "StartsFromSavestate": "True",
            }
            with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as movie:
                for name in parts:
                    movie.writestr(name, begun.read(name))
                movie.writestr("Header.txt", "".join(f"{k} {v}\n" for k, v in header.items()))
                movie.writestr("Comments.txt", "")
                movie.writestr("Subtitles.txt", "")
                key = "LogKey:#" + "".join(f"{name}|" for name in names)
                log = "".join(lines[move] * hold for move in moves)
                movie.writestr("Input Log.txt", f"[Input]\n{key}\n{log}[/Input]\n")
        temp.replace(to)
    except (OSError, zipfile.BadZipFile, zlib.error, EOFError, RuntimeError) as exc:
        raise AdapterError(f"the movie can't be written: {exc}") from exc
    finally:
        with contextlib.suppress(OSError):
            temp.unlink(missing_ok=True)
