"""Which practice copies a game gets (T-816): small programs on EmuHawk's own NES engine, or
hidden EmuHawks as before.

An engine copy is many times faster, and plays exactly as EmuHawk does or is not used: before
a game's first one, a hidden EmuHawk and the engine both begin at the user's starting point
and play the same moves, and after every one the whole of the memory and of the picture must
be the same. One difference, or anything that goes wrong, and that game is practised in
EmuHawk, as every game of another console is. Nothing has to be set up for any game.
"""

from __future__ import annotations

import contextlib
import logging
import random
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ai_goblin_gamer.adapters import MAX_SPEED_PERCENT, EmulatorAdapter
from ai_goblin_gamer.adapters.engine import EngineAdapter
from ai_goblin_gamer.adapters.nes_engine import BUTTONS, library_beside
from ai_goblin_gamer.core import Button, Capability, GoblinError
from ai_goblin_gamer.player.practice_env import moves_for
from ai_goblin_gamer.ui.emuhawk_games import BELOW_NORMAL, ON_WINDOWS

__all__ = ["CHECK_STEPS", "PracticeCopies", "difference", "nes_file"]

_LOG = logging.getLogger(__name__)
RAM = "RAM"
CHECK_STEPS = 150  # of 4 frames: ten seconds of the game
CHECK_HOLD = 4
CHECK_PLACE = 0  # the hidden EmuHawk the engine is compared with takes a copy's place
NO_WINDOW = 0x0800_0000  # Windows' CREATE_NO_WINDOW: a copy has nothing to show

MakeEngine = Callable[[Path, Path], EmulatorAdapter]


def nes_file(path: Path) -> bool:
    """Whether the engine may be able to open the file, by its name: an NES game, or a zip,
    which may hold one."""
    return path.suffix.lower() in (".nes", ".zip")


def engine_copy(library: Path, game: Path) -> EmulatorAdapter:
    options = {"creationflags": NO_WINDOW | BELOW_NORMAL} if ON_WINDOWS else {}
    return EngineAdapter(library, game, options=options)


def difference(emuhawk: EmulatorAdapter, engine: EmulatorAdapter, start: Path) -> str:
    """Play the same moves from the starting point in both; what differs, or nothing."""
    sizes = [_ram_size(adapter) for adapter in (emuhawk, engine)]
    if None in sizes or sizes[0] != sizes[1]:
        return "the console's memory is not shown the same way"
    pad = [Button(name) for name in BUTTONS]
    if not set(pad) <= set(emuhawk.capabilities.buttons):
        return "EmuHawk's controller is another one"

    def apart() -> bool:
        emuhawks, engines = (a.read_memory(RAM, 0, sizes[0] or 0) for a in (emuhawk, engine))
        return emuhawks != engines

    for adapter in (emuhawk, engine):
        adapter.load_state_file(start)
    if apart():
        return "the memory differs at the starting point"
    # The moves practice may make, drawn by a fixed rule (not any buttons: EmuHawk itself
    # leaves one out when Left and Right are held together, and practice never holds both).
    moves = moves_for(engine.capabilities.buttons)
    draw = random.Random(816)
    for step in range(1, CHECK_STEPS + 1):
        held = draw.choice(moves)
        shown = [adapter.play_step(held, CHECK_HOLD) for adapter in (emuhawk, engine)]
        if apart() or shown[0] != shown[1]:
            return f"the {'memory' if apart() else 'picture'} differs after {step} moves"
    return ""


def _ram_size(adapter: EmulatorAdapter) -> int | None:
    return next((r.size for r in adapter.capabilities.regions if r.name == RAM), None)


class PracticeCopies:
    """Makes and ends the farm's copies. ``emuhawk_copy``, ``close_emuhawk`` and
    ``close_emuhawks`` are ``EmuHawkGames``'s; ``start`` gives the chosen game's starting
    point (a file EmuHawk made)."""

    def __init__(
        self,
        exe: Callable[[], Path | None],
        emuhawk_copy: Callable[[Path, int], EmulatorAdapter],
        close_emuhawk: Callable[[int], None],
        close_emuhawks: Callable[[], None],
        start: Callable[[], Path | None],
        *,
        engine_copy: MakeEngine = engine_copy,
        find_library: Callable[[Path], Path | None] = library_beside,
    ) -> None:
        self._exe = exe
        self._emuhawk_copy = emuhawk_copy
        self._close_emuhawk, self._close_emuhawks = close_emuhawk, close_emuhawks
        self._start = start
        self._engine_copy, self._find = engine_copy, find_library
        self._engines: dict[int, EmulatorAdapter] = {}
        self._lock = threading.Lock()
        # For each game looked at since the app was opened: the engine's library, or None
        # where EmuHawk is to be used.
        self._chosen: dict[tuple[Path, Path], Path | None] = {}

    def make_copy(self, path: Path, index: int) -> EmulatorAdapter:
        """Practice copy ``index`` of the game, connected."""
        self.close_copy(index)
        library = self._library(path)
        if library is None:
            return self._emuhawk_copy(path, index)
        adapter = self._engine_copy(library, path)
        adapter.connect()
        with self._lock:
            self._engines[index] = adapter
        return adapter

    def close_copy(self, index: int) -> None:
        with self._lock:
            engine = self._engines.pop(index, None)
        if engine is not None:
            _end(engine)
        self._close_emuhawk(index)

    def close_copies(self) -> None:
        with self._lock:
            engines, self._engines = list(self._engines.values()), {}
        for engine in engines:
            _end(engine)
        self._close_emuhawks()

    def _library(self, path: Path) -> Path | None:
        """The engine to practise this game on, or None for EmuHawk."""
        exe, start = self._exe(), self._start()
        library = self._find(exe) if exe is not None and nes_file(path) else None
        if library is None or start is None:
            return None
        key = (library, path)
        if key not in self._chosen:
            why = self._compare(library, path, start)
            self._chosen[key] = None if why else library
            if why:
                _LOG.info("Practice uses hidden EmuHawks for this game: %s.", why)
            else:
                _LOG.info(
                    "Practice uses EmuHawk's NES engine without its window: it played %d frames "
                    "from the starting point exactly as EmuHawk does.",
                    CHECK_STEPS * CHECK_HOLD,
                )
        return self._chosen[key]

    def _compare(self, library: Path, path: Path, start: Path) -> str:
        """Why the engine is not to be used for this game; nothing if it plays the same."""
        try:
            engine = self._engine_copy(library, path)
        except GoblinError as exc:
            return str(exc)
        try:
            try:
                engine.connect()
                engine.load_state_file(start)
            except GoblinError as exc:
                return str(exc)
            # A hidden EmuHawk that will not start says nothing of the engine: the farm hears
            # of it as of any copy that won't start, and tries again.
            emuhawk = self._emuhawk_copy(path, CHECK_PLACE)
            if Capability.SPEED in emuhawk.capabilities.supported:
                emuhawk.set_speed(MAX_SPEED_PERCENT)
            return difference(emuhawk, engine, start)
        finally:
            _end(engine)
            self._close_emuhawk(CHECK_PLACE)


def _end(engine: EmulatorAdapter) -> None:
    with contextlib.suppress(GoblinError):
        if engine.is_connected:
            engine.disconnect()
    close: Any = getattr(engine, "close", None)
    if close is not None:
        close()
