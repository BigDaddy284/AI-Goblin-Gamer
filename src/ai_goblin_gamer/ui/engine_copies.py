"""Which practice copies a game gets (T-816): small programs on EmuHawk's own NES engine, or
hidden EmuHawks as before.

An engine copy is many times faster, and plays exactly as EmuHawk does or is not used: before
a game's first one, a hidden EmuHawk and the engine both begin at the user's starting point
and play the same moves, and after every one the whole of the memory and of the picture must
be the same, as after a moment is kept and brought back. One difference, or anything that goes
wrong, and that game is practised in EmuHawk, as every game of another console is; so it is
if its engine copies keep breaking later. Nothing has to be set up for any game.
"""

from __future__ import annotations

import contextlib
import logging
import random
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from ai_goblin_gamer.adapters import MAX_SPEED_PERCENT, EmulatorAdapter
from ai_goblin_gamer.adapters.engine import EngineAdapter
from ai_goblin_gamer.adapters.nes_engine import BUTTONS, library_beside
from ai_goblin_gamer.adapters.swift.program import Card, CardProgram
from ai_goblin_gamer.core import Button, Capability, GoblinError
from ai_goblin_gamer.player.practice_env import moves_for
from ai_goblin_gamer.ui.emuhawk_games import BELOW_NORMAL, ON_WINDOWS

__all__ = [
    "CHECK_STEPS",
    "FAILS_MOST",
    "FAILS_WITHIN",
    "PracticeCopies",
    "card_program",
    "difference",
    "nes_file",
]

_LOG = logging.getLogger(__name__)
RAM = "RAM"
CHECK_STEPS = 150  # of 4 frames: ten seconds of the game
CHECK_HOLD = 4
KEEP_AT, BACK_AT = 50, 80  # a moment is kept after the one step and brought back after the other
CHECK_PLACE = 0  # the hidden EmuHawk the engine is compared with takes a copy's place
FAILS_MOST = 3  # so many engine copies broken within FAILS_WITHIN seconds: EmuHawk instead
FAILS_WITHIN = 600.0
NO_WINDOW = 0x0800_0000  # Windows' CREATE_NO_WINDOW: a copy has nothing to show

# The library, the game, and the starting point as it was when looked at (its time and size).
_Key = tuple[Path, Path, int, int]
MakeEngine = Callable[[Path, Path], EmulatorAdapter]


def nes_file(path: Path) -> bool:
    """Whether the engine may be able to open the file, by its name: an NES game, or a zip,
    which may hold one."""
    return path.suffix.lower() in (".nes", ".zip")


def engine_copy(library: Path, game: Path) -> EmulatorAdapter:
    options = {"creationflags": NO_WINDOW | BELOW_NORMAL} if ON_WINDOWS else {}
    return EngineAdapter(library, game, options=options)


def card_program() -> Card:
    """What asks the graphics card for the search (T-845)."""
    options = {"creationflags": NO_WINDOW | BELOW_NORMAL} if ON_WINDOWS else {}
    return CardProgram(options=options)


class _EngineError(Exception):
    """The engine broke, not EmuHawk."""


@contextlib.contextmanager
def _engines_own() -> Iterator[None]:
    try:
        yield
    except GoblinError as exc:
        raise _EngineError(str(exc)) from exc


def difference(emuhawk: EmulatorAdapter, engine: EmulatorAdapter, start: Path) -> str:
    """Play the same moves from the starting point in both; what differs or what the engine
    broke on, or nothing. An EmuHawk that breaks is an error."""
    try:
        return _difference(emuhawk, engine, start)
    except _EngineError as exc:
        return str(exc)


def _difference(emuhawk: EmulatorAdapter, engine: EmulatorAdapter, start: Path) -> str:
    size = _ram_size(emuhawk)
    if size is None or size != _ram_size(engine):
        return "the console's memory is not shown the same way"
    pad = [Button(name) for name in BUTTONS]
    if not set(pad) <= set(emuhawk.capabilities.buttons):
        return "EmuHawk's controller is another one"

    def apart() -> bool:
        emuhawks = emuhawk.read_memory(RAM, 0, size)
        with _engines_own():
            return emuhawks != engine.read_memory(RAM, 0, size)

    emuhawk.load_state_file(start)
    with _engines_own():
        engine.load_state_file(start)
    if apart():
        return "the memory differs at the starting point"
    # The moves practice may make, drawn by a fixed rule (not any buttons: EmuHawk itself
    # leaves one out when Left and Right are held together, and practice never holds both).
    moves = moves_for(engine.capabilities.buttons)
    draw = random.Random(816)
    for step in range(1, CHECK_STEPS + 1):
        held = draw.choice(moves)
        shown = emuhawk.play_step(held, CHECK_HOLD)
        with _engines_own():
            same = engine.play_step(held, CHECK_HOLD) == shown
        if apart() or not same:
            return f"the {'memory' if apart() else 'picture'} differs after {step} moves"
        if step == KEEP_AT:
            kept = emuhawk.save_state()
            with _engines_own():
                engines_kept = engine.save_state()
        if step == BACK_AT:
            emuhawk.load_state(kept)
            with _engines_own():
                engine.load_state(engines_kept)
            if apart():
                return "a moment kept and brought back is not the same"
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
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._exe = exe
        self._emuhawk_copy = emuhawk_copy
        self._close_emuhawk, self._close_emuhawks = close_emuhawk, close_emuhawks
        self._start = start
        self._engine_copy, self._find = engine_copy, find_library
        self._clock = clock
        self._engines: dict[int, tuple[_Key, EmulatorAdapter]] = {}
        self._fails: list[float] = []  # when the latest engine copies broke
        self._lock = threading.Lock()
        # For each game looked at since the app was opened: the engine's library, or None
        # where EmuHawk is to be used.
        self._chosen: dict[_Key, Path | None] = {}

    def make_copy(self, path: Path, index: int) -> EmulatorAdapter:
        """Practice copy ``index`` of the game, connected."""
        self.close_copy(index)
        key = self._engine_for(path)
        if key is None:
            return self._emuhawk_copy(path, index)
        adapter = self._engine_copy(key[0], path)
        try:
            adapter.connect()
        except GoblinError:
            self._broke(key)
            raise
        with self._lock:
            self._engines[index] = (key, adapter)
        return adapter

    def _broke(self, key: _Key) -> None:
        """An engine copy of this game broke. One now and then is only made again."""
        now = self._clock()
        self._fails = [*(at for at in self._fails if now - at < FAILS_WITHIN), now]
        if len(self._fails) >= FAILS_MOST and self._chosen.get(key) is not None:
            self._chosen[key] = None
            self._fails = []
            _LOG.warning(
                "The NES engine without its window broke %d times within %d minutes. "
                "Practice goes on in hidden EmuHawks for this game.",
                FAILS_MOST,
                round(FAILS_WITHIN / 60),
            )

    def close_copy(self, index: int) -> None:
        with self._lock:
            key, engine = self._engines.pop(index, (None, None))
        if key is not None and engine is not None:
            if getattr(engine, "failed", False):
                self._broke(key)
            _end(engine)
        self._close_emuhawk(index)

    def close_copies(self) -> None:
        with self._lock:
            engines, self._engines = [engine for _, engine in self._engines.values()], {}
        for engine in engines:
            _end(engine)
        self._close_emuhawks()

    def _engine_for(self, path: Path) -> _Key | None:
        """The engine to practise this game on, first in what it was chosen by; None for
        EmuHawk."""
        exe, start = self._exe(), self._start()
        library = self._find(exe) if exe is not None and nes_file(path) else None
        if library is None or start is None:
            return None
        try:
            made = start.stat()
        except OSError:
            return None
        key = (library, path, made.st_mtime_ns, made.st_size)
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
        return key if self._chosen[key] is not None else None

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
