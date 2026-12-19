"""A test emulator on our side: a headless NES behind the common adapter interface (T-747).

``HeadlessAdapter`` runs an NES game here, without a window, through the emulator package
``cynes`` (an optional extra: ``pip install -e .[dev,headless]``). It is for the threads that
build and check the lab, so a build meets a real game here before the user runs it (A-033);
the Windows app doesn't carry it, and no lab module imports it.

The lab reads nothing of the game file: the package loads it, and the adapter hashes its bytes
once for the game's fingerprint, as BizHawk's own hash does for the BizHawk adapter. Save
states are kept in memory; the frame number is counted here (from 0 at each power-on) and
carried in each state. It makes no network connection of any kind.
"""

from __future__ import annotations

import hashlib
import importlib
import itertools
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ai_goblin_gamer.adapters.base import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.core import (
    AdapterError,
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
)

LOG = logging.getLogger(__name__)

PACKAGE = "cynes"
INSTALL = "pip install -e .[dev,headless]"
MISSING = f"the headless emulator package ({PACKAGE}) is not installed; install it with: {INSTALL}"

SYSTEM = "NES"
RAM = "RAM"
RAM_SIZE = 2048  # the console's own RAM, 0x0000 to 0x07FF
WIDTH, HEIGHT = 256, 240

# The pad's buttons, named as the BizHawk adapter names them, with the bit each is in the
# package's controller register (player 1: the low 8 bits).
BUTTON_BITS: dict[str, int] = {
    "P1 Up": 0x08,
    "P1 Down": 0x04,
    "P1 Left": 0x02,
    "P1 Right": 0x01,
    "P1 Start": 0x10,
    "P1 Select": 0x20,
    "P1 B": 0x40,
    "P1 A": 0x80,
}

CRASHED = (
    "the game's processor stopped on an instruction it doesn't know: frames go on, "
    "the game doesn't move, until a state is loaded or the game is powered on again"
)


def _load_package() -> Any:
    """The emulator package's module; the lab's own error, saying how to install it, if it
    is missing."""
    try:
        return importlib.import_module(PACKAGE)
    except ImportError as exc:
        raise AdapterError(MISSING) from exc


def _settled(nes: Any) -> Any:
    """The new emulator at the same power-on every time.

    The package (0.1.2) leaves one flag of a new emulator unset: whether a frame is ready.
    Where the memory it gets happens to say yes (seen on Windows), the first frame played
    after power-on runs nothing at all, so two power-ons could differ by a frame. Here the
    flag is settled to "no frame ready" by playing one frame with no button held: if that ran
    nothing, only the flag changed and the emulator is kept as it now is; if it ran a frame,
    the state from before it is loaded back. Either way no frame has been played, and the
    game's memory is as the emulator powered on with it.
    """
    before = nes.save().copy()
    nes.controller = 0
    nes.step(1)
    if int((nes.save() != before).sum()) > 1:  # a whole frame ran: undo it
        nes.load(before)
    return nes


@dataclass(frozen=True, slots=True)
class _Saved:
    """A save state held here: the package's dump, the frame number and the screen."""

    dump: Any
    frame: int
    screen: bytes


class HeadlessAdapter(EmulatorAdapter):
    """An NES game played here, without a window, through the lab's own adapter interface."""

    def __init__(self, rom_path: str | Path) -> None:
        if not isinstance(rom_path, str | Path):
            raise InvalidValueError(f"expected the path of a game file, got {rom_path!r}")
        path = Path(rom_path)
        if not path.is_file():
            raise InvalidValueError(f"not a file: {path}")
        self._package = _load_package()
        super().__init__()
        self._path = path
        self._game: GameId | None = None
        self._nes: Any = None
        self._frame = 0
        self._screen = bytes(WIDTH * HEIGHT * 3)
        self._controller = 0
        self._states: dict[str, _Saved] = {}
        self._ids = itertools.count(1)
        self._crash_said = False

    @property
    def rom_path(self) -> Path:
        return self._path

    # --- the emulator ---------------------------------------------------------------------

    def _start(self) -> None:
        """Power the console on with the game: a new emulator, from frame 0."""
        self._nes = _settled(self._package.NES(str(self._path)))
        self._frame = 0
        self._screen = bytes(WIDTH * HEIGHT * 3)  # nothing drawn yet
        self._nes.controller = self._controller
        self._crash_said = False

    def _emulator(self) -> Any:
        if self._nes is None:
            raise AdapterError("the emulator has not started")
        return self._nes

    def _fingerprint(self) -> GameId:
        """The sha1 of the game file's bytes: the only reading of the file by the lab."""
        digest = hashlib.sha1(self._path.read_bytes()).hexdigest()
        return GameId(SYSTEM, "sha1", digest)

    # --- the adapter's operations -----------------------------------------------------------

    def _do_connect(self) -> Capabilities:
        if self._game is None:
            self._game = self._fingerprint()
        if self._nes is None:
            self._start()
        self._states.clear()  # states of an earlier connection can't be vouched for
        supported = frozenset(Capability) - {Capability.SPEED, Capability.STATE_FILES}
        return Capabilities(
            supported,
            (MemoryRegion(RAM, RAM_SIZE, writable=True),),
            tuple(Button(name) for name in BUTTON_BITS),
        )

    def _do_disconnect(self) -> None:
        """The emulator keeps running the game, as EmuHawk does when the lab lets it go."""
        self._states.clear()

    def _do_game_id(self) -> GameId:
        assert self._game is not None  # set on connecting
        return self._game

    def _do_current_frame(self) -> Frame:
        return Frame(self._frame)

    def _do_advance_frames(self, count: int) -> None:
        nes = self._emulator()
        screen = nes.step(count)
        self._frame += count
        self._screen = bytes(screen.tobytes())
        if nes.has_crashed:
            if not self._crash_said:
                LOG.warning("Headless emulator at frame %d: %s", self._frame, CRASHED)
                self._crash_said = True
        else:
            self._crash_said = False

    def _do_set_speed(self, percent: int) -> None:  # pragma: no cover - not reported
        raise AdapterError("the headless emulator runs as fast as it can; it has no speed")

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        nes = self._emulator()
        return bytes([nes[a] for a in range(address, address + length)])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        nes = self._emulator()
        for offset, value in enumerate(data):
            nes[address + offset] = value

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(WIDTH, HEIGHT, self._screen)

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        bits = 0
        for button in pressed:
            bits |= BUTTON_BITS[button.name]
        self._controller = bits
        self._emulator().controller = bits

    def _do_save_state(self) -> StateHandle:
        nes = self._emulator()
        dump = nes.save().copy()
        handle = StateHandle(f"headless-{next(self._ids)}")
        self._states[handle.id] = _Saved(dump, self._frame, self._screen)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        saved = self._states.get(handle.id)
        if saved is None:
            raise InvalidValueError(f"the headless emulator holds no save state {handle.id!r}")
        nes = self._emulator()
        nes.load(saved.dump)
        self._frame = saved.frame
        self._screen = saved.screen
        nes.controller = self._controller  # the buttons held now stay held, as on EmuHawk
        self._crash_said = False

    def _do_release_state(self, handle: StateHandle) -> None:
        if self._states.pop(handle.id, None) is None:
            raise InvalidValueError(f"the headless emulator holds no save state {handle.id!r}")

    def _do_power_on(self) -> None:
        self._start()
