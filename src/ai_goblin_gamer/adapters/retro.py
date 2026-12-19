"""A second test emulator on our side: an NES game through stable-retro (T-747b).

``RetroAdapter`` runs an NES game here, without a window, through the emulator package
``stable-retro`` (Linux only; an optional extra: ``pip install -e .[dev,headless]``), beside
the cynes ``HeadlessAdapter`` (``adapters/headless.py``), which it follows: the buttons named
the same, the frame number counted the same way, states kept in memory with the base class's
histories, writes through the base class, power-on, the fingerprint, the jam and the errors.
It is for the threads that build and check the lab (A-033); the Windows app doesn't carry it,
and no lab module imports it.

The package's emulator is used directly from the game file's path: the game is not imported
into the package's data folder, and no integration data (nothing of any game) is used. The
lab reads nothing of the game file but its bytes' hash, for the fingerprint. Memory comes from
the package's memory map: ``RAM`` is the console's 2,048 bytes (0x0000-0x07FF), whatever
blocks the package splits it into; ``Cartridge RAM`` (0x6000-0x7FFF) is offered only when the
package's map has it for the cartridge. It makes no network connection of any kind.

The package runs one emulator in a process. An adapter that powers a game on takes the
process's emulator over from another adapter that is no longer connected (that one powers on
afresh if it connects again); while the other is connected it is refused.
"""

from __future__ import annotations

import gc
import hashlib
import importlib
import importlib.util
import itertools
import logging
import struct
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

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

PACKAGE = "stable_retro"  # the module the package ``stable-retro`` installs
DISTRIBUTION = "stable-retro"
INSTALL = "pip install -e .[dev,headless] (Linux only)"
MISSING = (
    f"the emulator package {DISTRIBUTION} is not installed (it exists for Linux only); "
    f"install it with: {INSTALL}"
)

SYSTEM = "NES"
CORE_SYSTEM = "Nes"  # the package's name for the console
RAM = "RAM"
RAM_START, RAM_SIZE = 0x0000, 2048  # the console's own RAM, 0x0000 to 0x07FF
CARTRIDGE_RAM = "Cartridge RAM"
CARTRIDGE_START, CARTRIDGE_SIZE = 0x6000, 8192  # 0x6000 to 0x7FFF
AREAS: tuple[tuple[str, int, int], ...] = (
    (RAM, RAM_START, RAM_SIZE),
    (CARTRIDGE_RAM, CARTRIDGE_START, CARTRIDGE_SIZE),
)
_STARTS = {name: start for name, start, _ in AREAS}

# The pad's buttons, named as the BizHawk adapter (and the cynes adapter) names them, with the
# package's own name for each; its order in the package's button mask is read from the package.
BUTTONS: dict[str, str] = {
    "P1 Up": "UP",
    "P1 Down": "DOWN",
    "P1 Left": "LEFT",
    "P1 Right": "RIGHT",
    "P1 Start": "START",
    "P1 Select": "SELECT",
    "P1 B": "B",
    "P1 A": "A",
}

CRASHED = (
    "the game's processor stopped on an instruction it doesn't know: frames go on, "
    "the game doesn't move, until a state is loaded or the game is powered on again"
)

# The package's save state (the emulator core's own format): a 16-byte header, then
# sections (a type byte and a 4-byte size), each made of chunks (a 4-byte name, a 4-byte
# size, the data). The processor's "jammed" flag is the chunk below.
_STATE_HEADER = 16
_JAMMED = b"JAMM"


def available() -> bool:
    """Whether the package is installed (it is looked for, not imported)."""
    try:
        return importlib.util.find_spec(PACKAGE) is not None
    except (ImportError, ValueError):
        return False


def _load_package() -> Any:
    """The emulator package's module; the lab's own error, saying how to install it, if it
    is missing."""
    try:
        return importlib.import_module(PACKAGE)
    except ImportError as exc:
        raise AdapterError(MISSING) from exc


def jammed(state: bytes) -> bool | None:
    """Whether the processor is jammed in a save state of the package's; None when the state
    doesn't say (a format this doesn't know)."""
    at = _STATE_HEADER
    end = len(state)
    while at + 5 <= end:
        (size,) = struct.unpack_from("<I", state, at + 1)
        chunk, stop = at + 5, min(at + 5 + size, end)
        while chunk + 8 <= stop:
            name = state[chunk : chunk + 4]
            (length,) = struct.unpack_from("<I", state, chunk + 4)
            if name == _JAMMED:
                return length > 0 and chunk + 8 < end and state[chunk + 8] != 0
            chunk += 8 + length
        at += 5 + size
    return None


# The adapter that holds the process's one emulator, if any.
_holder: weakref.ref[RetroAdapter] | None = None


@dataclass(frozen=True, slots=True)
class _Saved:
    """A save state held here: the package's state, the frame number and the screen."""

    state: bytes
    frame: int
    screen: ScreenImage


class RetroAdapter(EmulatorAdapter):
    """An NES game played here, without a window, through stable-retro."""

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
        self._emu: Any = None
        self._data: Any = None
        self._memory: Any = None
        self._power_on = b""
        self._blocks: dict[str, tuple[int, ...]] = {}
        self._mask_at: dict[str, int] = {}
        self._mask_size = 0
        self._frame = 0
        self._blank = ScreenImage(1, 1, bytes(3))
        self._screen = self._blank
        self._held: frozenset[Button] = frozenset()
        self._states: dict[str, _Saved] = {}
        self._ids = itertools.count(1)
        self._crash_said = False

    @property
    def rom_path(self) -> Path:
        return self._path

    # --- the emulator ---------------------------------------------------------------------

    def _start(self) -> None:
        """Power the console on with the game, from frame 0.

        The first time, a new emulator is made from the file and its state at that moment is
        kept: the power-on. Each later power-on puts that state back. (A new emulator made
        again in the same process would not do: the package leaves the cartridge RAM it gives
        a new emulator as it finds it in the process's memory, so two of them can start
        different; the one kept starts the same every time.)
        """
        if self._emu is None:
            self._power_on = bytes(self._make().get_state())
        elif not self._emu.set_state(self._power_on):
            raise AdapterError("the retro emulator could not go back to its power-on")
        self._frame = 0
        self._screen = self._blank  # nothing drawn yet
        self._crash_said = False
        self._press(self._held)

    def _make(self) -> Any:
        """A new emulator from the game file: the process's one."""
        global _holder  # noqa: PLW0603 - the process's one emulator
        holder = _holder() if _holder is not None else None
        if holder is not None and holder is not self:
            if holder.is_connected:
                raise AdapterError(
                    "stable-retro runs one game at a time in a process, and another adapter "
                    "is connected to it: disconnect that one first"
                )
            holder._drop()
            gc.collect()  # its emulator must be gone before a new one can be made
        package = self._package
        try:
            emu = package.RetroEmulator(str(self._path))
        except RuntimeError:
            gc.collect()  # an emulator nobody holds any more may not be gone yet
            emu = package.RetroEmulator(str(self._path))
        data = package.data.GameData()  # no game's data: only the package's memory map
        emu.configure_data(data)
        # The memory is the data's: the data must live as long as it is read.
        self._emu, self._data, self._memory = emu, data, data.memory
        _holder = weakref.ref(self)
        self._blocks = self._map(data.memory.blocks)
        buttons = list(package.get_system_info(CORE_SYSTEM)["buttons"])
        self._mask_at = {name: buttons.index(core) for name, core in BUTTONS.items()}
        self._mask_size = len(buttons)
        width, height = emu.get_resolution()
        self._blank = ScreenImage(int(width), int(height), bytes(int(width) * int(height) * 3))
        return emu

    def _drop(self) -> None:
        """Let the emulator go: another adapter is taking the process's emulator over while
        this one is disconnected (if it connects again, it powers the game on afresh)."""
        self._emu = self._data = self._memory = None
        self._states.clear()

    @staticmethod
    def _map(blocks: dict[int, bytes]) -> dict[str, tuple[int, ...]]:
        """The package's blocks making up each area the adapter offers: ``RAM`` always (an
        error if the package's map lacks it), ``Cartridge RAM`` when the map covers it."""
        found: dict[str, tuple[int, ...]] = {}
        for name, start, size in AREAS:
            covering: list[int] = []
            at = start
            while at < start + size and at in blocks and len(blocks[at]) > 0:
                covering.append(at)
                at += len(blocks[at])
            if at == start + size:
                found[name] = tuple(covering)
            elif name == RAM:
                raise AdapterError("the emulator package's memory map lacks the console's RAM")
        return found

    def _emulator(self) -> Any:
        if self._emu is None:
            raise AdapterError("the emulator has not started")
        return self._emu

    def _fingerprint(self) -> GameId:
        """The sha1 of the game file's bytes: the only reading of the file by the lab."""
        digest = hashlib.sha1(self._path.read_bytes()).hexdigest()
        return GameId(SYSTEM, "sha1", digest)

    def _press(self, held: frozenset[Button]) -> None:
        mask = bytearray(self._mask_size)
        for button in held:
            mask[self._mask_at[button.name]] = 1
        self._emulator().set_button_mask(np.frombuffer(bytes(mask), dtype=np.uint8), 0)

    def _area(self, region: str) -> bytes:
        blocks = self._memory.blocks
        return b"".join(bytes(blocks[at]) for at in self._blocks[region])

    def _check_jam(self) -> None:
        if jammed(self._emulator().get_state()):
            if not self._crash_said:
                LOG.warning("Retro emulator at frame %d: %s", self._frame, CRASHED)
                self._crash_said = True
        else:
            self._crash_said = False

    # --- the adapter's operations -----------------------------------------------------------

    def _do_connect(self) -> Capabilities:
        if self._game is None:
            self._game = self._fingerprint()
        if self._emu is None:
            self._start()
        self._states.clear()  # states of an earlier connection can't be vouched for
        supported = frozenset(Capability) - {Capability.SPEED, Capability.STATE_FILES}
        regions = tuple(
            MemoryRegion(name, size, writable=True)
            for name, _, size in AREAS
            if name in self._blocks
        )
        return Capabilities(supported, regions, tuple(Button(name) for name in BUTTONS))

    def _do_disconnect(self) -> None:
        """The emulator keeps running the game, as EmuHawk does when the lab lets it go."""
        self._states.clear()

    def _do_game_id(self) -> GameId:
        assert self._game is not None  # set on connecting
        return self._game

    def _do_current_frame(self) -> Frame:
        return Frame(self._frame)

    def _do_advance_frames(self, count: int) -> None:
        emu = self._emulator()
        for _ in range(count):
            emu.step()
        self._frame += count
        screen = emu.get_screen()
        height, width = int(screen.shape[0]), int(screen.shape[1])
        self._screen = ScreenImage(width, height, bytes(screen.tobytes()))
        self._check_jam()

    def _do_set_speed(self, percent: int) -> None:  # pragma: no cover - not reported
        raise AdapterError("the retro emulator runs as fast as it can; it has no speed")

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        self._emulator()
        return self._area(region)[address : address + length]

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self._emulator()
        start = _STARTS[region]
        memory = self._memory
        for offset, value in enumerate(data):
            memory.assign(start + address + offset, "|u1", value)

    def _do_screen(self) -> ScreenImage:
        return self._screen

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self._held = pressed
        self._press(pressed)

    def _do_save_state(self) -> StateHandle:
        state = bytes(self._emulator().get_state())
        handle = StateHandle(f"retro-{next(self._ids)}")
        self._states[handle.id] = _Saved(state, self._frame, self._screen)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        saved = self._states.get(handle.id)
        if saved is None:
            raise InvalidValueError(f"the retro emulator holds no save state {handle.id!r}")
        emu = self._emulator()
        if not emu.set_state(saved.state):
            raise AdapterError(f"the retro emulator could not load save state {handle.id!r}")
        self._frame = saved.frame
        self._screen = saved.screen
        self._press(self._held)  # the buttons held now stay held, as on EmuHawk
        self._crash_said = False

    def _do_release_state(self, handle: StateHandle) -> None:
        if self._states.pop(handle.id, None) is None:
            raise InvalidValueError(f"the retro emulator holds no save state {handle.id!r}")

    def _do_power_on(self) -> None:
        self._start()
