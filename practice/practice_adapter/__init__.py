"""An emulator adapter over the practice game, with fault injection for tests.

This is the only code that may import both the lab and the practice game.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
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
from practice_game import BUTTONS, RAM_SIZE, SCREEN_HEIGHT, SCREEN_WIDTH, PracticeGame

SYSTEM = "PRACTICE"
REGION = "RAM"

OPERATIONS = (
    "connect",
    "disconnect",
    "game_id",
    "current_frame",
    "advance_frames",
    "set_speed",
    "read_memory",
    "write_memory",
    "screen",
    "set_buttons",
    "save_state",
    "load_state",
    "power_on",
    "release_state",
)

FaultKind = Literal["raise", "short_read", "bad_screen"]


class EmulatorCrashedError(ConnectionResetError):
    """Raised by every operation after an injected crash."""


@dataclass
class _Fault:
    kind: FaultKind
    remaining: int | None  # None means forever


class PracticeAdapter(EmulatorAdapter):
    """Plays the practice game as if it were a game in an emulator."""

    def __init__(
        self, seed: int = 0, capabilities: frozenset[Capability] = frozenset(Capability)
    ) -> None:
        super().__init__()
        if not isinstance(capabilities, frozenset) or not all(
            isinstance(c, Capability) for c in capabilities
        ):
            raise InvalidValueError("capabilities must be a frozenset of Capability")
        self._seed = seed
        self._game = PracticeGame(seed)
        self._supported = capabilities
        self._held: tuple[str, ...] = ()
        self._states: dict[str, bytes] = {}
        self._next_state = 0
        self._faults: dict[str, _Fault] = {}
        self._crashed = False
        self.speed = 100

    # --- fault injection ------------------------------------------------------------------

    def inject(self, operation: str, kind: FaultKind = "raise", times: int | None = 1) -> None:
        """Make ``operation`` misbehave the next ``times`` times (``None``: every time)."""
        if operation not in OPERATIONS:
            raise InvalidValueError(f"unknown operation {operation!r}; choose from {OPERATIONS}")
        if kind not in ("raise", "short_read", "bad_screen"):
            raise InvalidValueError(f"unknown fault kind {kind!r}")
        if kind == "short_read" and operation != "read_memory":
            raise InvalidValueError("short_read applies only to read_memory")
        if kind == "bad_screen" and operation != "screen":
            raise InvalidValueError("bad_screen applies only to screen")
        if times is not None and (isinstance(times, bool) or not isinstance(times, int)):
            raise InvalidValueError(f"times must be a positive integer or None, got {times!r}")
        if times is not None and times <= 0:
            raise InvalidValueError(f"times must be positive, got {times}")
        self._faults[operation] = _Fault(kind, times)

    def crash(self) -> None:
        """The emulator vanishes: every later operation except disconnect fails."""
        self._crashed = True

    def _fault(self, operation: str) -> FaultKind | None:
        if self._crashed and operation != "disconnect":
            raise EmulatorCrashedError("the emulator is no longer responding")
        fault = self._faults.get(operation)
        if fault is None:
            return None
        if fault.remaining is not None:
            fault.remaining -= 1
            if fault.remaining == 0:
                del self._faults[operation]
        if fault.kind == "raise":
            raise OSError(f"injected fault in {operation}")
        return fault.kind

    # --- backend --------------------------------------------------------------------------

    def _do_connect(self) -> Capabilities:
        self._fault("connect")
        regions: tuple[MemoryRegion, ...] = ()
        if Capability.READ_MEMORY in self._supported:
            writable = Capability.WRITE_MEMORY in self._supported
            regions = (MemoryRegion(REGION, RAM_SIZE, writable=writable),)
        buttons = tuple(Button(b) for b in BUTTONS) if Capability.INPUT in self._supported else ()
        return Capabilities(self._supported, regions, buttons)

    def _do_disconnect(self) -> None:
        self._fault("disconnect")
        self._held = ()

    def _do_game_id(self) -> GameId:
        self._fault("game_id")
        return GameId(SYSTEM, "sha1", self._game.rom_sha1())

    def _do_current_frame(self) -> Frame:
        self._fault("current_frame")
        return Frame(self._game.frame)

    def _do_advance_frames(self, count: int) -> None:
        self._fault("advance_frames")
        for _ in range(count):
            self._game.step(self._held)

    def _do_set_speed(self, percent: int) -> None:
        self._fault("set_speed")
        self.speed = percent

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        fault = self._fault("read_memory")
        data = bytes(self._game.ram[address : address + length])
        return data[:-1] if fault == "short_read" else data

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self._fault("write_memory")
        self._game.ram[address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        fault = self._fault("screen")
        pixels = self._game.render()
        if fault == "bad_screen":
            return pixels  # type: ignore[return-value]  # raw bytes, not an image
        return ScreenImage(SCREEN_WIDTH, SCREEN_HEIGHT, pixels)

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self._fault("set_buttons")
        self._held = tuple(sorted(b.name for b in pressed))

    def _do_save_state(self) -> StateHandle:
        self._fault("save_state")
        handle = StateHandle(f"practice-{id(self):x}-{self._next_state}")
        self._next_state += 1
        self._states[handle.id] = self._game.snapshot()
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        self._fault("load_state")
        snapshot = self._states.get(handle.id)
        if snapshot is None:
            raise InvalidValueError(f"no save state {handle.id!r} in this emulator")
        self._game.restore(snapshot)

    def _do_save_state_file(self, path: Path) -> None:
        try:
            path.write_bytes(self._game.snapshot())
        except OSError as error:
            raise AdapterError(f"the state file was not written: {error}") from error

    def _do_load_state_file(self, path: Path) -> None:
        try:
            self._game.restore(path.read_bytes())
        except (OSError, ValueError) as error:
            raise AdapterError(f"the state file did not load: {error}") from error

    def _do_release_state(self, handle: StateHandle) -> None:
        self._fault("release_state")
        if self._states.pop(handle.id, None) is None:
            raise InvalidValueError(f"no save state {handle.id!r} in this emulator")

    def _do_power_on(self) -> None:
        self._fault("power_on")
        self._game = PracticeGame(self._seed)


__all__ = ["OPERATIONS", "REGION", "SYSTEM", "EmulatorCrashedError", "PracticeAdapter"]
