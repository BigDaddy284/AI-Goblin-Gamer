"""A made-up game for the tests of the search (T-825, T-826): a corridor with spikes, its
health, and doors that open to a button. No game's facts."""

from __future__ import annotations

from pathlib import Path

from ai_goblin_gamer.adapters import ScreenImage, SharesStates, StateHandle
from ai_goblin_gamer.core import Button, Capabilities, Capability, Frame, GameId, MemoryRegion
from ai_goblin_gamer.understanding.foe import FoeHealth
from ai_goblin_gamer.understanding.value_maps import ValueMap, ValueSpec

X, LIVES, LEVEL, HEALTH = 0x10, 0x20, 0x21, 0x30
FULL, SPIKE_EVERY, SPIKE_COSTS, DOOR_EVERY = 24, 64, 8, 256
PAD = ("P1 Up", "P1 Down", "P1 Left", "P1 Right", "P1 B", "P1 A")
MAP = ValueMap(
    values={
        "xscroll": ValueSpec(X, "<u2"),
        "lives": ValueSpec(LIVES, "|u1"),
        "level": ValueSpec(LEVEL, "|u1"),
        "health": ValueSpec(HEALTH, "|u1"),
    },
    reward={"xscroll": 1.0},
    done={},
)

# Nobody's: a search that knows of a foe's health does not stop to look for it (T-833).
NOBODY = FoeHealth(0x3F, 40, 10, 3, 3)


class Spikes(SharesStates):
    """Right walks 2 a frame. A spike every 64 steps of the way costs 8 of 24 health, unless A
    is held while it is passed. Every 256 there is a door, which only Up opens: a level
    further, with full health. No health left costs a life."""

    def __init__(self) -> None:
        super().__init__()
        self.ram = bytearray(64)
        self.ram[LIVES], self.ram[HEALTH] = 3, FULL
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.kept = 0
        self.broken = False

    @property
    def x(self) -> int:
        return int.from_bytes(self.ram[X : X + 2], "little")

    @x.setter
    def x(self, x: int) -> None:
        self.ram[X : X + 2] = x.to_bytes(2, "little")

    def _do_connect(self) -> Capabilities:
        supported = frozenset(Capability) - {Capability.WRITE_MEMORY}
        buttons = tuple(Button(name) for name in PAD)
        return Capabilities(supported, (MemoryRegion("RAM", 64, False),), buttons)

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GameId("TEST", "crc32", "825a0001")

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        assert not self.broken, "this copy is broken"
        names = {b.name.split()[-1] for b in self.held}
        for _ in range(count):
            self.frame += 1
            x = self.x
            at_door = x % DOOR_EVERY == DOOR_EVERY - 2
            if at_door and "Up" in names:
                self.ram[LEVEL] += 1
                self.ram[HEALTH] = FULL
                self.x = x + 2
            elif "Right" in names and not at_door:
                self.x = x = x + 2
                if x % SPIKE_EVERY == SPIKE_EVERY // 2 and "A" not in names:
                    self.ram[HEALTH] -= SPIKE_COSTS
                    if self.ram[HEALTH] == 0:
                        self.ram[LIVES], self.ram[HEALTH] = self.ram[LIVES] - 1, FULL
            elif "Left" in names and x % DOOR_EVERY:  # not back through a door
                self.x = x - 2

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return bytes(self.ram[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        raise AssertionError("nothing may be written")

    def _do_screen(self) -> ScreenImage:
        row = bytes([self.ram[X], self.ram[HEALTH] * 10, self.ram[LEVEL] * 40]) * 16
        return ScreenImage(16, 12, row * 12)

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

    def _keep(self, state: tuple[bytes, int]) -> StateHandle:
        self.kept += 1
        handle = StateHandle(f"s{self.kept}")
        self.states[handle.id] = state
        return handle

    def _do_save_state(self) -> StateHandle:
        return self._keep((bytes(self.ram), self.frame))

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]

    def _do_save_state_file(self, path: Path) -> None:
        path.write_bytes(bytes(self.ram) + self.frame.to_bytes(4, "little"))

    def _do_load_state_file(self, path: Path) -> None:
        data = path.read_bytes()
        self.ram[:], self.frame = data[:64], int.from_bytes(data[64:], "little")

    def _do_give_state(self, handle: StateHandle) -> tuple[bytes, Frame]:
        ram, frame = self.states[handle.id]
        return ram, Frame(frame)

    def _do_take_state(self, contents: bytes, frame: Frame) -> StateHandle:
        assert not self.broken, "this copy is broken"
        return self._keep((contents, frame.number))


__all__ = ["DOOR_EVERY", "FULL", "MAP", "NOBODY", "SPIKE_COSTS", "Spikes"]
