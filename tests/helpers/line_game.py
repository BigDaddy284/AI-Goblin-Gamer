"""A made-up game for the practice tests (T-763, T-765): a line to walk along, and its
made-up value map. No game's facts."""

from __future__ import annotations

from pathlib import Path

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.core import Button, Capabilities, Capability, Frame, GameId, MemoryRegion
from ai_goblin_gamer.understanding.value_maps import DoneRule, ValueMap, ValueSpec

X, SCORE, LIVES, LEVEL, OVER = 0x10, 0x12, 0x20, 0x21, 0x22
PAD = ("P1 Up", "P1 Down", "P1 Left", "P1 Right", "P1 Start", "P1 Select", "P1 B", "P1 A")
MAP = ValueMap(
    values={
        "xscrollLo": ValueSpec(X, "|u1"),
        "score": ValueSpec(SCORE, "<u2"),
        "lives": ValueSpec(LIVES, "|u1"),
        "level": ValueSpec(LEVEL, "|u1"),
        "over": ValueSpec(OVER, "|u1"),
    },
    reward={"xscrollLo": 1.0},
    done={"over": DoneRule("equal", 1)},
)


class Line(EmulatorAdapter):
    """Right walks 2 a frame along a one-byte line that wraps; A scores 10 a frame; the
    frame Down goes down costs a life; the frame Up goes down is a level further. Every count
    goes round, as a game's do (was: the level broke the game at 256, which a lab that had
    learnt to press Up reached; T-797)."""

    def __init__(self, pad: tuple[str, ...] = PAD) -> None:
        super().__init__()
        self.pad = pad
        self.ram = bytearray(64)
        self.ram[LIVES] = 3
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.before: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.wrote = False

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            frozenset(Capability),
            (MemoryRegion("Other", 8, False), MemoryRegion("RAM", 64, True)),
            tuple(Button(name) for name in self.pad),
        )

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GameId("TEST", "crc32", "763a0001")

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self.frame += 1
            names = {b.name.split()[-1] for b in self.held}
            was = {b.name.split()[-1] for b in self.before}
            if "Right" in names:
                self.ram[X] = (self.ram[X] + 2) % 256
            if "Left" in names:
                self.ram[X] = (self.ram[X] - 2) % 256
            if "A" in names:
                score = (int.from_bytes(self.ram[SCORE : SCORE + 2], "little") + 10) % 65536
                self.ram[SCORE : SCORE + 2] = score.to_bytes(2, "little")
            if "Down" in names and "Down" not in was:
                self.ram[LIVES] = (self.ram[LIVES] - 1) % 256
            if "Up" in names and "Up" not in was:
                self.ram[LEVEL] = (self.ram[LEVEL] + 1) % 256
            self.before = self.held

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        assert region == "RAM"
        return bytes(self.ram[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.wrote = True

    def _do_screen(self) -> ScreenImage:
        row = bytes([self.ram[X]] * 3) * 16
        return ScreenImage(16, 12, row * 12)

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        # was: f"s{len(self.states)}", which gave a new state the name of a kept one once an
        # older one had been let go (trouble spots, T-775)
        self._made = getattr(self, "_made", 0) + 1
        handle = StateHandle(f"s{self._made - 1}")
        self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram
        self.before = self.held = frozenset()

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]

    def _do_power_on(self) -> None:
        self.ram[:] = bytes(64)

    def _do_save_state_file(self, path: Path) -> None:
        path.write_bytes(bytes(self.ram) + self.frame.to_bytes(4, "little"))

    def _do_load_state_file(self, path: Path) -> None:
        data = path.read_bytes()
        self.ram[:] = data[:64]
        self.frame = int.from_bytes(data[64:], "little")
        self.before = self.held = frozenset()
