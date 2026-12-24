"""A made-up game for the tests of the ground the lab finds by itself (T-802): a big made-up
room that the view slides over, and its made-up value map, which has no ground in it. No
game's facts."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.core import Button, Capabilities, Capability, Frame, GameId, MemoryRegion
from ai_goblin_gamer.understanding.value_maps import ValueMap, ValueSpec

SIZE = 64
VIEW_X, VIEW_X_HI, VIEW_Y, TILE, FIGURE, CLOCK, NOISE = 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0E, 0x0F
SCORE, LIVES, MIRROR = 0x12, 0x20, 0x30
WIDE, HIGH = 128, 96
ROOM_WIDE, ROOM_HIGH = 2176, 256
START_X, START_Y = 600, 80
FIGURE_END = 100  # the figure walking this far across the screen costs a life
PAD = ("P1 Up", "P1 Down", "P1 Left", "P1 Right", "P1 Start", "P1 Select", "P1 B", "P1 A")
ROOM_MAP = ValueMap(
    values={"score": ValueSpec(SCORE, "<u2"), "lives": ValueSpec(LIVES, "|u1")},
    reward={"score": 1.0},
    done={},
)


def _room() -> np.ndarray:
    tiles = np.random.default_rng(802).integers(0, 256, (ROOM_HIGH // 4, ROOM_WIDE // 4, 3))
    return np.kron(tiles, np.ones((4, 4, 1), dtype=np.int64)).astype(np.uint8)


ROOM = _room()
_STRIP = np.tile(np.array([[[200, 200, 200]], [[20, 20, 20]]], dtype=np.uint8), (4, WIDE, 1))[:8]


class Rooms(EmulatorAdapter):
    """Right and Left slide the view 2 a frame over a made-up room, Up and Down 1 a frame; the
    room's edges stop it. The picture shows the view as it was a frame before, as a game's
    picture does, under a strip along the top that never moves. A scores 10 a frame. B walks
    a small figure across the screen, the view staying put; at FIGURE_END a life is lost and
    the figure starts again. A clock ticks every frame and a noise byte changes every frame.
    One byte counts the view's place within an 8-wide tile, and one counts the view backwards.
    """

    def __init__(
        self, pad: tuple[str, ...] = PAD, *, still: bool = False, backwards: bool = False
    ) -> None:
        super().__init__()
        self.pad = pad
        self.still = still  # a room whose view never moves, whatever is pressed
        self.backwards = backwards  # a game that counts its view backwards and no other way
        self.ram = bytearray(SIZE)
        self.x, self.y = START_X, START_Y
        self.shown = (self.x, self.y)
        self.ram[LIVES] = 3
        self._count()
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int, tuple[int, int], tuple[int, int]]] = {}
        self._made = 0
        self.wrote = False

    def _count(self) -> None:
        self.ram[VIEW_Y] = self.y % 256
        self.ram[MIRROR] = -self.x % 256
        if not self.backwards:
            self.ram[VIEW_X], self.ram[VIEW_X_HI] = self.x % 256, self.x // 256
            self.ram[TILE] = self.x % 8

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            frozenset(Capability),
            (MemoryRegion("RAM", SIZE, True),),
            tuple(Button(name) for name in self.pad),
        )

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GameId("TEST", "crc32", "802a0001")

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self.frame += 1
            self.shown = (self.x, self.y)
            names = {b.name.split()[-1] for b in self.held}
            if not self.still:
                self.x += 2 * (("Right" in names) - ("Left" in names))
                self.y += ("Down" in names) - ("Up" in names)
                self.x = min(max(self.x, 0), ROOM_WIDE - WIDE)
                self.y = min(max(self.y, 0), ROOM_HIGH - HIGH)
            self._count()
            if "A" in names:
                score = (int.from_bytes(self.ram[SCORE : SCORE + 2], "little") + 10) % 65536
                self.ram[SCORE : SCORE + 2] = score.to_bytes(2, "little")
            if "B" in names:
                self.ram[FIGURE] += 1
                if self.ram[FIGURE] >= FIGURE_END:
                    self.ram[FIGURE] = 0
                    self.ram[LIVES] = (self.ram[LIVES] - 1) % 256
            self.ram[CLOCK] = (self.ram[CLOCK] + 1) % 256
            self.ram[NOISE] = (self.ram[NOISE] * 5 + 17 + self.frame) % 256

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        assert region == "RAM"
        return bytes(self.ram[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.wrote = True

    def _do_screen(self) -> ScreenImage:
        x, y = self.shown
        view = ROOM[y : y + HIGH, x : x + WIDE].copy()
        view[:8] = _STRIP
        figure = 10 + self.ram[FIGURE]
        view[60:70, figure : figure + 6] = 255
        return ScreenImage(WIDE, HIGH, view.tobytes())

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        self._made += 1
        handle = StateHandle(f"s{self._made - 1}")
        self.states[handle.id] = (bytes(self.ram), self.frame, (self.x, self.y), self.shown)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame, (self.x, self.y), self.shown = self.states[handle.id]
        self.ram[:] = ram
        self.held = frozenset()

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]

    def _do_power_on(self) -> None:
        self.ram[:] = bytes(SIZE)

    def _do_save_state_file(self, path: Path) -> None:
        places = (self.frame, self.x, self.y, *self.shown)
        path.write_bytes(bytes(self.ram) + b"".join(n.to_bytes(4, "little") for n in places))

    def _do_load_state_file(self, path: Path) -> None:
        data = path.read_bytes()
        self.ram[:] = data[:SIZE]
        places = [int.from_bytes(data[k : k + 4], "little") for k in range(SIZE, SIZE + 20, 4)]
        self.frame, self.x, self.y = places[:3]
        self.shown = (places[3], places[4])
        self.held = frozenset()
