"""T-741 Part B2 (AC 4): the demonstration passes the regions of the usable play sign to the
running-out search, whose holds there come first.

The emulator is scripted in the test; it holds no fact of any game. It is T-739's long level
(``test_t739_demonstration.py``) in a 2,048-byte area "RAM", with a second 64-byte area "Work"
that the pad never moves: its byte 0 steps through 0, 1, 2 once every 97 frames, and its byte 1
counts the level's game overs. Right and Left move byte 0 of RAM by one a frame: the sign of
play is in RAM alone. Health (RAM byte 1, from 3) loses one at fixed frames that come at uneven
gaps; at none it stays at none for 10 frames (byte 6 holds the frame it ran out at), then a life
goes (byte 2, from 3) and health is 3 again. When the last life goes the game is over for 60
frames (byte 7 counts them down, the pad moving nothing), then it starts over. Bytes 4 and 5
count the frames played in the level; after 500 of them the level ends and byte 3 goes up.
"""

from __future__ import annotations

from typing import Any

import pytest
from hand_over import bring_to_play

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.cheats import running_out as running_out_module
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    MemoryRegion,
)
from ai_goblin_gamer.player import demonstration
from ai_goblin_gamer.player.demonstration import DemoSettings, demonstrate
from ai_goblin_gamer.understanding import PLAY_START, PlayStart

GAPS = (31, 53, 37, 67, 43, 41, 59)  # frames between hits, over and over
CYCLE = sum(GAPS)
HITS = frozenset(sum(GAPS[: k + 1]) % CYCLE for k in range(len(GAPS)))
DEATH = 10
LENGTH = 500
X, HEALTH, LIVES, LEVEL, TIME_LO, TIME_HI, OUT_AT, OVER = range(8)
GAME_OVER = 60
MIDDLE = 100
RAM_SIZE, WORK_SIZE = 2048, 64
SLOW = 97  # frames between the steps of Work's byte 0
GAME = GameId("TEST", "crc32", "00000741")
SETTINGS = DemoSettings(
    explore_frames=300,
    limit_frames=20,
    reach_frames=1200,
    attempt_frames=60,
    tries=1,
    practise_frames=200,
    reach_most=1200,
)
LEFT, RIGHT, IDLE = Button("Left"), Button("Right"), Button("Idle")


class TwoAreas(EmulatorAdapter):
    """The long level of the module's notes, with its "Work" area. ``sign_in_work``: Right and
    Left move Work's byte 8 instead of RAM's byte 0, so the sign of play is in Work alone."""

    def __init__(self, *, sign_in_work: bool = False) -> None:
        super().__init__()
        self.sign_in_work = sign_in_work
        self.ram = bytearray(RAM_SIZE)
        self.work = bytearray(WORK_SIZE)
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, bytes, int]] = {}
        self.made = 0
        self._reset()

    def _reset(self) -> None:
        self.ram[:] = bytes(RAM_SIZE)
        self.work[:] = bytes(WORK_SIZE)
        self.ram[HEALTH] = self.ram[LIVES] = 3
        self.ram[X] = self.work[8] = MIDDLE
        self.frame = 0

    def _do_connect(self) -> Capabilities:
        regions = (MemoryRegion("RAM", RAM_SIZE, True), MemoryRegion("Work", WORK_SIZE, True))
        return Capabilities(frozenset(Capability), regions, (LEFT, RIGHT, IDLE))

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self._tick()
            self.frame += 1

    def _tick(self) -> None:
        ram, work = self.ram, self.work
        if self.frame % SLOW == SLOW - 1:
            work[0] = (work[0] + 1) % 3
        if ram[OVER]:
            ram[OVER] -= 1
            if ram[OVER] == 0:
                ram[LEVEL] = ram[TIME_LO] = ram[TIME_HI] = 0
                ram[LIVES] = 3
                ram[X] = work[8] = MIDDLE
            return
        step = (RIGHT in self.held) - (LEFT in self.held)
        if self.sign_in_work:
            work[8] = min(max(work[8] + step, 0), 200)
        else:
            ram[X] = min(max(ram[X] + step, 0), 200)
        if ram[HEALTH] == 0:
            if (self.frame - ram[OUT_AT]) % 256 < DEATH:
                return
            ram[LIVES] = max(ram[LIVES] - 1, 0)
            ram[HEALTH] = 3
            if ram[LIVES] == 0:
                ram[OVER] = GAME_OVER
                work[1] = (work[1] + 1) % 256
            return
        time = (ram[TIME_LO] | ram[TIME_HI] << 8) + 1
        if time >= LENGTH:
            ram[LEVEL] += 1
            time = 0
        ram[TIME_LO], ram[TIME_HI] = time & 0xFF, time >> 8
        if self.frame % CYCLE in HITS:
            ram[HEALTH] -= 1
            if ram[HEALTH] == 0:
                ram[OUT_AT] = self.frame % 256

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _area(self, region: str) -> bytearray:
        return self.work if region == "Work" else self.ram

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return bytes(self._area(region)[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self._area(region)[address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(4, 4, bytes([self.ram[LEVEL] * 85 % 256]) * 48)

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        self.made += 1
        handle = StateHandle(f"t{self.made}")
        self.states[handle.id] = (bytes(self.ram), bytes(self.work), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, work, self.frame = self.states[handle.id]
        self.ram[:] = ram
        self.work[:] = work

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]

    def _do_power_on(self) -> None:
        self._reset()


class SeenError(Exception):
    """Raised once the running-out search has been seen: the rest of the demonstration isn't
    needed here."""


def until_running_out(
    monkeypatch: pytest.MonkeyPatch, **options: Any
) -> tuple[dict[str, Any], list[list[tuple[str, int]]], Any]:
    """The demonstration on ``TwoAreas`` up to its running-out search: what the search was
    given, the order of its holds (region, address) as ``run_out_order`` gave it, and the sign
    of play recorded on the way in."""
    given: dict[str, Any] = {}
    orders: list[list[tuple[str, int]]] = []
    real_search = running_out_module.find_running_out_costs
    real_order = running_out_module.run_out_order

    def order(holds: Any, places: Any, **kw: Any) -> Any:
        ordered = real_order(holds, places, **kw)
        orders.append([(c.region, c.address) for c, _ in ordered])
        return ordered

    def search(*args: Any, **kw: Any) -> Any:
        given.update(kw, notebook=args[2])
        real_search(*args, **kw)
        raise SeenError

    monkeypatch.setattr(running_out_module, "run_out_order", order)
    monkeypatch.setattr(demonstration, "find_running_out_costs", search)
    game = TwoAreas(**options)
    game.connect()
    bring_to_play(game)  # T-751b: the test stands in for the user
    with pytest.raises(SeenError):
        demonstrate(game, settings=SETTINGS)
    found = given["notebook"].get(PLAY_START)
    assert found is not None
    way = PlayStart.from_finding(found)
    assert way is not None
    return given, orders, way.opposed


@pytest.mark.parametrize(("in_work", "area"), [(False, "RAM"), (True, "Work")])
def test_ac4_the_demonstration_passes_the_area_of_the_sign_of_play(
    monkeypatch: pytest.MonkeyPatch, in_work: bool, area: str
) -> None:
    given, orders, sign = until_running_out(monkeypatch, sign_in_work=in_work)
    assert given["first_regions"] == [area]
    (order,) = orders
    regions = [region for region, _ in order]
    assert set(regions) == {"RAM", "Work"}  # holds in both areas
    first = regions.count(area)
    assert regions[:first] == [area] * first  # the sign's area first
    assert sign
    assert {place[0] for place in sign} == {area}  # the sign recorded on the way in
