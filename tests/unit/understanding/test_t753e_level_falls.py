"""T-753e: the level's end, a value that once came down is not thrown out
(``understanding.level_end``).

The rule's inputs are made by hand here, and one scripted game of the tests' own plays through
``find_level_end``: nothing in them is any real game's.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.core import Button, Capabilities, Capability, Frame, GameId, MemoryRegion
from ai_goblin_gamer.understanding import END_OF_LEVEL, LevelValue, find_level_end
from ai_goblin_gamer.understanding.level_end import (
    LEVEL_MOVE,
    LEVEL_NEAR,
    RISES_LEAST,
    RISES_MOST,
    LevelPlay,
    level_rule,
)

LOOKS = 400
EVERY = 20  # a burst every EVERY looks, from look EVERY on


def _shares(bursts: Sequence[int], looks: int = LOOKS) -> list[float]:
    shares = [0.0] * looks
    for b in bursts:
        shares[b] = 0.9
    return shares


BURSTS = tuple(range(EVERY, LOOKS, EVERY))  # 19 bursts in 400 looks: the usual share is 0
SHARES = _shares(BURSTS)


def _column(changes: dict[int, int], start: int = 10, looks: int = LOOKS) -> list[int]:
    """A byte that starts at ``start`` and changes by ``changes[look]`` at each of those looks."""
    column, value = [], start
    for look in range(looks):
        value += changes.get(look, 0)
        column.append(value)
    return column


def _table(columns: dict[int, list[int]], size: int, looks: int = LOOKS) -> list[bytes]:
    steady = [0] * looks
    return [bytes(columns.get(a, steady)[look] for a in range(size)) for look in range(looks)]


def _rule(
    columns: dict[int, list[int]], shares: Sequence[float] = SHARES, size: int = 8
) -> LevelPlay:
    return level_rule(len(shares) * LEVEL_MOVE, shares, [("RAM", _table(columns, size))])


def _found(columns: dict[int, list[int]], shares: Sequence[float] = SHARES) -> list[int]:
    return [v.address for v in _rule(columns, shares).values]


def test_the_new_field_comes_after_rises() -> None:
    names = [f.name for f in dataclasses.fields(LevelValue)]
    assert names == [
        "region",
        "address",
        "rises",
        "falls",
        "by_one",
        "first",
        "last",
        "frames",
        "steps",
    ]


# --- AC 1: a count that came down once is found; one that never did comes first ------------------

UP_FIVE_DOWN_ONE = {20: 1, 40: 1, 60: 1, 80: -1, 100: 1, 120: 1}  # five rises, one fall
UP_FOUR = {20: 1, 40: 1, 60: 1, 80: 1}  # four rises, no fall


def test_ac1_five_rises_and_one_fall_found() -> None:
    play = _rule({2: _column(UP_FIVE_DOWN_ONE)})
    assert play.bursts == len(BURSTS)
    (value,) = play.values
    assert (value.region, value.address, value.rises, value.falls) == ("RAM", 2, 5, 1)
    assert value.by_one
    assert (value.first, value.last) == (10, 14)
    # only the rises are kept as frames and steps: the fall at look 80 is not among them
    assert value.frames == tuple((x + 1) * LEVEL_MOVE for x in (20, 40, 60, 100, 120))
    assert value.steps == ((10, 11), (11, 12), (12, 13), (12, 13), (13, 14))


def test_ac1_the_one_that_never_came_down_is_first() -> None:
    play = _rule({2: _column(UP_FIVE_DOWN_ONE), 5: _column(UP_FOUR)})
    assert [(v.address, v.rises, v.falls) for v in play.values] == [(5, 4, 0), (2, 5, 1)]
    assert play.best is play.values[0]


def test_ac1_the_finding_has_one_evidence_a_rise_and_the_same_claim() -> None:
    play = _rule({2: _column(UP_FIVE_DOWN_ONE)})
    finding = play.to_finding(with_cheats=True)
    assert finding is not None
    assert finding.subject == END_OF_LEVEL
    assert finding.claim == (
        "a level ends when RAM 0x0002 goes up with a burst of screen change (seen 5 times in "
        "one unbroken play of 3,200 frames)"
    )
    assert [e.frames for e in finding.evidence] == [
        (Frame((x + 1) * LEVEL_MOVE),) for x in (20, 40, 60, 100, 120)
    ]
    assert [(e.details["before"], e.details["after"]) for e in finding.evidence] == [
        (10, 11),
        (11, 12),
        (12, 13),
        (12, 13),
        (13, 14),
    ]
    assert all(e.with_cheats for e in finding.evidence)


GAME = GameId("TEST", "crc32", "0753e001")
RIGHT, LEFT = Button("Right"), Button("Left")
SIGN = (("RAM", 0, "Right", "Left"),)
MOVES: tuple[tuple[Button, ...], ...] = ((RIGHT,), (LEFT,), ())
SIDE = 10
SCENES = (400, 800, 1200, 1600, 2000, 2400)  # the frames the scene changes at
FALL_AT = SCENES[3]  # the count comes down at the fourth scene change
PLAY = 3_200


class Rooms(EmulatorAdapter):
    """In play from frame 0: Right raises byte 0 and Left lowers it. At each frame of ``SCENES``
    the scene changes (half the screen); byte 1 goes up at five of them and comes down at the
    fourth (``FALL_AT``), byte 2 goes up at the first four and never comes down."""

    def __init__(self) -> None:
        super().__init__()
        self.ram = bytearray(4)
        self.ram[0], self.ram[1], self.ram[2] = 100, 1, 1
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.writes = 0
        self.loads = 0

    def _do_connect(self) -> Capabilities:
        return Capabilities(frozenset(Capability), (MemoryRegion("RAM", 4, True),), (RIGHT, LEFT))

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_power_on(self) -> None:
        pass

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self.frame += 1
            ram = self.ram
            ram[0] = (ram[0] + (RIGHT in self.held) - (LEFT in self.held)) % 256
            if self.frame == FALL_AT:
                ram[1] -= 1
            elif self.frame in SCENES:
                ram[1] += 1
            if self.frame in SCENES[:4]:
                ram[2] += 1

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return bytes(self.ram[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.writes += 1

    def _do_screen(self) -> ScreenImage:
        scene = sum(1 for s in SCENES if s <= self.frame)
        half = SIDE * SIDE // 2
        pixels = bytes([scene * 40 % 256] * 3 * half) + bytes(3 * (SIDE * SIDE - half))
        return ScreenImage(SIDE, SIDE, pixels)

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        return StateHandle("s")

    def _do_load_state(self, handle: StateHandle) -> None:
        self.loads += 1

    def _do_release_state(self, handle: StateHandle) -> None:
        pass


def test_ac1_through_the_play() -> None:
    game = Rooms()
    game.connect()
    play = find_level_end(game, SIGN, MOVES, frames=PLAY)
    assert play is not None
    assert play.bursts == len(SCENES)
    assert [(v.address, v.rises, v.falls, v.by_one) for v in play.values] == [
        (2, 4, 0, True),
        (1, 5, 1, True),
    ]
    count = play.values[1]
    assert (count.first, count.last) == (1, 5)
    assert count.frames == (400, 800, 1200, 2000, 2400)
    assert (game.writes, game.loads) == (0, 0)


# --- AC 2: not found, each shown beside one that is ---


def _alternating(rises: int, falls: int, first_up: bool = True) -> dict[int, int]:
    """Changes at looks 1, 2, 3, ...: up and down in turn (``first_up``: the first is up) until
    one kind runs out, then the rest of the other."""
    kinds = []
    up, down = rises, falls
    turn_up = first_up
    while up or down:
        if (turn_up and up) or not down:
            kinds.append(1)
            up -= 1
        else:
            kinds.append(-1)
            down -= 1
        turn_up = not turn_up
    return {look + 1: k for look, k in enumerate(kinds)}


def test_ac2_as_many_falls_as_rises_not_found() -> None:
    every_look = _shares(range(0, LOOKS, EVERY))  # every look within 10 of a burst
    assert _found({1: _column(_alternating(3, 3))}, every_look) == []
    assert _found({1: _column(_alternating(3, 2))}, every_look) == [1]
    assert _found({1: _column(_alternating(5, 5))}, every_look) == []
    assert _found({1: _column(_alternating(5, 4))}, every_look) == [1]


def test_ac2_a_first_change_that_is_a_fall_not_found() -> None:
    first_down = {20: -1, 40: 1, 60: 1, 80: 1}
    last_down = {20: 1, 40: 1, 60: 1, 80: -1}
    assert _found({1: _column(first_down)}) == []
    assert _found({1: _column(last_down)}) == [1]
    # the first change a fall, even with no fall after it among many rises
    assert _found({1: _column({20: -1, 40: 1, 60: 1, 80: 1, 100: 1, 120: 1})}) == []


@pytest.mark.parametrize(("away", "counts"), [(LEVEL_NEAR, True), (LEVEL_NEAR + 1, False)])
def test_ac2_a_fall_further_than_near_from_any_burst_not_found(away: int, counts: bool) -> None:
    shares = _shares((20, 40, 60, 200))
    # every rise at a burst; the fall ``away`` looks after the burst at 60 (and further from 200)
    changes = {20: 1, 40: 1, 60: 1, 60 + away: -1, 200: 1}
    assert 200 - (60 + away) > away
    assert _found({1: _column(changes)}, shares) == ([1] if counts else [])
    # and a fall that far before the burst it is nearest
    early = {20: 1, 40: 1, 60: 1, 200 - away: -1, 200: 1}
    assert (200 - away) - 60 >= away
    assert _found({1: _column(early)}, shares) == ([1] if counts else [])


def test_ac2_a_rise_far_from_any_burst_still_not_found() -> None:
    shares = _shares((20, 40, 60))
    assert _found({1: _column({20: 1, 40: 1, 60 + LEVEL_NEAR + 1: 1})}, shares) == []
    assert _found({1: _column({20: 1, 40: 1, 60 + LEVEL_NEAR: 1})}, shares) == [1]


def test_ac2_more_than_rises_most_changes_counting_falls_not_found() -> None:
    every_look = _shares(range(0, LOOKS, EVERY))
    # 21 rises and 20 falls: 41 changes, more than RISES_MOST although the rises are fewer
    assert RISES_MOST == 40
    assert _found({1: _column(_alternating(21, 20))}, every_look) == []
    # 21 rises and 19 falls: 40 changes, found
    assert _found({1: _column(_alternating(21, 19))}, every_look) == [1]
    # 40 rises and 1 fall: 41 changes, not found; 39 rises and 1 fall: found
    assert _found({1: _column(_alternating(40, 1, first_up=True))}, every_look) == []
    assert _found({1: _column(_alternating(39, 1, first_up=True))}, every_look) == [1]


def test_ac2_fewer_than_rises_least_rises_not_found() -> None:
    assert RISES_LEAST == 3
    assert _found({1: _column({20: 1, 40: 1})}) == []
    assert _found({1: _column({20: 1, 60: -1, 100: 1})}) == []  # 2 rises, 1 fall: no
    assert _found({1: _column({20: 1, 40: 1, 60: -1, 100: 1})}) == [1]  # 3 rises, 1 fall: yes


# --- AC 3: the order ---


def _by(step: int, changes: dict[int, int]) -> list[int]:
    return [v * step for v in _column(changes, start=1)]


def test_ac3_fewest_falls_before_most_rises() -> None:
    many = {20: 1, 40: 1, 60: -1, 80: 1, 100: 1, 120: 1, 140: 1}  # 6 rises, 1 fall
    few = {20: 1, 40: 1, 60: 1}  # 3 rises, 0 falls
    play = _rule({1: _column(many), 6: _column(few)})
    assert [(v.address, v.rises, v.falls) for v in play.values] == [(6, 3, 0), (1, 6, 1)]
    one_fall = {20: 1, 40: 1, 60: -1, 80: 1}  # 3 rises, 1 fall
    two_falls = {20: 1, 40: -1, 60: 1, 80: -1, 100: 1, 120: 1, 140: 1}  # 5 rises, 2 falls
    play = _rule({1: _column(two_falls), 6: _column(one_fall)})
    assert [(v.address, v.falls) for v in play.values] == [(6, 1), (1, 2)]


def test_ac3_then_most_rises() -> None:
    four = {20: 1, 40: -1, 60: 1, 80: 1, 100: 1}  # 4 rises, 1 fall
    five = {20: 1, 40: -1, 60: 1, 80: 1, 100: 1, 120: 1}  # 5 rises, 1 fall
    play = _rule({1: _column(four), 6: _column(five)})
    assert [(v.address, v.rises, v.falls) for v in play.values] == [(6, 5, 1), (1, 4, 1)]


def test_ac3_then_by_one() -> None:
    changes = {20: 1, 40: -1, 60: 1, 80: 1}
    play = _rule({1: _by(2, changes), 6: _by(1, changes)})
    assert [(v.address, v.by_one, v.rises, v.falls) for v in play.values] == [
        (6, True, 3, 1),
        (1, False, 3, 1),
    ]


def test_ac3_then_the_areas_order_then_the_address() -> None:
    changes = {20: 1, 40: -1, 60: 1, 80: 1}
    columns = {3: _column(changes), 1: _column(changes)}
    a, b = _table(columns, 8), _table(columns, 8)
    play = level_rule(LOOKS * LEVEL_MOVE, SHARES, [("A", a), ("B", b)])
    assert [(v.region, v.address) for v in play.values] == [
        ("A", 1),
        ("A", 3),
        ("B", 1),
        ("B", 3),
    ]
    swapped = level_rule(LOOKS * LEVEL_MOVE, SHARES, [("B", b), ("A", a)])
    assert [(v.region, v.address) for v in swapped.values] == [
        ("B", 1),
        ("B", 3),
        ("A", 1),
        ("A", 3),
    ]


def test_ac3_all_keys_together() -> None:
    rows = {
        0: _by(1, {20: 1, 40: -1, 60: 1, 80: 1, 100: 1}),  # 4 rises, 1 fall, by one
        1: _by(2, {20: 1, 40: 1, 60: 1}),  # 3 rises, 0 falls, by two
        2: _by(1, {20: 1, 40: 1, 60: 1}),  # 3 rises, 0 falls, by one
        3: _by(1, {20: 1, 40: 1, 60: 1, 80: 1}),  # 4 rises, 0 falls, by one
        4: _by(1, {20: 1, 40: -1, 60: 1, 80: -1, 100: 1, 120: 1, 140: 1}),  # 5, 2, by one
        5: _by(1, {20: 1, 40: 1, 60: 1}),  # 3 rises, 0 falls, by one, a higher address
    }
    play = _rule(rows)
    assert [v.address for v in play.values] == [3, 2, 5, 1, 0, 4]
