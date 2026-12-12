"""T-753b: the level's end found in one unbroken play (``understanding.level_end``).

Every game here is scripted in the tests (``Levels``: a count that goes up with a scene change
every so often, a timer, a value that goes up with no screen change, one that once comes down,
one that goes up twice only), and the rule's inputs are made by hand: nothing in them is any
real game's.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from itertools import pairwise
from typing import Any

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    GoblinError,
    InvalidValueError,
    MemoryRegion,
)
from ai_goblin_gamer.observation.screen_changes import diff_screens
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    LEVEL_FRAMES,
    Confidence,
    EvidenceKind,
    LevelPlay,
    LevelValue,
    find_level_end,
)
from ai_goblin_gamer.understanding import level_end as module
from ai_goblin_gamer.understanding.level_end import (
    BURST_LEAST,
    BURST_TIMES,
    LEVEL_MOVE,
    LEVEL_NEAR,
    RISES_LEAST,
    RISES_MOST,
    level_rule,
)
from ai_goblin_gamer.understanding.places import first_details

GAME = GameId("TEST", "crc32", "0753b001")
LEFT, RIGHT, UP = Button("Left"), Button("Right"), Button("Up")
BUTTONS = (LEFT, RIGHT, UP)
# The bytes: the place Right and Left steer, the count, a timer, a value that goes up with no
# screen change, one that goes up and once comes down, one that goes up twice only.
PLACE, COUNT, TIMER, QUIET, DIP, TWICE = range(6)
SIZE = 16
SIGN = (("RAM", PLACE, "Right", "Left"),)
MOVES: tuple[tuple[Button, ...], ...] = ((LEFT,), (RIGHT,), (UP,), ())
SIDE = 10  # the screen is SIDE x SIDE pixels
SCENE = 60  # pixels a scene change changes
FLICKER = 2  # pixels that change at every look
BURSTS = (400, 1200, 2000, 2800, 3600)  # the frames the scene changes at
QUIET_UP = (800, 1600, 2400, 3200)  # each 50 looks from the nearest burst
TIMER_EVERY = 64
PLAY = 4_000


class FailedError(GoblinError):
    """The scripted emulator fails at a request the test chose (a ``GoblinError``, so the
    adapter passes it on as it is)."""


class Levels(EmulatorAdapter):
    """In play from frame 0: Right raises ``PLACE`` and Left lowers it. At each frame of
    ``BURSTS`` the scene changes (``SCENE`` pixels); ``COUNT`` goes up by one at the first four,
    ``DIP`` at the first three and it comes down at the fifth, ``TWICE`` at the first two.
    ``QUIET`` goes up at ``QUIET_UP`` with no screen change; ``TIMER`` every ``TIMER_EVERY``
    frames. ``FLICKER`` pixels change every ``LEVEL_MOVE`` frames. ``second``: a second area,
    ``WRAM``, whose byte 0 shows ``COUNT`` and byte 1 ``PLACE``. ``fail``, when given, is asked
    before each request (its name and how many of them came before) and may raise."""

    def __init__(self, *, second: bool = False) -> None:
        super().__init__()
        self.second = second
        self.ram = bytearray(SIZE)
        self.ram[PLACE], self.ram[COUNT] = 100, 1
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.pressed: list[frozenset[Button]] = []
        self.advances: list[tuple[int, frozenset[Button]]] = []
        self.reads: list[tuple[str, int, int]] = []
        self.screens = 0
        self.loads = 0
        self.writes = 0
        self.asked: dict[str, int] = {}
        self.fail: Callable[[str, int], None] | None = None

    def _ask(self, name: str) -> None:
        count = self.asked.get(name, 0)
        self.asked[name] = count + 1
        if self.fail is not None:
            self.fail(name, count)

    def _do_connect(self) -> Capabilities:
        regions = [MemoryRegion("RAM", SIZE, True)]
        if self.second:
            regions.append(MemoryRegion("WRAM", 4, True))
        return Capabilities(frozenset(Capability), tuple(regions), BUTTONS)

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
        self._ask("advance")
        self.advances.append((count, self.held))
        for _ in range(count):
            self.frame += 1
            self._tick()

    def _tick(self) -> None:
        ram, f = self.ram, self.frame
        moved = (RIGHT in self.held) - (LEFT in self.held)
        ram[PLACE] = (ram[PLACE] + moved) % 256
        if f % TIMER_EVERY == 0:
            ram[TIMER] += 1
        if f in BURSTS[:4]:
            ram[COUNT] += 1
        if f in BURSTS[:3]:
            ram[DIP] += 1
        if f == BURSTS[4]:
            ram[DIP] -= 1
        if f in BURSTS[:2]:
            ram[TWICE] += 1
        if f in QUIET_UP:
            ram[QUIET] += 1

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        self._ask("read")
        self.reads.append((region, address, length))
        if region == "WRAM":
            return bytes([self.ram[COUNT], self.ram[PLACE], 0, 0])[address : address + length]
        return bytes(self.ram[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.writes += 1
        self.ram[address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        self._ask("screen")
        self.screens += 1
        scene = sum(1 for b in BURSTS if b <= self.frame)
        pixels = bytearray(SIDE * SIDE * 3)
        for i in range(SCENE):
            pixels[3 * i : 3 * i + 3] = bytes([scene * 40 % 256] * 3)
        flick = 255 if (self.frame // LEVEL_MOVE) % 2 else 0
        for i in range(SIDE * SIDE - FLICKER, SIDE * SIDE):
            pixels[3 * i : 3 * i + 3] = bytes([flick] * 3)
        return ScreenImage(SIDE, SIDE, bytes(pixels))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self._ask("buttons")
        self.pressed.append(pressed)
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        return StateHandle("s")

    def _do_load_state(self, handle: StateHandle) -> None:
        self.loads += 1

    def _do_release_state(self, handle: StateHandle) -> None:
        pass


def connected(game: Levels) -> Levels:
    game.connect()
    return game


def played(**kwargs: Any) -> tuple[Levels, LevelPlay]:
    game = connected(Levels())
    play = find_level_end(game, SIGN, MOVES, frames=PLAY, **kwargs)
    assert play is not None
    return game, play


def test_the_constants() -> None:
    assert (LEVEL_FRAMES, LEVEL_MOVE, LEVEL_NEAR) == (200_000, 8, 40)
    assert (RISES_LEAST, RISES_MOST, BURST_LEAST, BURST_TIMES) == (3, 40, 0.2, 5)
    assert module.LEVEL_FRAMES == LEVEL_FRAMES
    assert find_level_end.__kwdefaults__ == {"frames": 200_000, "seed": 0, "progress": None}


# --- AC 1: the count alone is found --------------------------------------------------------------

# T-753e: the new field ``falls`` (0) after ``rises``; was:
# LevelValue("RAM", COUNT, 4, True, 1, 5, (400, 1200, 2000, 2800), ((1, 2), (2, 3), (3, 4), (4, 5)))
COUNT_VALUE = LevelValue(
    "RAM", COUNT, 4, 0, True, 1, 5, (400, 1200, 2000, 2800), ((1, 2), (2, 3), (3, 4), (4, 5))
)
# T-753e: the dip (three rises, then one fall) is a level value now, after the count (one fall).
DIP_VALUE = LevelValue("RAM", DIP, 3, 1, True, 0, 2, (400, 1200, 2000), ((0, 1), (1, 2), (2, 3)))
CLAIM = (
    "a level ends when RAM 0x0001 goes up with a burst of screen change (seen 4 times in one "
    "unbroken play of 4,000 frames)"
)


def test_ac1_the_count_alone_is_found() -> None:
    _, play = played()
    assert (play.frames, play.looks, play.mark, play.bursts) == (4_000, 500, 0.2, 5)
    # T-753e: was ``assert play.values == (COUNT_VALUE,)`` and ``(value,) = play.values``
    assert play.values == (COUNT_VALUE, DIP_VALUE)
    value = play.values[0]
    assert value == COUNT_VALUE
    assert (value.region, value.address, value.rises, value.by_one) == ("RAM", 1, 4, True)
    assert (value.first, value.last) == (1, 5)
    assert value.frames == (400, 1200, 2000, 2800)
    assert value.steps == ((1, 2), (2, 3), (3, 4), (4, 5))
    assert value.subject == "RAM 0x0001"
    assert play.best is value
    assert play.usual == pytest.approx(FLICKER / SIDE**2)
    assert play.mark == BURST_LEAST


def test_ac1_the_others_are_not_found_and_each_for_its_reason() -> None:
    """The timer rises too often, the quiet one far from any burst, the twice one rises too
    seldom, the place falls: each left out (shown by the rule on its bytes alone with the
    count's area). T-753e: the dip, which comes down once after three rises, is found now."""
    _, play = played()
    found = {v.address for v in play.values}
    # T-753e: was ``assert found == {COUNT}`` and DIP among the left out
    assert found == {COUNT, DIP}
    assert not found & {PLACE, TIMER, QUIET, TWICE}
    game = connected(Levels())
    shares, reads = [], []
    last = game.screen()
    for _ in range(PLAY // LEVEL_MOVE):
        game.advance_frames(LEVEL_MOVE)
        now = game.screen()
        shares.append(diff_screens(last, now).fraction)
        last = now
        reads.append(game.read_memory("RAM", 0, SIZE))
    timer = [r[TIMER] for r in reads]
    assert sum(b > a for a, b in pairwise(timer)) > RISES_MOST
    dip = [r[DIP] for r in reads]
    assert any(b < a for a, b in pairwise(dip))
    twice = [r[TWICE] for r in reads]
    assert sum(b > a for a, b in pairwise(twice)) == 2
    quiet = [r[QUIET] for r in reads]
    assert sum(b > a for a, b in pairwise(quiet)) == 4
    # the rule on these reads gives what the play gave
    assert level_rule(PLAY, shares, [("RAM", reads)]) == play


def test_ac1_the_finding_word_for_word() -> None:
    _, play = played()
    assert play.claim() == CLAIM
    finding = play.to_finding(with_cheats=True)
    assert finding is not None
    assert finding.subject == END_OF_LEVEL == "finish: end of level"
    assert finding.claim == CLAIM
    assert finding.confidence is Confidence.HIGH
    assert len(finding.evidence) == 4
    for evidence, frame, (before, after) in zip(
        finding.evidence, COUNT_VALUE.frames, COUNT_VALUE.steps, strict=True
    ):
        assert evidence.kind is EvidenceKind.RECORDING
        assert evidence.summary == (
            f"at frame {frame:,} of one unbroken play RAM 0x0001 went from {before} to {after}, "
            "within 40 looks of a burst of screen change"
        )
        assert evidence.frames == (Frame(frame),)
        assert evidence.supports
        assert evidence.with_cheats
        assert dict(evidence.details) == {
            "kind": "progress",
            "region": "RAM",
            "address": 1,
            "size": 1,
            "order": "little",
            "before": before,
            "after": after,
            "value_subject": "RAM 0x0001",
        }
    assert finding.found_with_cheats
    assert finding.evidence[0].summary == (
        "at frame 400 of one unbroken play RAM 0x0001 went from 1 to 2, within 40 looks of a "
        "burst of screen change"
    )
    without = play.to_finding(with_cheats=False)
    assert without is not None
    assert not any(e.with_cheats for e in without.evidence)
    assert not without.found_with_cheats


def test_ac1_no_value_no_finding_and_with_cheats_must_be_a_flag() -> None:
    _, play = played()
    empty = LevelPlay(play.frames, play.looks, play.usual, play.mark, play.bursts, ())
    assert empty.best is None
    assert empty.claim() is None
    assert empty.to_finding(with_cheats=True) is None
    for bad in (1, None, "yes"):
        with pytest.raises(InvalidValueError):
            play.to_finding(with_cheats=bad)  # type: ignore[arg-type]


def test_ac1_the_finding_reads_as_the_referee_reads_a_level_end() -> None:
    _, play = played()
    finding = play.to_finding(with_cheats=False)
    assert finding is not None
    details = first_details(finding)
    assert details is not None
    assert (details["region"], details["address"], details["size"], details["order"]) == (
        "RAM",
        COUNT,
        1,
        "little",
    )


# --- AC 2: the mark and the nearness to a burst --------------------------------------------------


def _one(column: list[int]) -> list[bytes]:
    return [bytes([v]) for v in column]


def _steady(looks: int) -> list[int]:
    return [0] * looks


@pytest.mark.parametrize(("change", "burst"), [(0.4, False), (0.5, True), (0.49, False)])
def test_ac2_with_a_usual_share_of_a_tenth(change: float, burst: bool) -> None:
    shares = [0.1] * 99 + [change]
    play = level_rule(800, shares, [("RAM", _one(_steady(100)))])
    assert play.usual == pytest.approx(0.1)
    assert play.mark == 0.5 == BURST_TIMES * 0.1
    assert play.bursts == int(burst)


@pytest.mark.parametrize(("change", "burst"), [(0.2, True), (0.19, False)])
def test_ac2_with_a_usual_share_of_a_hundredth(change: float, burst: bool) -> None:
    shares = [0.01] * 99 + [change]
    play = level_rule(800, shares, [("RAM", _one(_steady(100)))])
    assert play.usual == pytest.approx(0.01)
    assert play.mark == BURST_LEAST
    assert play.bursts == int(burst)


def _rising_at(looks: int, at: tuple[int, ...]) -> list[int]:
    """A byte higher by one than the look before at each look of ``at``."""
    column, value = [], 0
    for look in range(looks):
        if look in at:
            value += 1
        column.append(value)
    return column


@pytest.mark.parametrize(("away", "counts"), [(LEVEL_NEAR, True), (LEVEL_NEAR + 1, False)])
def test_ac2_a_rise_near_a_burst_counts_one_look_further_does_not(away: int, counts: bool) -> None:
    shares = [0.0] * 200
    shares[100] = 0.9  # the only burst, at look 100
    for rises in ((100 - away, 100, 101), (99, 100, 100 + away)):
        play = level_rule(1_600, shares, [("RAM", _one(_rising_at(200, rises)))])
        assert play.bursts == 1
        assert [v.address for v in play.values] == ([0] if counts else []), rises
        if counts:
            assert play.values[0].frames == tuple((x + 1) * LEVEL_MOVE for x in rises)


def test_ac2_rises_least_and_most() -> None:
    shares = [0.0] * 400
    for b in range(0, 400, 40):
        shares[b] = 0.9
    columns = {
        0: _rising_at(400, (40, 80)),  # two rises: too few
        1: _rising_at(400, (40, 80, 120)),  # three: enough
        2: _rising_at(400, tuple(range(1, 41))),  # forty: not too many
        3: _rising_at(400, tuple(range(1, 42))),  # forty-one: too many
    }
    reads = [bytes(columns[a][look] for a in range(4)) for look in range(400)]
    play = level_rule(3_200, shares, [("RAM", reads)])
    assert sorted(v.address for v in play.values) == [1, 2]


# --- AC 3: the order of the values ---------------------------------------------------------------


def test_ac3_the_order() -> None:
    looks = 100
    shares = [0.0] * looks
    for b in range(10, looks, 10):
        shares[b] = 0.9  # 9 bursts in 100 looks: the usual share is 0
    by_one = (10, 20, 30)

    def by(step: int, at: tuple[int, ...]) -> list[int]:
        return [v * step for v in _rising_at(looks, at)]

    first_area = {
        1: by(1, by_one),  # three rises by one
        3: by(1, by_one),  # the same, a higher address
        5: by(2, (10, 20, 30, 40)),  # four rises by two: the most rises
        7: by(2, by_one),  # three rises, not by one
    }
    second_area = {0: by(1, by_one)}  # three rises by one, in the second area

    def table(columns: dict[int, list[int]], size: int) -> list[bytes]:
        return [
            bytes(columns.get(a, [0] * looks)[look] for a in range(size)) for look in range(looks)
        ]

    play = level_rule(800, shares, [("A", table(first_area, 8)), ("B", table(second_area, 2))])
    assert play.usual == 0.0
    assert play.bursts == 9
    assert [(v.region, v.address) for v in play.values] == [
        ("A", 5),  # more rises first
        ("A", 1),  # then by one, the first area, the lower address
        ("A", 3),
        ("B", 0),  # by one, the second area
        ("A", 7),  # three rises, not by one: after every three by one, whatever the area
    ]
    assert [v.by_one for v in play.values] == [False, True, True, True, False]
    assert [v.rises for v in play.values] == [4, 3, 3, 3, 3]
    # the areas' order is the order they are handed in
    swapped = level_rule(800, shares, [("B", table(second_area, 2)), ("A", table(first_area, 8))])
    assert [(v.region, v.address) for v in swapped.values] == [
        ("A", 5),
        ("B", 0),
        ("A", 1),
        ("A", 3),
        ("A", 7),
    ]


@pytest.mark.parametrize("wram_first", [False, True])
def test_ac3_the_signs_areas_order_through_the_play(wram_first: bool) -> None:
    """The count shown in a second area: the area the sign names first comes first, and the
    areas are read in the sign's order, each once a look, whole."""
    game = connected(Levels(second=True))
    places = [("RAM", PLACE, "Right", "Left"), ("WRAM", 1, "Right", "Left")]
    sign = tuple(reversed(places)) if wram_first else tuple(places)
    play = find_level_end(game, sign, MOVES, frames=PLAY)
    assert play is not None
    order = ["WRAM", "RAM"] if wram_first else ["RAM", "WRAM"]
    expected = {"RAM": ("RAM", COUNT), "WRAM": ("WRAM", 0)}
    # T-753e: was ``== [expected[o] for o in order]``; the dip, one fall, comes after both
    assert [(v.region, v.address) for v in play.values] == [
        *(expected[o] for o in order),
        ("RAM", DIP),
    ]
    sizes = {"RAM": SIZE, "WRAM": 4}
    assert game.reads == [(o, 0, sizes[o]) for _ in range(PLAY // LEVEL_MOVE) for o in order]


def test_ac3_an_area_the_emulator_does_not_offer_is_left_out() -> None:
    game = connected(Levels())
    sign = (("VRAM", 3, "Right", "Left"), *SIGN)
    play = find_level_end(game, sign, MOVES, frames=PLAY)
    assert play is not None
    assert {r[0] for r in game.reads} == {"RAM"}
    # T-753e: was ``== [COUNT]``; the dip, one fall, after it
    assert [v.address for v in play.values] == [COUNT, DIP]


# --- AC 4: the play ------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 7])
def test_ac4_the_moves_drawn_and_held(seed: int) -> None:
    game, play = played(seed=seed)
    rng = random.Random(seed)
    expected = [frozenset(rng.choice(MOVES)) for _ in range(PLAY // LEVEL_MOVE)]
    assert [held for _, held in game.advances] == expected
    assert [count for count, _ in game.advances] == [LEVEL_MOVE] * (PLAY // LEVEL_MOVE)
    assert game.pressed == [*expected, frozenset()]  # then no button held
    assert game.held == frozenset()
    assert game.frame == PLAY
    assert play.looks == PLAY // LEVEL_MOVE
    assert game.screens == PLAY // LEVEL_MOVE + 1  # one before the first move
    assert game.loads == 0
    assert game.writes == 0
    assert len(game.write_log) == 0


def test_ac4_frames_not_a_multiple_of_the_move() -> None:
    game = connected(Levels())
    play = find_level_end(game, SIGN, MOVES, frames=PLAY + 7)
    assert play is not None
    assert (play.frames, play.looks, game.frame) == (PLAY, PLAY // LEVEL_MOVE, PLAY)
    assert play.claim() == CLAIM  # the frames played


def test_ac4_progress_told_every_five_thousand_frames() -> None:
    told: list[str] = []
    game = connected(Levels())
    play = find_level_end(game, SIGN, MOVES, frames=15_000, progress=told.append)
    assert play is not None
    assert told == ["frame 5,000 of 15,000", "frame 10,000 of 15,000", "frame 15,000 of 15,000"]
    quiet: list[str] = []
    find_level_end(connected(Levels()), SIGN, MOVES, frames=PLAY, progress=quiet.append)
    assert quiet == []


@pytest.mark.parametrize(
    ("where", "after"),
    [
        ("advance", 0),
        ("advance", 3),
        ("screen", 0),
        ("screen", 5),
        ("read", 0),
        ("read", 9),
        ("buttons", 2),
        ("progress", 0),
    ],
)
def test_ac4_an_error_raised_and_no_button_held(where: str, after: int) -> None:
    game = connected(Levels())
    raised = FailedError(f"{where} {after}")

    def fail(name: str, count: int) -> None:
        if name == where and count == after:
            raise raised

    def told(_: str) -> None:
        if where == "progress":
            raise raised

    game.fail = fail
    with pytest.raises(FailedError) as caught:
        find_level_end(game, SIGN, MOVES, frames=10_000, progress=told)
    assert caught.value is raised
    assert game.held == frozenset()
    assert game.pressed[-1] == frozenset()
    assert game.loads == 0
    assert game.writes == 0


# --- AC 5: no usable sign; bad arguments ---------------------------------------------------------


def _untouched(game: Levels) -> None:
    assert game.advances == []
    assert game.screens == 0
    assert game.pressed == []
    assert game.reads == []
    assert game.loads == 0


@pytest.mark.parametrize("sign", [(), (("VRAM", 3, "Right", "Left"),)])
def test_ac5_no_usable_sign_none_and_nothing_played(sign: Any) -> None:
    game = connected(Levels())
    assert find_level_end(game, sign, MOVES, frames=PLAY) is None
    _untouched(game)


@pytest.mark.parametrize(
    "bad",
    [
        {"moves": ()},
        {"moves": "Left"},
        {"moves": ((Button("Jump"),),)},
        {"moves": (("Left",),)},
        {"moves": (LEFT,)},
        {"frames": LEVEL_MOVE - 1},
        {"frames": 0},
        {"frames": True},
        {"frames": 8.0},
        {"frames": "8000"},
        {"seed": 1.5},
        {"seed": True},
        {"seed": None},
        {"progress": 3},
        {"progress": "told"},
        {"opposed": (("RAM", PLACE, "Right"),)},
        {"opposed": (("RAM", "0", "Right", "Left"),)},
    ],
)
def test_ac5_bad_arguments_refused_before_anything_is_played(bad: dict[str, Any]) -> None:
    game = connected(Levels())
    given: dict[str, Any] = {"opposed": SIGN, "moves": MOVES, "frames": PLAY}
    given.update(bad)
    opposed, moves = given.pop("opposed"), given.pop("moves")
    with pytest.raises(InvalidValueError):
        find_level_end(game, opposed, moves, **given)
    _untouched(game)


def test_ac5_the_least_frames_play_one_look() -> None:
    game = connected(Levels())
    play = find_level_end(game, SIGN, MOVES, frames=LEVEL_MOVE)
    assert play is not None
    assert (play.frames, play.looks, play.values) == (LEVEL_MOVE, 1, ())
