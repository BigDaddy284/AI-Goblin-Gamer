"""T-748d1: the long play's record. From the moment the game is at, the lab plays on with moves
drawn at random, asks ``control`` at regular checks with a snapshot of the memory at each, gets
back into play when control stays away, and hands back the checks, the stretches without
control and a save state from before each (``long_play``).

Every game here is scripted in the test; nothing in it is any real game's. The practice game is
reached through its adapter only (AC 9), by the lab's own way in.
"""

from __future__ import annotations

import logging
import random
from collections.abc import Sequence
from typing import Any

import pytest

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
from ai_goblin_gamer.understanding import (
    BACK_CHECK,
    BACK_PATIENCE,
    KEPT_BACK,
    LONG_CHECK,
    LONG_FRAMES,
    LONG_LOST,
    MOVE_FRAMES,
    Check,
    Control,
    PlayRecord,
    Stretch,
    WayBack,
    long_play,
    playing,
    reach_play,
    setbacks,
)
from ai_goblin_gamer.understanding.playing import PLAY_FRAMES
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "0748d101")
BUTTONS = tuple(Button(n) for n in ("Left", "Right", "Up", "Down", "Start", "A"))
LEFT, RIGHT, UP, DOWN, START, A = BUTTONS
# The bytes: what part of the game it is in, the pad as last read, the place Right and Left
# steer, two clocks that run in play (the game going on by itself), the frames left of the
# wait after Start (two bytes), and whether the game has got stuck yet.
PHASE, PAD, PLACE, CLOCK, CLOCK2, GAP_LOW, GAP_HIGH, STUCK = range(8)
SIZE = 8
WORK = 4
PLAY, SCREEN, AWAY, WAITING, DEAD = range(5)
SIGN = (("RAM", PLACE, "Right", "Left"),)
MOVES: tuple[tuple[Button, ...], ...] = (
    (LEFT,),
    (RIGHT,),
    (UP,),
    (DOWN,),
    (LEFT, A),
    (RIGHT, A),
)


class Long(EmulatorAdapter):
    """A scripted game in play from frame 0.

    ``screens``: game frames ``[from, to)`` at which the game shows a screen away from play
    that goes by itself (the pad steers nothing, the clocks stop). ``stuck_at``: from that game
    frame a screen away from play that only a newly pressed Start leaves, after ``gap`` frames
    that take no input. ``dead_at``: from that game frame nothing answers ever again. In play
    Right raises ``PLACE`` and Left lowers it, one a frame, and the clocks run. The second area
    holds the game frame's low byte (every area is in a check's memory). ``fail_after``:
    advancing fails after that many more frames. Every tick's held buttons are kept by game
    frame (a later tick at the same frame replaces an earlier one, so what is left is the
    play's own); every set, save, load and release is counted.
    """

    def __init__(
        self,
        *,
        screens: Sequence[tuple[int, int]] = (),
        stuck_at: int | None = None,
        dead_at: int | None = None,
        gap: int = 100,
    ) -> None:
        super().__init__()
        self.screens, self.stuck_at, self.dead_at, self.gap = screens, stuck_at, dead_at, gap
        self.ram = bytearray(SIZE)
        self.ram[PLACE] = 100
        self.work = bytearray(WORK)
        self.frame = 0
        self.advanced = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, bytes, int]] = {}
        self.made = 0
        self.most_states = 0
        self.writes = 0
        self.fail_after: int | None = None
        self.ticks: dict[int, frozenset[Button]] = {}
        self.inside = 0  # inside a control or a way back (T-748d3's spies)
        self.own: list[frozenset[Button]] = []  # the play's own frames, in order

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            frozenset(Capability),
            (MemoryRegion("RAM", SIZE, True), MemoryRegion("WORK", WORK, True)),
            BUTTONS,
        )

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _set_gap(self, value: int) -> None:
        self.ram[GAP_LOW], self.ram[GAP_HIGH] = value % 256, value // 256

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            if self.fail_after is not None:
                if self.fail_after == 0:
                    raise RuntimeError("the game stopped answering")
                self.fail_after -= 1
            self.ticks[self.frame] = self.held
            if not self.inside:
                self.own.append(self.held)
            self._tick()
            self.frame += 1
            self.advanced += 1

    def _tick(self) -> None:
        ram, at = self.ram, self.frame
        if self.dead_at is not None and at >= self.dead_at:
            ram[PHASE] = DEAD
        if ram[PHASE] == DEAD:
            return
        if self.stuck_at is not None and at >= self.stuck_at and not ram[STUCK]:
            ram[STUCK] = 1
            ram[PHASE] = AWAY
        if ram[PHASE] in (PLAY, SCREEN):
            ram[PHASE] = SCREEN if any(a <= at < b for a, b in self.screens) else PLAY
        mask = sum(1 << BUTTONS.index(b) for b in self.held)
        new = mask & ~ram[PAD]
        ram[PAD] = mask
        self.work[0] = (at + 1) % 256
        if ram[PHASE] == SCREEN:
            return
        if ram[PHASE] == AWAY:
            if new & (1 << BUTTONS.index(START)):
                ram[PHASE] = WAITING
                self._set_gap(self.gap)
            return
        if ram[PHASE] == WAITING:
            left = ram[GAP_LOW] + 256 * ram[GAP_HIGH]
            if new:
                self._set_gap(self.gap)
            elif left:
                self._set_gap(left - 1)
            else:
                ram[PHASE] = PLAY
            return
        ram[PLACE] = (ram[PLACE] + (RIGHT in self.held) - (LEFT in self.held)) % 256
        ram[CLOCK] = (ram[CLOCK] + 1) % 256
        ram[CLOCK2] = (ram[CLOCK2] + 3) % 256

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        area = self.ram if region == "RAM" else self.work
        return bytes(area[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.writes += 1
        self.ram[address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes(3))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        self.made += 1
        handle = StateHandle(f"s{self.made}")
        self.states[handle.id] = (bytes(self.ram), bytes(self.work), self.frame)
        self.most_states = max(self.most_states, len(self.states))
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, work, self.frame = self.states[handle.id]
        self.ram[:] = ram
        self.work[:] = work

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]

    def memory(self) -> dict[str, bytes]:
        return {"RAM": bytes(self.ram), "WORK": bytes(self.work)}


def connected(**options: Any) -> Long:
    game = Long(**options)
    game.connect()
    return game


class Spies:
    """Every ``control`` and ``back_into_play`` the long play asks, with what was held then."""

    def __init__(self) -> None:
        self.controls: list[tuple[int, frozenset[Button], int]] = []  # frame, held, least
        self.backs: list[tuple[int, WayBack | None]] = []
        self.states_at_checks: list[int] = []


@pytest.fixture
def spies(monkeypatch: pytest.MonkeyPatch) -> Spies:
    found = Spies()
    ask, back = playing.control, playing.back_into_play

    def control_spy(adapter: Any, opposed: Any, **options: Any) -> Control | None:
        found.controls.append((adapter.frame, adapter.held, int(options.get("alive_least", -1))))
        found.states_at_checks.append(len(adapter.states))
        return ask(adapter, opposed, **options)

    def back_spy(adapter: Any, opposed: Any, **options: Any) -> WayBack | None:
        got = back(adapter, opposed, **options)
        found.backs.append((adapter.frame, got))
        return got

    monkeypatch.setattr(setbacks, "control", control_spy)
    monkeypatch.setattr(setbacks, "back_into_play", back_spy)
    return found


def played(game: Long, frames: int, seed: int, record: PlayRecord | None = None) -> None:
    """The play's own held buttons are the generator's choices, ``MOVE_FRAMES`` frames each
    (the game frames are the play frames when no way back was asked); with ``record``, nothing
    is held at a play frame whose last check was away (T-748d3)."""
    assert [game.ticks[k] for k in range(frames)] == expected_held(frames, seed, record)


def expected_held(frames: int, seed: int, record: PlayRecord | None) -> list[frozenset[Button]]:
    """At each play frame, the move the generator drew at the last multiple of ``MOVE_FRAMES``,
    or nothing when the last check at or before it (the later of two at the same frame) was
    away (T-748d3)."""
    rng = random.Random(seed)
    chosen = [frozenset(rng.choice(MOVES)) for _ in range(0, frames, MOVE_FRAMES)]
    held = []
    for k in range(frames):
        last = [c for c in (record.checks if record else ()) if c.frame <= k]
        away = bool(last) and not last[-1].held
        held.append(frozenset() if away else chosen[k // MOVE_FRAMES])
    return held


def play(game: Long, **options: Any) -> PlayRecord:
    record = long_play(game, SIGN, MOVES, **options)
    assert record is not None
    return record


# --- AC 1: in control throughout ---------------------------------------------------------------


def test_ac1_the_constants() -> None:
    assert (LONG_FRAMES, LONG_CHECK, LONG_LOST, MOVE_FRAMES, KEPT_BACK) == (
        60_000,
        100,
        12,
        8,
        3,
    )


def test_ac1_in_control_throughout(spies: Spies) -> None:
    game = connected()
    record = play(game, frames=1000, seed=1)
    assert [c.frame for c in record.checks] == list(range(0, 1000, 100))
    assert all(c.held for c in record.checks)
    assert record.stretches == ()
    assert record.frames == 1000
    assert record.not_back is False
    assert record.alive_least == 1  # two clocks run at the start: a quarter, rounded up
    assert game.frame == 1000  # the play frames are played exactly
    played(game, 1000, 1)
    # control at the start, then once at each check, with no button held and the least
    assert [(f, held) for f, held, _ in spies.controls] == [(0, frozenset())] + [
        (k, frozenset()) for k in range(0, 1000, 100)
    ]
    assert [least for _, _, least in spies.controls] == [-1] + [1] * 10
    assert spies.backs == []
    assert game.held == frozenset()
    assert game.writes == 0


def test_ac1_each_check_reads_every_area_in_order() -> None:
    game = connected()
    record = play(game, frames=300, seed=1)
    for check in record.checks:
        assert list(check.memory) == ["RAM", "WORK"]
        assert check.memory["WORK"][0] == check.frame % 256
        assert check.memory["RAM"][CLOCK] == check.frame % 256
    with pytest.raises(TypeError):
        record.checks[0].memory["RAM"] = b""  # type: ignore[index]


def test_ac1_the_same_seed_plays_the_same_and_another_other() -> None:
    one, two, other = connected(), connected(), connected()
    first = play(one, frames=800, seed=1)
    again = play(two, frames=800, seed=1)
    elsewhere = play(other, frames=800, seed=2)
    assert one.ticks == two.ticks
    assert first.checks == again.checks
    assert one.ticks != other.ticks
    assert first.checks != elsewhere.checks
    played(other, 800, 2)


@pytest.mark.parametrize("frames", [1, 7, 8, 99, 100, 101, 250])
def test_ac1_frames_not_on_a_boundary_are_played_exactly(frames: int) -> None:
    game = connected()
    record = play(game, frames=frames, seed=3)
    assert record.frames == frames
    assert game.frame == frames
    assert [c.frame for c in record.checks] == list(range(0, frames, 100))
    played(game, frames, 3)


def test_ac1_the_move_is_held_again_after_a_check_between_two_moves() -> None:
    """100 isn't a multiple of 8: the move drawn at 96 is held on after the check at 100."""
    game = connected()
    play(game, frames=120, seed=5)
    assert game.ticks[99] == game.ticks[100] == game.ticks[103]


# --- T-748d3 step 2: nothing held while control is away -----------------------------------------


@pytest.fixture
def apart(monkeypatch: pytest.MonkeyPatch) -> None:
    """The frames ``control`` and the way back play are counted apart from the play's own."""
    ask, back = playing.control, playing.back_into_play

    def control_spy(adapter: Any, opposed: Any, **options: Any) -> Control | None:
        adapter.inside += 1
        try:
            return ask(adapter, opposed, **options)
        finally:
            adapter.inside -= 1

    def back_spy(adapter: Any, opposed: Any, **options: Any) -> WayBack | None:
        adapter.inside += 1
        try:
            return back(adapter, opposed, **options)
        finally:
            adapter.inside -= 1

    monkeypatch.setattr(setbacks, "control", control_spy)
    monkeypatch.setattr(setbacks, "back_into_play", back_spy)


def drawn(frames: int, seed: int) -> list[frozenset[Button]]:
    """The generator's draw held at each play frame, as if control were never away."""
    return expected_held(frames, seed, None)


@pytest.mark.usefixtures("apart")
def test_t748d3_nothing_held_after_a_check_away_until_one_in_control() -> None:
    game = connected(screens=[(300, 600)])
    record = play(game, frames=1000, seed=1)
    assert [c.held for c in record.checks] == [True] * 3 + [False] * 3 + [True] * 4
    assert len(game.own) == 1000  # every play frame, and only those
    assert game.own == expected_held(1000, 1, record)
    every = drawn(1000, 1)
    assert game.own[:300] == every[:300]
    assert all(held == frozenset() for held in game.own[300:600])
    assert game.own[600:] == every[600:]  # the draws went on while away: unchanged
    assert any(held for held in every[300:600])  # moves were drawn there, and not held


@pytest.mark.usefixtures("apart")
def test_t748d3_back_at_a_check_between_two_moves_holds_the_move_drawn_before_it() -> None:
    """Away at 300 and 400, in control at 500 (not a multiple of 8): from 500 the move drawn
    at 496, the one the generator gave at that frame, is held; the same before the first
    check away (296 to 299)."""
    game = connected(screens=[(250, 500)])
    record = play(game, frames=800, seed=7)
    assert [c.held for c in record.checks] == [True] * 3 + [False] * 2 + [True] * 3
    every = drawn(800, 7)
    assert game.own == expected_held(800, 7, record)
    assert game.own[296:300] == every[296:300] == [every[296]] * 4
    assert all(held == frozenset() for held in game.own[300:500])
    assert game.own[500:504] == every[496:500] == [every[496]] * 4
    assert game.own[500:] == every[500:]


@pytest.mark.usefixtures("apart")
def test_t748d3_with_the_way_back_nothing_held_up_to_it_and_the_moves_after() -> None:
    game = connected(stuck_at=300)
    record = play(game, frames=2000, seed=1)
    assert record.checks[14].frame == record.checks[15].frame == 1400
    assert (record.checks[14].held, record.checks[15].held) == (False, True)
    assert len(game.own) == 2000  # the way back's frames are its own
    every = drawn(2000, 1)
    assert game.own[:300] == every[:300]
    assert all(held == frozenset() for held in game.own[300:1400])
    assert game.own[1400:] == every[1400:]  # the second check, by the way back, counts
    assert game.own == expected_held(2000, 1, record)


@pytest.mark.usefixtures("apart")
def test_t748d3_in_control_throughout_unchanged() -> None:
    game = connected()
    play(game, frames=1000, seed=3)
    assert game.own == drawn(1000, 3)


# --- AC 2: control away at 3 checks and back -------------------------------------------------


def test_ac2_away_at_three_checks_one_stretch(spies: Spies) -> None:
    game = connected(screens=[(300, 600)])
    record = play(game, frames=1000, seed=1)
    assert [c.held for c in record.checks] == [True] * 3 + [False] * 3 + [True] * 4
    assert len(record.stretches) == 1
    stretch = record.stretches[0]
    assert (stretch.before, stretch.after, stretch.pressed, stretch.waited) == (2, 6, False, 0)
    assert spies.backs == []
    played(game, 1000, 1, record)
    game.load_state(stretch.state)
    assert game.frame == 200
    assert game.memory() == dict(record.checks[2].memory)
    game.load_state(stretch.earlier)  # fewer than 3 checks in control before: the first
    assert game.frame == 0
    assert game.memory() == dict(record.checks[0].memory)
    record.release(game)
    assert game.states == {}


def test_ac2_earlier_is_three_checks_in_control_before() -> None:
    game = connected(screens=[(500, 800)])
    record = play(game, frames=1000, seed=1)
    stretch = record.stretches[0]
    assert (stretch.before, stretch.after) == (4, 8)
    game.load_state(stretch.earlier)
    assert game.frame == 100
    assert game.memory() == dict(record.checks[1].memory)
    game.load_state(stretch.state)
    assert game.frame == 400
    assert game.memory() == dict(record.checks[4].memory)


def test_ac2_two_stretches_each_with_its_own_states() -> None:
    game = connected(screens=[(300, 500), (900, 1000)])
    record = play(game, frames=1300, seed=4)
    assert [(s.before, s.after) for s in record.stretches] == [(2, 5), (8, 10)]
    second = record.stretches[1]
    game.load_state(second.state)
    assert game.memory() == dict(record.checks[8].memory)
    game.load_state(second.earlier)
    assert game.frame == 500  # checks in control 5, 6, 7, 8: three before 8 is 5
    assert game.memory() == dict(record.checks[5].memory)
    assert len(record.states()) == 4
    record.release(game)
    assert game.states == {}


# --- AC 3: away for good until a press ---------------------------------------------------------


def test_ac3_stuck_until_a_press(spies: Spies) -> None:
    game = connected(stuck_at=300)
    record = play(game, frames=2000, seed=1)
    away = [c for c in record.checks if not c.held]
    assert [c.frame for c in away] == list(range(300, 1500, 100))  # 12 checks away
    assert len(spies.backs) == 1  # asked once, at the 12th
    # the second check at the same play frame, in control
    assert record.checks[15].frame == record.checks[14].frame == 1400
    assert record.checks[14].held is False
    assert record.checks[15].held is True
    assert [c.frame for c in record.checks] == [*range(0, 1500, 100), *range(1400, 2000, 100)]
    assert len(record.stretches) == 1
    stretch = record.stretches[0]
    got = spies.backs[0][1]
    assert got is not None
    assert got.way is not None
    assert got.way.presses
    assert (stretch.before, stretch.after, stretch.pressed) == (2, 15, True)
    assert stretch.waited == got.waited == BACK_PATIENCE
    assert record.frames == 2000  # the play goes on: every play frame is played
    assert record.not_back is False
    assert game.ram[PHASE] == PLAY
    game.load_state(stretch.state)
    assert game.memory() == dict(record.checks[2].memory)
    assert game.writes == 0


def test_t748d2_the_way_back_is_given_the_least_alive(monkeypatch: pytest.MonkeyPatch) -> None:
    """T-748d2 step 4a (from T-748d1's check): ``long_play`` hands its ``alive_least`` to
    ``back_into_play``, as it does to every ``control``."""
    asked: list[dict[str, Any]] = []
    back = playing.back_into_play

    def back_spy(adapter: Any, opposed: Any, **options: Any) -> WayBack | None:
        asked.append(dict(options))
        return back(adapter, opposed, **options)

    monkeypatch.setattr(setbacks, "back_into_play", back_spy)
    record = play(connected(stuck_at=300), frames=2000, seed=1)
    assert record.alive_least == 1  # not the way back's own default, so leaving it out shows
    assert len(asked) == 1
    assert asked[0].get("alive_least") == record.alive_least


def test_ac3_twelve_in_a_row_not_over_the_whole_play(spies: Spies) -> None:
    """Away at 11 checks, back, then away at 11 more: never 12 in a row, no way back."""
    game = connected(screens=[(300, 1400), (1600, 2700)])
    record = play(game, frames=3000, seed=1)
    assert sum(1 for c in record.checks if not c.held) == 22
    assert spies.backs == []
    assert [(s.before, s.after) for s in record.stretches] == [(2, 14), (15, 27)]


# --- AC 4: control comes back by itself during the way back's wait ---------------------------


def test_ac4_back_by_itself_during_the_wait(spies: Spies) -> None:
    game = connected(screens=[(300, 2100)])
    record = play(game, frames=2000, seed=1)
    assert len(spies.backs) == 1
    got = spies.backs[0][1]
    assert got is not None
    assert got.back
    assert got.way is None
    assert got.waited == 3 * BACK_CHECK  # back at the look after 900 frames of nothing
    stretch = record.stretches[0]
    assert (stretch.before, stretch.after, stretch.pressed, stretch.waited) == (2, 15, False, 900)
    assert record.frames == 2000


# --- AC 5: nothing gets back -----------------------------------------------------------------


def test_ac5_nothing_gets_back(spies: Spies) -> None:
    game = connected(dead_at=300)
    record = play(game, frames=3000, seed=1)
    assert record.not_back is True
    assert record.frames == 1400  # the play stops there
    assert len(record.checks) == 16
    assert record.checks[-1].frame == 1400
    assert record.checks[-1].held is False
    assert record.stretches == ()  # the open stretch is dropped
    assert game.states == {}  # and its states let go
    assert game.held == frozenset()
    assert len(spies.backs) == 1


# --- AC 6: away at the very first check ------------------------------------------------------


def test_ac6_away_at_the_first_check_opens_no_stretch() -> None:
    game = connected(screens=[(0, 300), (500, 700)])
    record = play(game, frames=1000, seed=1)
    assert [c.held for c in record.checks][:4] == [False, False, False, True]
    assert [(s.before, s.after) for s in record.stretches] == [(4, 7)]


def test_ac6_away_until_the_way_back_at_the_start_opens_no_stretch(spies: Spies) -> None:
    game = connected(stuck_at=0)
    record = play(game, frames=1500, seed=1)
    assert len(spies.backs) == 1
    assert record.checks[12].held is True  # the second check, after the way back
    assert record.stretches == ()
    assert record.frames == 1500


# --- AC 7: states, writes, errors and refusals ------------------------------------------------


def test_ac7_states_kept_during_the_play_and_let_go_at_release(spies: Spies) -> None:
    game = connected()
    record = play(game, frames=3000, seed=1)
    assert max(spies.states_at_checks) <= KEPT_BACK + 1
    assert game.states == {}  # no stretch: the record holds nothing
    assert record.states() == ()
    record.release(game)
    record.release(game)  # safe twice


def test_ac7_states_a_stretch_holds_stay_until_release(spies: Spies) -> None:
    game = connected(screens=[(300, 500), (900, 1000), (1500, 1700)])
    record = play(game, frames=2500, seed=1)
    assert len(record.stretches) == 3
    assert max(spies.states_at_checks) <= KEPT_BACK + 1 + 2 * len(record.stretches)
    assert set(game.states) == {s.id for s in record.states()}
    record.release(game)
    assert game.states == {}
    record.release(game)
    assert game.states == {}


@pytest.mark.parametrize("fail_after", [0, 30, 100, 450, 900, 1500, 3000, 4100])
def test_ac7_an_error_part_way_lets_every_state_go(fail_after: int) -> None:
    """Failing in the first control, a check, a move, a stretch and the way back."""
    game = connected(stuck_at=300, screens=[(100, 200)])
    game.fail_after = fail_after
    with pytest.raises(AdapterError, match="stopped answering"):
        long_play(game, SIGN, MOVES, frames=5000, seed=1)
    assert game.states == {}
    assert game.held == frozenset()
    assert game.writes == 0


def test_ac7_nothing_is_written() -> None:
    game = connected(stuck_at=300, screens=[(100, 200)])
    play(game, frames=2500, seed=1)
    assert game.writes == 0
    assert game.write_log.is_clean


@pytest.mark.parametrize(
    "moves",
    [
        [],
        (),
        "Right",
        None,
        [[Button("Select")]],
        [["Right"]],
        ["Right"],
        [(RIGHT,), (Button("C"),)],
        42,
    ],
)
def test_ac7_bad_moves_are_refused_with_nothing_played(moves: Any) -> None:
    game = connected()
    with pytest.raises(InvalidValueError):
        long_play(game, SIGN, moves)
    assert game.advanced == 0
    assert game.made == 0


@pytest.mark.parametrize("frames", [0, -1, True, 1.5, "100", None])
def test_ac7_bad_frames_are_refused_with_nothing_played(frames: Any) -> None:
    game = connected()
    with pytest.raises(InvalidValueError):
        long_play(game, SIGN, MOVES, frames=frames)
    assert game.advanced == 0
    assert game.made == 0


@pytest.mark.parametrize("seed", [True, 1.0, "1", None])
def test_ac7_bad_seed_is_refused_with_nothing_played(seed: Any) -> None:
    game = connected()
    with pytest.raises(InvalidValueError):
        long_play(game, SIGN, MOVES, seed=seed)
    assert game.advanced == 0


def test_ac7_any_whole_seed_and_an_empty_move_are_allowed() -> None:
    game = connected()
    record = long_play(game, SIGN, [(), (RIGHT,)], frames=50, seed=-7)
    assert record is not None
    assert record.frames == 50


@pytest.mark.parametrize("sign", [(), (("BUS", 0, "Right", "Left"),)])
def test_ac7_no_usable_sign_none_and_nothing_played(sign: Any) -> None:
    game = connected()
    assert long_play(game, sign, MOVES) is None
    assert game.advanced == 0
    assert game.made == 0


def test_ac7_the_record_types() -> None:
    game = connected(screens=[(300, 600)])
    record = play(game, frames=700, seed=1)
    assert isinstance(record.checks, tuple)
    assert isinstance(record.stretches, tuple)
    assert all(isinstance(c, Check) for c in record.checks)
    assert all(isinstance(s, Stretch) for s in record.stretches)
    with pytest.raises(AttributeError):
        record.frames = 3  # type: ignore[misc]


# --- AC 8: the log line -------------------------------------------------------------------------


def test_ac8_the_log_line(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer")
    play(connected(stuck_at=300, screens=[(100, 200)]), frames=2500, seed=1)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("The long")]
    # T-751b (plan step 3: the log's line gains ", N ended a go"). Was:
    # assert lines == [
    #     "The long play: 2500 frames, 26 checks (13 in control), 2 stretches, "
    #     "the game wanted a press at 1"
    # ]
    assert lines == [
        "The long play: 2500 frames, 26 checks (13 in control), 2 stretches, "
        "the game wanted a press at 1, 0 ended a go"
    ]


# --- AC 9: the practice game, the lab's own way in ---------------------------------------------


def practice_play(seed: int) -> tuple[PracticeAdapter, PlayRecord]:
    adapter = PracticeAdapter(seed)
    adapter.connect()
    adapter.power_on()
    way = reach_play(adapter)
    names = [b.name for b in adapter.capabilities.buttons]
    dirs = [n for n in names if n.split()[-1] in ("Up", "Down", "Left", "Right")]
    acts = [n for n in names if n.split()[-1] in ("A", "B")]
    moves = [(Button(d),) for d in dirs] + [(Button(d), Button(b)) for b in acts for d in dirs]
    record = long_play(adapter, way.opposed, moves, frames=6000, seed=1)
    assert record is not None
    return adapter, record


def test_ac9_the_practice_game_the_same_twice_and_each_state_its_check() -> None:
    # practice seed 5 has a stretch at 6,000 frames (T-748d1's check; T-748d2 step 4b), so the
    # state check below is not over an empty list
    first_game, first = practice_play(5)
    second_game, second = practice_play(5)
    assert first.stretches
    assert first.checks == second.checks
    assert [(s.before, s.after, s.pressed, s.waited) for s in first.stretches] == [
        (s.before, s.after, s.pressed, s.waited) for s in second.stretches
    ]
    assert (first.frames, first.alive_least, first.not_back) == (6000, second.alive_least, False)
    assert len(first.checks) >= 60
    regions = first_game.capabilities.regions
    for stretch in first.stretches:
        first_game.load_state(stretch.state)
        memory = {r.name: first_game.read_memory(r.name, 0, r.size) for r in regions}
        assert memory == dict(first.checks[stretch.before].memory)
    first.release(first_game)
    second.release(second_game)
    assert first_game.write_log.is_clean


def test_the_module_text_says_the_rule() -> None:
    text = " ".join((setbacks.__doc__ or "").split())
    assert "T-748d1" in text
    assert "Nothing is written" in text
    assert PLAY_FRAMES == 20
