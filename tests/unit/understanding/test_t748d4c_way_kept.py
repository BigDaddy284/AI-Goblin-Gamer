"""T-748d4c: the way back is remembered. A way back that got the lab back with a press is kept
and followed first the next time (``back_into_play``'s ``ways``); the way-in search runs only
when no kept way gets the lab back. ``long_play`` keeps its own list, the one used last first,
and hands it back in the record (``PlayRecord.ways``). The long play's results do not change.

Every game here is scripted in the test; nothing in it is any real game's. The practice game is
reached through its adapter only (AC 8), by the lab's own way in.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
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
    InvalidValueError,
    MemoryRegion,
)
from ai_goblin_gamer.understanding import (
    BACK_CHECK,
    BACK_PATIENCE,
    LONG_CHECK,
    LONG_LOST,
    PlayRecord,
    WayBack,
    back_into_play,
    long_play,
    playing,
    reach_play,
    setbacks,
)
from ai_goblin_gamer.understanding.playing import PLAY_FRAMES
from ai_goblin_gamer.understanding.starting import PlayStart
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "0748d4c1")
BUTTONS = tuple(Button(n) for n in ("Left", "Right", "Start", "Select", "A"))
LEFT, RIGHT, START, SELECT, A = BUTTONS
# The bytes: what part of the game it is in; the pad as last read; the place Right and Left
# steer; the button that leaves the screen away from play (an index into BUTTONS); the frames
# left of the wait after that button (it takes no input); two bytes counting the frames in play
# with Right or Left held; and the setbacks so far.
PHASE, PAD, PLACE, KEY, GAP, TICK_LOW, TICK_HIGH, FALLS = range(8)
SIZE = 8
PLAY, AWAY, WAITING = 0, 1, 2
SIGN = (("RAM", PLACE, "Right", "Left"),)
# one control: nothing held, then Right, then Left, PLAY_FRAMES frames each
ONE_CONTROL = 3 * PLAY_FRAMES
WAIT = BACK_PATIENCE // BACK_CHECK  # the looks at control during the wait


class Kept(EmulatorAdapter):
    """A scripted game whose screens away from play are each left by one press.

    ``key``: the game starts away, on the screen that a newly pressed ``key`` leaves (None: in
    play). After that press ``gap`` frames take no input (a newly pressed button starts them
    again), then play. ``back_at``: a screen away is left by itself at that frame. ``trap``:
    in play, every ``trap`` frames with Right or Left held send the game away, to the screen of
    the next button of ``screens`` (in turn). In play Right raises ``PLACE`` and Left lowers it,
    one a frame; nothing changes in play while nothing is held. ``fail_after``: advancing a
    frame fails after that many frames.
    """

    def __init__(
        self,
        *,
        key: Button | None = START,
        gap: int = 30,
        back_at: int | None = None,
        trap: int | None = None,
        screens: Sequence[Button] = (START,),
    ) -> None:
        super().__init__()
        self.gap, self.back_at, self.trap = gap, back_at, trap
        self.screens = tuple(screens)
        self.ram = bytearray(SIZE)
        self.ram[PLACE] = 100
        if key is None:
            self.ram[PHASE] = PLAY
        else:
            self.ram[PHASE] = AWAY
            self.ram[KEY] = BUTTONS.index(key)
        self.frame = 0
        self.advanced = 0  # every frame played, whatever played it
        self.advances: list[tuple[int, frozenset[Button], int]] = []  # (advanced, held, count)
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0
        self.loads: list[tuple[int, bytes]] = []  # the game's frame and memory after each load
        self.writes = 0
        self.fail_after: int | None = None

    def _do_connect(self) -> Capabilities:
        return Capabilities(frozenset(Capability), (MemoryRegion("RAM", SIZE, True),), BUTTONS)

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_advance_frames(self, count: int) -> None:
        self.advances.append((self.advanced, self.held, count))
        for _ in range(count):
            if self.fail_after is not None:
                if self.fail_after == 0:
                    raise RuntimeError("the game stopped answering")
                self.fail_after -= 1
            self._tick()
            self.frame += 1
            self.advanced += 1

    def _tick(self) -> None:
        ram = self.ram
        if ram[PHASE] == AWAY and self.back_at is not None and self.frame + 1 >= self.back_at:
            ram[PHASE] = PLAY
        mask = sum(1 << BUTTONS.index(b) for b in self.held)
        new = mask & ~ram[PAD]
        ram[PAD] = mask  # the game's copy of the pad: every button changes it
        if ram[PHASE] == AWAY:
            if new & (1 << ram[KEY]):
                ram[PHASE], ram[GAP] = WAITING, self.gap
            return
        if ram[PHASE] == WAITING:
            if new:
                ram[GAP] = self.gap
            elif ram[GAP]:
                ram[GAP] -= 1
            else:
                ram[PHASE] = PLAY
            return
        ram[PLACE] = (ram[PLACE] + (RIGHT in self.held) - (LEFT in self.held)) % 256
        if self.trap is not None and (RIGHT in self.held or LEFT in self.held):
            tick = ram[TICK_LOW] + 256 * ram[TICK_HIGH] + 1
            ram[TICK_LOW], ram[TICK_HIGH] = tick % 256, tick // 256 % 256
            if tick % self.trap == 0:
                ram[PHASE] = AWAY
                ram[KEY] = BUTTONS.index(self.screens[ram[FALLS] % len(self.screens)])
                ram[FALLS] = (ram[FALLS] + 1) % 256

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return bytes(self.ram[address : address + length])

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
        self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram
        self.loads.append((self.frame, bytes(self.ram)))

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]


def connected(**options: Any) -> Kept:
    game = Kept(**options)
    game.connect()
    return game


def way_for(key: Button) -> PlayStart:
    """The way the lab's own search finds out of the screen ``key`` leaves (on a game of its
    own, from frame 0)."""
    way = reach_play(connected(key=key))
    assert [p.button for p in way.presses] == [key]
    return way


def at_wait_end(key: Button) -> tuple[int, bytes]:
    """The game's frame and memory when the wait ends on the screen ``key`` leaves."""
    twin = connected(key=key)
    twin.advance_frames(BACK_PATIENCE)
    return twin.frame, bytes(twin.ram)


@pytest.fixture
def searches(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, bytes]]:
    """Every way-in search ``back_into_play`` runs: the game's frame and memory it began at."""
    began: list[tuple[int, bytes]] = []
    search = reach_play

    def spy(adapter: Any, **options: Any) -> PlayStart:
        began.append((adapter.frame, bytes(adapter.ram)))
        return search(adapter, **options)

    monkeypatch.setattr(playing, "reach_play", spy)
    return began


@pytest.fixture
def follows(monkeypatch: pytest.MonkeyPatch) -> list[tuple[PlayStart, int, bool]]:
    """Every kept way ``back_into_play`` follows: the way, the frame it began at, whether it
    got back."""
    seen: list[tuple[PlayStart, int, bool]] = []
    follow = playing._follow

    def spy(adapter: Any, way: PlayStart, *rest: Any) -> bool:
        began = adapter.frame
        got = follow(adapter, way, *rest)
        seen.append((way, began, got))
        return got

    monkeypatch.setattr(playing, "_follow", spy)
    return seen


# --- AC 1: no ways, as before -------------------------------------------------------------------


def test_ac1_no_ways_the_search_as_before(
    searches: list[tuple[int, bytes]], follows: list[Any]
) -> None:
    game = connected(key=START)
    got = back_into_play(game, SIGN)
    assert got is not None
    assert (got.back, got.waited, got.followed) == (True, BACK_PATIENCE, False)
    assert got.way is not None
    assert [p.button for p in got.way.presses] == [START]
    assert searches == [at_wait_end(START)]
    assert follows == []
    assert game.states == {}


def test_ac1_followed_defaults_to_false() -> None:
    assert WayBack(True, 0, None).followed is False
    assert WayBack(True, 0, None) == WayBack(True, 0, None, False)
    game = connected(key=None)
    assert back_into_play(game, SIGN) == WayBack(True, 0, None, False)


# --- AC 2: a kept way followed -------------------------------------------------------------------


def test_ac2_a_kept_way_is_followed_after_the_wait_and_no_search_runs(
    searches: list[tuple[int, bytes]], follows: list[Any]
) -> None:
    way = way_for(START)
    game = connected(key=START)
    got = back_into_play(game, SIGN, ways=(way,))
    assert got == WayBack(True, BACK_PATIENCE, way, followed=True)
    assert got is not None
    assert got.way is way
    assert searches == []
    assert [(w, f, g) for w, f, g in follows] == [(way, BACK_PATIENCE, True)]
    steps = way.steps()
    # the first control, the wait (its frames and a control after each look), the way's steps,
    # and the control that says it is back: counted by hand
    assert game.advanced == ONE_CONTROL + WAIT * (BACK_CHECK + ONE_CONTROL) + len(steps) + 60
    assert game.advanced - len(steps) == 2280  # 60 + 6 * (300 + 60) + 60, the frames by hand
    assert game.frame == BACK_PATIENCE + len(steps)
    assert game.ram[PHASE] == PLAY
    assert game.held == frozenset()
    assert game.states == {}
    assert game.writes == 0


def test_ac2_the_way_is_played_with_its_own_buttons_runs_in_one_advance() -> None:
    way = way_for(START)
    game = connected(key=START)
    back_into_play(game, SIGN, ways=(way,))
    began = ONE_CONTROL + WAIT * (BACK_CHECK + ONE_CONTROL)
    steps = [frozenset(step) for step in way.steps()]
    played = [(h, n) for at, h, n in game.advances if began <= at < began + len(steps)]
    expanded = [h for h, n in played for _ in range(n)]
    assert expanded == steps  # the buttons at every frame are the way's
    runs = 1 + sum(1 for one, two in pairwise(steps) if one != two)
    assert len(played) == runs  # frames in a row with the same buttons in one advance
    assert len(played) < len(steps)
    assert sum(n for _, n in played) == len(steps)


# --- AC 3: two ways, the first for another screen ------------------------------------------------


def test_ac3_the_first_way_fails_its_state_is_loaded_the_second_gets_back(
    searches: list[tuple[int, bytes]], follows: list[Any]
) -> None:
    other, way = way_for(SELECT), way_for(START)
    game = connected(key=START)
    got = back_into_play(game, SIGN, ways=(other, way))
    assert got == WayBack(True, BACK_PATIENCE, way, followed=True)
    assert [(w, f, g) for w, f, g in follows] == [
        (other, BACK_PATIENCE, False),
        (way, BACK_PATIENCE, True),
    ]
    assert searches == []
    # the state from before the first way is loaded: the game's frame and memory as before it
    assert at_wait_end(START) in game.loads
    assert game.states == {}
    assert game.ram[PHASE] == PLAY
    assert game.writes == 0


def test_ac3_neither_way_works_both_put_back_then_the_search_from_the_wait_end(
    searches: list[tuple[int, bytes]], follows: list[Any]
) -> None:
    one, two = way_for(START), way_for(A)
    game = connected(key=SELECT)
    got = back_into_play(game, SIGN, ways=(one, two))
    assert [(w, f, g) for w, f, g in follows] == [
        (one, BACK_PATIENCE, False),
        (two, BACK_PATIENCE, False),
    ]
    end = at_wait_end(SELECT)
    assert game.loads.count(end) >= 2  # each way's state loaded after it
    assert searches == [end]  # from the moment the wait ended: frame and memory
    assert got is not None
    assert (got.back, got.waited, got.followed) == (True, BACK_PATIENCE, False)
    assert got.way is not None
    assert got.way not in (one, two)
    assert [p.button for p in got.way.presses] == [SELECT]
    # the result as with no ways at all
    alone = back_into_play(connected(key=SELECT), SIGN)
    assert alone == got
    assert game.states == {}
    assert game.held == frozenset()
    assert game.writes == 0


# --- AC 4: ways passed over, control back in the wait, refused ways ------------------------------


def test_ac4_a_way_with_no_press_is_passed_over(
    searches: list[tuple[int, bytes]], follows: list[Any]
) -> None:
    none = reach_play(connected(key=None))
    assert not none.presses
    game = connected(key=START)
    got = back_into_play(game, SIGN, ways=(none,))
    assert follows == []
    assert len(searches) == 1
    assert got is not None
    assert got.back
    assert not got.followed
    assert game.states == {}


def test_ac4_control_back_during_the_wait_no_way_is_followed(
    searches: list[tuple[int, bytes]], follows: list[Any]
) -> None:
    game = connected(key=START, back_at=700)
    got = back_into_play(game, SIGN, ways=(way_for(START),))
    assert got == WayBack(True, 900, None, False)
    assert follows == []
    assert searches == []


@pytest.mark.parametrize("bad", ["ways", b"ways", None, 3, [None], ["way"], [(START,)]])
def test_ac4_not_a_playstart_among_ways_is_refused_before_anything(bad: object) -> None:
    game = connected(key=START)
    with pytest.raises(InvalidValueError):
        back_into_play(game, SIGN, ways=bad)  # type: ignore[arg-type]
    assert game.advanced == 0
    assert game.made == 0


def test_ac4_a_bad_way_after_a_good_one_is_refused_before_anything() -> None:
    game = connected(key=START)
    with pytest.raises(InvalidValueError):
        back_into_play(game, SIGN, ways=[way_for(START), "way"])  # type: ignore[list-item]
    assert game.advanced == 0
    assert game.made == 0


# --- AC 5: states and errors ---------------------------------------------------------------------


def test_ac5_an_error_while_a_way_is_followed(
    searches: list[tuple[int, bytes]], follows: list[Any]
) -> None:
    way = way_for(START)
    game = connected(key=START)
    game.fail_after = ONE_CONTROL + WAIT * (BACK_CHECK + ONE_CONTROL) + 2  # in the way's steps
    with pytest.raises(Exception, match="stopped answering"):
        back_into_play(game, SIGN, ways=(way,))
    assert game.states == {}  # the saved state let go
    assert game.held == frozenset()
    assert searches == []
    assert game.writes == 0


def test_ac5_an_error_in_the_control_after_a_way(
    monkeypatch: pytest.MonkeyPatch, searches: list[tuple[int, bytes]]
) -> None:
    way = way_for(START)
    game = connected(key=START)
    game.fail_after = ONE_CONTROL + WAIT * (BACK_CHECK + ONE_CONTROL) + len(way.steps()) + 25
    with pytest.raises(Exception, match="stopped answering"):
        back_into_play(game, SIGN, ways=(way,))
    assert game.states == {}
    assert game.held == frozenset()
    assert game.writes == 0


# --- AC 6: the long play keeps its ways ----------------------------------------------------------

MOVES = [(RIGHT,), (LEFT,)]
TRAP = 1000
FRAMES = 12000


@pytest.fixture
def backs(monkeypatch: pytest.MonkeyPatch) -> list[tuple[tuple[PlayStart, ...], WayBack | None]]:
    """Every way back the long play asks: the ways it handed over, and the result."""
    seen: list[tuple[tuple[PlayStart, ...], WayBack | None]] = []
    back = playing.back_into_play

    def spy(adapter: Any, opposed: Any, **options: Any) -> WayBack | None:
        handed = tuple(options.get("ways", ()))
        got = back(adapter, opposed, **options)
        seen.append((handed, got))
        return got

    monkeypatch.setattr(setbacks, "back_into_play", spy)
    return seen


def forgetting(monkeypatch: pytest.MonkeyPatch) -> None:
    """The remembering switched off: every way back is handed no ways (the search every time)."""
    back = playing.back_into_play

    def forget(adapter: Any, opposed: Any, **options: Any) -> WayBack | None:
        options["ways"] = ()
        return back(adapter, opposed, **options)

    monkeypatch.setattr(setbacks, "back_into_play", forget)


def shape(record: PlayRecord) -> tuple[Any, ...]:
    return (
        tuple((c.frame, c.held, dict(c.memory)) for c in record.checks),
        tuple((s.before, s.after, s.pressed, s.waited) for s in record.stretches),
        record.frames,
        record.alive_least,
        record.not_back,
    )


def long(game: Kept, **options: Any) -> PlayRecord:
    record = long_play(game, SIGN, MOVES, frames=FRAMES, seed=3, **options)
    assert record is not None
    return record


def test_ac6_the_same_press_five_times_one_search_four_followed(
    monkeypatch: pytest.MonkeyPatch,
    backs: list[Any],
    searches: list[Any],
) -> None:
    game = connected(key=None, trap=TRAP)
    record = long(game)
    assert len(record.stretches) == 5
    assert all(s.pressed for s in record.stretches)
    assert len(searches) == 1
    results = [got for _, got in backs]
    assert [got.followed for got in results] == [False, True, True, True, True]
    assert all(got.back for got in results)
    searched = results[0].way
    assert searched is not None
    assert record.ways == (searched,)
    assert all(got.way is searched for got in results[1:])
    # each way back was handed the play's own list as it stood then
    assert [handed for handed, _ in backs] == [(), *[(searched,)] * 4]
    assert not record.not_back
    record.release(game)
    assert game.states == {}
    assert game.writes == 0


def test_ac6_the_checks_and_stretches_as_with_the_remembering_off(
    monkeypatch: pytest.MonkeyPatch, searches: list[Any]
) -> None:
    kept_game = connected(key=None, trap=TRAP)
    kept = long(kept_game)
    assert len(searches) == 1
    forgetting(monkeypatch)
    off_game = connected(key=None, trap=TRAP)
    off = long(off_game)
    assert len(searches) == 1 + 5  # the search every time
    assert len(off.ways) == 5  # each searched way put in front, none ever handed over
    assert shape(kept) == shape(off)
    assert kept_game.advanced < off_game.advanced  # the emulator plays fewer frames
    kept.release(kept_game)
    off.release(off_game)


def test_ac6_two_screens_in_turn_both_kept_the_one_used_last_first(
    backs: list[Any], searches: list[Any]
) -> None:
    game = connected(key=None, trap=TRAP, screens=(START, SELECT))
    record = long(game)
    assert len(record.stretches) == 5  # Start, Select, Start, Select, Start
    assert len(searches) == 2
    results = [got for _, got in backs]
    assert [got.followed for got in results] == [False, False, True, True, True]
    start, select = results[0].way, results[1].way
    assert start is not None
    assert select is not None
    assert [p.button for p in start.presses] == [START]
    assert [p.button for p in select.presses] == [SELECT]
    assert [got.way for got in results[2:]] == [start, select, start]
    assert [handed for handed, _ in backs] == [
        (),
        (start,),
        (select, start),
        (start, select),
        (select, start),
    ]
    assert record.ways == (start, select)  # the one used last first
    record.release(game)


def test_ac6_ways_given_at_the_start_are_followed_and_copied(
    backs: list[Any], searches: list[Any]
) -> None:
    other, way = way_for(SELECT), way_for(START)
    given = [other, way]
    game = connected(key=None, trap=TRAP)
    record = long(game, ways=given)
    assert searches == []
    assert all(got.followed and got.way is way for _, got in backs)
    assert len(backs) == 5
    assert given == [other, way]  # not changed
    assert given[0] is other
    assert given[1] is way
    assert record.ways == (way, other)
    assert record.ways[0] is way
    record.release(game)


@pytest.mark.parametrize("bad", ["ways", None, [None], [(START,)]])
def test_ac6_long_play_refuses_ways_not_playstarts_before_anything(bad: object) -> None:
    game = connected(key=None, trap=TRAP)
    with pytest.raises(InvalidValueError):
        long_play(game, SIGN, MOVES, frames=FRAMES, ways=bad)  # type: ignore[arg-type]
    assert game.advanced == 0
    assert game.made == 0


def test_ac6_a_way_that_didnt_get_back_isnt_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    """A way back that isn't back stops the play; its way is not put in the record's ways."""
    game = connected(key=None, trap=TRAP)
    back = playing.back_into_play

    def away(adapter: Any, opposed: Any, **options: Any) -> WayBack | None:
        got = back(adapter, opposed, **options)
        assert got is not None
        return WayBack(False, got.waited, got.way, got.followed)

    monkeypatch.setattr(setbacks, "back_into_play", away)
    record = long(game, ways=[way_for(SELECT)])
    assert record.not_back
    assert [p.button for p in record.ways[0].presses] == [SELECT]
    assert len(record.ways) == 1
    record.release(game)


def test_ac6_the_record_built_by_hand_keeps_no_ways() -> None:
    assert PlayRecord((), (), 0, 1, False).ways == ()


# --- AC 7: the log lines ------------------------------------------------------------------------


def back_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("Back into play")]


def test_ac7_the_log_lines_of_both_kinds(caplog: pytest.LogCaptureFixture) -> None:
    way, other = way_for(START), way_for(SELECT)
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer")
    back_into_play(connected(key=START), SIGN, ways=(other, way))
    back_into_play(connected(key=A), SIGN, ways=(other, way))
    frames = len(way.steps())
    assert back_lines(caplog) == [
        "Back into play: after 1800 frames of nothing followed a way kept from before "
        f"(1 button(s), {frames} frames): control is back",
        "Back into play: after 1800 frames of nothing the way-in search pressed 1 button(s): "
        "control is back",
    ]


# --- AC 8: the practice game, the lab's own way in ---------------------------------------------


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


def test_ac8_the_practice_game_as_with_the_remembering_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kept_game, kept = practice_play(5)
    forgetting(monkeypatch)
    off_game, off = practice_play(5)
    assert kept.stretches
    assert kept.checks == off.checks
    assert [(s.before, s.after, s.pressed, s.waited) for s in kept.stretches] == [
        (s.before, s.after, s.pressed, s.waited) for s in off.stretches
    ]
    assert (kept.frames, kept.alive_least, kept.not_back) == (
        off.frames,
        off.alive_least,
        off.not_back,
    )
    kept.release(kept_game)
    off.release(off_game)
    assert kept_game.write_log.is_clean


def test_the_constants_the_counts_by_hand_rest_on() -> None:
    assert (BACK_CHECK, BACK_PATIENCE, PLAY_FRAMES) == (300, 1800, 20)
    assert (LONG_CHECK, LONG_LOST) == (100, 12)
