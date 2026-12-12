"""T-753d AC 1 to 5: ``find_clean_line`` looks ahead with save states for a line of play from the
starting point to the level value's rise with no setback, with no cheat on and nothing written.

Every game here is the tests' own (``Course``): a setback value (RAM 0, from 5), a level value
(RAM 1, from 1), hazards at given frames that cost the setback value one unless A is held as
they pass (at once, or ``delay`` frames later), a wall after which the value falls every frame,
and the level value's rise at a given frame. Nothing in them is any real game's.
"""

from __future__ import annotations

import random
import types
from collections.abc import Callable
from typing import Any

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.cheats import CheatsOnError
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
from ai_goblin_gamer.player import CleanLine, clean_run, find_clean_line
from ai_goblin_gamer.player.clean_run import (
    CLEAN_BUDGET,
    CLEAN_KEEP,
    CLEAN_LOOK,
    CLEAN_MOVE,
    CLEAN_PICK,
    CLEAN_ROLLS,
    CLEAN_STEP,
    CLEAN_TRIES,
    sight,
)

GAME = GameId("TEST", "crc32", "0753d0d0")
VALUE, LEVEL = 0, 1
A, B, R = Button("A"), Button("B"), Button("Right")
MOVES = [(A,), (B,), (R,)]
SETBACK = {"region": "RAM", "address": VALUE, "size": 1, "order": "little"}
LEVEL_PLACE = {"region": "RAM", "address": LEVEL, "size": 1, "order": "little"}
WIDE, HIGH = 22, 16


class Course(EmulatorAdapter):
    """The tests' own game (see the module's docstring). ``screen`` gives the grey of the whole
    screen: by default it moves on every step's length of frames; ``"move"`` makes it the last
    held move's own grey (R 0, A 100, B 200)."""

    def __init__(
        self,
        *,
        hazards: dict[int, int] | None = None,
        rise: int = 600,
        wall: int | None = None,
        screen: str = "frame",
        caps: frozenset[Capability] = frozenset(Capability),
        size: tuple[int, int] = (WIDE, HIGH),
    ) -> None:
        super().__init__()
        self.hazards = {300: 0} if hazards is None else hazards
        self.rise, self.wall, self.screen_mode, self.caps, self.size = (
            rise,
            wall,
            screen,
            caps,
            size,
        )
        self.ram = bytearray(16)
        self.ram[VALUE], self.ram[LEVEL] = 5, 1
        self.frame = 0
        self.doom: list[int] = []  # the frames a fall is due at
        self.held: frozenset[Button] = frozenset()
        self.last: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int, tuple[int, ...], frozenset[Button]]] = {}
        self.live: set[str] = set()
        self.made = 0
        self.log: list[tuple[Any, ...]] = []
        self.writes = 0
        self.fail: dict[str, int] = {}  # a request and the call of it that fails
        self.calls: dict[str, int] = {}

    def _count(self, name: str) -> None:
        self.calls[name] = self.calls.get(name, 0) + 1
        if self.fail.get(name) == self.calls[name]:
            raise AdapterError(f"{name} failed (the test's own)")

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            self.caps,
            (MemoryRegion("RAM", 16, writable=True), MemoryRegion("CART", 8, writable=False)),
            (A, B, R),
        )

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        self._count("advance")
        self.log.append(("advance", count))
        for _ in range(count):
            self.frame += 1
            if self.frame in self.hazards and A not in self.held:
                self.doom.append(self.frame + self.hazards[self.frame])
            while self.frame in self.doom:
                self.doom.remove(self.frame)
                self.ram[VALUE] = max(self.ram[VALUE] - 1, 0)
            if self.wall is not None and self.frame >= self.wall:
                self.ram[VALUE] = max(self.ram[VALUE] - 1, 0)
            if self.frame == self.rise:
                self.ram[LEVEL] += 1

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        self._count("read")
        if region == "CART":
            return bytes(length)
        return bytes(self.ram[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.writes += 1
        self.ram[address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        self._count("screen")
        if self.screen_mode == "move":
            grey = 100 if A in self.last else 200 if B in self.last else 0
        else:
            grey = (self.frame // CLEAN_STEP * 40) % 256
        width, height = self.size
        return ScreenImage(width, height, bytes([grey]) * (width * height * 3))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self._count("buttons")
        self.log.append(("buttons", tuple(sorted(b.name for b in pressed))))
        self.held = pressed
        if pressed:
            self.last = pressed

    def _do_save_state(self) -> StateHandle:
        self._count("save")
        handle = StateHandle(f"c{self.made}")
        self.made += 1
        self.states[handle.id] = (bytes(self.ram), self.frame, tuple(self.doom), self.last)
        self.live.add(handle.id)
        self.log.append(("save", handle.id))
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        self._count("load")
        self.log.append(("load", handle.id))
        ram, self.frame, doom, self.last = self.states[handle.id]
        self.ram[:] = ram
        self.doom = list(doom)

    def _do_release_state(self, handle: StateHandle) -> None:
        self.log.append(("release", handle.id))
        self.live.discard(handle.id)  # a failed release is forgotten all the same, as the lab does
        self._count("release")

    def _do_power_on(self) -> None:
        pass


def course(**kwargs: Any) -> tuple[Course, StateHandle]:
    game = Course(**kwargs)
    game.connect()
    game.take_over()  # the test stands in for the user: the game is handed over at frame 0
    start = game.save_state()
    game.log.clear()
    return game, start


def play_line(game: Course, start: StateHandle, inputs: tuple[tuple[str, ...], ...]) -> list[int]:
    """The test plays the line's inputs itself from the start, one frame at a time, with no
    state loaded after the start: the setback value after every frame."""
    named = {b.name: b for b in (A, B, R)}
    game.load_state(start)
    values = []
    for step in inputs:
        game.set_buttons([named[n] for n in step])
        game.advance_frames(1)
        values.append(game.ram[VALUE])
    game.set_buttons(())
    return values


def at_start(game: Course, start: StateHandle) -> None:
    """No state left but ``start``, the game at ``start``, no button held."""
    assert game.live == {start.id}
    assert game.frame == 0
    assert game.ram[VALUE] == 5
    assert game.ram[LEVEL] == 1
    assert game.doom == []
    assert game.held == frozenset()
    assert game.log[-1] == ("buttons", ())


# --- AC 1: a line is found, and played from the start it reaches the rise with no setback ------


def test_ac1_a_line_is_found_and_reaches_the_rise_with_no_setback() -> None:
    game, start = course()
    line = find_clean_line(game, MOVES, SETBACK, LEVEL_PLACE, start=start)
    assert isinstance(line, CleanLine)
    assert line.found is True
    assert len(line.inputs) == 7 * CLEAN_STEP  # the rise at frame 600 is in the 7th step
    assert len(line.inputs) % CLEAN_STEP == 0
    assert all(step in (("A",), ("B",), ("Right",)) for step in line.inputs)
    for frame in range(0, len(line.inputs), CLEAN_MOVE):  # each move held CLEAN_MOVE frames
        assert len(set(line.inputs[frame : frame + CLEAN_MOVE])) == 1
    assert line.inputs[299] == ("A",)  # A held as the hazard at frame 300 passed
    assert line.furthest == len(line.inputs)
    assert line.level_before == 1
    assert line.level_after == 2
    assert line.played >= len(line.inputs)
    assert line.played % CLEAN_STEP == 0  # tried steps and looks are whole numbers of steps
    assert line.backs >= 0
    values = play_line(game, start, line.inputs)
    assert min(values) == 5  # the setback value never lower, at any frame
    assert game.ram[LEVEL] == 2
    assert game.frame == len(line.inputs)
    game.load_state(start)
    play_line(game, start, line.inputs[: len(line.inputs) - CLEAN_STEP])
    assert game.ram[LEVEL] == 1  # not risen before the line's last step


def test_ac1_the_record_of_a_line_found_and_one_not_found() -> None:
    game, start = course()
    found = find_clean_line(game, MOVES, SETBACK, LEVEL_PLACE, start=start, seed=3)
    again, start_again = course()
    same = find_clean_line(again, MOVES, SETBACK, LEVEL_PLACE, start=start_again, seed=3)
    assert same == found  # the same seed, the same line
    blocked, start_b = course(wall=500)
    none = find_clean_line(blocked, MOVES, SETBACK, LEVEL_PLACE, start=start_b, budget=20_000)
    assert none.found is False
    assert none.inputs == ()
    assert none.level_before == 1
    assert none.level_after == 1
    assert none.furthest == 3 * CLEAN_STEP  # a step at 384 is looked past into the wall
    assert none.backs >= 1


def test_ac1_places_read_as_the_referee_reads_them() -> None:
    """Size and order: two bytes little-endian (value 5, level 1: 0x0105) and big-endian."""
    game, start = course()
    wide_level = {"region": "RAM", "address": 0, "size": 2}  # 0x0105, rises when RAM 1 does
    line = find_clean_line(game, MOVES, SETBACK, wide_level, start=start)
    assert (line.level_before, line.level_after) == (0x0105, 0x0205)
    game, start = course()
    big = {"region": "RAM", "address": 0, "size": 2, "order": "big"}  # 0x0501
    line = find_clean_line(game, MOVES, SETBACK, big, start=start)
    assert (line.level_before, line.level_after) == (0x0501, 0x0502)


# --- AC 2: a fallen step is never kept; a step every look loses the value after is not kept ---


def test_ac2_a_step_the_value_fell_across_is_never_in_the_line() -> None:
    game, start = course(hazards={150: 0, 300: 0, 450: 0})
    line = find_clean_line(game, MOVES, SETBACK, LEVEL_PLACE, start=start)
    assert line.found
    assert [line.inputs[f - 1] for f in (150, 300, 450)] == [("A",)] * 3
    assert min(play_line(game, start, line.inputs)) == 5


def test_ac2_a_step_that_passes_but_every_look_after_it_loses_the_value_is_not_kept() -> None:
    """The fall comes 100 frames after the mistake at frame 300: a step ending at frame 384
    without A held at 300 passes the step's own check, and every look past it sees the fall."""
    game, start = course(hazards={300: 100})
    doomed: list[str] = []
    saves = game._do_save_state

    def save() -> StateHandle:
        handle = saves()
        if game.doom:  # saved after the mistake, before the fall
            assert game.ram[VALUE] == 5
            doomed.append(handle.id)
        return handle

    game._do_save_state = save  # type: ignore[method-assign]
    line = find_clean_line(game, MOVES, SETBACK, LEVEL_PLACE, start=start)
    assert line.found
    assert doomed  # such steps passed their own check and were looked past
    released = {entry[1] for entry in game.log if entry[0] == "release"}
    assert set(doomed) <= released  # and none was kept
    assert line.inputs[299] == ("A",)  # the line avoids the mistake
    assert min(play_line(game, start, line.inputs)) == 5


# --- AC 3: the draws, the picks, the tries, the least-seen sight, going back -------------------


class Spy(random.Random):
    """``random.Random`` with every draw written into the game's log, in order."""

    def __init__(self, seed: int, log: list[tuple[Any, ...]]) -> None:
        super().__init__(seed)
        self.into = log

    def random(self) -> float:
        drawn = super().random()
        self.into.append(("random", drawn))
        return drawn

    def getrandbits(self, k: int) -> int:  # so ``choice`` draws as ``random.Random``'s does
        return super().getrandbits(k)

    def choice(self, seq: Any) -> Any:
        drawn = super().choice(seq)
        self.into.append(("choice", tuple(b.name for b in drawn)))
        return drawn


def spied(monkeypatch: pytest.MonkeyPatch, game: Course) -> list[int]:
    seeds: list[int] = []

    def make(seed: int) -> Spy:
        seeds.append(seed)
        return Spy(seed, game.log)

    monkeypatch.setattr(clean_run, "random", types.SimpleNamespace(Random=make))
    return seeds


def segments(log: list[tuple[Any, ...]]) -> list[tuple[str, list[tuple[Any, ...]]]]:
    """The log cut at each state load: (the state loaded, what followed until the next)."""
    cut: list[tuple[str, list[tuple[Any, ...]]]] = []
    for entry in log:
        if entry[0] == "load":
            cut.append((entry[1], []))
        elif cut:
            cut[-1][1].append(entry)
    return cut


def advances(entries: list[tuple[Any, ...]]) -> int:
    return sum(1 for e in entries if e[0] == "advance")


@pytest.mark.parametrize("seed", [0, 7])
def test_ac3_the_draws_in_the_references_order(monkeypatch: pytest.MonkeyPatch, seed: int) -> None:
    game, start = course(hazards={150: 100, 300: 0})
    seeds = spied(monkeypatch, game)
    line = find_clean_line(game, MOVES, SETBACK, LEVEL_PLACE, start=start, seed=seed)
    assert seeds == [seed]  # one generator, from the seed
    drawn = [e for e in game.log if e[0] in ("random", "choice")]
    fresh = random.Random(seed)  # the same draws in the same order from a fresh generator
    for kind, value in drawn:
        if kind == "random":
            assert fresh.random() == value
        else:
            assert tuple(b.name for b in fresh.choice(MOVES)) == value
    move = ("A",)  # the move before the first is the first of the lab's moves
    steps = looks = 0
    for _, entries in segments(game.log):
        moves_here = advances(entries)
        if moves_here == CLEAN_STEP // CLEAN_MOVE:  # a tried step: keep-or-draw before each move
            steps += 1
            it = iter(entries)
            for _ in range(CLEAN_STEP // CLEAN_MOVE):
                kind, number = next(it)
                assert kind == "random"
                entry = next(it)
                if number >= CLEAN_KEEP:
                    assert entry[0] == "choice"
                    move = entry[1]
                    entry = next(it)
                assert entry == ("buttons", tuple(sorted(move)))
                assert next(it) == ("advance", CLEAN_MOVE)
        elif moves_here == CLEAN_LOOK // CLEAN_MOVE:  # a look: a fresh draw before each move
            looks += 1
            it = iter(entries)
            for _ in range(CLEAN_LOOK // CLEAN_MOVE):
                kind, chosen = next(it)
                assert kind == "choice"
                assert next(it) == ("buttons", tuple(sorted(chosen)))
                assert next(it) == ("advance", CLEAN_MOVE)
        else:
            assert moves_here == 0  # a load to take a sight: no draw
            assert not [e for e in entries if e[0] in ("random", "choice")]
    assert steps * CLEAN_STEP + looks * CLEAN_LOOK == line.played
    assert sum(1 for e in drawn if e[0] == "random") == steps * (CLEAN_STEP // CLEAN_MOVE)


def test_ac3_at_most_pick_at_a_time_and_tries_from_one_moment() -> None:
    game, start = course(wall=500)
    line = find_clean_line(game, MOVES, SETBACK, LEVEL_PLACE, start=start, budget=60_000)
    assert not line.found
    tried: dict[str, int] = {}
    in_a_row = most_in_a_row = 0
    for state, entries in segments(game.log):
        if advances(entries) == CLEAN_STEP // CLEAN_MOVE:
            tried[state] = tried.get(state, 0) + 1
            in_a_row += 1
            most_in_a_row = max(most_in_a_row, in_a_row)
        if any(e[0] == "save" for e in entries) and not any(e[0] == "release" for e in entries):
            in_a_row = 0  # a step was kept
    assert all(n <= CLEAN_TRIES for s, n in tried.items() if s != start.id)
    assert max(n for s, n in tried.items() if s != start.id) == CLEAN_TRIES
    assert most_in_a_row >= CLEAN_PICK
    assert line.backs >= 1  # moments with no step standing sent the line back
    # every step taken back had its tries used up (the last ones may not be taken back yet)
    assert line.backs <= sum(1 for s, n in tried.items() if s != start.id and n == CLEAN_TRIES)


def test_ac3_at_the_start_the_count_begins_again() -> None:
    """A wall at frame 150: no step from the start stands (every look runs into it), so the
    start's tries are used up again and again and the line never goes back past it."""
    game, start = course(wall=150)
    line = find_clean_line(game, MOVES, SETBACK, LEVEL_PLACE, start=start, budget=30_000)
    tried = [s for s, e in segments(game.log) if advances(e) == CLEAN_STEP // CLEAN_MOVE]
    assert set(tried) == {start.id}
    assert len(tried) > 2 * CLEAN_TRIES
    assert (line.found, line.backs, line.furthest) == (False, 0, 0)
    assert line.played >= 30_000


def test_ac3_pick_steps_tried_at_a_time_when_every_step_stands() -> None:
    game, start = course(hazards={}, rise=10 * CLEAN_STEP)
    line = find_clean_line(game, MOVES, SETBACK, LEVEL_PLACE, start=start)
    tried = sum(1 for _, e in segments(game.log) if advances(e) == CLEAN_STEP // CLEAN_MOVE)
    looks = sum(1 for _, e in segments(game.log) if advances(e) == CLEAN_LOOK // CLEAN_MOVE)
    assert line.found
    assert len(line.inputs) == 10 * CLEAN_STEP
    assert tried == 9 * CLEAN_PICK + 1  # the step the level rose in is kept at once
    assert looks == 9 * CLEAN_PICK  # each stood at its first look
    assert line.played == tried * CLEAN_STEP + looks * CLEAN_LOOK
    assert line.backs == 0


def test_ac3_of_the_steps_that_stand_the_least_seen_sight_is_kept_the_first_on_a_tie() -> None:
    """The screen is the last held move's own grey. In each round the test works out from the
    tried steps which one should be kept, and the line's steps are those."""
    game, start = course(hazards={}, rise=12 * CLEAN_STEP, screen="move")
    line = find_clean_line(game, MOVES, SETBACK, LEVEL_PLACE, start=start, seed=5)
    tried = [
        [e[1] for e in entries if e[0] == "buttons"][: CLEAN_STEP // CLEAN_MOVE]
        for _, entries in segments(game.log)
        if advances(entries) == CLEAN_STEP // CLEAN_MOVE
    ]
    counts: dict[str, int] = {}
    expected = []
    for round_ in range(11):
        picks = tried[round_ * CLEAN_PICK : (round_ + 1) * CLEAN_PICK]
        seen = [counts.get(step[-1][0], 0) for step in picks]
        best = seen.index(min(seen))  # the first of the least seen
        counts[picks[best][-1][0]] = counts.get(picks[best][-1][0], 0) + 1
        expected.append(picks[best])
    kept = [
        [line.inputs[s * CLEAN_STEP + m * CLEAN_MOVE] for m in range(CLEAN_STEP // CLEAN_MOVE)]
        for s in range(11)
    ]
    assert kept == expected
    assert len({tuple(k[-1]) for k in kept[:3]}) == 3  # each sight kept once before any twice


def test_ac3_the_sight_as_the_reference_shrinks_a_screen() -> None:
    game = Course(size=(23, 17))
    game.connect()
    pixels = bytearray(23 * 17 * 3)
    for y in range(17):
        for x in range(23):
            pixels[(y * 23 + x) * 3 : (y * 23 + x) * 3 + 3] = bytes([x * 11, y * 15, 64])
    game._do_screen = lambda: ScreenImage(23, 17, bytes(pixels))  # type: ignore[method-assign]
    seen = sight(game)
    assert len(seen) == 88
    # the block in row r, column c covers pixels y 2r..2r+1, x 2c..2c+1 (the rest cut off)
    for r in range(8):
        for c in range(11):
            greys = [
                (x * 11 + y * 15 + 64) / 3 for y in (2 * r, 2 * r + 1) for x in (2 * c, 2 * c + 1)
            ]
            assert seen[r * 11 + c] == int(sum(greys) / 4 // 32)
    small = Course(size=(10, 10))
    small.connect()
    assert sight(small) == bytes(88)  # narrower than 11: nothing in any block


# --- AC 4: the budget --------------------------------------------------------------------------


def test_ac4_the_search_stops_when_the_frames_tried_reach_the_budget() -> None:
    round_most = CLEAN_PICK * (CLEAN_STEP + CLEAN_ROLLS * CLEAN_LOOK)
    for budget in (1, 5_000, 30_000):
        game, start = course(wall=500)
        line = find_clean_line(game, MOVES, SETBACK, LEVEL_PLACE, start=start, budget=budget)
        assert not line.found
        assert budget <= line.played < budget + round_most
        assert line.furthest <= 3 * CLEAN_STEP
        at_start(game, start)
    game, start = course(wall=500)
    line = find_clean_line(game, MOVES, SETBACK, LEVEL_PLACE, start=start, budget=30_000)
    assert line.furthest == 3 * CLEAN_STEP  # the furthest frame said
    game, start = course()
    assert find_clean_line(game, MOVES, SETBACK, LEVEL_PLACE, start=start, budget=1).played > 0


def test_ac4_the_default_budget() -> None:
    assert CLEAN_BUDGET == 1_500_000
    assert (CLEAN_STEP, CLEAN_MOVE, CLEAN_LOOK, CLEAN_ROLLS) == (96, 8, 192, 2)
    assert (CLEAN_PICK, CLEAN_TRIES, CLEAN_KEEP) == (4, 12, 0.75)


def test_ac4_progress_every_fifty_kept_steps() -> None:
    told: list[str] = []
    game, start = course(hazards={}, rise=120 * CLEAN_STEP)
    line = find_clean_line(game, MOVES, SETBACK, LEVEL_PLACE, start=start, progress=told.append)
    assert line.found
    per_step = CLEAN_PICK * (CLEAN_STEP + CLEAN_LOOK)  # four tried, each stood at its first look
    assert told == [
        f"a line of 4,800 frames so far, {50 * per_step:,} frames tried",
        f"a line of 9,600 frames so far, {100 * per_step:,} frames tried",
    ]
    assert told[0] == "a line of 4,800 frames so far, 57,600 frames tried"


# --- AC 5: nothing written, no cheat, and the game put back --------------------------------------


def test_ac5_it_writes_nothing() -> None:
    game, start = course(hazards={150: 100, 300: 0})
    before = len(game.write_log)
    line = find_clean_line(game, MOVES, SETBACK, LEVEL_PLACE, start=start)
    assert line.found
    assert len(game.write_log) == before
    assert game.writes == 0
    assert game.history.clean
    at_start(game, start)


def test_ac5_a_cheat_on_is_refused_before_anything_is_played() -> None:
    game, start = course()
    game.add_frame_hook(lambda: None)
    with pytest.raises(CheatsOnError, match="a cheat is on"):
        find_clean_line(game, MOVES, SETBACK, LEVEL_PLACE, start=start)
    assert game.log == []
    assert game.live == {start.id}


def test_ac5_a_start_with_a_write_on_the_way_is_refused() -> None:
    game, _ = course()
    game.write_memory("RAM", 5, b"\x01", source="the test")
    written = game.save_state()
    game.log.clear()
    with pytest.raises(InvalidValueError, match="written on the way"):
        find_clean_line(game, MOVES, SETBACK, LEVEL_PLACE, start=written)
    assert game.log == []


@pytest.mark.parametrize(
    ("request_", "call"),
    [
        ("advance", 1),
        ("advance", 40),
        ("load", 1),
        ("load", 9),
        ("save", 3),
        ("release", 2),
        ("screen", 2),
        ("read", 4),
        ("buttons", 30),
    ],
)
def test_ac5_on_an_error_no_state_is_left_and_the_game_is_at_start(
    request_: str, call: int
) -> None:
    game, start = course(hazards={150: 100, 300: 0})
    game.calls.clear()
    game.fail[request_] = call
    with pytest.raises(AdapterError, match=f"{request_} failed"):
        find_clean_line(game, MOVES, SETBACK, LEVEL_PLACE, start=start)
    at_start(game, start)


def test_ac5_an_error_from_progress_is_raised_with_everything_put_back() -> None:
    game, start = course(hazards={}, rise=120 * CLEAN_STEP)

    def told(_text: str) -> None:
        raise RuntimeError("told")

    with pytest.raises(RuntimeError, match="told"):
        find_clean_line(game, MOVES, SETBACK, LEVEL_PLACE, start=start, progress=told)
    at_start(game, start)


def test_ac5_after_a_line_found_only_start_is_left() -> None:
    game, start = course()
    find_clean_line(game, MOVES, SETBACK, LEVEL_PLACE, start=start)
    at_start(game, start)
    made = {e[1] for e in game.log if e[0] == "save"}
    gone = {e[1] for e in game.log if e[0] == "release"}
    assert made == gone  # every state it made let go
    assert game.log[-2:] == [("load", start.id), ("buttons", ())]


# --- arguments ---------------------------------------------------------------------------------

BAD: list[tuple[str, Callable[[Course, StateHandle], dict[str, Any]]]] = [
    ("moves empty", lambda g, s: {"moves": []}),
    ("moves text", lambda g, s: {"moves": "A"}),
    ("a move not buttons", lambda g, s: {"moves": [("A",)]}),
    ("a button the emulator lacks", lambda g, s: {"moves": [(Button("Z"),)]}),
    ("setback not a place", lambda g, s: {"setback": ("RAM", 0)}),
    ("setback region not text", lambda g, s: {"setback": {"region": 1, "address": 0}}),
    ("setback region unknown", lambda g, s: {"setback": {"region": "WRAM", "address": 0}}),
    ("setback address missing", lambda g, s: {"setback": {"region": "RAM"}}),
    ("setback address a bool", lambda g, s: {"setback": {"region": "RAM", "address": True}}),
    ("setback address negative", lambda g, s: {"setback": {"region": "RAM", "address": -1}}),
    ("setback past the end", lambda g, s: {"setback": {"region": "RAM", "address": 16}}),
    ("level size 0", lambda g, s: {"level": {"region": "RAM", "address": 1, "size": 0}}),
    ("level size past", lambda g, s: {"level": {"region": "RAM", "address": 15, "size": 2}}),
    ("budget 0", lambda g, s: {"budget": 0}),
    ("budget a bool", lambda g, s: {"budget": True}),
    ("budget text", lambda g, s: {"budget": "9"}),
    ("seed a float", lambda g, s: {"seed": 1.5}),
    ("progress not a function", lambda g, s: {"progress": "told"}),
    ("start not a state", lambda g, s: {"start": "c0"}),
    ("start unknown", lambda g, s: {"start": StateHandle("nowhere")}),
]


@pytest.mark.parametrize(("what", "change"), BAD, ids=[b[0] for b in BAD])
def test_bad_arguments_are_refused_before_anything_is_played(
    what: str, change: Callable[[Course, StateHandle], dict[str, Any]]
) -> None:
    game, start = course()
    arguments: dict[str, Any] = {
        "moves": MOVES,
        "setback": SETBACK,
        "level": LEVEL_PLACE,
        "start": start,
    }
    arguments.update(change(game, start))
    with pytest.raises(InvalidValueError):
        find_clean_line(
            game,
            arguments.pop("moves"),
            arguments.pop("setback"),
            arguments.pop("level"),
            **arguments,
        )
    assert game.log == []
    assert game.live == {start.id}


@pytest.mark.parametrize("missing", [Capability.SCREEN, Capability.SAVE_STATES])
def test_an_emulator_without_screens_or_save_states_is_refused(missing: Capability) -> None:
    game = Course(caps=frozenset(c for c in Capability if c is not missing))
    game.connect()
    game.take_over()
    start = StateHandle("c0")
    if missing is not Capability.SAVE_STATES:
        start = game.save_state()
    game.log.clear()
    with pytest.raises(Exception, match=missing.value):
        find_clean_line(game, MOVES, SETBACK, LEVEL_PLACE, start=start)
    assert game.log == []
