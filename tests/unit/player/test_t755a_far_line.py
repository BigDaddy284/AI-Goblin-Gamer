"""T-755a AC 1 to 5: ``find_clean_line`` with no level value looks ahead with save states for the
longest line of play with no setback it can find in its budget, holding the states of at most
``held_most`` steps behind the line's end.

The game is ``test_t753d_clean_line``'s own (``Course``: a setback value at RAM 0 from 5, a level
value at RAM 1, hazards, a wall), with each state also keeping the inputs played on the way to
it, so the test can tell which line a state ends. Nothing in it is any real game's.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

from ai_goblin_gamer.adapters import StateHandle
from ai_goblin_gamer.cheats import CheatsOnError
from ai_goblin_gamer.core import AdapterError, InvalidValueError
from ai_goblin_gamer.player import find_clean_line
from ai_goblin_gamer.player.clean_run import (
    CLEAN_HELD,
    CLEAN_LOOK,
    CLEAN_MOVE,
    CLEAN_PICK,
    CLEAN_ROLLS,
    CLEAN_STEP,
)


def _sibling() -> Any:
    """The game of ``test_t753d_clean_line``, loaded from beside this file (the tests are not a
    package)."""
    path = Path(__file__).with_name("test_t753d_clean_line.py")
    spec = importlib.util.spec_from_file_location("t753d_clean_line_game_t755a", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_GAME = _sibling()
Course, MOVES, SETBACK, LEVEL_PLACE, VALUE, LEVEL = (
    _GAME.Course,
    _GAME.MOVES,
    _GAME.SETBACK,
    _GAME.LEVEL_PLACE,
    _GAME.VALUE,
    _GAME.LEVEL,
)
play_line, at_start = _GAME.play_line, _GAME.at_start
STEP_MOVES = CLEAN_STEP // CLEAN_MOVE  # the moves of one tried step (a look has twice as many)
DOOM = {1000: 700}  # A not held at frame 1,000 costs the value one at frame 1,700
TRAPS = {frame: 200 for frame in range(150, 40_000, 300)}  # hazards whose cost comes 200 frames on


class Traced(Course):  # type: ignore[misc,valid-type]
    """The course, each state also keeping the inputs played from frame 0 to it, and every read
    of memory logged by address."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.played: list[tuple[str, ...]] = []
        self.kept: dict[str, list[tuple[str, ...]]] = {}
        self.reads: list[int] = []
        self.live_at_start: set[str] = set()

    def _do_advance_frames(self, count: int) -> None:
        held = tuple(sorted(b.name for b in self.held))
        super()._do_advance_frames(count)
        self.played.extend([held] * count)

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        self.reads.append(address)
        return bytes(super()._do_read_memory(region, address, length))

    def _do_save_state(self) -> StateHandle:
        handle: StateHandle = super()._do_save_state()
        self.kept[handle.id] = list(self.played)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        super()._do_load_state(handle)
        self.played = list(self.kept[handle.id])


def traced(**kwargs: Any) -> tuple[Traced, StateHandle]:
    game = Traced(**kwargs)
    game.connect()
    game.take_over()
    start = game.save_state()
    game.live_at_start = set(game.live)
    game.log.clear()
    game.reads.clear()
    return game, start


def far(game: Traced, start: StateHandle, **kwargs: Any) -> Any:
    return find_clean_line(game, MOVES, SETBACK, None, start=start, **kwargs)


def bases(game: Traced) -> list[tuple[int, str, set[str]]]:
    """Each moment a step was tried from (a state loaded, then one step's moves played; a look
    plays twice as many): its place in the log, the state, and the states live just before."""
    found = []
    live: set[str] = set(game.live_at_start)
    log = game.log
    for i, entry in enumerate(log):
        if entry[0] == "load":
            moves = 0
            for after in log[i + 1 :]:
                if after[0] == "advance":
                    moves += 1
                elif after[0] != "buttons":
                    break
            if moves == STEP_MOVES:
                found.append((i, entry[1], set(live)))
        elif entry[0] == "save":
            live.add(entry[1])
        elif entry[0] == "release":
            live.discard(entry[1])
    return found


def depth(game: Traced, state: str) -> int:
    return len(game.kept[state]) // CLEAN_STEP


def end_line(game: Traced, start: StateHandle) -> int:
    """The steps of the line at the search's end: the states it let go last, in the order made
    (a step tried and let go just before them was made after them all)."""
    log = game.log
    assert log[-2:] == [("load", start.id), ("buttons", ())]
    last: list[int] = []
    for entry in reversed(log[:-2]):
        if entry[0] != "release":
            break
        last.insert(0, int(entry[1][1:]))
    while len(last) > 1 and last[0] > last[1]:
        last.pop(0)
    return max((depth(game, f"c{n}") for n in last), default=0)


# --- AC 1: a line with no setback, to the budget, nothing written, everything put back ---------


def test_ac1_a_line_is_found_that_never_lowers_the_setback_value() -> None:
    game, start = traced(hazards={150: 100, 300: 0})
    before = len(game.write_log)
    line = far(game, start, budget=20_000)
    assert line.found is True
    assert line.played >= 20_000
    assert line.level_before == 0
    assert line.level_after == 0
    assert len(line.inputs) >= CLEAN_STEP
    assert len(line.inputs) % CLEAN_STEP == 0
    assert line.furthest == len(line.inputs)
    assert line.inputs[299] == ("A",)  # A held as the hazard at frame 300 passed
    assert len(game.write_log) == before
    assert game.writes == 0
    at_start(game, start)
    values = play_line(game, start, line.inputs)
    assert min(values) == 5  # played from the start with nothing loaded, never lower


def test_ac1_no_level_value_is_read_and_the_search_goes_on_past_the_rise() -> None:
    game, start = traced(hazards={}, rise=3 * CLEAN_STEP)
    line = far(game, start, budget=30_000)
    assert LEVEL not in game.reads  # only the setback value is read
    assert set(game.reads) == {VALUE}
    assert line.played >= 30_000  # a rise of the level value does not stop it
    assert len(line.inputs) > 3 * CLEAN_STEP
    assert (line.level_before, line.level_after) == (0, 0)


@pytest.mark.parametrize("budget", [1, 5_000, 40_000])
def test_ac1_the_search_goes_on_until_the_budget(budget: int) -> None:
    round_most = CLEAN_PICK * (CLEAN_STEP + CLEAN_ROLLS * CLEAN_LOOK)
    game, start = traced(hazards={})
    line = far(game, start, budget=budget)
    assert budget <= line.played < budget + round_most
    assert line.found
    at_start(game, start)


def test_ac1_with_no_step_kept_nothing_is_found() -> None:
    game, start = traced(wall=1)  # the value falls from the first frame: no step stands
    line = far(game, start, budget=5_000)
    assert line.found is False
    assert line.inputs == ()
    assert line.furthest == 0
    assert line.played >= 5_000
    at_start(game, start)


def test_ac1_a_cheat_on_is_refused_before_anything_is_played() -> None:
    game, start = traced()
    game.add_frame_hook(lambda: None)
    with pytest.raises(CheatsOnError, match="a cheat is on"):
        far(game, start)
    assert game.log == []
    assert game.live == {start.id}


@pytest.mark.parametrize(("request_", "call"), [("save", 5), ("load", 40), ("release", 30)])
def test_ac1_on_an_error_every_state_is_let_go_and_the_game_is_at_start(
    request_: str, call: int
) -> None:
    game, start = traced(hazards=TRAPS)
    game.calls.clear()
    game.fail[request_] = call
    with pytest.raises(AdapterError, match=f"{request_} failed"):
        far(game, start, held_most=3)
    at_start(game, start)


def test_ac1_after_the_search_only_start_is_left() -> None:
    game, start = traced(hazards=TRAPS)
    far(game, start, budget=30_000, held_most=3)
    at_start(game, start)
    made = {e[1] for e in game.log if e[0] == "save"}
    gone = {e[1] for e in game.log if e[0] == "release"}
    assert made == gone
    assert start.id not in gone


# --- AC 2: the longest line is given, the first to reach that length -----------------------------


def test_ac2_the_longest_line_is_given_not_the_one_at_the_end() -> None:
    game, start = traced(wall=500)
    line = far(game, start, budget=16_000)
    steps = len(line.inputs) // CLEAN_STEP
    assert steps == 3  # the wall lets no step past frame 288 stand
    assert end_line(game, start) < steps  # the line had gone back by the end
    tried = bases(game)
    deepest = [state for _, state, _ in tried if depth(game, state) == steps]
    assert len({tuple(game.kept[s]) for s in deepest}) >= 2  # two lines of that length
    assert line.inputs == tuple(game.kept[deepest[0]])  # the first of them
    assert min(play_line(game, start, line.inputs)) == 5


# --- AC 3: held_most -------------------------------------------------------------------------


def test_ac3_never_more_than_held_most_steps_behind_the_end_are_held() -> None:
    game, start = traced(hazards=DOOM)
    line = far(game, start, budget=300_000, held_most=3)
    assert line.found
    tried = bases(game)
    depths = [depth(game, s) for _, s, _ in tried]
    assert max(depths) == 15  # past it, the doom 1,700 frames in is seen by a look
    assert line.backs > 0
    oldest = 0  # the oldest held step but the start, as far as the test can tell
    went_back_to_oldest = False
    for _, state, live in tried:
        assert start.id in live  # start is never let go
        assert state in live  # a step is only ever tried from a state still held
        k = depth(game, state)
        behind = [s for s in live - {start.id, state} if depth(game, s) < k]
        assert len(behind) <= 3
        if k == 0:
            assert oldest <= 1  # back at the start only while it is the line's oldest step
            continue
        held_line = sorted(depth(game, s) for s in live - {start.id} if depth(game, s) <= k)
        assert held_line == list(range(held_line[0], k + 1))  # the line's own, unbroken
        assert held_line[0] >= oldest  # the oldest held step only ever moves up
        oldest = held_line[0]
        went_back_to_oldest |= k == oldest > 1
    assert oldest == 12  # the line's end at 15, three steps behind it held
    assert went_back_to_oldest  # it went back as far as it may, and tried again from there
    assert min(play_line(game, start, line.inputs)) == 5


def test_ac3_the_default_and_a_held_most_larger_than_the_line_give_the_same() -> None:
    assert CLEAN_HELD == 600
    game, start = traced(hazards=DOOM)
    default = far(game, start, budget=300_000)
    game_b, start_b = traced(hazards=DOOM)
    larger = far(game_b, start_b, budget=300_000, held_most=10_000)
    assert larger == default
    game_c, start_c = traced(hazards=DOOM)
    few = far(game_c, start_c, budget=300_000, held_most=3)
    assert few != default  # with fewer held the line can't go back as far


@pytest.mark.parametrize("held_most", [0, -1, True, 2.0, "3", None])
def test_ac3_a_bad_held_most_is_refused_before_anything_is_played(held_most: object) -> None:
    game, start = traced()
    with pytest.raises(InvalidValueError, match="held_most"):
        far(game, start, held_most=held_most)
    assert game.log == []
    assert game.live == {start.id}


def test_ac3_held_most_is_checked_with_a_level_value_too() -> None:
    game, start = traced()
    with pytest.raises(InvalidValueError, match="held_most"):
        find_clean_line(game, MOVES, SETBACK, LEVEL_PLACE, start=start, held_most=0)
    assert game.log == []


# --- AC 4: the same seed, the same line --------------------------------------------------------


def test_ac4_the_same_seed_gives_the_same_line_another_may_not() -> None:
    lines = []
    for seed in (0, 0, 1, 2, 3):
        game, start = traced(hazards=TRAPS)
        lines.append(far(game, start, budget=20_000, seed=seed))
    assert lines[0] == lines[1]
    assert any(other.inputs != lines[0].inputs for other in lines[2:])


# --- AC 5: with a level value, as before --------------------------------------------------------


def test_ac5_with_a_level_value_held_most_changes_nothing() -> None:
    game, start = traced(hazards=TRAPS, rise=20 * CLEAN_STEP)
    plain = find_clean_line(game, MOVES, SETBACK, LEVEL_PLACE, start=start, budget=60_000)
    game_b, start_b = traced(hazards=TRAPS, rise=20 * CLEAN_STEP)
    held = find_clean_line(
        game_b, MOVES, SETBACK, LEVEL_PLACE, start=start_b, budget=60_000, held_most=1
    )
    assert held == plain
    assert plain.level_before == 1
    assert LEVEL in game.reads
