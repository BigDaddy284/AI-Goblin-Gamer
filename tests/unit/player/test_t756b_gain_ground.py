"""T-756b AC 1 to 8: with ``ground`` the far run's search keeps, of the steps that stand, the one
that moved the picture furthest the way the line has been going, and draws more often the moves
of steps that gained ground.

The games are the tests' own: ``Course`` of ``test_t753d_clean_line`` (a setback value at RAM 0
from 5, a level value at RAM 1, hazards, a wall) and ``Slide`` below, the same game whose
picture is a window on a long strip of greys of the test's own that moves one pixel to the left
for each frame Right is held and one to the right for each frame B is held. The practice game is
reached only through its adapter and the lab's own seven steps. Nothing in them is any real
game's.
"""

from __future__ import annotations

import contextlib
import importlib.util
import random
import types
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hand_over import bring_to_play

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.cheats import CheatsOnError
from ai_goblin_gamer.core import AdapterError, Button, GoblinError, InvalidValueError
from ai_goblin_gamer.player import clean_run, demonstration, find_clean_line
from ai_goblin_gamer.player.clean_run import (
    CLEAN_HELD,
    CLEAN_KEEP,
    CLEAN_LOOK,
    CLEAN_MOVE,
    CLEAN_PICK,
    CLEAN_ROLLS,
    CLEAN_STEP,
    CLEAN_TRIES,
    GROUND_BLOCK,
    GROUND_CLEAR,
    GROUND_EDGE,
    GROUND_EVERY,
    GROUND_POWER,
    GROUND_REACH,
    GROUND_SETTLED,
    picture,
    shift,
    sight,
)
from ai_goblin_gamer.player.demonstration import DemoSettings, demonstrate
from practice_adapter import PracticeAdapter


def _sibling(name: str) -> Any:
    """A test module beside this file, loaded by path (the tests are not a package)."""
    path = Path(__file__).with_name(name)
    spec = importlib.util.spec_from_file_location(f"t756b_{path.stem}", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


COURSE = _sibling("test_t753d_clean_line.py")
FAR = _sibling("test_t755b_far_runner.py")
STEP5 = FAR.STEP5
Course, MOVES, SETBACK, LEVEL_PLACE, VALUE, LEVEL = (
    COURSE.Course,
    COURSE.MOVES,
    COURSE.SETBACK,
    COURSE.LEVEL_PLACE,
    COURSE.VALUE,
    COURSE.LEVEL,
)
A, B, R = COURSE.A, COURSE.B, COURSE.R
STEP_MOVES = CLEAN_STEP // CLEAN_MOVE


def test_the_constants() -> None:
    assert (GROUND_BLOCK, GROUND_EVERY, GROUND_REACH, GROUND_EDGE) == (4, 6, 30, 8)
    assert (GROUND_CLEAR, GROUND_SETTLED, GROUND_POWER) == (0.6, 8, 2)


# --- the oracle: the reference's search, copied from the planner's reference_flow.py ------------


def o_picture(adapter: EmulatorAdapter) -> Any:
    screen = adapter.screen()
    rows, columns = screen.height // 4, screen.width // 4
    grey = (
        np.frombuffer(screen.pixels, dtype=np.uint8)
        .reshape(screen.height, screen.width, 3)
        .mean(axis=2)
    )
    return grey[: rows * 4, : columns * 4].reshape(rows, 4, columns, 4).mean(axis=(1, 3))


def o_shift(before: Any, after: Any, axis: int) -> int:
    n = before.shape[axis]
    best_d, best_c, zero = 0, None, None
    for d in range(-30, 31):
        if abs(d) >= n - 8:
            continue
        if axis == 1:
            x, y = (
                (before[:, d:], after[:, : n - d])
                if d >= 0
                else (before[:, : n + d], after[:, -d:])
            )
        else:
            x, y = (before[d:], after[: n - d]) if d >= 0 else (before[: n + d], after[-d:])
        c = float(np.abs(x - y).mean())
        if d == 0:
            zero = c
        if best_c is None or c < best_c:
            best_d, best_c = d, c
    return best_d if zero is not None and best_c is not None and best_c < 0.6 * zero else 0


def oracle(  # noqa: PLR0912, PLR0913, PLR0915 - the reference's search, step for step
    adapter: EmulatorAdapter,
    moves: Sequence[Sequence[Button]],
    setback: Mapping[str, Any],
    *,
    start: StateHandle,
    budget: int,
    seed: int = 0,
    held_most: int = CLEAN_HELD,
    ground: bool = True,
    make: Callable[[int], random.Random] = random.Random,
) -> tuple[bool, tuple[tuple[str, ...], ...], int, int, int]:
    """The reference's search with no level value: (found, inputs, played, backs, furthest)."""
    chosen = [tuple(m) for m in moves]
    place = clean_run._place(adapter, setback, "setback")
    rng = make(seed)
    held: list[StateHandle] = []
    adapter.load_state(start)
    adapter.set_buttons(())
    states, values, tries = [start], [clean_run._value(adapter, place)], [0]
    line: list[list[tuple[Button, ...]]] = [[]]
    longest: list[list[tuple[Button, ...]]] = [[]]
    low = 0
    sights: dict[bytes, int] = {}
    move = chosen[0]
    played = backs = furthest = 0
    way = [(0, 0)]
    pictures: list[Any] = [None]  # T-756c: the picture kept with each state
    tried_moves = [0] * len(chosen)
    gained_moves = [0] * len(chosen)

    def draw() -> tuple[Button, ...]:
        if not ground:
            return rng.choice(chosen)
        weights = [((gained_moves[i] + 1) / (tried_moves[i] + 2)) ** 2 for i in range(len(chosen))]
        return rng.choices(chosen, weights)[0]

    while played < budget:
        k = len(states) - 1
        if tries[k] >= CLEAN_TRIES:
            if k == low:
                tries[k] = 0
                continue
            gone = states.pop()
            held.remove(gone)
            adapter.release_state(gone)
            values.pop()
            tries.pop()
            line.pop()
            way.pop()
            pictures.pop()  # T-756c
            backs += 1
            continue
        best: tuple[int, int, StateHandle, int, bytes, list[Any], tuple[int, int], Any] | None = (
            None
        )
        for _ in range(CLEAN_PICK):
            if tries[k] >= CLEAN_TRIES:
                break
            adapter.load_state(states[k])
            tries[k] += 1
            step: list[tuple[Button, ...]] = []
            # T-756b: before = o_picture(adapter) if ground else None
            before = pictures[k] if ground else None  # T-756c
            across = down = 0
            for j in range(STEP_MOVES):
                if rng.random() >= CLEAN_KEEP:
                    move = draw()
                adapter.set_buttons(move)
                adapter.advance_frames(CLEAN_MOVE)
                step.append(move)
                if ground and j % 6 == 5:
                    after = o_picture(adapter)
                    if before is not None:  # T-756c
                        across += o_shift(before, after, 1)
                        down += o_shift(before, after, 0)
                    before = after
            played += CLEAN_STEP
            now = clean_run._value(adapter, place)
            used = {chosen.index(m) for m in step}
            for i in used:
                tried_moves[i] += 1
            if now < values[k]:
                continue
            far_across, far_down = way[k]
            if abs(far_across) + abs(far_down) < 8:
                gain = abs(across) + abs(down)
            elif abs(far_across) >= abs(far_down):
                gain = across if far_across > 0 else -across
            else:
                gain = down if far_down > 0 else -down
            if not ground:
                gain = 0
            if gain > 0:
                for i in used:
                    gained_moves[i] += 1
            adapter.set_buttons(())
            end_sight = sight(adapter)  # T-756c: read before the state is saved
            here = adapter.save_state()
            held.append(here)
            stands = False
            for _ in range(CLEAN_ROLLS):
                adapter.load_state(here)
                for _ in range(CLEAN_LOOK // CLEAN_MOVE):
                    adapter.set_buttons(rng.choice(chosen))
                    adapter.advance_frames(CLEAN_MOVE)
                played += CLEAN_LOOK
                if clean_run._value(adapter, place) >= now:
                    stands = True
                    break
            adapter.set_buttons(())
            if not stands:
                held.remove(here)
                adapter.release_state(here)
                continue
            adapter.load_state(here)
            # T-756b: seen_sight = sight(adapter)
            seen_sight = end_sight  # T-756c
            seen = sights.get(seen_sight, 0)
            if best is None or (-gain, seen) < (-best[0], best[1]):
                if best is not None:
                    held.remove(best[2])
                    adapter.release_state(best[2])
                # T-756b: best = (gain, seen, here, now, seen_sight, step, (across, down))
                best = (gain, seen, here, now, seen_sight, step, (across, down), before)  # T-756c
            else:
                held.remove(here)
                adapter.release_state(here)
        if best is None:
            continue
        sights[best[4]] = sights.get(best[4], 0) + 1
        states.append(best[2])
        values.append(best[3])
        tries.append(0)
        line.append(best[5])
        way.append((way[k][0] + best[6][0], way[k][1] + best[6][1]))
        pictures.append(best[7])  # T-756c
        if len(line) > len(longest):
            longest = [list(s) for s in line]
        while len(states) - 1 - low > held_most:
            if states[low] is not start:
                held.remove(states[low])
                adapter.release_state(states[low])
            low += 1
        furthest = max(furthest, len(states) - 1)
    found = len(longest) > 1
    inputs = (
        tuple(
            tuple(sorted(b.name for b in held_move))
            for step_moves in longest
            for held_move in step_moves
            for _ in range(CLEAN_MOVE)
        )
        if found
        else ()
    )
    for state in held:
        adapter.release_state(state)
    adapter.load_state(start)
    adapter.set_buttons(())
    return found, inputs, played, backs, furthest * CLEAN_STEP


def as_row(line: Any) -> tuple[bool, tuple[tuple[str, ...], ...], int, int, int]:
    return line.found, line.inputs, line.played, line.backs, line.furthest


# --- the tests' own game whose picture moves across -------------------------------------------

WIDE, HIGH = 128, 64  # 32 x 16 blocks
STRIP = np.random.default_rng(756).integers(0, 256, size=(HIGH, 4096), dtype=np.uint8)
FROM = 2000  # where the window starts on the strip, in pixels


class Slide(Course):  # type: ignore[misc,valid-type]
    """``Course`` (no hazard by default) whose screen is a window ``WIDE`` pixels wide on
    ``STRIP`` at ``x``: Right held moves ``x`` one pixel on a frame, B one back, A nothing."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("hazards", {})
        super().__init__(**kwargs)
        self.x = FROM
        self.xs: dict[str, int] = {}

    def _do_advance_frames(self, count: int) -> None:
        step = (R in self.held) - (B in self.held)
        super()._do_advance_frames(count)
        self.x += step * count

    def _do_screen(self) -> ScreenImage:
        self._count("screen")
        columns = (np.arange(WIDE) + self.x) % STRIP.shape[1]
        grey = STRIP[:, columns]
        return ScreenImage(WIDE, HIGH, np.repeat(grey, 3, axis=1).tobytes())

    def _do_save_state(self) -> StateHandle:
        handle: StateHandle = super()._do_save_state()
        self.xs[handle.id] = self.x
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        super()._do_load_state(handle)
        self.x = self.xs[handle.id]


def slide(**kwargs: Any) -> tuple[Slide, StateHandle]:
    game = Slide(**kwargs)
    game.connect()
    game.take_over()  # the test stands in for the user
    start = game.save_state()
    game.log.clear()
    return game, start


def at_start(game: Any, start: StateHandle) -> None:
    COURSE.at_start(game, start)
    if isinstance(game, Slide):
        assert game.x == FROM


def end_x(game: Slide, start: StateHandle, inputs: tuple[tuple[str, ...], ...]) -> int:
    """Where the window is after the line is played from the start with no state loaded."""
    COURSE.play_line(game, start, inputs)
    return game.x


# --- AC 1: shift ---------------------------------------------------------------------------------

PICTURE = np.random.default_rng(1).integers(0, 256, size=(300, 300)).astype(float)


def window(down: int, across: int, rows: int = 20, columns: int = 40) -> Any:
    """A picture of the test's own: ``rows`` x ``columns`` blocks of ``PICTURE`` from (100 +
    down, 100 + across): moved by ``across`` blocks across and ``down`` down from (100, 100)."""
    return PICTURE[100 + down : 100 + down + rows, 100 + across : 100 + across + columns]


@pytest.mark.parametrize("d", [-30, -7, -1, 1, 7, 30])
def test_ac1_a_picture_moved_by_d_blocks_gives_d(d: int) -> None:
    before = window(0, 0, columns=40)
    assert shift(before, window(0, d, columns=40), 1) == d
    assert shift(before, window(0, d, columns=40), 0) == 0
    tall = window(0, 0, rows=40, columns=20)
    assert shift(tall, window(d, 0, rows=40, columns=20), 0) == d
    assert shift(tall, window(d, 0, rows=40, columns=20), 1) == 0


def test_ac1_the_same_picture_gives_0_and_two_unlike_pictures_give_0() -> None:
    before = window(0, 0)
    assert shift(before, before, 1) == 0
    assert shift(before, before, 0) == 0
    unlike = np.random.default_rng(2).integers(0, 256, size=before.shape).astype(float)
    assert shift(before, unlike, 1) == 0
    assert shift(before, unlike, 0) == 0


def test_ac1_a_picture_moved_by_31_gives_no_31() -> None:
    before = window(0, 0, columns=80)
    assert shift(before, window(0, 31, columns=80), 1) != 31
    assert shift(before, window(0, -31, columns=80), 1) != -31
    assert shift(before, window(0, 30, columns=80), 1) == 30  # the furthest it reaches


def walks(rows: int, columns: int) -> Any:
    """Rows of the test's own that go up or down 10 at every block, as often up as down."""
    rng = random.Random(756)
    out = []
    for _ in range(rows):
        steps = [10] * (columns // 2) + [-10] * (columns // 2)
        rng.shuffle(steps)
        out.append(np.cumsum([100, *steps]))
    return np.array(out, dtype=float)


@pytest.mark.parametrize(("e", "want"), [(6.0, 0), (7.0, 0), (5.5, 1), (0.0, 1)])
def test_ac1_a_shift_whose_difference_is_not_under_0_6_of_no_shifts_gives_0(
    e: float, want: int
) -> None:
    # ``after`` is ``before`` moved by 1 across with ``e`` added everywhere: moved by 1 they
    # differ by ``e``; with no shift by 10 - e and 10 + e as often, 10 in the mean. So the
    # shift of 1 counts only when e < 0.6 * 10.
    strip = walks(8, 40)
    before, after = strip[:, :40], strip[:, 1:41] + e
    assert float(np.abs(before[:, 1:] - after[:, :-1]).mean()) == e
    assert float(np.abs(before - after).mean()) == 10.0
    assert shift(before, after, 1) == want
    assert shift(before, after, 1) == o_shift(before, after, 1)


def test_ac1_of_two_equal_least_differences_the_first_d_wins() -> None:
    # A picture that repeats every 2 blocks across: d = -2, 2, ... all match exactly; the first
    # tried (in the order -30 .. 30, within the reach of 24 - 8) is the lowest.
    base = np.tile([[0.0, 100.0]], (4, 12))
    assert shift(base, base, 1) == 0  # 0 differs as much as the least: 0 < 0.6 * 0 is false
    moved = np.roll(base, -1, axis=1)
    assert shift(base, moved, 1) == -15  # -15, -13, ..., 15 all exact: the first is -15
    assert shift(base, moved[:, ::1], 1) == o_shift(base, moved, 1)


def test_ac1_a_picture_too_small_for_any_shift_but_0_gives_0() -> None:
    small = np.arange(9 * 9, dtype=float).reshape(9, 9)  # 9 - 8 = 1: only 0 is under it
    assert shift(small, np.roll(small, 1, axis=1), 1) == 0
    assert shift(small, np.roll(small, 1, axis=0), 0) == 0
    tiny = np.arange(4, dtype=float).reshape(2, 2)  # not even 0
    assert shift(tiny, tiny[:, ::-1], 1) == 0
    empty = np.zeros((0, 0))
    assert shift(empty, empty, 1) == 0


@pytest.mark.parametrize("seed", range(20))
def test_ac1_shift_is_the_references(seed: int) -> None:
    rng = np.random.default_rng(seed)
    rows, columns = int(rng.integers(1, 30)), int(rng.integers(1, 70))
    before = rng.integers(0, 4, size=(rows, columns)).astype(float)
    after = np.roll(before, int(rng.integers(-35, 35)), axis=int(rng.integers(0, 2)))
    after = after + rng.integers(0, 2, size=after.shape)
    for axis in (0, 1):
        assert shift(before, after, axis) == o_shift(before, after, axis)


# --- AC 2: picture ------------------------------------------------------------------------------


class Shown(Course):  # type: ignore[misc,valid-type]
    """The course with a screen of the test's own."""

    def __init__(self, image: ScreenImage) -> None:
        super().__init__()
        self.image = image
        self.connect()

    def _do_screen(self) -> ScreenImage:
        return self.image


def test_ac2_the_grey_is_the_mean_of_the_three_colours_and_each_blocks_mean() -> None:
    # 9 x 6 pixels: 2 x 1 whole blocks of 4; the last column and the last two rows are cut.
    width, height = 9, 6
    pixels = bytearray()
    for y in range(height):
        for x in range(width):
            pixels += bytes([x * 10 + y, 3 * y, 2 * x])
    shown = Shown(ScreenImage(width, height, bytes(pixels)))
    got = picture(shown)
    assert got.shape == (1, 2)
    grey = [[((x * 10 + y) + 3 * y + 2 * x) / 3 for x in range(width)] for y in range(height)]
    for bx in range(2):
        block = [grey[y][x] for y in range(4) for x in range(4 * bx, 4 * bx + 4)]
        assert got[0, bx] == pytest.approx(sum(block) / 16)


def test_ac2_a_screen_of_whole_blocks_and_one_too_small() -> None:
    flat = Shown(ScreenImage(8, 8, bytes([30, 60, 90]) * 64))
    assert picture(flat).tolist() == [[60.0, 60.0], [60.0, 60.0]]
    small = Shown(ScreenImage(3, 3, bytes(27)))
    assert picture(small).shape == (0, 0)
    assert shift(picture(small), picture(small), 1) == 0


def test_ac2_picture_is_the_references_on_the_slide() -> None:
    game, _ = slide()
    for x in (0, 1, 2, 3, 7, 1234):
        game.x = x
        assert np.array_equal(picture(game), o_picture(game))
    assert picture(game).shape == (HIGH // 4, WIDE // 4)


# --- AC 3: ground False is the search as it was -------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 7])
def test_ac3_ground_false_is_the_line_without_it(seed: int) -> None:
    for level in (LEVEL_PLACE, None):
        game, start = COURSE.course(hazards={150: 100, 300: 0, 900: 0})
        plain = find_clean_line(game, MOVES, SETBACK, level, start=start, seed=seed, budget=9000)
        asked = (list(game.log), dict(game.calls))
        game, start = COURSE.course(hazards={150: 100, 300: 0, 900: 0})
        off = find_clean_line(
            game, MOVES, SETBACK, level, start=start, seed=seed, budget=9000, ground=False
        )
        assert off == plain
        assert (game.log, game.calls) == asked  # the same asked of the game, in the same order


@pytest.mark.parametrize("seed", [0, 3])
def test_ac3_ground_false_is_the_oracle_without_ground(seed: int) -> None:
    game, start = slide()
    lab = find_clean_line(game, MOVES, SETBACK, None, start=start, seed=seed, budget=9000)
    game, start = slide()
    assert as_row(lab) == oracle(
        game, MOVES, SETBACK, start=start, seed=seed, budget=9000, ground=False
    )


# --- AC 4: ground True is the reference ---------------------------------------------------------


class Spy(random.Random):
    """``random.Random`` with every ``choices`` (its weights) and ``choice`` written down."""

    def __init__(self, seed: int, into: list[tuple[Any, ...]]) -> None:
        super().__init__(seed)
        self.into = into

    def choices(self, population: Any, weights: Any = None, **kwargs: Any) -> Any:
        self.into.append(("choices", tuple(weights) if weights is not None else None))
        return super().choices(population, weights, **kwargs)

    def choice(self, seq: Any) -> Any:
        self.into.append(("choice",))
        return super().choice(seq)


def spied(monkeypatch: pytest.MonkeyPatch, into: list[tuple[Any, ...]]) -> None:
    monkeypatch.setattr(
        clean_run, "random", types.SimpleNamespace(Random=lambda seed: Spy(seed, into))
    )


@pytest.mark.parametrize(
    ("seed", "budget", "hazards"),
    [
        (0, 30_000, None),
        (1, 30_000, None),
        (5, 20_000, {f: 0 for f in range(400, 30_000, 700)}),
        (9, 12_000, {f: 150 for f in range(300, 30_000, 500)}),
    ],
)
def test_ac4_on_the_slide_the_line_frames_played_and_steps_back_are_the_references(
    monkeypatch: pytest.MonkeyPatch, seed: int, budget: int, hazards: dict[int, int] | None
) -> None:
    drawn: list[tuple[Any, ...]] = []
    spied(monkeypatch, drawn)
    game, start = slide(hazards=hazards or {})
    lab = find_clean_line(
        game, MOVES, SETBACK, None, start=start, seed=seed, budget=budget, ground=True
    )
    told: list[tuple[Any, ...]] = []
    game, start = slide(hazards=hazards or {})
    want = oracle(
        game,
        MOVES,
        SETBACK,
        start=start,
        seed=seed,
        budget=budget,
        make=lambda s: Spy(s, told),
    )
    assert as_row(lab) == want
    assert drawn == told  # the same draws, the same weights, in the same order
    assert any(e[0] == "choices" for e in drawn)
    assert lab.found


def test_ac4_with_held_most_the_line_is_the_references() -> None:
    game, start = slide(hazards={f: 0 for f in range(400, 30_000, 900)})
    lab = find_clean_line(
        game, MOVES, SETBACK, None, start=start, seed=2, budget=20_000, held_most=3, ground=True
    )
    game, start = slide(hazards={f: 0 for f in range(400, 30_000, 900)})
    assert as_row(lab) == oracle(
        game, MOVES, SETBACK, start=start, seed=2, budget=20_000, held_most=3
    )


PRACTICE = DemoSettings(  # T-756a's short budgets: the seven steps in some seconds
    far=True,
    far_frames=3000,
    explore_frames=60,
    limit_frames=20,
    reach_frames=60,
    attempt_frames=60,
    tries=1,
    practise_frames=200,
    reach_most=60,
)


@pytest.mark.parametrize("seed", [13, 5, 7])
def test_ac4_on_the_practice_game_the_far_line_is_the_references(
    monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    """The practice game through the lab's own seven steps: step 5's search is asked with
    ``ground`` True, and from the same place it gives the oracle's line."""
    real = find_clean_line
    asked: list[tuple[Any, ...]] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        adapter, chosen, setback = args[0], args[1], args[2]
        assert args[3] is None
        start, budget = kwargs["start"], kwargs["budget"]
        want = oracle(adapter, chosen, setback, start=start, budget=budget)
        line = real(*args, **kwargs)
        asked.append((kwargs.get("ground"), as_row(line), want))
        return line

    monkeypatch.setattr(demonstration, "find_clean_line", spy)
    game = PracticeAdapter(seed)
    bring_to_play(game)
    demonstrate(game, settings=PRACTICE)
    ((ground, lab, want),) = asked
    assert ground is True
    assert lab == want
    assert lab[0]  # a line was found


# --- AC 5: the line gains ground; the pick ------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ac5_with_ground_the_lines_end_is_further_across(seed: int) -> None:
    game, start = slide()
    off = find_clean_line(game, MOVES, SETBACK, None, start=start, seed=seed, budget=30_000)
    plain = abs(end_x(game, start, off.inputs) - FROM)
    game, start = slide()
    on = find_clean_line(
        game, MOVES, SETBACK, None, start=start, seed=seed, budget=30_000, ground=True
    )
    gained = abs(end_x(game, start, on.inputs) - FROM)
    assert gained > plain
    assert gained > 4 * len(on.inputs) // CLEAN_STEP  # more than a block a step, on average


class Scripted:
    """``shift``, ``sight`` and the setback value made the test's own: each tried step moves
    the picture as ``moved`` says in turn (across, down, given at the step's last look, its
    12th move's, and 0 at its 6th move's when that is measured), the sight of each standing
    step is the next of ``sights``, and the value after each tried step is the next of
    ``after`` (5 otherwise; 5 at a look).

    T-756c: the step's place is told by the pictures taken (two in every tried step, at its
    6th and 12th moves), not by the shifts measured: a step from a state with no picture
    measures only once. T-756b counted shifts, four to a step."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        moved: list[tuple[int, int]],
        sights: list[bytes],
        after: list[int] | None = None,
    ) -> None:
        self.moved, self.sights, self.after = list(moved), list(sights), list(after or [])
        self.pictures = 0  # T-756c: the pictures taken (T-756b: self.shifts, the shifts)
        self.reads = 0
        self.in_step = False
        real_picture = clean_run.picture

        def counted_picture(adapter: EmulatorAdapter) -> Any:
            self.pictures += 1
            if self.pictures % 2 == 0:  # the step's last picture: its value is read next
                self.in_step = True
            return real_picture(adapter)

        monkeypatch.setattr(clean_run, "picture", counted_picture)
        monkeypatch.setattr(clean_run, "shift", self.shift)
        monkeypatch.setattr(clean_run, "sight", self.sight)
        monkeypatch.setattr(clean_run, "_value", self.value)

    # T-756c (plan change 1): T-756b's lines were
    #     def shift(self, before, after, axis):
    #         pair = self.shifts // 2 % 2  # 0: the step's first look, 1: its second
    #         self.shifts += 1
    #         if pair == 1:
    #             if self.shifts % 4 == 0:  # the step's last shift: its value is read next
    #                 self.in_step = True
    #             return 0
    #         across, down = self.moved[(self.shifts - 1) // 4]
    #         return across if axis == 1 else down
    def shift(self, before: Any, after: Any, axis: int) -> int:
        if self.pictures % 2 == 1:  # the step's first look (its 6th move's)
            return 0
        across, down = self.moved[self.pictures // 2 - 1]
        return across if axis == 1 else down

    def sight(self, adapter: EmulatorAdapter) -> bytes:
        return self.sights.pop(0)

    def value(self, adapter: EmulatorAdapter, place: Any) -> int:
        if self.in_step:
            self.in_step = False
            return self.after.pop(0) if self.after else 5
        return 5


def tried_steps(log: list[tuple[Any, ...]]) -> list[tuple[tuple[str, ...], ...]]:
    """Each tried step's moves, in the order tried, read from the game's log: a state loaded,
    then one step's moves (a look's are twice as many, a sight's none)."""
    tried: list[tuple[tuple[str, ...], ...]] = []
    current: list[tuple[str, ...]] = []
    for entry in [*log, ("load", None)]:
        if entry[0] == "load":
            if len(current) == STEP_MOVES:
                tried.append(tuple(current))
            current = []
        elif entry[0] == "buttons" and entry[1]:
            current.append(entry[1])
    return tried


def kept(line: Any, game: Any) -> list[int]:
    """Which of the tried steps (counted from 0, in the order tried) the line holds: each step
    of the line found among the tried steps' moves, read from the game's log."""
    tried = tried_steps(game.log)
    steps = [
        tuple(line.inputs[i] for i in range(at, at + CLEAN_STEP, CLEAN_MOVE))
        for at in range(0, len(line.inputs), CLEAN_STEP)
    ]
    found = []
    for step in steps:
        hits = [i for i, t in enumerate(tried) if t == step]
        assert len(hits) == 1, "a step of the line tried once, and no other tried step like it"
        found.append(hits[0])
    return found


ROUND = CLEAN_PICK * (CLEAN_STEP + CLEAN_LOOK)  # one moment's tries when every step stands


def picked(
    monkeypatch: pytest.MonkeyPatch,
    moved: list[tuple[int, int]],
    sights: list[bytes],
    seed: int = 4,
) -> list[int]:
    """The tried steps kept, with every step standing and each moment's four tries scripted."""
    Scripted(monkeypatch, moved, sights)
    game, start = COURSE.course(hazards={})
    line = find_clean_line(
        game,
        MOVES,
        SETBACK,
        None,
        start=start,
        budget=ROUND * (len(moved) // 4),
        seed=seed,
        ground=True,
    )
    return kept(line, game)


S, T, U, V, W = (bytes([n]) for n in range(5))
SEED_AC6 = 2  # a seed whose first step holds a move twice and leaves one out (asserted)


def test_ac5_the_greatest_gain_is_kept_even_when_its_sight_was_kept_more_often(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # moment 1: nothing moves, S kept; moment 2: the step of most ground has S again
    moved = [(0, 0)] * 4 + [(1, 0), (3, 0), (2, 0), (0, 0)]
    assert picked(monkeypatch, moved, [S, S, S, S, T, S, U, V]) == [0, 5]


def test_ac5_with_equal_gains_the_fewest_seen_is_kept_the_first_such(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    moved = [(0, 0)] * 4 + [(2, 0), (2, 0), (1, 0), (2, 0)]
    assert picked(monkeypatch, moved, [S, T, U, V, S, W, U, T]) == [0, 5]
    moved = [(0, 0)] * 4 + [(2, 0), (0, 2), (1, 1), (2, 0)]
    assert picked(monkeypatch, moved, [S, T, U, V, S, S, W, T]) == [0, 6]  # 0 + 2 = 1 + 1


@pytest.mark.parametrize(
    ("way", "steps", "want"),
    [
        # the way across to the right: across counts, against it negative, down nothing
        ((10, 0), [(-3, 0), (0, 0), (0, 5), (1, -9)], 7),
        ((10, 0), [(-3, 0), (0, 5), (0, 0), (-1, 0)], 5),
        # the way to the left: the sign turned
        ((-10, 0), [(2, 0), (-3, 0), (0, 0), (-4, 0)], 7),
        ((-10, 0), [(3, 0), (0, 0), (5, 0), (0, 9)], 5),
        # the way down, and up
        ((2, 10), [(9, -1), (0, 1), (0, 2), (5, 0)], 6),
        ((2, -10), [(9, 1), (0, -1), (0, -2), (5, 0)], 6),
        # across at least down in size: across counts
        ((5, -5), [(0, -9), (1, 0), (0, 0), (0, 9)], 5),
        ((-5, 5), [(0, 9), (-1, 0), (0, 0), (2, 0)], 5),
        # not yet settled (under 8 blocks): either way gains
        ((4, 3), [(1, 0), (-3, 0), (0, 0), (0, 2)], 5),
        ((-4, -3), [(0, 1), (0, 0), (0, 2), (2, 0)], 6),
        ((4, 4), [(1, 0), (-3, 0), (0, 0), (0, 2)], 4),  # 8: settled, across: 1 is the most
    ],
)
def test_ac5_a_steps_gain_by_the_lines_way(
    monkeypatch: pytest.MonkeyPatch,
    way: tuple[int, int],
    steps: list[tuple[int, int]],
    want: int,
) -> None:
    # moment 1: the first step moves the picture by ``way`` and is the only one that does
    # (it gains the most); moment 2: four steps, each a sight not seen, and the one of
    # greatest gain by the way is kept (the first such)
    moved = [way, (0, 0), (0, 0), (0, 0), *steps]
    sights = [S, T, U, V, W, *(bytes([10 + n]) for n in range(3))]
    assert picked(monkeypatch, moved, sights) == [0, want]


def test_ac5_a_step_against_the_way_has_a_negative_gain_and_loses_to_one_with_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    moved = [(10, 0), (0, 0), (0, 0), (0, 0), (-3, 0), (0, 0), (-1, 0), (-2, 0)]
    # the step with no gain has a sight kept before (seen 1) and still wins
    assert picked(monkeypatch, moved, [S, T, U, V, W, S, U, V]) == [0, 5]


def test_ac5_the_way_goes_back_with_a_step_taken_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """A step taken back takes its movement with it: the oracle and the lab agree on a slide
    where the line goes back (a step's tries used up)."""
    hazards = {f: 200 for f in range(150, 40_000, 300)}  # each costs 200 frames after it
    for seed in (0, 3):
        game, start = slide(hazards=hazards)
        lab = find_clean_line(
            game, MOVES, SETBACK, None, start=start, seed=seed, budget=20_000, ground=True
        )
        assert lab.backs > 0
        game, start = slide(hazards=hazards)
        assert as_row(lab) == oracle(game, MOVES, SETBACK, start=start, seed=seed, budget=20_000)


@pytest.mark.parametrize("seed", [0, 1, 3])  # seeds whose tried steps all differ
def test_ac5_a_step_taken_back_takes_its_movement_with_it(
    monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    """Scripted: from the start the step that moves 10 right is kept (the way (10, 0)); every
    try after it falls, so the line goes back to the start; there a step moving 3 left is kept
    (the way, its movement taken back, now (-3, 0): not settled); then of a step 2 left and one
    1 right the one 2 left gains more. Were the way still (10, 0), the one 1 right would win."""
    moved = (
        [(10, 0), (0, 0), (0, 0), (0, 0)]  # from the start: the first kept
        + [(0, 0)] * CLEAN_TRIES  # from it: every try falls, so the line goes back
        + [(-3, 0), (0, 0), (2, 0), (0, 0)]  # from the start again: 3 left gains the most
        + [(-2, 0), (1, 0), (0, 0), (0, 0)]  # from it: 2 left by the way (-3, 0)
    )
    after = [5] * 4 + [4] * CLEAN_TRIES + [5] * 8
    Scripted(monkeypatch, moved, [bytes([n]) for n in range(12)], after)
    game, start = COURSE.course(hazards={})
    budget = 3 * ROUND + CLEAN_TRIES * CLEAN_STEP
    line = find_clean_line(
        game, MOVES, SETBACK, None, start=start, budget=budget, seed=seed, ground=True
    )
    assert line.backs == 1
    assert line.played == budget
    first = 4 + CLEAN_TRIES
    assert kept(line, game) == [first, first + 4]


# --- AC 6: the moves' counts and their weights -------------------------------------------------


def weights_by_step(
    monkeypatch: pytest.MonkeyPatch, moved: list[tuple[int, int]], after: list[int], seed: int
) -> tuple[list[tuple[tuple[str, ...], ...]], dict[int, list[tuple[float, ...]]]]:
    """The tried steps' moves, and the weights of every fresh draw made in each tried step."""
    script = Scripted(monkeypatch, moved, [bytes([n]) for n in range(100)], after)
    marks: list[tuple[int, tuple[float, ...]]] = []

    class Marked(random.Random):
        def choices(self, population: Any, weights: Any = None, **kwargs: Any) -> Any:
            # T-756b: marks.append((script.shifts // 4, tuple(weights)))
            marks.append((script.pictures // 2, tuple(weights)))  # T-756c: the step's index
            return super().choices(population, weights, **kwargs)

    monkeypatch.setattr(clean_run, "random", types.SimpleNamespace(Random=Marked))
    game, start = COURSE.course(hazards={})
    find_clean_line(
        game,
        MOVES,
        SETBACK,
        None,
        start=start,
        seed=seed,
        budget=CLEAN_STEP * len(moved),
        ground=True,
    )
    tried = tried_steps(game.log)
    by_step: dict[int, list[tuple[float, ...]]] = {}
    for step, weights in marks:
        by_step.setdefault(step, []).append(weights)
    return tried, by_step


def counted(moves_of: tuple[tuple[str, ...], ...]) -> set[int]:
    names = [tuple(b.name for b in m) for m in MOVES]
    return {names.index(m) for m in moves_of}


def w(gained: int, tried: int) -> float:
    return ((gained + 1) / (tried + 2)) ** GROUND_POWER


@pytest.mark.parametrize("seed", [SEED_AC6])
def test_ac6_a_move_in_a_step_whose_value_fell_is_tried_not_gained_and_counted_once(
    monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    # step 0: the picture moves 5 but the value falls; steps 1 and 2: it moves 3 and the value
    # holds (gained); step 3: nothing moves (tried only). The weights of every fresh draw in a
    # step are those of the counts of the steps before it.
    tried, by_step = weights_by_step(
        monkeypatch, [(5, 0), (3, 0), (3, 0), (0, 0)] * 3, [4, 5, 5, 5] * 3, seed
    )
    tries = [0] * len(MOVES)
    gains = [0] * len(MOVES)
    for index, gained in enumerate([False, True, True, False]):
        for weights in by_step.get(index, []):
            assert weights == tuple(w(gains[i], tries[i]) for i in range(len(MOVES)))
        for i in counted(tried[index]):
            tries[i] += 1
            gains[i] += gained
    assert by_step.get(1)  # fresh draws after the fall: their weights checked above
    assert by_step.get(3)  # and after the gains
    assert len(set(tried[0])) < len(tried[0])  # step 0 held some move more than once
    assert len(counted(tried[0])) < len(MOVES)  # and some move not at all
    assert by_step[1][0] != tuple(w(0, 0) for _ in MOVES)  # the fall's step was counted


def test_ac6_the_weights_against_the_oracle(monkeypatch: pytest.MonkeyPatch) -> None:
    """The draws from one seed on the slide: every fresh draw's weights are the oracle's."""
    drawn: list[tuple[Any, ...]] = []
    spied(monkeypatch, drawn)
    hazards = {f: 0 for f in range(300, 30_000, 450)}
    game, start = slide(hazards=hazards)
    find_clean_line(game, MOVES, SETBACK, None, start=start, seed=11, budget=15_000, ground=True)
    told: list[tuple[Any, ...]] = []
    game, start = slide(hazards=hazards)
    oracle(game, MOVES, SETBACK, start=start, seed=11, budget=15_000, make=lambda s: Spy(s, told))
    weights = [e[1] for e in drawn if e[0] == "choices"]
    assert weights == [e[1] for e in told if e[0] == "choices"]
    assert len(set(weights)) > 5  # the weights moved as the counts did
    assert all(len(x) == len(MOVES) for x in weights)


def test_ac6_the_looks_draw_as_without_ground(monkeypatch: pytest.MonkeyPatch) -> None:
    """A tried step draws afresh with weights (``choices``); a look past a step draws every
    move with ``choice``, as without ``ground``."""
    game, start = slide(hazards={f: 0 for f in range(300, 9000, 450)})
    spied(monkeypatch, game.log)
    find_clean_line(game, MOVES, SETBACK, None, start=start, seed=1, budget=9000, ground=True)
    steps = looks = 0
    for _, entries in COURSE.segments(game.log):
        moves_here = COURSE.advances(entries)
        kinds = {e[0] for e in entries} & {"choice", "choices"}
        if moves_here == STEP_MOVES:
            steps += 1
            assert kinds <= {"choices"}
        elif moves_here == CLEAN_LOOK // CLEAN_MOVE:
            looks += 1
            assert sum(1 for e in entries if e[0] == "choice") == moves_here
            assert kinds == {"choice"}
        else:
            assert not kinds
    assert steps > 0
    assert looks > 0


# --- AC 7: nothing written, no cheat, everything put back, with ground ------------------------


def test_ac7_it_writes_nothing() -> None:
    game, start = slide(hazards={150: 100, 300: 0})
    before = len(game.write_log)
    line = find_clean_line(game, MOVES, SETBACK, None, start=start, budget=9000, ground=True)
    assert line.found
    assert len(game.write_log) == before
    assert game.writes == 0
    assert game.history.clean
    at_start(game, start)


def test_ac7_a_cheat_on_is_refused_before_anything_is_played() -> None:
    game, start = slide()
    game.add_frame_hook(lambda: None)
    with pytest.raises(CheatsOnError, match="a cheat is on"):
        find_clean_line(game, MOVES, SETBACK, None, start=start, ground=True)
    assert game.log == []
    assert game.live == {start.id}


@pytest.mark.parametrize("bad", [1, 0, "yes", None, 1.0])
def test_ac7_ground_is_true_or_false_checked_before_anything_is_played(bad: Any) -> None:
    game, start = slide()
    game.calls.clear()
    with pytest.raises(InvalidValueError, match="ground"):
        find_clean_line(game, MOVES, SETBACK, None, start=start, ground=bad)
    assert game.log == []
    assert game.calls == {}
    assert game.live == {start.id}


@pytest.mark.parametrize(
    ("request_", "call"),
    [
        ("advance", 1),
        ("advance", 40),
        ("load", 1),
        ("load", 9),
        ("save", 3),
        ("release", 2),
        ("screen", 1),
        ("screen", 2),
        ("screen", 30),
        ("read", 4),
        ("buttons", 30),
    ],
)
def test_ac7_on_an_error_no_state_is_left_and_the_game_is_at_start(
    request_: str, call: int
) -> None:
    game, start = slide(hazards={150: 100, 300: 0})
    game.calls.clear()
    game.fail[request_] = call
    with pytest.raises(AdapterError, match=f"{request_} failed"):
        find_clean_line(game, MOVES, SETBACK, None, start=start, budget=20_000, ground=True)
    at_start(game, start)


def test_ac7_after_a_line_found_only_start_is_left() -> None:
    game, start = slide(hazards={150: 100, 300: 0})
    find_clean_line(game, MOVES, SETBACK, None, start=start, budget=9000, ground=True)
    at_start(game, start)
    made = {e[1] for e in game.log if e[0] == "save"}
    gone = {e[1] for e in game.log if e[0] == "release"}
    assert made == gone
    assert game.log[-2:] == [("load", start.id), ("buttons", ())]


def test_ac7_with_a_level_value_ground_is_the_same_search_rules() -> None:
    """``ground`` with a level value (not asked by the lab): still nothing written and put back."""
    game, start = COURSE.course(hazards={150: 100, 300: 0})
    line = find_clean_line(game, MOVES, SETBACK, LEVEL_PLACE, start=start, ground=True)
    assert line.found
    assert game.writes == 0
    COURSE.at_start(game, start)


# --- AC 8: the far run asks for ground; the level route does not -------------------------------


class AskedError(Exception):
    pass


def test_ac8_the_far_run_asks_for_ground_and_the_level_route_does_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, Any]] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs)
        raise AskedError

    monkeypatch.setattr(demonstration, "find_clean_line", spy)
    state, _, _, _ = FAR.at_step_5(STEP5.notebook(level=False))
    with contextlib.suppress(AskedError, GoblinError):
        demonstration._challenge(state)
    state, _, _, _ = STEP5.state_at_step_5(STEP5.notebook())
    with contextlib.suppress(AskedError, GoblinError):
        demonstration._challenge(state)
    far, level = seen
    assert far["ground"] is True
    assert "ground" not in level  # the level route: the default, False
    assert set(far) == {"start", "budget", "ground", "progress"}
    assert set(level) == {"start", "progress"}


def test_the_module_text_says_it() -> None:
    text = " ".join((clean_run.__doc__ or "").split())
    assert "With ``ground`` (T-756b" in text
    assert "the one of greatest gain is kept" in text
    assert "Without ``ground`` the search, its draws and its line are as before" in text
