"""T-756c AC 1 to 5: ``find_clean_line`` never reads the screen between a state's load and the
next frame. A tried step's sight is read when its frames are played and no button is held, just
before its state is saved; with ``ground`` the picture a step is measured from is the one kept
with the state it starts from (the last picture of the kept step that ended there), and the
starting point has none. An emulator may show the picture from before a load until a frame is
advanced (the real EmuHawk does), so a screen read right after a load may be another moment's.

The games are the tests' own: T-753d's ``Course`` and T-756b's ``Slide`` (its picture moves
across when Right or B is held). The practice game is reached only through its adapter and the
lab's own seven steps, as T-756b's tests reach it. Nothing in them is any real game's.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from hand_over import bring_to_play

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.player import clean_run, demonstration, find_clean_line
from ai_goblin_gamer.player.clean_run import CLEAN_STEP, CLEAN_TRIES
from ai_goblin_gamer.player.demonstration import demonstrate
from practice_adapter import PracticeAdapter


def _sibling(name: str) -> Any:
    """A test module beside this file, loaded by path (the tests are not a package)."""
    path = Path(__file__).with_name(name)
    spec = importlib.util.spec_from_file_location(f"t756c_{path.stem}", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GAIN = _sibling("test_t756b_gain_ground.py")  # its oracle copy takes the T-756c lines
COURSE, oracle, as_row, slide, PRACTICE = (
    GAIN.COURSE,
    GAIN.oracle,
    GAIN.as_row,
    GAIN.slide,
    GAIN.PRACTICE,
)
MOVES, SETBACK, LEVEL_PLACE = COURSE.MOVES, COURSE.SETBACK, COURSE.LEVEL_PLACE
ROUND, kept = GAIN.ROUND, GAIN.kept


# --- the wrapping adapters -----------------------------------------------------------------------


class ScreenAfterLoadError(AssertionError):
    """The screen was read after a state was loaded, with no frame advanced since."""


class Wrapped:
    """An adapter of the test's own around another: every call goes to the one inside, but
    ``load_state``, ``advance_frames`` and ``screen``, which the subclasses change."""

    def __init__(self, inner: EmulatorAdapter) -> None:
        self._inner = inner
        self.loaded = False  # a state loaded and no frame advanced since
        self.screens = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def load_state(self, handle: StateHandle) -> None:
        self._inner.load_state(handle)
        self.loaded = True

    def advance_frames(self, count: int) -> None:
        self._inner.advance_frames(count)
        if count > 0:
            self.loaded = False

    def screen(self) -> ScreenImage:
        self.screens += 1
        return self._inner.screen()


class Strict(Wrapped):
    """Raises when the screen is read after a load with no frame advanced since."""

    def screen(self) -> ScreenImage:
        if self.loaded:
            raise ScreenAfterLoadError("the screen was read right after a state was loaded")
        return super().screen()


class Stale(Wrapped):
    """After a load, until a frame is advanced, shows the picture from before the load (as the
    real EmuHawk does)."""

    def __init__(self, inner: EmulatorAdapter) -> None:
        super().__init__(inner)
        self.old: ScreenImage | None = None
        self.stale_reads = 0

    def load_state(self, handle: StateHandle) -> None:
        if not self.loaded:  # the picture shown when the load came
            self.old = self._inner.screen()
        super().load_state(handle)

    def screen(self) -> ScreenImage:
        if self.loaded and self.old is not None:
            self.stale_reads += 1
            self.screens += 1
            return self.old
        return super().screen()


def wrap(kind: Callable[[EmulatorAdapter], Wrapped], inner: EmulatorAdapter) -> Any:
    return kind(inner)


def test_the_wrappers_do_what_they_say() -> None:
    game, start = slide()
    game.advance_frames(1)
    strict = wrap(Strict, game)
    strict.screen()  # no load yet
    strict.load_state(start)
    with pytest.raises(ScreenAfterLoadError):
        strict.screen()
    strict.advance_frames(1)
    strict.screen()
    game, start = slide()
    game.set_buttons([b for b in game.capabilities.buttons if b.name == "Right"])
    game.advance_frames(40)
    game.set_buttons(())
    moved = game.screen()
    stale = wrap(Stale, game)
    stale.load_state(start)
    assert stale.screen() == moved  # the picture from before the load
    assert game.screen() != moved
    stale.advance_frames(1)
    assert stale.screen() == game.screen()


# --- the practice game, through the lab's own seven steps ----------------------------------------

# The practice game's own setback place is used as the level value too, for the search with a
# level value: one the line never raises, so the search runs its whole budget by the level
# route's rules (no ``held_most``). Nothing of the game's is read but what the lab found.
BUDGET = 9000


def on_practice(seed: int, runs: Callable[[Any, Any, Any, StateHandle], Any]) -> Any:
    """The practice game brought to play and through the lab's seven steps; at step 5, from the
    place the lab asks from, ``runs(adapter, moves, setback, start)`` is called and its answer
    returned (the lab's own search then goes on as asked)."""
    real = find_clean_line
    answers: list[Any] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        answers.append(runs(args[0], args[1], args[2], kwargs["start"]))
        return real(*args, **kwargs)

    patch = pytest.MonkeyPatch()
    patch.setattr(demonstration, "find_clean_line", spy)
    try:
        game = PracticeAdapter(seed)
        bring_to_play(game)
        demonstrate(game, settings=PRACTICE)
    finally:
        patch.undo()
    (answer,) = answers
    return answer


def search(
    adapter: Any, moves: Any, setback: Any, start: StateHandle, *, ground: bool, level: bool
) -> tuple[bool, tuple[tuple[str, ...], ...], int, int, int]:
    line = find_clean_line(
        adapter,
        moves,
        setback,
        setback if level else None,
        start=start,
        budget=BUDGET,
        seed=3,
        ground=ground,
    )
    row: tuple[bool, tuple[tuple[str, ...], ...], int, int, int] = as_row(line)
    return row


CASES = [(g, lv) for g in (True, False) for lv in (True, False)]


# --- AC 1: no screen read right after a load -----------------------------------------------------


def test_ac1_on_the_practice_game_no_screen_is_read_after_a_load() -> None:
    def runs(adapter: Any, moves: Any, setback: Any, start: StateHandle) -> Any:
        out = []
        for ground, level in CASES:
            strict = wrap(Strict, adapter)
            row = search(strict, moves, setback, start, ground=ground, level=level)
            plain = search(adapter, moves, setback, start, ground=ground, level=level)
            out.append((row, plain, strict.screens))
        return out

    for row, plain, screens in on_practice(13, runs):
        assert row == plain
        assert screens > 0  # the screen was read, only never right after a load
        assert row[2] >= BUDGET


@pytest.mark.parametrize(("ground", "level"), CASES)
def test_ac1_on_the_slide_no_screen_is_read_after_a_load(ground: bool, level: bool) -> None:
    for seed in (0, 1):
        game, start = slide(hazards={f: 0 for f in range(400, 30_000, 900)})
        strict = wrap(Strict, game)
        row = as_row(
            find_clean_line(
                strict,
                MOVES,
                SETBACK,
                LEVEL_PLACE if level else None,
                start=start,
                budget=12_000,
                seed=seed,
                ground=ground,
            )
        )
        assert strict.screens > 0
        assert row[0] or row[2] >= 12_000


# --- AC 2: a stale screen after a load changes nothing -------------------------------------------


@pytest.mark.parametrize("seed", [13, 5, 7])
def test_ac2_on_the_practice_game_a_stale_screen_gives_the_same_line(seed: int) -> None:
    def runs(adapter: Any, moves: Any, setback: Any, start: StateHandle) -> Any:
        out = []
        for ground in (True, False):
            stale = wrap(Stale, adapter)
            row = search(stale, moves, setback, start, ground=ground, level=False)
            plain = search(adapter, moves, setback, start, ground=ground, level=False)
            out.append((row, plain, stale.stale_reads))
        return out

    for row, plain, stale_reads in on_practice(seed, runs):
        assert row == plain
        assert stale_reads == 0  # nothing read while the stale picture showed
        assert row[0]


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("ground", [True, False])
def test_ac2_on_the_slide_a_stale_screen_gives_the_same_line(seed: int, ground: bool) -> None:
    hazards = {f: 0 for f in range(400, 30_000, 700)}
    game, start = slide(hazards=hazards)
    plain = find_clean_line(
        game, MOVES, SETBACK, None, start=start, seed=seed, budget=20_000, ground=ground
    )
    game, start = slide(hazards=hazards)
    stale = wrap(Stale, game)
    line = find_clean_line(
        stale, MOVES, SETBACK, None, start=start, seed=seed, budget=20_000, ground=ground
    )
    assert as_row(line) == as_row(plain)
    assert stale.stale_reads == 0
    assert line.found


# --- AC 3: equal to the reference ----------------------------------------------------------------


@pytest.mark.parametrize("seed", [13, 5, 7])
def test_ac3_on_the_practice_game_the_line_is_the_references(seed: int) -> None:
    def runs(adapter: Any, moves: Any, setback: Any, start: StateHandle) -> Any:
        lab = search(adapter, moves, setback, start, ground=True, level=False)
        want = oracle(adapter, moves, setback, start=start, budget=BUDGET, seed=3)
        stale = oracle(wrap(Stale, adapter), moves, setback, start=start, budget=BUDGET, seed=3)
        return lab, want, stale

    lab, want, stale = on_practice(seed, runs)
    assert lab == want == stale
    assert lab[0]


@pytest.mark.parametrize("seed", [0, 3, 4])
def test_ac3_on_the_slide_the_line_is_the_references(seed: int) -> None:
    hazards = {f: 200 for f in range(150, 40_000, 300)}  # steps taken back (T-756b's)
    game, start = slide(hazards=hazards)
    lab = find_clean_line(
        game, MOVES, SETBACK, None, start=start, seed=seed, budget=20_000, ground=True
    )
    game, start = slide(hazards=hazards)
    assert as_row(lab) == oracle(game, MOVES, SETBACK, start=start, seed=seed, budget=20_000)
    game, start = slide(hazards=hazards)
    stale = wrap(Stale, game)
    assert as_row(lab) == oracle(stale, MOVES, SETBACK, start=start, seed=seed, budget=20_000)
    assert lab.found
    assert lab.backs > 0


# --- AC 4: which picture a step is measured from -------------------------------------------------


class Pictures:
    """``picture`` and ``shift`` made the test's own: each picture taken is the next whole
    number (1, 2, ...: tried step i takes 2i + 1 at its 6th move and 2i + 2 at its 12th) and
    every shift asked is written down as (before, after) and is 0. The setback value after each
    tried step is the next of ``after`` (5 otherwise; 5 at a look)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, after: list[int]) -> None:
        self.taken = 0
        self.asked: list[tuple[Any, int]] = []
        self.after = list(after)
        self.in_step = False
        monkeypatch.setattr(clean_run, "picture", self.picture)
        monkeypatch.setattr(clean_run, "shift", self.shift)
        monkeypatch.setattr(clean_run, "_value", self.value)

    def picture(self, adapter: EmulatorAdapter) -> int:
        self.taken += 1
        if self.taken % 2 == 0:  # the step's last picture: its value is read next
            self.in_step = True
        return self.taken

    def shift(self, before: Any, after: Any, axis: int) -> int:
        if axis == 1:  # each pair is asked across, then down
            self.asked.append((before, after))
        return 0

    def value(self, adapter: EmulatorAdapter, place: Any) -> int:
        if self.in_step:
            self.in_step = False
            return self.after.pop(0) if self.after else 5
        return 5

    def measured(self, step: int) -> list[tuple[Any, int]]:
        """The pairs measured in tried step ``step`` (from 0)."""
        first, last = 2 * step + 1, 2 * step + 2
        return [pair for pair in self.asked if pair[1] in (first, last)]


@pytest.mark.parametrize("seed", [0, 1, 3])  # seeds whose tried steps all differ
def test_ac4_the_picture_a_step_is_measured_from(
    monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    """From the start four steps, the first kept (step 0); from it twelve that all fall, so the
    line goes back to the start; from the start again four (16 to 19), the first kept; from it
    four (20 to 23)."""
    after = [5] * 4 + [4] * CLEAN_TRIES + [5] * 8
    script = Pictures(monkeypatch, after)
    game, start = COURSE.course(hazards={})
    budget = 3 * ROUND + CLEAN_TRIES * CLEAN_STEP
    line = find_clean_line(
        game, MOVES, SETBACK, None, start=start, budget=budget, seed=seed, ground=True
    )
    assert line.backs == 1
    assert line.played == budget
    back = 4 + CLEAN_TRIES
    assert kept(line, game) == [back, back + 4]
    # A step from the starting point: only from its 6th move's picture to its 12th's.
    for step in (0, 1, 2, 3, back, back + 1, back + 2, back + 3):
        assert script.measured(step) == [(2 * step + 1, 2 * step + 2)]
    # A step from a kept step: from that step's last picture (step 0's 12th move's: 2).
    for step in range(4, back):
        assert script.measured(step) == [(2, 2 * step + 1), (2 * step + 1, 2 * step + 2)]
    # After the step taken back: from the step kept after it (``back``'s last picture).
    last = 2 * back + 2
    for step in range(back + 4, back + 8):
        assert script.measured(step) == [(last, 2 * step + 1), (2 * step + 1, 2 * step + 2)]
    assert script.taken == 2 * (back + 8)  # two pictures a tried step, none at a load
    assert len(script.asked) == 2 * (back + 8) - 8  # the eight steps from the start: one each


def test_ac4_with_ground_off_no_picture_is_taken(monkeypatch: pytest.MonkeyPatch) -> None:
    script = Pictures(monkeypatch, [])
    game, start = COURSE.course(hazards={})
    find_clean_line(game, MOVES, SETBACK, None, start=start, budget=ROUND * 3, seed=0)
    assert script.taken == 0
    assert script.asked == []


# --- AC 5: ground False is the line as it was ----------------------------------------------------


class Sights(Wrapped):
    """Writes down the screen when each state is saved and the screen when it is loaded again
    (read inside the load, once a frame has shown it: the one loaded at once on this game)."""

    def __init__(self, inner: EmulatorAdapter) -> None:
        super().__init__(inner)
        self.saved: dict[str, ScreenImage] = {}
        self.same = self.different = 0

    def save_state(self) -> StateHandle:
        handle: StateHandle = self._inner.save_state()
        self.saved[handle.id] = self._inner.screen()
        return handle

    def load_state(self, handle: StateHandle) -> None:
        super().load_state(handle)
        if handle.id in self.saved:
            if self._inner.screen() == self.saved[handle.id]:
                self.same += 1
            else:
                self.different += 1


@pytest.mark.parametrize("level", [True, False])
def test_ac5_ground_false_reads_the_same_sight_earlier_on_the_practice_game(
    level: bool,
) -> None:
    """With ``ground`` False the sight is read just before the save where it was read after the
    load; on the practice game the screen then is the same picture, so the line is ``main``'s
    (and the oracle's without ground)."""

    def runs(adapter: Any, moves: Any, setback: Any, start: StateHandle) -> Any:
        sights = wrap(Sights, adapter)
        row = search(sights, moves, setback, start, ground=False, level=level)
        want = (
            None
            if level
            else oracle(adapter, moves, setback, start=start, budget=BUDGET, seed=3, ground=False)
        )
        return row, want, sights.same, sights.different

    row, want, same, different = on_practice(13, runs)
    assert same > 0
    assert different == 0
    if want is not None:
        assert row == want
