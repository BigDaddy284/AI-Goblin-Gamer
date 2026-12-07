"""T-741 Part A (AC 1 and 2): ``moving`` holds each button once for all places.

``reference`` below is ``moving`` as it was on ``main`` before T-741 (T-736 Part F), kept here
only as the reference: one hold of ``frames`` frames for each place and button, reading one
byte a frame. ``moving`` must give exactly what it gives.

Every game here is scripted in the test; nothing in it is any real game's. ``Wide`` has one
65,536-byte area "Bus" and four buttons. Each of its bytes has a raising button, a lowering
button and a pace for each: held, the raising button adds one to it every ``pace`` frames of
holds of that button, the lowering one takes one away the same way (pace 0: never). The bytes
are worked out from the frames each button has been held, so a read costs the same whatever
was played. The practice game is reached through its adapter only.
"""

from __future__ import annotations

import contextlib
import functools
from collections import Counter
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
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
from ai_goblin_gamer.understanding import learn_controls, starting
from ai_goblin_gamer.understanding.starting import (
    MIN_MOVES,
    READ_SPAN,
    Opposed,
    _step,
    moving,
    opposed,
    reach_play,
)
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "00000741")
BUTTONS = tuple(Button(n) for n in ("Up", "Down", "Left", "Right"))
SIZE = 65_536
SEEDS = (1, 2, 3, 4, 5, 6, 7, 13, 99)


# --- the reference: ``moving`` as on main before T-741 -------------------------------------------


def _moves(
    adapter: EmulatorAdapter, button: Button, frames: int, region: str, address: int, way: int
) -> int:
    last = adapter.read_memory(region, address, 1)[0]
    moved = 0
    for _ in range(frames):
        adapter.set_buttons([button])
        adapter.advance_frames(1)
        now = adapter.read_memory(region, address, 1)[0]
        if _step(last, now) * way > 0:
            moved += 1
        last = now
    adapter.set_buttons([])
    return moved


def reference(
    adapter: EmulatorAdapter, places: Opposed, frames: int, *, least: int | None = None
) -> Opposed:
    """``moving`` as on main before T-741, word for word but for this docstring."""
    starting._whole(frames, "frames", 1)
    if least is None:
        least = MIN_MOVES
    starting._whole(least, "least", 1)
    if not places:
        return ()
    buttons = {button.name: button for button in adapter.capabilities.buttons}
    counted: dict[tuple[str, int, str, int], int] = {}
    kept = []
    back = adapter.save_state()
    try:
        for place in places:
            region, address, up, down = place
            enough = True
            for name, way in ((up, 1), (down, -1)):
                key = (region, address, name, way)
                if key not in counted:
                    if name not in buttons:
                        raise InvalidValueError(f"the emulator did not report a button {name!r}")
                    counted[key] = _moves(adapter, buttons[name], frames, region, address, way)
                    adapter.load_state(back)
                if counted[key] < least:
                    enough = False
                    break
            if enough:
                kept.append(place)
    except BaseException:
        with contextlib.suppress(GoblinError):
            adapter.set_buttons([])
            adapter.load_state(back)
        raise
    finally:
        with contextlib.suppress(GoblinError):
            adapter.release_state(back)
    return tuple(kept)


# --- the scripted game ---------------------------------------------------------------------------


class Wide(EmulatorAdapter):
    """See the module's notes. ``rules`` maps an address to (raising button, its pace, lowering
    button, its pace); every other byte stays at its start. Every request is counted in
    ``asked`` by name, and every read's length kept in ``lengths``."""

    def __init__(self, rules: dict[int, tuple[int, int, int, int]]) -> None:
        super().__init__()
        self.start = np.array([(a * 37 + 11) % 256 for a in range(SIZE)], dtype=np.int64)
        self.raise_by = np.full(SIZE, -1, dtype=np.int64)
        self.raise_pace = np.zeros(SIZE, dtype=np.int64)
        self.lower_by = np.full(SIZE, -1, dtype=np.int64)
        self.lower_pace = np.zeros(SIZE, dtype=np.int64)
        for address, (up, up_pace, down, down_pace) in rules.items():
            self.raise_by[address], self.raise_pace[address] = up, up_pace
            self.lower_by[address], self.lower_pace[address] = down, down_pace
        self.held_for = [0] * len(BUTTONS)  # frames each button has been held
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[list[int], int]] = {}
        self.made = 0
        self.asked: Counter[str] = Counter()
        self.lengths: list[int] = []

    def _do_connect(self) -> Capabilities:
        return Capabilities(frozenset(Capability), (MemoryRegion("Bus", SIZE, True),), BUTTONS)

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        self.asked["advance_frames"] += count
        for _ in range(count):
            for k, button in enumerate(BUTTONS):
                if button in self.held:
                    self.held_for[k] += 1
            self.frame += 1

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _moved(self, by: npt.NDArray[np.int64], pace: npt.NDArray[np.int64]) -> Any:
        held = np.array([*self.held_for, 0], dtype=np.int64)[by]  # -1: no button, never held
        return np.where(pace > 0, held // np.maximum(pace, 1), 0)

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        self.asked["read_memory"] += 1
        self.lengths.append(length)
        span = slice(address, address + length)
        values = (
            self.start[span]
            + self._moved(self.raise_by[span], self.raise_pace[span])
            - self._moved(self.lower_by[span], self.lower_pace[span])
        ) % 256
        return bytes(values.astype(np.uint8).tolist())

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        raise AssertionError("nothing is written")

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes(3))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        self.made += 1
        handle = StateHandle(f"w{self.made}")
        self.states[handle.id] = (list(self.held_for), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        held_for, self.frame = self.states[handle.id]
        self.held_for = list(held_for)

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]

    def _do_power_on(self) -> None:
        self.held_for = [0] * len(BUTTONS)
        self.frame = 0


UP, DOWN, LEFT, RIGHT = range(4)
NAMES = [b.name for b in BUTTONS]
PAIRS = ((RIGHT, LEFT), (UP, DOWN), (LEFT, RIGHT), (DOWN, UP), (RIGHT, UP), (UP, LEFT))
PACES = (1, 1, 2, 3, 5, 0)  # with 8 frames held: moves at 8, 8, 4, 2, 1 and 0 frames


def wide_game() -> tuple[Wide, Opposed]:
    """``Wide`` with 8,000 opposed places over its whole area, as ``opposed`` would give them:
    each address with a pair of buttons and paces drawn from a fixed sequence (no randomness),
    a few named twice with other buttons, some the wrong way round, sorted."""
    rules: dict[int, tuple[int, int, int, int]] = {}
    places: set[tuple[str, int, str, str]] = set()
    address = 3
    k = 0
    while len(places) < 8_000:
        up, down = PAIRS[k % len(PAIRS)]
        up_pace, down_pace = PACES[k % len(PACES)], PACES[(k // 7) % len(PACES)]
        rules[address] = (up, up_pace, down, down_pace)
        places.add(("Bus", address, NAMES[up], NAMES[down]))
        if k % 50 == 0:  # named the wrong way round too
            places.add(("Bus", address, NAMES[down], NAMES[up]))
        if k % 97 == 0:  # with another pair of buttons too
            other_up, other_down = PAIRS[(k + 1) % len(PAIRS)]
            places.add(("Bus", address, NAMES[other_up], NAMES[other_down]))
        address += 1 + (k * 13) % 15  # spread over the whole area, gaps of 1 to 15
        k += 1
    assert address < SIZE
    game = Wide(rules)
    game.connect()
    return game, tuple(sorted(places))[:8_000]


def run_counted(game: Wide, call: Callable[[], Opposed]) -> tuple[Opposed, Counter[str], list[int]]:
    """``call()``'s result, the requests it made and its reads' lengths; checks that the game
    is put back where it was, nothing held, no state left."""
    held_for, frame, states = list(game.held_for), game.frame, dict(game.states)
    asked_before, lengths_before = Counter(game.asked), len(game.lengths)
    result = call()
    assert (game.held_for, game.frame, game.states) == (held_for, frame, states)
    assert game.held == frozenset()
    return result, game.asked - asked_before, game.lengths[lengths_before:]


# --- AC 1: the same result as the reference ------------------------------------------------------


@pytest.mark.parametrize("least", [1, MIN_MOVES])
def test_ac1_eight_thousand_places_over_a_large_area_as_the_reference(least: int) -> None:
    game, places = wide_game()
    assert len(places) == 8_000
    assert len({(r, a) for r, a, _, _ in places}) < 8_000  # some places named twice
    assert {u for _, _, u, _ in places} | {d for _, _, _, d in places} == set(NAMES)
    expected, _, _ = run_counted(game, lambda: reference(game, places, 8, least=least))
    got, _, _ = run_counted(game, lambda: moving(game, places, 8, least=least))
    assert got == expected
    assert 0 < len(got) < len(places)  # some places kept and some not


def test_ac1_least_1_keeps_more_than_min_moves_and_both_as_the_reference() -> None:
    game, places = wide_game()
    some = places[::40]  # 200 places: the reference is quick enough to try every least
    results = {}
    for least in (1, 2, 3, MIN_MOVES, 8, 9):
        expected = reference(game, some, 8, least=least)
        assert moving(game, some, 8, least=least) == expected
        results[least] = expected
    assert len(results[1]) > len(results[MIN_MOVES]) > len(results[8]) > 0
    assert results[9] == ()  # no byte moves at more frames than it was held
    assert moving(game, some, 8) == results[MIN_MOVES]  # least None: MIN_MOVES


def test_ac1_empty_places_play_and_read_nothing() -> None:
    game, _ = wide_game()
    for least in (None, 1, MIN_MOVES):
        got, asked, _ = run_counted(game, functools.partial(moving, game, (), 8, least=least))
        assert got == ()
        assert asked == Counter()


def test_ac1_each_way_counted_from_its_own_buttons_hold() -> None:
    """A byte raised by one button and lowered by another: named with its buttons the right
    way round it is kept; named the wrong way round, or with a button that does nothing to it,
    it is not (as the reference)."""
    game = Wide({10: (RIGHT, 1, LEFT, 1), 20: (UP, 1, DOWN, 0), 30: (DOWN, 1, UP, 1)})
    game.connect()
    places: Opposed = (
        ("Bus", 10, "Right", "Left"),
        ("Bus", 10, "Left", "Right"),
        ("Bus", 20, "Up", "Down"),
        ("Bus", 30, "Down", "Up"),
        ("Bus", 30, "Down", "Left"),
        ("Bus", 30, "Right", "Up"),
    )
    expected = reference(game, places, 6)
    assert expected == (("Bus", 10, "Right", "Left"), ("Bus", 30, "Down", "Up"))
    assert moving(game, places, 6) == expected


@pytest.mark.parametrize("seed", SEEDS)
def test_ac1_the_practice_game_at_the_way_in_moment_as_the_reference(
    seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The practice game's way in, with every call ``reach_play`` makes to ``moving`` checked
    against the reference from the same moment; then, at the moment the way in ends, the bytes
    ``opposed`` gives there, with ``least`` 1 and ``MIN_MOVES``."""
    calls: list[tuple[Opposed, Opposed]] = []

    def checked(adapter: EmulatorAdapter, places: Opposed, frames: int, **kw: Any) -> Opposed:
        expected = reference(adapter, places, frames, **kw)
        got = moving(adapter, places, frames, **kw)
        assert got == expected
        calls.append((places, got))
        return got

    game = PracticeAdapter(seed)
    game.connect()
    game.power_on()
    monkeypatch.setattr(starting, "moving", checked)
    found = reach_play(game)
    monkeypatch.undo()
    assert found.shows_play
    assert any(kept for _, kept in calls)  # the way in's moment kept a sign
    effects = learn_controls(game, frames=found.frames)
    game.set_buttons([])
    places = opposed(effects)
    assert places
    for least in (1, MIN_MOVES):
        expected = reference(game, places, found.frames, least=least)
        assert moving(game, places, found.frames, least=least) == expected
    assert moving(game, places, found.frames) == found.opposed


# --- AC 2: at most one hold per button -----------------------------------------------------------


def test_ac2_one_hold_per_button_where_the_reference_holds_over_100_times_more() -> None:
    game, places = wide_game()
    buttons = {u for _, _, u, _ in places} | {d for _, _, _, d in places}
    _, new, lengths = run_counted(game, lambda: moving(game, places, 8))
    _, old, _ = run_counted(game, lambda: reference(game, places, 8))
    assert new["advance_frames"] <= len(buttons) * 8
    assert old["advance_frames"] > 100 * new["advance_frames"]
    # Each read covers at most READ_SPAN bytes; the area's 65,536 bytes take 16 reads a frame
    # at most, before each hold and after each of its frames.
    assert max(lengths) <= READ_SPAN
    assert new["read_memory"] <= len(buttons) * (8 + 1) * (SIZE // READ_SPAN)


def test_ac2_a_button_no_place_needs_is_not_held() -> None:
    """A place whose raising button didn't move it is not kept, and its lowering button is not
    held for it (as the reference: that way is never looked at)."""
    game = Wide({5: (RIGHT, 0, LEFT, 1)})
    game.connect()
    places: Opposed = (("Bus", 5, "Right", "Left"),)
    got, asked, _ = run_counted(game, lambda: moving(game, places, 6))
    assert got == reference(game, places, 6) == ()
    assert asked["advance_frames"] == 6  # Right alone


def test_ac2_an_unknown_button_refused_as_the_reference_and_the_game_put_back() -> None:
    game = Wide({5: (RIGHT, 1, LEFT, 1)})
    game.connect()
    for places in (
        (("Bus", 5, "Right", "Jump"),),
        (("Bus", 5, "Jump", "Left"),),
    ):
        for call in (reference, moving):
            with pytest.raises(InvalidValueError, match="did not report a button 'Jump'"):
                run_counted(game, functools.partial(call, game, places, 6))
            assert game.states == {}
            assert (game.held_for, game.frame, game.held) == ([0, 0, 0, 0], 0, frozenset())
    # The raising button didn't move it: the unknown lowering one is never asked about.
    still = Wide({5: (RIGHT, 0, LEFT, 1)})
    still.connect()
    unknown: Opposed = (("Bus", 5, "Right", "Jump"),)
    assert moving(still, unknown, 6) == reference(still, unknown, 6) == ()


def test_ac2_spans_split_at_read_span() -> None:
    assert starting._spans([]) == []
    assert starting._spans([7]) == [(7, 1)]
    assert starting._spans([9, 3, 3, 5]) == [(3, 7)]
    assert starting._spans([0, READ_SPAN - 1]) == [(0, READ_SPAN)]
    assert starting._spans([0, READ_SPAN]) == [(0, 1), (READ_SPAN, 1)]
    assert starting._spans([0, 100, READ_SPAN + 50, 2 * READ_SPAN + 49]) == [
        (0, 101),
        (READ_SPAN + 50, READ_SPAN),
    ]
