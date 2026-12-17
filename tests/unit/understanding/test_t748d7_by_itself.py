"""T-748d7: a setback's fall is one the game comes back from by itself.

``candidates`` counts a small fall only across a stretch that ended by itself (its ``pressed``
False: the game gave control back with no press); a rise or a big fall across such a stretch
counts against the value with the changes in control; a change across a stretch the lab
pressed its way back at (the end of a go) counts with the small falls. The finding's claim
counts the times the game gave control back by itself (the round's ``stretches - by_press``).

Every record here is made by hand in the test and every game is scripted in the test: nothing
in it is any real game's.
"""

from __future__ import annotations

import dataclasses
import logging
import random
from collections.abc import Collection, Mapping, Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.core import Button, Capabilities, Capability, Frame, GameId, MemoryRegion
from ai_goblin_gamer.player import demonstration
from ai_goblin_gamer.player import learning as learning_module
from ai_goblin_gamer.player.learning import GameEnvironment
from ai_goblin_gamer.understanding import (
    IN_CONTROL_SHARE,
    SETBACK,
    Check,
    Confidence,
    Notebook,
    PlayRecord,
    ProofVerdict,
    SetbackCandidate,
    SetbackProof,
    SetbackRound,
    SetbackSearch,
    Stretch,
    find_setback,
    setback_candidates,
    setback_place,
    setbacks,
)
from ai_goblin_gamer.understanding.starting import SMALL_FALL

HANDLE = StateHandle("kept")
ITSELF = "itself"  # a check away in a stretch that ended by itself
PRESS = "press"  # a check away in a stretch the lab pressed its way back at


# --- records made by hand -----------------------------------------------------------------------


def record_of(
    checks: Sequence[tuple[bool, Mapping[str, bytes]]], pressed: Collection[int] = ()
) -> PlayRecord:
    """A record of these checks with its stretches as the long play makes them (from the last
    check in control before checks away to the first check in control after them); those whose
    indexes are in ``pressed`` the lab pressed its way back at."""
    made = []
    stretches: list[Stretch] = []
    last_held: int | None = None
    opened: int | None = None
    for index, (held, memory) in enumerate(checks):
        made.append(Check(index * 100, held, dict(memory)))
        if held:
            if opened is not None:
                by_press = len(stretches) in pressed
                stretches.append(Stretch(opened, index, by_press, 0, HANDLE, HANDLE))
                opened = None
            last_held = index
        elif opened is None and last_held is not None:
            opened = last_held
    return PlayRecord(tuple(made), tuple(stretches), len(made) * 100, 1, False)


def story(*tokens: int | str, size: int = 2) -> PlayRecord:
    """A record of one area "RAM": each number a check in control with byte 0 at that value
    (the other bytes 0); each ``ITSELF`` or ``PRESS`` a check away, its stretch of that kind
    (the check away takes the last value; the change across shows at the next check in
    control)."""
    checks: list[tuple[bool, Mapping[str, bytes]]] = []
    pressed: set[int] = set()
    stretches = 0
    away = False
    value = 0
    for token in tokens:
        if isinstance(token, str):
            checks.append((False, {"RAM": bytes([value] + [0] * (size - 1))}))
            if checks[0][0]:
                away = True
            if token == PRESS:
                pressed.add(stretches)
            continue
        value = token
        checks.append((True, {"RAM": bytes([value] + [0] * (size - 1))}))
        if away:
            stretches += 1
            away = False
    return record_of(checks, pressed)


def staircase(start: int, falls: int, kind: str = ITSELF) -> list[int | str]:
    """``falls`` small falls of 1 from ``start``, each across a stretch of the kind."""
    tokens: list[int | str] = [start]
    for k in range(1, falls + 1):
        tokens += [kind, start - k]
    return tokens


def candidate(**fields: Any) -> SetbackCandidate:
    whole: dict[str, Any] = {
        "region": "RAM",
        "address": 0,
        "rises": 0,
        "big_falls": 0,
        "in_control": 0,
    }
    whole.update(fields)
    return SetbackCandidate(**whole)


def only(record: PlayRecord) -> SetbackCandidate:
    found = setback_candidates(record)
    assert len(found) == 1, found
    return found[0]


# --- AC 1 ---------------------------------------------------------------------------------------


def test_ac1_two_falls_across_stretches_that_ended_by_themselves_are_a_candidate() -> None:
    record = story(5, ITSELF, 4, ITSELF, 3)
    assert [s.pressed for s in record.stretches] == [False, False]
    assert only(record) == candidate(
        falls=2,
        fell_at=(0, 1),
        lowest=3,
        highest=5,
        fell_from=5,  # Updated on purpose by T-751d (new field)
    )


def test_ac1_the_same_falls_across_pressed_stretches_are_none() -> None:
    record = story(5, PRESS, 4, PRESS, 3)
    assert [s.pressed for s in record.stretches] == [True, True]
    assert setback_candidates(record) == ()


# --- AC 2 ---------------------------------------------------------------------------------------


def test_ac2_a_small_fall_across_a_pressed_stretch_is_not_in_the_candidate() -> None:
    record = story(5, ITSELF, 4, ITSELF, 3, PRESS, 2)
    assert [s.pressed for s in record.stretches] == [False, False, True]
    assert only(record) == candidate(
        falls=2,
        fell_at=(0, 1),
        lowest=2,
        highest=5,
        fell_from=5,  # Updated on purpose by T-751d (new field)
    )


def test_ac2_a_small_fall_across_a_pressed_stretch_breaks_the_staircase() -> None:
    record = story(5, ITSELF, 4, PRESS, 3, ITSELF, 2)
    assert [s.pressed for s in record.stretches] == [False, True, False]
    assert setback_candidates(record) == ()
    # the same with the middle fall by itself is one
    assert only(story(5, ITSELF, 4, ITSELF, 3, ITSELF, 2)).falls == 3


# --- AC 3 ---------------------------------------------------------------------------------------


def test_ac3_a_rise_across_a_stretch_that_ended_by_itself_counts_against() -> None:
    assert setback_candidates(story(5, ITSELF, 4, ITSELF, 3, ITSELF, 6)) == ()


def test_ac3_the_same_rise_across_a_pressed_stretch_counts_for() -> None:
    record = story(5, ITSELF, 4, ITSELF, 3, PRESS, 6)
    assert only(record) == candidate(
        falls=2,
        rises=1,
        fell_at=(0, 1),
        lowest=3,
        highest=6,
        fell_from=5,  # Updated on purpose by T-751d (new field)
    )


def test_ac3_ten_falls_and_one_rise_by_itself_kept_nine_not() -> None:
    assert IN_CONTROL_SHARE == (1, 10)
    ten = story(*staircase(30, 10), ITSELF, 40)
    assert only(ten) == candidate(
        falls=10,
        rises=1,
        fell_at=tuple(range(10)),
        lowest=20,
        highest=40,
        fell_from=30,  # Updated on purpose by T-751d (new field)
    )
    assert setback_candidates(story(*staircase(30, 9), ITSELF, 40)) == ()


def test_ac3_a_big_fall_by_itself_counts_the_same_as_a_rise() -> None:
    drop = SMALL_FALL + 1
    ten = story(*staircase(60, 10), ITSELF, 50 - drop)
    assert only(ten) == candidate(
        falls=10,
        big_falls=1,
        fell_at=tuple(range(10)),
        lowest=50 - drop,
        highest=60,
        fell_from=60,  # Updated on purpose by T-751d (new field)
    )
    assert setback_candidates(story(*staircase(60, 9), ITSELF, 51 - drop)) == ()
    # a fall of SMALL_FALL by itself is a small fall: an eleventh, not against it
    assert only(story(*staircase(60, 9), ITSELF, 51 - SMALL_FALL)).falls == 10


def pressed_changes(count: int) -> list[int | str]:
    """``count`` changes across pressed stretches: up to 30 and down to 10, in turn."""
    tokens: list[int | str] = []
    for k in range(count):
        tokens += [PRESS, 30 if k % 2 == 0 else 10]
    return tokens


def test_ac3_one_change_in_control_two_falls_and_eight_pressed_changes_kept_seven_not() -> None:
    # Updated on purpose by T-754a (plan change 2): the change in control is a rise (3 to 4), as
    # a small fall in control (3 to 2) is no longer held against a value with 2 falls across
    # stretches; "3, 2" below was the old change, and lowest was 2
    eight = story(5, ITSELF, 4, ITSELF, 3, 4, *pressed_changes(8))
    assert only(eight) == candidate(
        falls=2,
        rises=4,
        big_falls=4,
        in_control=1,
        fell_at=(0, 1),
        lowest=3,
        highest=30,
        fell_from=5,  # Updated on purpose by T-751d (new field)
    )
    assert setback_candidates(story(5, ITSELF, 4, ITSELF, 3, 4, *pressed_changes(7))) == ()


# --- AC 4 ---------------------------------------------------------------------------------------


def test_ac4_rises_and_big_falls_count_every_stretch() -> None:
    # 10 falls by itself; a rise by itself; a rise and a big fall across pressed stretches
    record = story(*staircase(30, 10), ITSELF, 25, PRESS, 60, PRESS, 40)
    assert [s.pressed for s in record.stretches] == [False] * 11 + [True, True]
    assert only(record) == candidate(
        falls=10,
        rises=2,
        big_falls=1,
        fell_at=tuple(range(10)),
        lowest=20,
        highest=60,
        fell_from=30,  # Updated on purpose by T-751d (new field)
    )


def column_record(
    areas: Mapping[str, Sequence[Sequence[int]]], same_go: int, pressed: Collection[int]
) -> PlayRecord:
    """A check in control for each value of each byte's column, with a check away between two,
    but none between value ``same_go`` and the next (two checks in control in a row)."""
    count = len(next(iter(areas.values()))[0])
    checks: list[tuple[bool, Mapping[str, bytes]]] = []
    for index in range(count):
        memory = {name: bytes(column[index] for column in cols) for name, cols in areas.items()}
        if index and index != same_go + 1:
            checks.append((False, checks[-1][1]))
        checks.append((True, memory))
    return record_of(checks, pressed)


def test_ac4_the_order_is_as_before() -> None:
    # 13 checks in control, a check away between two but between the fourth and fifth: 11
    # stretches, 0 to 3 by themselves, 4 to 10 pressed; the values go back up at a press
    constant = [9] * 13
    three = [5, 4, 3, 2, 2, 2, 9, 9, 9, 9, 9, 9, 9]
    four = [6, 5, 4, 3, 3, 2, 9, 9, 9, 9, 9, 9, 9]
    # three falls, one change in control (2 to 1), then 7 changes across pressed stretches
    once = [5, 4, 3, 2, 1, 1, 30, 10, 40, 20, 50, 30, 60]
    areas = {
        "Work": [constant, three, three],  # listed first: the record's order, not the name's
        "Cart": [three, four, once, constant],
    }
    record = column_record(areas, same_go=3, pressed=range(4, 11))
    assert len(record.stretches) == 11
    assert [s.pressed for s in record.stretches] == [False] * 4 + [True] * 7
    found = setback_candidates(record)
    assert [(c.region, c.address, c.falls, c.in_control) for c in found] == [
        ("Cart", 1, 4, 0),  # most falls first
        ("Work", 1, 3, 0),  # then fewest in control, then the areas in the record's order
        ("Work", 2, 3, 0),  # then the address
        ("Cart", 0, 3, 0),
        ("Cart", 2, 3, 1),
    ]
    assert (found[-1].rises, found[-1].big_falls, found[-1].fell_at) == (4, 3, (0, 1, 2))


def main_rule(record: PlayRecord) -> tuple[SetbackCandidate, ...]:
    """``candidates`` with T-748d2's rule (``main`` before T-748d7): its three rule lines, on the
    whole table of every area."""
    if not record.checks or not record.stretches:
        return ()
    held = np.array([c.held for c in record.checks], dtype=bool)
    steps = held[:-1] & held[1:]
    before_at = np.array([s.before for s in record.stretches], dtype=np.intp)
    after_at = np.array([s.after for s in record.stretches], dtype=np.intp)
    share, whole = IN_CONTROL_SHARE
    found: list[tuple[int, SetbackCandidate]] = []
    for order, name in enumerate(record.checks[0].memory):
        values = np.stack(
            [np.frombuffer(c.memory[name], dtype=np.uint8) for c in record.checks]
        ).astype(np.int16)
        if values.shape[1] == 0:
            continue

        # Updated on purpose by T-754c: 0 then 255 is -1, and a change that is not then a small
        # fall onto the first check's value is none; the lines were:
        #     in_control = (values[1:] != values[:-1])[steps].sum(axis=0)
        #     step_change = (values[1:] - values[:-1])[steps]
        #     change = afters - befores
        def wrapped_and_reset(
            b: npt.NDArray[np.int16], a: npt.NDArray[np.int16], start: npt.NDArray[np.int16]
        ) -> npt.NDArray[np.int16]:
            c = np.where((b == 0) & (a == 255), -1, a - b)
            again = (c != 0) & ~((c < 0) & (c >= -SMALL_FALL)) & (a == start)
            return np.where(again, 0, c).astype(np.int16)

        step_change = wrapped_and_reset(values[:-1][steps], values[1:][steps], values[0])
        in_control = (step_change != 0).sum(axis=0)
        # Updated on purpose by T-754a (plan change 2): the small falls in control
        small_in = ((step_change < 0) & (step_change >= -SMALL_FALL)).sum(axis=0)
        befores, afters = values[before_at], values[after_at]
        change = wrapped_and_reset(befores, afters, values[0])
        # T-748d2's three lines:
        small = (change < 0) & (change >= -SMALL_FALL)
        falls, rises = small.sum(axis=0), (change > 0).sum(axis=0)
        big_falls = (change < -SMALL_FALL).sum(axis=0)
        # Updated on purpose by T-754a (plan change 2); the line was:
        # kept = (falls >= 2) & (in_control * whole <= (falls + rises + big_falls) * share)
        against = np.where(small_in <= falls, in_control - small_in, in_control)
        kept = (falls >= 2) & (against * whole <= (falls + rises + big_falls) * share)
        kept &= setbacks._staircase(befores, afters, small)
        lowest, highest = values.min(axis=0), values.max(axis=0)
        for address in np.flatnonzero(kept).tolist():
            found.append(
                (
                    order,
                    SetbackCandidate(
                        name,
                        address,
                        int(falls[address]),
                        int(rises[address]),
                        int(big_falls[address]),
                        int(in_control[address]),
                        tuple(np.flatnonzero(small[:, address]).tolist()),
                        int(lowest[address]),
                        int(highest[address]),
                        # Updated on purpose by T-754a (plan change 2): the new field
                        fell_in_control=int(small_in[address]),
                    ),
                )
            )
    found.sort(key=lambda item: (-item[1].falls, item[1].in_control, item[0], item[1].address))
    return tuple(c for _, c in found)


def as_main(found: tuple[SetbackCandidate, ...]) -> tuple[SetbackCandidate, ...]:
    """Updated on purpose by T-751d: the candidates without ``fell_from``, the new last field
    that ``main``'s rule never had (each one's own is checked by T-751d's finder tests)."""
    return tuple(dataclasses.replace(c, fell_from=0) for c in found)


def falls_only_record(seed: int) -> PlayRecord:
    """A random record with no pressed stretch, whose values only ever stay or fall by 1 to
    ``SMALL_FALL`` (in control too): no rise and no big fall."""
    rng = random.Random(seed)
    count = rng.randint(2, 60)
    held = [rng.random() < 0.6 for _ in range(count)]
    sizes = {"RAM": rng.randint(1, 10), "WORK": rng.randint(0, 3)}
    value = {name: [rng.randint(130, 250) for _ in range(size)] for name, size in sizes.items()}
    checks: list[tuple[bool, Mapping[str, bytes]]] = []
    for is_held in held:
        fall = 0.03 if is_held else 0.35
        for values in value.values():
            for i in range(len(values)):
                if rng.random() < fall:
                    values[i] -= rng.choice((1, 1, 2))
        checks.append((is_held, {name: bytes(values) for name, values in value.items()}))
    return record_of(checks)


def no_rise_nor_big_fall(record: PlayRecord) -> bool:
    for s in record.stretches:
        for name in record.checks[0].memory:
            before = record.checks[s.before].memory[name]
            after = record.checks[s.after].memory[name]
            if any(b - a > 0 or b - a < -SMALL_FALL for a, b in zip(before, after, strict=True)):
                return False
    return not any(s.pressed for s in record.stretches)


# Updated on purpose by T-754a (plan change 3): seeds range(60), was range(40)
@pytest.mark.parametrize("seed", range(60))
def test_ac4_as_main_on_records_with_no_press_rise_or_big_fall(seed: int) -> None:
    record = falls_only_record(seed)
    assert no_rise_nor_big_fall(record)
    # Updated on purpose by T-751d: assert setback_candidates(record) == main_rule(record)
    assert as_main(setback_candidates(record)) == main_rule(record)


def test_ac4_the_random_records_give_candidates_and_none() -> None:
    # Updated on purpose by T-754a (plan change 3): seeds range(60), was range(40)
    found = [main_rule(falls_only_record(seed)) for seed in range(60)]
    assert sum(1 for f in found if f) >= 5
    assert sum(1 for f in found if not f) >= 5


def test_ac4_as_main_on_the_hand_made_records_with_no_press_rise_or_big_fall() -> None:
    for record in (
        story(5, ITSELF, 4, ITSELF, 3),
        story(*staircase(30, 10)),
        story(5, ITSELF, 4, ITSELF, ITSELF, 3, 2, ITSELF, 1),
        story(5, ITSELF, 4, 3, ITSELF, 2),
    ):
        assert no_rise_nor_big_fall(record)
        # Updated on purpose by T-751d: assert setback_candidates(record) == main_rule(record)
        assert as_main(setback_candidates(record)) == main_rule(record)


# --- scripted games -----------------------------------------------------------------------------

GAME = GameId("TEST", "crc32", "0748d7b1")
BUTTONS = tuple(Button(n) for n in ("Left", "Right", "Up", "A"))
LEFT, RIGHT, UP, A = BUTTONS
# The bytes: what part of the game it is in, the place Right and Left steer, a clock that runs
# in play, the count that falls by one when the character is caught, the frames left away.
PHASE, PLACE, CLOCK, COUNT, AWAY_LEFT = range(5)
SIZE = 8
PLAY, AWAY, WAITING = range(3)
AWAY_FRAMES = 150
GO = 4  # the count at the start of a go
SIGN = (("RAM", PLACE, "Right", "Left"),)
MOVES: tuple[tuple[Button, ...], ...] = ((LEFT,), (RIGHT,), (UP,), (LEFT, UP), (RIGHT, UP))


class Caught(EmulatorAdapter):
    """In play from frame 0: Right raises ``PLACE`` and Left lowers it, and the clock runs.
    Holding Up gets the character caught: ``COUNT`` falls by one and nothing answers for
    ``AWAY_FRAMES`` frames. Then, by ``back``: "goes", the game gives control back by itself
    unless the count has run out to 0, when the go has ended: it waits until A is held and the
    next go starts with the count at ``GO``; "press", it waits until A is held after every
    catch, and the count goes on down."""

    def __init__(self, back: str) -> None:
        super().__init__()
        self.back = back
        self.ram = bytearray(SIZE)
        self.ram[PLACE], self.ram[COUNT] = 100, GO if back == "goes" else 200
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0
        self.writes = 0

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
        for _ in range(count):
            self._tick()
            self.frame += 1

    def _tick(self) -> None:
        ram = self.ram
        if ram[PHASE] == WAITING:
            if A in self.held:
                ram[PHASE] = PLAY
                if self.back == "goes":
                    ram[COUNT] = GO
            return
        if ram[PHASE] == AWAY:
            ram[AWAY_LEFT] -= 1
            if ram[AWAY_LEFT] == 0:
                ends = self.back == "press" or ram[COUNT] == 0
                ram[PHASE] = WAITING if ends else PLAY
            return
        if UP in self.held:
            ram[COUNT] = (ram[COUNT] - 1) % 256
            ram[PHASE], ram[AWAY_LEFT] = AWAY, AWAY_FRAMES
            return
        ram[PLACE] = (ram[PLACE] + (RIGHT in self.held) - (LEFT in self.held)) % 256
        ram[CLOCK] = (ram[CLOCK] + 1) % 256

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
        handle = StateHandle(f"c{self.made}")
        self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]


def connected(back: str) -> Caught:
    game = Caught(back)
    game.connect()
    return game


def without_rises_nor_big_falls(record: PlayRecord) -> tuple[PlayRecord, list[int]]:
    """The record with only the bytes that never rise nor fall far across a stretch, as one
    area "KEPT" (their order kept), and their addresses."""
    name = next(iter(record.checks[0].memory))
    columns = [
        address
        for address in range(len(record.checks[0].memory[name]))
        if all(
            -SMALL_FALL
            <= record.checks[s.after].memory[name][address]
            - record.checks[s.before].memory[name][address]
            <= 0
            for s in record.stretches
        )
    ]
    checks = tuple(
        Check(c.frame, c.held, {"KEPT": bytes(c.memory[name][a] for a in columns)})
        for c in record.checks
    )
    return dataclasses.replace(record, checks=checks), columns


def test_ac4_as_main_on_a_long_play_of_a_scripted_game() -> None:
    # a long play of a game that gives control back by itself every time (the count starts
    # high enough not to run out): no pressed stretch; the bytes that rise or fall far across
    # a stretch (the place the lab steered before a catch) taken out
    game = Caught("goes")
    game.ram[COUNT] = 250
    game.connect()
    record = setbacks.long_play(game, SIGN, MOVES, frames=6_000, seed=3)
    assert record is not None
    try:
        assert len(record.stretches) >= 5
        assert not any(s.pressed for s in record.stretches)
        kept, columns = without_rises_nor_big_falls(record)
        assert COUNT in columns
        assert PLACE not in columns
        assert no_rise_nor_big_fall(kept)
        found = setback_candidates(kept)
        assert [columns[c.address] for c in found] == [COUNT]
        # Updated on purpose by T-751d: assert found == main_rule(kept)
        assert as_main(found) == main_rule(kept)
        # on the whole record the two differ only by what rises across a stretch by itself
        assert [c.address for c in setback_candidates(record)] == [COUNT]
    finally:
        record.release(game)


# --- AC 5: the claims ---------------------------------------------------------------------------

COUNT_CANDIDATE = SetbackCandidate("RAM", COUNT, 4, 2, 0, 1, (0, 1, 3, 5), 190, 200)


def round_of(**fields: Any) -> SetbackRound:
    whole: dict[str, Any] = {
        "frames": 60_000,
        "seed": 0,
        "played": 60_000,
        "checks": 600,
        "stretches": 9,
        "by_press": 3,
        "not_back": False,
        "candidates": (COUNT_CANDIDATE,),
        "proofs": (SetbackProof(ProofVerdict.PROVED, (0, 1), 12, 6, 0, 0, 6, 1_200),),
    }
    whole.update(fields)
    return SetbackRound(**whole)


def test_ac5_found() -> None:
    played = round_of()
    assert played.stretches - played.by_press == 6
    assert SetbackSearch((played,)).claim() == (
        "RAM 0x0003 goes down at a setback: in a long play of 60,000 frames it fell at 4 of the "
        "6 times the game gave control back by itself and changed 1 times while in control; "
        "avoiding the setback at 2 of them kept it the same"
    )


def test_ac5_found_the_count_is_the_last_rounds() -> None:
    first = round_of(stretches=40, by_press=4, candidates=(), proofs=())
    last = round_of(played=300_000, frames=300_000, seed=1, stretches=2_100, by_press=1_000)
    assert SetbackSearch((first, last)).claim() == (
        "RAM 0x0003 goes down at a setback: in a long play of 300,000 frames it fell at 4 of the "
        "1,100 times the game gave control back by itself and changed 1 times while in control; "
        "avoiding the setback at 2 of them kept it the same"
    )


def test_ac5_no_candidate() -> None:
    played = round_of(played=41_234, candidates=(), proofs=())
    assert SetbackSearch((played,)).claim() == (
        "not found: no value fell at two or more of the 6 times the game gave control back by "
        "itself in 41,234 frames of play"
    )


def test_ac5_never_lost_control() -> None:
    played = round_of(stretches=0, by_press=0, candidates=(), proofs=())
    assert SetbackSearch((played,)).claim() == (
        "not found: the lab never lost control in 60,000 frames of play"
    )


def test_ac5_not_shown_and_refuted() -> None:
    shown = SetbackProof(ProofVerdict.NOT_SHOWN, (), 10, 0, 0, 0, 10, 1_000)
    assert SetbackSearch((round_of(proofs=(shown,)),)).claim() == (
        "not found: 1 value fell when the lab lost control, but avoiding the setback did not "
        "show which one counts them"
    )
    refuted = dataclasses.replace(shown, verdict=ProofVerdict.REFUTED)
    other = dataclasses.replace(COUNT_CANDIDATE, address=5)
    two = round_of(candidates=(COUNT_CANDIDATE, other), proofs=(refuted, shown))
    assert SetbackSearch((two,)).claim() == (
        "not found: 2 values fell when the lab lost control, but avoiding the setback did not "
        "show which one counts them; RAM 0x0003 also fell while the lab kept control"
    )


def test_ac5_the_stopped_tail_stays() -> None:
    tail = "; the long play stopped after 41,234 frames: nothing got the lab back into play"
    played = round_of(played=41_234, not_back=True, candidates=(), proofs=())
    assert SetbackSearch((played,)).claim() == (
        "not found: no value fell at two or more of the 6 times the game gave control back by "
        f"itself in 41,234 frames of play{tail}"
    )
    never = dataclasses.replace(played, stretches=0, by_press=0)
    assert SetbackSearch((never,)).claim() == (
        f"not found: the lab never lost control in 41,234 frames of play{tail}"
    )


def test_ac5_the_finding_has_the_claim() -> None:
    search = SetbackSearch((round_of(),))
    finding = search.to_finding()
    assert finding.claim == search.claim()
    assert finding.confidence is Confidence.CONFIRMED
    unknown = SetbackSearch((round_of(candidates=(), proofs=()),)).to_finding()
    assert unknown.claim == (
        "not found: no value fell at two or more of the 6 times the game gave control back by "
        "itself in 60,000 frames of play"
    )


# --- AC 6: end to end ---------------------------------------------------------------------------


def step_2(game: Caught, monkeypatch: pytest.MonkeyPatch) -> tuple[str, Notebook]:
    """The runner's step 2 on the setback (``demonstration._find_setback``) on a fresh notebook,
    the game's sign of play given as the notebook would give it."""
    monkeypatch.setattr(demonstration, "play_sign", lambda book: SIGN)
    book = Notebook(GAME)
    state = SimpleNamespace(
        adapter=game,
        notebook=book,
        now=lambda text: None,
        settings=SimpleNamespace(setback_rounds=(6_000, 6_000)),
    )
    return demonstration._find_setback(state), book  # type: ignore[arg-type]


def practice_lines(game: Caught, book: Notebook, caplog: pytest.LogCaptureFixture) -> list[str]:
    """Practice's lines at its first start on this game and notebook."""
    caplog.clear()
    env = GameEnvironment(game, book, start=game.save_state(), action_frames=2)
    with caplog.at_level(logging.INFO, logger=learning_module.LOG.name):
        env.reset()
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("Practice: ")]


def test_ac6_a_value_that_falls_only_where_the_lab_presses_is_not_found(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    game = connected("press")
    found = find_setback(game, SIGN, MOVES, rounds=(6_000, 6_000))
    assert found is not None
    for played in found.rounds:
        assert played.stretches >= 2
        assert played.by_press == played.stretches  # every catch needed a press
        assert played.candidates == ()
    assert found.found is None
    finding = found.to_finding()
    assert finding.claim.startswith("not found: no value fell at two or more of the 0 times")
    assert finding.confidence is Confidence.UNKNOWN
    assert game.writes == 0
    assert game.states == {}
    # through step 2 and practice's first start
    said, book = step_2(connected("press"), monkeypatch)
    # T-751b (step 10: the setback finding's words and counts): step 2's long play now goes on
    # from the starting point each time a go ends; still none of the times the lab lost control
    # did the game give it back by itself, so still nothing is found. Was:
    # assert said.startswith(
    #     "what goes down at a setback: not found: no value fell at two or more of the 0 times"
    # )
    assert said.startswith(
        "what goes down at a setback: not found: no value fell at two or more of the 4 times the "
        "lab lost control (0 times the game gave control back by itself, 4 times a go ended)"
    )
    assert book.get(SETBACK) is not None
    assert setback_place(book) is None
    assert practice_lines(connected("press"), book, caplog)[0] == (
        "Practice: no proven setback value; lives and health as named: lives not named, health "
        "not named"
    )


def test_ac6_a_value_that_falls_by_itself_and_is_put_back_at_a_press_is_found(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    game = connected("goes")
    found = find_setback(game, SIGN, MOVES, rounds=(6_000, 6_000))
    assert found is not None
    played = found.rounds[-1]
    assert 0 < played.by_press < played.stretches  # both kinds of stretch
    assert found.found is not None
    best, proof = found.found
    assert (best.region, best.address) == ("RAM", COUNT)
    assert proof.verdict is ProofVerdict.PROVED
    # Updated on purpose by T-754c (plan change 2c); the line was:
    # assert best.rises >= 1  # put back up at the presses
    assert best.rises == 0  # put back to its first value at the presses: set again (T-754c)
    finding = found.to_finding()
    assert finding.confidence is Confidence.CONFIRMED
    assert f"the {played.stretches - played.by_press:,} times the game gave control back by " in (
        finding.claim
    )
    assert game.writes == 0
    assert game.states == {}
    # through step 2 and practice's first start
    said, book = step_2(connected("goes"), monkeypatch)
    assert said.startswith("what goes down at a setback: RAM 0x0003 goes down at a setback: ")
    assert said.endswith("[confirmed, 2 pieces of evidence]")
    assert setback_place(book) is not None
    assert practice_lines(connected("goes"), book, caplog)[0] == (
        "Practice: a setback costs 5 (RAM 0x0003 going down, proven in step 2)"
    )
