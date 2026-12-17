"""T-748d2: the candidates from a long play's record. From a ``PlayRecord`` (T-748d1), the values
that behave like a count of setbacks: they fell a little across two or more stretches without
control, hardly ever changed while the lab was in control, and stepped down more than once
before they went back up (``candidates``, exported as ``setback_candidates``).

Every record here is made by hand in the test: no emulator, and nothing in it is any game's.
"""

from __future__ import annotations

import random
import time
from collections.abc import Collection, Mapping, Sequence
from typing import Any

import numpy as np
import pytest

from ai_goblin_gamer.adapters import StateHandle
from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.understanding import (
    IN_CONTROL_SHARE,
    Check,
    PlayRecord,
    SetbackCandidate,
    Stretch,
    setback_candidates,
    setbacks,
)
from ai_goblin_gamer.understanding.starting import SMALL_FALL

HANDLE = StateHandle("kept")


class Away:
    """A check without control in a story; its values are the last check's unless given.
    ``pressed``: the stretch it is in is one the lab pressed its way back at (T-748d7)."""

    def __init__(self, *values: int, pressed: bool = False) -> None:
        self.values = values
        self.pressed = pressed


AWAY = Away()
# Updated on purpose by T-748d7 (plan change 1): a check away in a stretch the lab pressed its
# way back at, where a story's value is put back up (as at a new go on the real games)
PRESS = Away(pressed=True)


def record_of(
    checks: Sequence[tuple[bool, Mapping[str, bytes]]],
    frames: Sequence[int] = (),
    pressed: Collection[int] = (),
) -> PlayRecord:
    """A record of these checks (in control or not, and the memory), with its stretches as the
    long play makes them: from the last check in control before checks away to the first check
    in control after them. The stretches whose indexes are in ``pressed`` are ones the lab
    pressed its way back at, the others ended by themselves (T-748d7)."""
    made = []
    stretches: list[Stretch] = []  # T-748d7: typed, as its length is read below
    last_held: int | None = None
    opened: int | None = None
    for index, (held, memory) in enumerate(checks):
        frame = frames[index] if frames else index * 100
        made.append(Check(frame, held, dict(memory)))
        if held:
            if opened is not None:
                # Updated on purpose by T-748d7 (plan change 1): the stretch may be pressed
                # stretches.append(Stretch(opened, index, False, 0, HANDLE, HANDLE))
                by_press = len(stretches) in pressed
                stretches.append(Stretch(opened, index, by_press, 0, HANDLE, HANDLE))
                opened = None
            last_held = index
        elif opened is None and last_held is not None:
            opened = last_held
    return PlayRecord(tuple(made), tuple(stretches), len(made) * 100, 1, False)


def story(*tokens: int | Sequence[int] | Away, size: int = 4, area: str = "RAM") -> PlayRecord:
    """A record of one area: each number (or sequence, the first bytes) a check in control with
    those values, the other bytes 0; each ``Away`` a check without control; a stretch with a
    pressed ``Away`` in it (``PRESS``) is one the lab pressed its way back at (T-748d7)."""
    checks: list[tuple[bool, Mapping[str, bytes]]] = []
    last = [0] * size
    pressed: set[int] = set()
    stretches = 0  # the stretches closed so far
    away = False  # a stretch is open: a check away after a check in control
    seen_held = False
    for token in tokens:
        if isinstance(token, Away):
            values = list(token.values) + last[len(token.values) :] if token.values else last
            checks.append((False, {area: bytes(values)}))
            last = values
            away = away or seen_held
            if token.pressed and away:
                pressed.add(stretches)
            continue
        given = [token] if isinstance(token, int) else list(token)
        last = given + [0] * (size - len(given))
        checks.append((True, {area: bytes(last)}))
        if away:
            stretches += 1
            away = False
        seen_held = True
    return record_of(checks, pressed=pressed)


def only(record: PlayRecord) -> SetbackCandidate:
    found = setback_candidates(record)
    assert len(found) == 1, found
    return found[0]


# --- AC 1: a count that steps down and goes back up -------------------------------------------


def test_ac1_the_constants() -> None:
    assert IN_CONTROL_SHARE == (1, 10)
    assert vars(setbacks)["SMALL_FALL"] is SMALL_FALL
    assert SMALL_FALL == 16
    assert setbacks.Candidate is SetbackCandidate
    assert setbacks.candidates is setback_candidates


def test_ac1_three_falls_then_back_up() -> None:
    # the value starts at 4, goes 3, 2, 1 across stretches 0 to 2 and back to 3 across stretch 3
    # (the plan's AC 1 as the planner corrected it), never changing in control
    # Updated on purpose by T-748d7 (plan change 1): back up across a pressed stretch
    # record = story(4, 4, AWAY, 3, 3, AWAY, AWAY, 2, AWAY, 1, 1, 1, AWAY, 3, 3)
    record = story(4, 4, AWAY, 3, 3, AWAY, AWAY, 2, AWAY, 1, 1, 1, PRESS, 3, 3)
    assert len(record.stretches) == 4
    assert [s.pressed for s in record.stretches] == [False, False, False, True]
    assert only(record) == SetbackCandidate(
        region="RAM",
        address=0,
        falls=3,
        rises=1,
        big_falls=0,
        in_control=0,
        fell_at=(0, 1, 2),
        lowest=1,
        highest=4,
        fell_from=4,  # Updated on purpose by T-751d: the new last field (was its default, 0)
    )


def test_ac1_the_cycle_three_two_one_back_to_three() -> None:
    # Updated on purpose by T-748d7 (plan change 1): back up across a pressed stretch
    # record = story(3, AWAY, 2, AWAY, 1, AWAY, 3)
    # Updated on purpose by T-754c (plan change 2a): back up to 4, as back to 3, the first
    # value, is now a setting-again (no rise); the lines were:
    # record = story(3, AWAY, 2, AWAY, 1, PRESS, 3)
    # assert (found.fell_at, found.lowest, found.highest) == ((0, 1), 1, 3)
    record = story(3, AWAY, 2, AWAY, 1, PRESS, 4)
    found = only(record)
    assert (found.falls, found.rises, found.big_falls, found.in_control) == (2, 1, 0, 0)
    assert (found.fell_at, found.lowest, found.highest) == ((0, 1), 1, 4)


def test_ac1_lowest_and_highest_are_over_every_check_away_ones_too() -> None:
    record = story(4, Away(9), 3, AWAY, 2, Away(0), 2)
    found = only(record)
    assert (found.lowest, found.highest) == (0, 9)
    assert (found.falls, found.rises) == (2, 0)


def test_ac1_a_value_that_never_moves_or_moves_in_control_is_none() -> None:
    # byte 0 the count; byte 1 never moves; byte 2 a clock that runs in control and across too
    tokens: list[Any] = []
    for step in range(6):
        tokens += [(5 - step, 7, step * 3), (5 - step, 7, step * 3 + 1), AWAY]
    tokens.append((0, 7, 40))
    found = setback_candidates(story(*tokens))
    assert [(c.region, c.address) for c in found] == [("RAM", 0)]


# --- AC 2: each rule alone keeps a value out ---------------------------------------------------


def test_ac2_only_one_small_fall_is_not_enough() -> None:
    assert setback_candidates(story(3, AWAY, 2, AWAY, 2, AWAY, 2)) == ()
    # with a second it is
    assert only(story(3, AWAY, 2, AWAY, 1, AWAY, 1)).falls == 2


def tenth(in_control_changes: int) -> PlayRecord:
    """Ten small falls in a staircase, then the value changed in control so many times."""
    tokens: list[Any] = []
    for value in range(12, 2, -1):
        tokens += [value, AWAY]
    tokens.append(2)
    for change in range(in_control_changes):
        tokens.append(20 + change)
    return story(*tokens)


def test_ac2_changes_in_control_at_most_a_tenth_of_those_across() -> None:
    assert only(tenth(0)).in_control == 0
    exactly = only(tenth(1))  # 1 in control, 10 across: exactly a tenth, kept
    assert (exactly.in_control, exactly.falls) == (1, 10)
    assert setback_candidates(tenth(2)) == ()  # 2 of 10: more than a tenth
    assert setback_candidates(tenth(5)) == ()


def test_ac2_the_tenth_counts_rises_and_big_falls_too() -> None:
    # Updated on purpose by T-748d7 (plan change 1): the share's two sides are now the changes
    # in control and the rises and big falls across stretches that ended by themselves, against
    # the small falls and the changes across stretches the lab pressed at. The old lines:
    #     # 2 small falls, 1 change in control; 8 more changes across, rises and big falls
    #     # (40 to 20)
    #     tokens: list[Any] = [5, AWAY, 4, AWAY, 3, 1]
    #     for _ in range(4):
    #         tokens += [AWAY, 40, AWAY, 20]
    #     found = only(story(*tokens))
    #     assert (found.falls, found.rises, found.big_falls, found.in_control) == (2, 4, 4, 1)
    #     # without them it is out
    #     assert setback_candidates(story(5, AWAY, 4, AWAY, 3, 1)) == ()
    def pressed_changes(count: int) -> list[Any]:
        # ``count`` changes across pressed stretches, rises and big falls (40 to 20)
        tokens: list[Any] = []
        for k in range(count):
            tokens += [PRESS, 40 if k % 2 == 0 else 20]
        return tokens

    # Updated on purpose by T-754a (plan change 2): the change in control is a rise (3 to 4), as
    # a small fall in control (3 to 1) is no longer held against a value with 2 falls across
    # stretches; in the lines below "3, 1" was the old change. The old line here:
    #     found = only(story(5, AWAY, 4, AWAY, 3, 1, *pressed_changes(8)))
    # 2 small falls, 1 change in control; 8 changes across pressed stretches: exactly a tenth
    found = only(story(5, AWAY, 4, AWAY, 3, 4, *pressed_changes(8)))
    assert (found.falls, found.rises, found.big_falls, found.in_control) == (2, 4, 4, 1)
    # with 7: out; without them: out
    assert setback_candidates(story(5, AWAY, 4, AWAY, 3, 4, *pressed_changes(7))) == ()
    assert setback_candidates(story(5, AWAY, 4, AWAY, 3, 4)) == ()
    # the same 8 changes across stretches that ended by themselves count on the other side
    by_itself = [AWAY if isinstance(t, Away) else t for t in pressed_changes(8)]
    assert setback_candidates(story(5, AWAY, 4, AWAY, 3, 4, *by_itself)) == ()
    # a rise across a stretch that ended by itself in place of the change in control: the same
    found = only(story(5, AWAY, 4, AWAY, 3, AWAY, 30, *pressed_changes(8)))
    assert (found.falls, found.rises, found.big_falls, found.in_control) == (2, 5, 4, 0)
    assert setback_candidates(story(5, AWAY, 4, AWAY, 3, AWAY, 30, *pressed_changes(7))) == ()
    # and a big fall there too
    found = only(story(45, AWAY, 44, AWAY, 43, AWAY, 20, *pressed_changes(8)))
    assert (found.falls, found.rises, found.big_falls, found.in_control) == (2, 4, 5, 0)
    assert setback_candidates(story(45, AWAY, 44, AWAY, 43, AWAY, 20, *pressed_changes(7))) == ()
    # ten small falls against one change by itself or in control: kept; nine: out
    ten = [v for value in range(14, 3, -1) for v in (value, AWAY)][:-1]
    assert only(story(*ten, AWAY, 30)).falls == 10
    # Updated on purpose by T-754a (plan change 2): the change in control is a rise (4 to 6), as
    # a small fall in control (4 to 2) is no longer held against; the old lines:
    #     assert only(story(*ten, 2)).falls == 10
    #     assert setback_candidates(story(*ten[2:], 2)) == ()
    assert only(story(*ten, 6)).falls == 10
    assert setback_candidates(story(*ten[2:], AWAY, 30)) == ()
    assert setback_candidates(story(*ten[2:], 6)) == ()


def test_ac2_a_value_that_flips_has_no_staircase() -> None:
    tokens: list[Any] = []
    for _ in range(8):
        tokens += [5, AWAY, 4, AWAY]
    tokens.append(5)
    assert setback_candidates(story(*tokens)) == ()


def test_ac2_two_small_falls_with_a_rise_between_have_no_staircase() -> None:
    assert setback_candidates(story(5, AWAY, 4, AWAY, 6, AWAY, 5)) == ()


def test_ac2_a_change_in_control_between_two_falls_breaks_the_staircase() -> None:
    # 5 to 4 across a stretch, 4 to 9 in control, 9 to 8 across the next: two small falls in a
    # row, but the second doesn't start where the first ended; the flips after give the changes
    # across that keep it within a tenth, and have no staircase of their own
    # Updated on purpose by T-748d7 (plan change 1): the flips are across pressed stretches
    tokens: list[Any] = [5, AWAY, 4, 9, AWAY, 8]
    for _ in range(5):
        # tokens += [AWAY, 9, AWAY, 8]
        tokens += [PRESS, 9, PRESS, 8]
    assert setback_candidates(story(*tokens)) == ()
    # the same without the change in control is a candidate
    tokens = [5, AWAY, 4, AWAY, 3]
    for _ in range(5):
        # tokens += [AWAY, 9, AWAY, 8]
        tokens += [PRESS, 9, PRESS, 8]
    assert only(story(*tokens)).in_control == 0


def test_ac2_a_fall_of_seventeen_is_big_and_sixteen_small() -> None:
    big = story(40, AWAY, 23, AWAY, 6)
    assert setback_candidates(big) == ()
    small = only(story(40, AWAY, 24, AWAY, 8))
    assert (small.falls, small.big_falls) == (2, 0)
    # Updated on purpose by T-748d7 (plan change 1): the big fall across a pressed stretch
    # mixed = only(story(40, AWAY, 23, AWAY, 22, AWAY, 21))
    mixed = only(story(40, PRESS, 23, AWAY, 22, AWAY, 21))
    assert (mixed.falls, mixed.big_falls, mixed.fell_at) == (2, 1, (1, 2))


def test_ac2_the_difference_is_plain_with_no_wrap() -> None:
    # 0 to 255 is a rise of 255, not a fall of 1; 255 to 0 a big fall, not a rise of 1
    # Updated on purpose by T-748d7 (plan change 1): the rise and the big fall across pressed
    # stretches
    # found = only(story(3, AWAY, 2, AWAY, 1, AWAY, 0, AWAY, 255))
    # Updated on purpose by T-754c (0 to 255 is now a fall by one): 255 moved to 254, and
    # 255, 254 to 254, 253; the lines were:
    # found = only(story(3, AWAY, 2, AWAY, 1, AWAY, 0, PRESS, 255))
    # assert (found.lowest, found.highest) == (0, 255)
    # assert setback_candidates(story(1, AWAY, 0, AWAY, 255, AWAY, 254)) == ()
    found = only(story(3, AWAY, 2, AWAY, 1, AWAY, 0, PRESS, 254))
    assert (found.falls, found.rises, found.big_falls) == (3, 1, 0)
    assert (found.lowest, found.highest) == (0, 254)
    assert setback_candidates(story(1, AWAY, 0, AWAY, 254, AWAY, 253)) == ()
    # found = only(story(3, AWAY, 2, AWAY, 1, AWAY, 255, AWAY, 0))
    found = only(story(3, AWAY, 2, AWAY, 1, PRESS, 255, PRESS, 0))
    assert (found.falls, found.rises, found.big_falls) == (2, 1, 1)


# --- AC 3: stretches it doesn't change across -------------------------------------------------


def test_ac3_stretches_without_a_change_between_two_falls_keep_the_staircase() -> None:
    found = only(story(5, AWAY, 5, AWAY, 4, AWAY, 4, AWAY, 4, AWAY, 3, AWAY, 3))
    assert (found.falls, found.fell_at) == (2, (1, 4))


# --- AC 4: the way back's second check ---------------------------------------------------------


def way_back_record(away_value: int, back_value: int) -> PlayRecord:
    """In control at 0 (value 5) and 100 (5); away at 200 to 1,300 (the first away check
    ``away_value``, then the last); the way back's second check at 1,300 in control
    (``back_value``); then in control at 1,400, away at 1,500, in control at 1,600 (one less)."""
    checks: list[tuple[bool, Mapping[str, bytes]]] = [
        (True, {"RAM": bytes([5])}),
        (True, {"RAM": bytes([5])}),
    ]
    frames = [0, 100]
    for k in range(12):
        checks.append((False, {"RAM": bytes([away_value])}))
        frames.append(200 + k * 100)
    checks.append((True, {"RAM": bytes([back_value])}))  # the second check, same play frame
    frames.append(1300)
    checks += [
        (True, {"RAM": bytes([back_value])}),
        (False, {"RAM": bytes([back_value])}),
        (True, {"RAM": bytes([back_value - 1])}),
    ]
    frames += [1400, 1500, 1600]
    return record_of(checks, frames)


def test_ac4_the_way_backs_second_check_is_no_step_in_control() -> None:
    record = way_back_record(away_value=9, back_value=4)
    assert record.checks[13].frame == record.checks[14].frame == 1300
    assert [(s.before, s.after) for s in record.stretches] == [(1, 14), (15, 17)]
    # 2 falls, no rise: a single change counted in control would be more than a tenth
    found = only(record)
    assert (found.falls, found.in_control, found.fell_at) == (2, 0, (0, 1))
    assert (found.lowest, found.highest) == (3, 9)


def test_ac4_nor_is_the_step_from_the_last_check_away() -> None:
    # the away check before it differs from the second check; neither step counts in control
    record = way_back_record(away_value=4, back_value=4)
    assert only(record).in_control == 0


def test_ac4_the_step_after_the_second_check_counts() -> None:
    # two checks in control next to each other after the way back: that step counts
    checks: list[tuple[bool, Mapping[str, bytes]]] = [
        (True, {"RAM": bytes([5])}),
        (False, {"RAM": bytes([5])}),
        (True, {"RAM": bytes([4])}),
        (True, {"RAM": bytes([7])}),
        (False, {"RAM": bytes([7])}),
        (True, {"RAM": bytes([6])}),
    ]
    record = record_of(checks, [0, 100, 100, 200, 300, 300])
    # 2 small falls but no staircase (it changed in control between), and a change in control
    assert setback_candidates(record) == ()


# --- AC 5: the order, two areas, no stretch, not a record -------------------------------------


def columns_record(
    areas: Mapping[str, Sequence[Sequence[int]]],
    held: Sequence[bool],
    pressed: Collection[int] = (),
) -> PlayRecord:
    """A record from each area's bytes' values at every check (a column per byte); the
    stretches in ``pressed`` are ones the lab pressed its way back at (T-748d7)."""
    checks: list[tuple[bool, Mapping[str, bytes]]] = []
    for index, is_held in enumerate(held):
        memory = {name: bytes(column[index] for column in cols) for name, cols in areas.items()}
        checks.append((is_held, memory))
    return record_of(checks, pressed=pressed)


def segments(*values: int | tuple[int, int]) -> list[int]:
    """One byte over the layout ``layout_held``: each value a pair of checks in control (one
    number: both the same; a pair: the first then the second), and a check away after each but
    the last with the second's value."""
    found: list[int] = []
    for index, value in enumerate(values):
        first, second = value if isinstance(value, tuple) else (value, value)
        found += [first, second]
        if index < len(values) - 1:
            found.append(second)
    return found


def layout_held(count: int) -> list[bool]:
    return ([True, True, False] * count)[:-1]


def test_ac5_the_order() -> None:
    # Updated on purpose by T-748d7 (plan change 1): the values go back up, rise and fall far
    # only across stretches the lab pressed at (5 onwards), each held one or two goes longer
    # first so that its small falls stay across stretches that ended by themselves. The old
    # lines:
    #     count = 12
    #     constant = [9] * count
    #     four_falls = [6, 5, 4, 3, 2, *constant[5:]]
    #     three_falls = [5, 4, 3, 2, *constant[4:]]
    #     one_in_control: list[int | tuple[int, int]] = [
    #         5, 4, 3, (2, 1), 30, 10, 40, 20, 50, 30, 60, 60
    #     ]
    count = 14
    constant = [9] * count
    four_falls = [6, 5, 4, 3, 2, 2, *constant[6:]]
    three_falls = [5, 4, 3, 2, 2, 2, *constant[6:]]
    # three falls and one change in control, kept within a tenth by rises and big falls
    one_in_control: list[int | tuple[int, int]] = [
        5, 4, 3, (2, 1), 1, 1, 30, 10, 40, 20, 50, 30, 60, 60
    ]  # fmt: skip
    areas = {
        # listed first, though its name sorts after the other's; its byte at a higher address
        "Work": [
            segments(*constant),
            segments(*constant),
            segments(*constant),
            segments(*three_falls),
        ],
        "Cart": [
            segments(*constant),
            segments(*three_falls),
            segments(*one_in_control),
            segments(*four_falls),
            segments(*constant),
            segments(*three_falls),
        ],
    }
    # record = columns_record(areas, layout_held(count))
    record = columns_record(areas, layout_held(count), pressed=range(5, count - 1))
    assert len(record.stretches) == count - 1
    found = setback_candidates(record)
    assert [(c.region, c.address, c.falls, c.in_control) for c in found] == [
        ("Cart", 3, 4, 0),  # most falls first
        ("Work", 3, 3, 0),  # then fewest in control, then the areas in the record's order
        ("Cart", 1, 3, 0),  # then the address
        ("Cart", 5, 3, 0),
        ("Cart", 2, 3, 1),
    ]
    assert (found[-1].rises, found[-1].big_falls) == (4, 3)


def test_ac5_two_areas_each_byte_its_own() -> None:
    record = record_of(
        [
            (True, {"A": bytes([0, 3]), "B": bytes([8, 0, 0])}),
            (False, {"A": bytes([0, 3]), "B": bytes([8, 0, 0])}),
            (True, {"A": bytes([0, 2]), "B": bytes([8, 0, 0])}),
            (False, {"A": bytes([0, 2]), "B": bytes([8, 0, 0])}),
            (True, {"A": bytes([0, 2]), "B": bytes([8, 0, 7])}),
            (False, {"A": bytes([0, 2]), "B": bytes([8, 0, 7])}),
            (True, {"A": bytes([0, 1]), "B": bytes([8, 0, 6])}),
            (False, {"A": bytes([0, 1]), "B": bytes([8, 0, 6])}),
            (True, {"A": bytes([0, 1]), "B": bytes([8, 0, 5])}),
        ],
        # Updated on purpose by T-748d7 (plan change 1): B's rise across a pressed stretch
        pressed={1},
    )
    found = setback_candidates(record)
    assert [(c.region, c.address, c.falls, c.fell_at) for c in found] == [
        ("A", 1, 2, (0, 2)),
        ("B", 2, 2, (2, 3)),
    ]
    # B's byte 2 rose across stretch 1, then fell across 2 and 3; it never changed in control
    assert found[1].in_control == 0
    assert found[1].rises == 1


def test_ac5_a_record_with_no_stretch_has_no_candidate() -> None:
    assert setback_candidates(story(5, 4, 3, 2, 1)) == ()
    assert setback_candidates(story(5, AWAY, AWAY)) == ()  # never back: no stretch
    assert setback_candidates(PlayRecord((), (), 0, 1, False)) == ()


@pytest.mark.parametrize(
    "thing", [None, 42, "record", (), [], {"checks": ()}, Check(0, True, {"RAM": b"\x00"})]
)
def test_ac5_not_a_play_record_is_refused(thing: Any) -> None:
    with pytest.raises(InvalidValueError):
        setback_candidates(thing)


def test_ac5_a_record_whose_checks_differ_in_areas_is_refused() -> None:
    record = record_of(
        [(True, {"RAM": b"\x05"}), (False, {"RAM": b"\x05"}), (True, {"RAM": b"\x04\x00"})]
    )
    with pytest.raises(InvalidValueError):
        setback_candidates(record)
    renamed = record_of(
        [(True, {"RAM": b"\x05"}), (False, {"RAM": b"\x05"}), (True, {"WORK": b"\x04"})]
    )
    with pytest.raises(InvalidValueError):
        setback_candidates(renamed)


@pytest.mark.parametrize("index", [-1, 3, 7])
def test_ac5_a_stretch_outside_the_record_is_refused(index: int) -> None:
    checks = tuple(Check(k * 100, True, {"RAM": b"\x05"}) for k in range(3))
    record = PlayRecord(checks, (Stretch(0, index, False, 0, HANDLE, HANDLE),), 300, 1, False)
    with pytest.raises(InvalidValueError):
        setback_candidates(record)


def test_ac5_the_candidate_type_is_frozen() -> None:
    found = only(story(3, AWAY, 2, AWAY, 1))
    with pytest.raises(AttributeError):
        found.falls = 9  # type: ignore[misc]
    assert isinstance(found.fell_at, tuple)
    assert all(type(v) is int for v in (found.falls, found.address, found.lowest))


def test_ac5_the_record_is_left_as_it_was() -> None:
    record = story(3, AWAY, 2, AWAY, 1)
    before = (record.checks, record.stretches)
    setback_candidates(record)
    setback_candidates(record)
    assert (record.checks, record.stretches) == before


# --- the rule against a plain reading of it, on many small records ----------------------------


def wrapped_and_reset(before: int, after: int, start: int) -> int:
    """T-754c's change, in plain Python: 0 then 255 is -1; then a change that is not a small
    fall and lands on ``start`` (the value at the first check) is 0."""
    change = -1 if (before, after) == (0, 255) else after - before
    if change != 0 and not -SMALL_FALL <= change < 0 and after == start:
        return 0
    return change


def plain(record: PlayRecord) -> list[tuple[Any, ...]]:
    """The rule read byte by byte in plain Python (as the planner's reference script); T-748d7's
    rule (plan change 1): a small fall only across a stretch that ended by itself; a rise or big
    fall there counts with the changes in control, a change across a pressed stretch with the
    small falls."""
    names = list(record.checks[0].memory)
    found = []
    for order, name in enumerate(names):
        for address in range(len(record.checks[0].memory[name])):
            values = [c.memory[name][address] for c in record.checks]
            held = [c.held for c in record.checks]
            # Updated on purpose by T-754c: a change is counted after the wrap and the
            # setting-again (``wrapped_and_reset``); the lines were:
            #     if held[i] and held[i + 1] and values[i] != values[i + 1]
            #     if held[i] and held[i + 1] and -SMALL_FALL <= values[i + 1] - values[i] < 0
            in_control = sum(
                1
                for i in range(len(values) - 1)
                if held[i]
                and held[i + 1]
                and wrapped_and_reset(values[i], values[i + 1], values[0])
            )
            # Updated on purpose by T-754a (plan change 2): the small falls in control
            small_in = sum(
                1
                for i in range(len(values) - 1)
                if held[i]
                and held[i + 1]
                and -SMALL_FALL <= wrapped_and_reset(values[i], values[i + 1], values[0]) < 0
            )
            falls = rises = big = other = new_go = 0
            fell_at = []
            staircase = False
            after_fall = None
            for j, s in enumerate(record.stretches):
                # Updated on purpose by T-754c; the lines were:
                #     change = values[s.after] - values[s.before]
                #     if change == 0:
                #         continue
                change = wrapped_and_reset(values[s.before], values[s.after], values[0])
                if values[s.after] == values[s.before]:
                    continue
                if change == 0:  # set again: on neither side, and it ends a run of falls
                    after_fall = None
                    continue
                rises += change > 0
                big += change < -SMALL_FALL
                if s.pressed:
                    new_go += 1
                    after_fall = None
                elif -SMALL_FALL <= change < 0:
                    falls += 1
                    fell_at.append(j)
                    if after_fall is not None and after_fall == values[s.before]:
                        staircase = True
                    after_fall = values[s.after]
                else:
                    other += 1
                    after_fall = None
            # Updated on purpose by T-748d7 (plan change 1); T-748d2's lines were:
            #     if -SMALL_FALL <= change < 0:
            #         falls += 1
            #         fell_at.append(j)
            #         if after_fall is not None and after_fall == values[s.before]:
            #             staircase = True
            #         after_fall = values[s.after]
            #     else:
            #         rises += change > 0
            #         big += change < 0
            #         after_fall = None
            # if falls >= 2 and in_control * 10 <= falls + rises + big and staircase:
            # Updated on purpose by T-754a (plan change 2); T-748d7's line was:
            # if falls >= 2 and (in_control + other) * 10 <= falls + new_go and staircase:
            against = (in_control - small_in if small_in <= falls else in_control) + other
            if falls >= 2 and against * 10 <= falls + new_go and staircase:
                found.append(
                    (
                        order,
                        name,
                        address,
                        falls,
                        rises,
                        big,
                        in_control,
                        tuple(fell_at),
                        min(values),
                        max(values),
                        small_in,  # Updated on purpose by T-754a (plan change 2): the new field
                    )
                )
    found.sort(key=lambda f: (-f[3], f[6], f[0], f[2]))
    return [f[1:] for f in found]


def random_record(seed: int) -> PlayRecord:
    # Updated on purpose by T-748d7 (plan change 1): every stretch is pressed or not at random,
    # and the values change the more as a count of setbacks would across a stretch that ended
    # by itself (small falls) or a pressed one (put back up, wrapped), and seldom otherwise, so
    # that the rule's two kinds of stretch are tried on every seed and candidates are found
    # (with T-748d2's rule's records, the new rule almost never finds one). The old lines:
    #     rng = random.Random(seed)
    #     count = rng.randint(2, 60)
    #     held = [rng.random() < 0.6 for _ in range(count)]
    #     sizes = {"RAM": rng.randint(1, 12), "WORK": rng.randint(0, 4)}
    #     value = {name: [rng.randint(0, 6) for _ in range(size)] for name, size in sizes.items()}
    #     checks: list[tuple[bool, Mapping[str, bytes]]] = []
    #     for is_held in held:
    #         for values in value.values():
    #             for i in range(len(values)):
    #                 roll = rng.random()
    #                 if roll < 0.25:
    #                     values[i] = max(0, values[i] - rng.choice((1, 1, 2, 17)))
    #                 elif roll < 0.32:
    #                     values[i] = min(255, values[i] + rng.randint(1, 40))
    #                 elif roll < 0.34:
    #                     values[i] = rng.choice((0, 255))
    #         checks.append((is_held, {name: bytes(values) for name, values in value.items()}))
    #     return record_of(checks)
    rng = random.Random(seed)
    count = rng.randint(2, 60)
    held = [rng.random() < 0.6 for _ in range(count)]
    sizes = {"RAM": rng.randint(1, 12), "WORK": rng.randint(0, 4)}
    value = {name: [rng.randint(0, 6) for _ in range(size)] for name, size in sizes.items()}
    checks: list[tuple[bool, Mapping[str, bytes]]] = []
    pressed: set[int] = set()
    stretches = 0
    away = False  # a stretch is open
    by_press = False  # the open stretch is pressed
    for index, is_held in enumerate(held):
        if not is_held and not away and index > 0 and any(held[:index]):
            away, by_press = True, rng.random() < 0.4
            if by_press:
                pressed.add(stretches)
        # the chances of a small fall, a rise and a wrap: across a stretch that ended by
        # itself, across a pressed one, and in control
        fall, rise, wrap = (0.1, 0.3, 0.05) if by_press else (0.3, 0.02, 0.01)
        if not away:
            fall, rise, wrap = 0.02, 0.01, 0.005
        for values in value.values():
            for i in range(len(values)):
                roll = rng.random()
                if roll < fall:
                    values[i] = max(0, values[i] - rng.choice((1, 1, 2, 17)))
                elif roll < fall + rise:
                    values[i] = min(255, values[i] + rng.randint(1, 40))
                elif roll < fall + rise + wrap:
                    values[i] = rng.choice((0, 255))
        checks.append((is_held, {name: bytes(values) for name, values in value.items()}))
        if is_held and away:
            stretches += 1
            away = by_press = False
    return record_of(checks, pressed=pressed)


@pytest.mark.parametrize("seed", range(40))
def test_the_rule_is_the_plain_reading_on_random_records(seed: int) -> None:
    record = random_record(seed)
    got = [
        (
            c.region,
            c.address,
            c.falls,
            c.rises,
            c.big_falls,
            c.in_control,
            c.fell_at,
            c.lowest,
            c.highest,
            c.fell_in_control,  # Updated on purpose by T-754a (plan change 2): the new field
        )
        for c in setback_candidates(record)
    ]
    assert got == plain(record)


def test_the_random_records_give_candidates_and_none() -> None:
    # the comparison above is not over empty lists only
    found = [len(plain(random_record(seed))) for seed in range(40)]
    assert sum(1 for n in found if n) >= 5
    assert sum(1 for n in found if not n) >= 5
    # Added by T-748d7 (plan change 1): both kinds of stretch are in the records
    kinds = [{s.pressed for s in random_record(seed).stretches} for seed in range(40)]
    assert sum(1 for k in kinds if k == {False, True}) >= 20


# --- AC 6: speed -------------------------------------------------------------------------------


def test_ac6_a_full_record_in_under_a_second() -> None:
    rng = np.random.default_rng(6)
    count, size = 600, 10_240
    memory = rng.integers(0, 256, size=(count, size), dtype=np.uint8)
    memory[:, :64] = rng.integers(0, 4, size=(count, 64), dtype=np.uint8)  # slow values too
    held = [True] * count
    away = sorted(rng.choice(np.arange(2, count - 2, 7), size=84, replace=False).tolist())
    for index in away:
        held[index] = False
    checks = [
        (held[k], {"RAM": memory[k, :8192].tobytes(), "WORK": memory[k, 8192:].tobytes()})
        for k in range(count)
    ]
    record = record_of(checks)
    assert len(record.checks) == 600
    assert len(record.stretches) == 84
    assert sum(len(m) for m in record.checks[0].memory.values()) == 10_240
    began = time.perf_counter()
    setback_candidates(record)
    assert time.perf_counter() - began < 1.0


def test_the_module_text_says_the_rule() -> None:
    text = " ".join((setbacks.__doc__ or "").split())
    assert "T-748d2" in text
    assert "a staircase" in text
    assert "Nothing about lives is assumed" in text
