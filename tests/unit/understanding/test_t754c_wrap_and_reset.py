"""T-754c: a lives count that wraps and is set again is not ruled out.

Step 2's candidates take a byte that goes from 0 to 255 as a fall of 1 (the count wrapped as its
last one went), and a change that is not then a small fall and lands on the byte's value at the
record's first check as no change at all (the game set the count again for a new go), across a
stretch and between two checks in control alike. Everything else of the candidates is as before.

Every record here is made by hand in the test: no emulator, and nothing in it is any game's.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

from ai_goblin_gamer.adapters import StateHandle
from ai_goblin_gamer.understanding import (
    IN_CONTROL_SHARE,
    Check,
    PlayRecord,
    SetbackCandidate,
    Stretch,
    setback_candidates,
)
from ai_goblin_gamer.understanding.starting import SMALL_FALL

HANDLE = StateHandle("hand-made")
A = object()  # a check without control, the values of the check before
PRESS = object()  # a check without control in a stretch the lab pressed its way back at


def record(*tokens: int | Sequence[int] | object, size: int = 4) -> PlayRecord:
    """A record of one area: each number (or sequence, the first bytes) a check in control with
    those values and the other bytes 0; ``A`` and ``PRESS`` a check without control holding the
    values before it. A stretch runs from the last check in control before checks away to the
    first check in control after them; with a ``PRESS`` in it the lab pressed its way back
    there, otherwise control came back by itself."""
    checks: list[Check] = []
    stretches: list[Stretch] = []
    last = bytes(size)
    last_held: int | None = None
    opened: int | None = None
    pressed = False
    for index, token in enumerate(tokens):
        if token is A or token is PRESS:
            checks.append(Check(index * 100, False, {"RAM": last}))
            if opened is None and last_held is not None:
                opened = last_held
            pressed = pressed or token is PRESS
            continue
        given = [token] if isinstance(token, int) else list(cast(Sequence[int], token))
        last = bytes(given + [0] * (size - len(given)))
        checks.append(Check(index * 100, True, {"RAM": last}))
        if opened is not None:
            stretches.append(Stretch(opened, index, pressed, 0, HANDLE, HANDLE))
            opened = None
        pressed = False
        last_held = index
    return PlayRecord(tuple(checks), tuple(stretches), len(checks) * 100, 1, False)


def only(made: PlayRecord) -> SetbackCandidate:
    found = setback_candidates(made)
    assert [(c.region, c.address) for c in found] == [("RAM", 0)], found
    return found[0]


def none(made: PlayRecord) -> None:
    assert setback_candidates(made) == ()


def kept_by(against: int, falls: int, new_go: int = 0) -> bool:
    """The share test, on counts given by hand."""
    share, whole = IN_CONTROL_SHARE
    return falls >= 2 and against * whole <= (falls + new_go) * share


def test_constants() -> None:
    assert IN_CONTROL_SHARE == (1, 10)
    assert SMALL_FALL == 16


# --- AC 1 ---------------------------------------------------------------------------------------


def test_ac1_a_count_that_wraps_and_is_set_again_twice_over() -> None:
    made = record(2, A, 1, A, 0, A, 255, A, 2, A, 1, A, 0, A, 255)
    assert len(made.stretches) == 7
    assert not any(s.pressed for s in made.stretches)
    count = only(made)
    assert (count.falls, count.rises, count.big_falls, count.in_control) == (6, 0, 0, 0)
    assert (count.lowest, count.highest) == (0, 255)
    assert count.fell_at == (0, 1, 2, 4, 5, 6)
    assert (count.ended_falls, count.fell_in_control) == (0, 0)
    assert count.fell_from == 2  # the highest value before a fall control came back from
    # before T-754c: 2 rises (0 to 255) and a big fall (255 to 2) held against 4 small falls
    assert not kept_by(against=3, falls=4)


# --- AC 2: the wrap alone -----------------------------------------------------------------------


def test_ac2_zero_to_255_across_a_stretch_is_one_small_fall() -> None:
    count = only(record(2, A, 1, A, 0, A, 255))
    assert (count.falls, count.rises, count.big_falls) == (3, 0, 0)
    assert count.fell_at == (0, 1, 2)
    # it carries a staircase on: 1 to 0, then 0 to 255
    count = only(record(9, PRESS, 1, A, 0, A, 255))
    assert (count.falls, count.rises, count.big_falls, count.fell_at) == (2, 0, 0, (1, 2))


def test_ac2_zero_to_254_is_a_rise_as_today() -> None:
    count = only(record(2, A, 1, A, 0, PRESS, 254))
    assert (count.falls, count.rises, count.big_falls) == (2, 1, 0)
    # across a stretch control came back from, held against as today
    none(record(2, A, 1, A, 0, A, 254))


def test_ac2_one_to_255_is_a_rise_as_today() -> None:
    count = only(record(3, A, 2, A, 1, PRESS, 255))
    assert (count.falls, count.rises, count.big_falls) == (2, 1, 0)
    none(record(3, A, 2, A, 1, A, 255))


def test_ac2_zero_to_255_in_control_falls_in_control() -> None:
    count = only(record(3, A, 2, A, 1, A, 0, 255))
    assert (count.falls, count.in_control, count.fell_in_control) == (3, 1, 1)
    assert (count.rises, count.big_falls) == (0, 0)
    # 0 to 254 in control is a change in control as today, held against
    none(record(3, A, 2, A, 1, A, 0, 254))


# --- AC 3: set again ----------------------------------------------------------------------------


def test_ac3_a_rise_onto_the_first_value_across_a_stretch() -> None:
    count = only(record(5, A, 4, A, 3, A, 5))
    assert (count.falls, count.rises, count.big_falls, count.in_control) == (2, 0, 0, 0)
    # the same rise, 3 to 5, onto a value that is not the first: held against
    none(record(6, A, 5, A, 4, A, 3, A, 5))


def test_ac3_a_big_fall_onto_the_first_value_across_a_stretch() -> None:
    count = only(record(2, PRESS, 40, A, 39, A, 38, A, 2))
    assert (count.falls, count.rises, count.big_falls, count.in_control) == (2, 1, 0, 0)
    # the same big fall, 38 to 2, with the first value 3: held against
    none(record(3, PRESS, 40, A, 39, A, 38, A, 2))


def test_ac3_a_rise_onto_the_first_value_in_control() -> None:
    count = only(record(5, A, 4, A, 3, 5))
    assert (count.falls, count.in_control, count.fell_in_control) == (2, 0, 0)
    assert (count.rises, count.big_falls) == (0, 0)
    # the same rise in control, 3 to 5, onto a value that is not the first: held against
    none(record(6, A, 5, A, 4, A, 3, 5))


def test_ac3_a_big_fall_onto_the_first_value_in_control() -> None:
    count = only(record(2, PRESS, 40, A, 39, A, 38, 2))
    assert (count.falls, count.in_control, count.fell_in_control) == (2, 0, 0)
    # the same big fall in control, 38 to 2, with the first value 3: held against
    none(record(3, PRESS, 40, A, 39, A, 38, 2))


def test_ac3_a_small_fall_onto_the_first_value_is_still_a_small_fall() -> None:
    count = only(record(4, PRESS, 6, A, 5, A, 4))
    assert (count.falls, count.rises, count.fell_at) == (2, 1, (1, 2))
    # in control too: still a small fall in control
    count = only(record(4, PRESS, 7, A, 6, A, 5, 4))
    assert (count.falls, count.in_control, count.fell_in_control) == (2, 1, 1)


def test_ac3_a_setting_again_across_a_pressed_stretch_is_not_a_new_go() -> None:
    falls = (30, A, 29, A, 28, A, 27, A, 26, A, 25, A, 24, A, 23, A, 22, A, 21)
    # nine small falls, one rise in control (21 to 25) held against, then a pressed stretch
    # back up: onto 31 it is a new go and the value is kept; onto 30, the first value, it is set
    # again, on neither side, and the one change in control rules it out
    assert kept_by(against=1, falls=9, new_go=1)
    assert not kept_by(against=1, falls=9, new_go=0)
    count = only(record(*falls, 25, PRESS, 31))
    assert (count.falls, count.rises, count.in_control) == (9, 1, 1)
    none(record(*falls, 25, PRESS, 30))


def test_ac3_a_setting_again_across_a_pressed_stretch_is_no_rise_and_not_held_against() -> None:
    # (plan change 2: what the moved values of t748d2's cycle and t748d4b's large record showed)
    count = only(record(3, A, 2, A, 1, PRESS, 3, A, 2, A, 1))
    assert (count.falls, count.rises, count.big_falls, count.in_control) == (4, 0, 0, 0)
    assert count.fell_at == (0, 1, 3, 4)
    assert (count.lowest, count.highest) == (1, 3)
    # put back onto any other value it is a rise across a pressed stretch, as before
    count = only(record(3, A, 2, A, 1, PRESS, 4, A, 3, A, 2))
    assert (count.falls, count.rises, count.big_falls, count.in_control) == (4, 1, 0, 0)


# --- AC 4: the staircase ------------------------------------------------------------------------


def test_ac4_a_setting_again_ends_a_run_of_falls() -> None:
    none(record(2, A, 1, A, 2, A, 1))
    # the same falls with one more after them: a staircase, and the setting-again on no side
    count = only(record(2, A, 1, A, 2, A, 1, A, 0))
    assert (count.falls, count.rises, count.big_falls, count.fell_at) == (3, 0, 0, (0, 2, 3))
    # as any change between two falls ends the run today
    none(record(3, A, 2, PRESS, 3, A, 2))


# --- AC 5 ---------------------------------------------------------------------------------------


def test_ac5_zero_wrapping_to_255_and_set_back_to_zero_is_not_a_candidate() -> None:
    none(record(0, A, 255, A, 0, A, 255, A, 0, A, 255, A, 0))
    none(record(0, A, 255, 0, A, 255, 0, A, 255, 0))
