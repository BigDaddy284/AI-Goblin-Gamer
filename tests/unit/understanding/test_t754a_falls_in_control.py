"""T-754a: a fall that came without control being lost does not rule a setback value out.

Step 2's candidates no longer hold against a value its small falls in control (steps in control
across which it is lower by 1 to ``SMALL_FALL``) as long as there are no more of them than its
small falls across stretches. Everything else of the candidates is as before.

Every record here is made by hand in the test: no emulator, and nothing in it is any game's.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import cast

import pytest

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
AWAY = object()  # a check without control, the values of the check before
PRESS = object()  # a check without control in a stretch the lab pressed its way back at


def record(
    *tokens: int | Sequence[int] | object,
    areas: Sequence[str] = ("RAM",),
    size: int = 4,
) -> PlayRecord:
    """A record: each number (or sequence, the first bytes) a check in control with those values
    and the other bytes 0, in every one of ``areas`` alike; ``AWAY`` and ``PRESS`` a check without
    control holding the values before it. A stretch runs from the last check in control before
    checks away to the first check in control after them; with a ``PRESS`` in it the lab pressed
    its way back there, otherwise control came back by itself."""
    checks: list[Check] = []
    stretches: list[Stretch] = []
    last = bytes(size)
    last_held: int | None = None
    opened: int | None = None
    pressed = False
    for index, token in enumerate(tokens):
        if token is AWAY or token is PRESS:
            checks.append(Check(index * 100, False, dict.fromkeys(areas, last)))
            if opened is None and last_held is not None:
                opened = last_held
            pressed = pressed or token is PRESS
            continue
        given = [token] if isinstance(token, int) else list(cast(Sequence[int], token))
        last = bytes(given + [0] * (size - len(given)))
        checks.append(Check(index * 100, True, dict.fromkeys(areas, last)))
        if opened is not None:
            stretches.append(Stretch(opened, index, pressed, 0, HANDLE, HANDLE))
            opened = None
        pressed = False
        last_held = index
    return PlayRecord(tuple(checks), tuple(stretches), len(checks) * 100, 1, False)


def at(found: Sequence[SetbackCandidate], address: int, region: str = "RAM") -> SetbackCandidate:
    matches = [c for c in found if c.address == address and c.region == region]
    assert len(matches) == 1, found
    return matches[0]


def addresses(found: Sequence[SetbackCandidate]) -> list[int]:
    return [c.address for c in found]


def held_today(candidate_like: Mapping[str, int]) -> bool:
    """The test before T-754a, on the counts (no rise or big fall across stretches, no pressed
    stretch): every change in control held against the value."""
    share, whole = IN_CONTROL_SHARE
    return candidate_like["in_control"] * whole <= candidate_like["falls"] * share


# AC 1's count: 20 down by one across 6 stretches control came back from, and by one across
# 2 steps in control (18 to 17, 15 to 14), nothing else
AC1 = (20, AWAY, 19, AWAY, 18, 17, AWAY, 16, AWAY, 15, 14, AWAY, 13, AWAY, 12)


def test_constants_and_field() -> None:
    assert IN_CONTROL_SHARE == (1, 10)
    assert SMALL_FALL == 16
    fields = dataclasses.fields(SetbackCandidate)
    assert fields[-1].name == "fell_in_control"
    assert fields[-1].default == 0


# --- AC 1 ---------------------------------------------------------------------------------------


def test_ac1_small_falls_in_control_no_longer_held_against() -> None:
    found = setback_candidates(record(*AC1))
    assert addresses(found) == [0]
    count = found[0]
    assert (count.falls, count.in_control, count.fell_in_control) == (6, 2, 2)
    assert (count.rises, count.big_falls) == (0, 0)
    assert count.fell_at == (0, 1, 2, 3, 4, 5)
    assert (count.lowest, count.highest) == (12, 20)
    # before T-754a it was not a candidate: 2 against, 6 falls
    assert not held_today({"in_control": 2, "falls": 6})


def test_ac1_no_fall_in_control_field_is_zero() -> None:
    count = at(setback_candidates(record(9, AWAY, 8, AWAY, 7, AWAY, 6)), 0)
    assert (count.falls, count.in_control, count.fell_in_control) == (3, 0, 0)


def test_ac1_a_fall_of_exactly_small_fall_in_control_counts() -> None:
    top = 100
    tokens = (top, AWAY, top - 1, AWAY, top - 2, top - 2 - SMALL_FALL, AWAY, top - 3 - SMALL_FALL)
    count = at(setback_candidates(record(*tokens)), 0)
    assert (count.falls, count.in_control, count.fell_in_control) == (3, 1, 1)


# --- AC 2: the limit ----------------------------------------------------------------------------


def test_ac2_as_many_falls_in_control_as_across_stretches() -> None:
    tokens = (20, AWAY, 19, AWAY, 18, 17, 16, 15, AWAY, 14)
    count = at(setback_candidates(record(*tokens)), 0)
    assert (count.falls, count.in_control, count.fell_in_control) == (3, 3, 3)


def test_ac2_one_more_fall_in_control_than_across_stretches() -> None:
    tokens = (20, AWAY, 19, AWAY, 18, 17, 16, 15, 14, AWAY, 13)
    assert setback_candidates(record(*tokens)) == ()
    # all four held against, as today: 4 against 3 falls
    assert not held_today({"in_control": 4, "falls": 3})


def test_ac2_the_limit_is_the_falls_across_stretches() -> None:
    # 4 small falls in control and 30 across stretches: none held against (today 4 against 30)
    tokens: list[int | object] = [200]
    value = 200
    for step in range(30):
        value -= 1
        tokens += [AWAY, value]
        if step < 4:
            value -= 1
            tokens.append(value)
    count = at(setback_candidates(record(*tokens)), 0)
    assert (count.falls, count.in_control, count.fell_in_control) == (30, 4, 4)
    assert not held_today({"in_control": 4, "falls": 30})


# --- AC 3: a rise or a big fall in control is still held against ---------------------------------


def with_more_falls(base: Sequence[int | object], more: int) -> tuple[int | object, ...]:
    tokens = list(base)
    value = tokens[-1]
    assert isinstance(value, int)
    for _ in range(more):
        value -= 1
        tokens += [AWAY, value]
    return tuple(tokens)


def test_ac3_a_rise_in_control_is_held_against() -> None:
    # AC 1's value with one rise in control (12 to 30) after its falls
    six = (*AC1, 30)
    assert setback_candidates(record(*six)) == ()
    ten = with_more_falls(six, 4)
    count = at(setback_candidates(record(*ten)), 0)
    assert (count.falls, count.in_control, count.fell_in_control) == (10, 3, 2)


def test_ac3_a_big_fall_in_control_is_held_against() -> None:
    # AC 1's value, from higher up, with one fall of more than SMALL_FALL in control after it
    base = tuple(t + 100 if isinstance(t, int) else t for t in AC1)
    low = 112 - SMALL_FALL - 1
    six = (*base, low)
    assert setback_candidates(record(*six)) == ()
    ten = with_more_falls(six, 4)
    count = at(setback_candidates(record(*ten)), 0)
    assert (count.falls, count.in_control, count.fell_in_control) == (10, 3, 2)


# --- AC 4: falls in control alone are no setbacks; the staircase is still needed ---------------


def test_ac4_only_falls_in_control() -> None:
    assert setback_candidates(record(20, 19, 18, 17, AWAY, 17, 16, 15, AWAY, 15)) == ()


def test_ac4_one_stretch_fall_is_not_enough() -> None:
    assert setback_candidates(record(20, 19, AWAY, 18, 17)) == ()


def test_ac4_the_staircase_is_still_needed() -> None:
    # falls across stretches that never follow one another (a pressed stretch between each two,
    # where the value goes back up), with small falls in control no more than them
    broken = (20, AWAY, 19, 18, PRESS, 30, AWAY, 29, 28, PRESS, 40, AWAY, 39)
    assert setback_candidates(record(*broken)) == ()
    # the same falls one after another: a candidate
    stairs = (20, AWAY, 19, 18, AWAY, 17, AWAY, 16, 15)
    count = at(setback_candidates(record(*stairs)), 0)
    assert (count.falls, count.in_control, count.fell_in_control) == (3, 2, 2)


# --- AC 5: the order is today's ------------------------------------------------------------------


def test_ac5_fewest_changes_in_control_comes_first_every_change_counted() -> None:
    # byte 0: AC 1's count (6 falls, 2 small falls in control, none held against);
    # byte 1: the same falls across stretches, never changing in control;
    # byte 2: one more fall across a stretch, 2 small falls in control
    rows = [
        (20, 20, 20),
        AWAY,
        (19, 19, 19),
        AWAY,
        (18, 18, 18),
        (17, 18, 17),
        AWAY,
        (16, 17, 16),
        AWAY,
        (15, 16, 15),
        (14, 16, 14),
        AWAY,
        (13, 15, 13),
        AWAY,
        (12, 14, 12),
        AWAY,
        (12, 14, 11),
    ]
    found = setback_candidates(record(*rows))
    assert addresses(found) == [2, 1, 0]
    assert [(c.falls, c.in_control, c.fell_in_control) for c in found] == [
        (7, 2, 2),
        (6, 0, 0),
        (6, 2, 2),
    ]


def test_ac5_then_the_sign_s_areas_then_the_areas_order_then_the_address() -> None:
    rows = [(row if row is AWAY else (row, row)) for row in AC1]
    made = record(*rows, areas=("A", "B"))
    plain = setback_candidates(made)
    assert [(c.region, c.address) for c in plain] == [("A", 0), ("A", 1), ("B", 0), ("B", 1)]
    preferred = setback_candidates(made, ("B",))
    assert [(c.region, c.address) for c in preferred] == [("B", 0), ("B", 1), ("A", 0), ("A", 1)]
    assert {c.fell_in_control for c in plain} == {2}


# --- AC 6: no small fall in control: what it gave ----------------------------------------------


def test_ac6_a_change_in_control_that_is_no_small_fall_is_held_against_as_before() -> None:
    # 10 falls across stretches; one change in control is a rise: held against as before
    tokens = with_more_falls((30, 31), 10)
    count = at(setback_candidates(record(*tokens)), 0)
    assert (count.falls, count.in_control, count.fell_in_control) == (10, 1, 0)
    assert setback_candidates(record(*with_more_falls((30, 31), 9))) == ()


@pytest.mark.parametrize("falls_in_control", [0, 1, 2])
def test_ac6_rises_and_big_falls_across_stretches_still_held_against(falls_in_control: int) -> None:
    # 6 falls across stretches, and one rise across a stretch control came back from
    tokens: list[int | object] = [50, AWAY, 49, AWAY, 48]
    value = 48
    for _ in range(falls_in_control):
        value -= 1
        tokens.append(value)
    for _ in range(4):
        value -= 1
        tokens += [AWAY, value]
    tokens += [AWAY, value + 5]
    assert setback_candidates(record(*tokens)) == ()
