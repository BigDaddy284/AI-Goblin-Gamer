"""T-833: which byte of memory is a foe's health, told from what tries showed. All made up."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.understanding.foe import FoeHealth, Record, falling, judge

FOE, CLOCK, WAY, OWN, LOOSE, AFTER = 3, 5, 8, 11, 14, 17
SIZE, GATE, FULL = 24, 200, 40


def find_foe(records: Sequence[Record], among: Sequence[int] | None = None) -> FoeHealth | None:
    return judge(records, among).found


def possible(records: Sequence[Record]) -> list[FoeHealth]:
    return list(judge(records).possible)


def played(
    seed: int,
    moves: int = 260,
    *,
    luck: float = 0.2,
    hit: Callable[[np.random.Generator], int] = lambda rng: int(rng.integers(8, 25)),
    dead: int = 0,
    heals: bool = False,
    gate: bool = True,
    ends: bool = False,
) -> Record:
    """One try: 2 of ground a move, held up at GATE by a foe until its health is gone. ``ends``:
    the place ends there, once what is left of the player's health is counted off."""
    rng, through, lost = np.random.default_rng(seed), False, False
    ram, rows, ground, at, down = np.zeros(SIZE, np.uint8), [], [], 0, 0
    ram[[FOE, CLOCK, WAY, OWN, LOOSE, AFTER]] = FULL, 90, 250, 48, 60, 30
    for n in range(moves):
        left = int(ram[FOE]) if not down else 0
        if down and ends:
            ram[OWN] = max(0, int(ram[OWN]) - 1)
            through = ram[OWN] == 0
        elif at < GATE or down or not gate:
            at += 2
            ram[WAY] = 250 - at // 2 if at < 500 else 0
        elif rng.random() < luck:
            left -= hit(rng)
            ram[FOE] = left if left > 0 else dead
            down = n if left <= 0 else 0
        elif rng.random() < 0.1:
            ram[OWN] -= min(int(ram[OWN]), int(rng.integers(4)))
        elif heals and left < FULL and n % 9 == 0:
            ram[FOE] = left + 1
        if n >= 70 and n % 3 == 0:
            ram[CLOCK] = max(0, int(ram[CLOCK]) - 5)
        if n > 80 and rng.random() < 0.05:
            ram[LOOSE] = max(0, int(ram[LOOSE]) - 20)
        if down and n > down + 5:  # the same each time, once the foe is down
            ram[AFTER] = max(0, int(ram[AFTER]) - 3)
        if gate and not down and at >= GATE and rng.random() < 0.01:
            lost = True  # one blow of the foe's
            break
        rows.append(ram.copy())
        ground.append(float(at))
        if through:
            break
    memory = np.array(rows)
    return Record(memory, np.array(ground), bool(through), lost, memory[:, OWN] / 48)


def tries(count: int = 60, **how: Any) -> list[Record]:
    """A way that got through, and tries of all kinds after it."""
    way = played(1, 400, luck=0.5, **how)
    return [way, *(played(n + 2, luck=(0.02, 0.05, 0.2)[n % 3], **how) for n in range(count))]


def test_the_byte_nobody_gets_past_is_found_with_its_evidence() -> None:
    records = tries()
    foe = find_foe(records)
    assert foe is not None
    assert (foe.address, foe.full) == (FOE, FULL)
    assert foe.past >= 4
    assert foe.stood >= 3
    assert "0x0003" in foe.evidence
    assert f"{foe.past} of {foe.past}" in foe.evidence


@pytest.mark.parametrize(
    "how",
    [
        {"dead": 254},
        {"heals": True},
        {"hit": lambda rng: 10},
        {"hit": lambda rng: 25},
        {"ends": True},
    ],
    ids=["below zero", "heals", "every hit the same", "two hits", "the place ends there"],
)
def test_a_foe_of_another_kind_is_found_too(how: dict[str, Any]) -> None:
    foe = find_foe(tries(**how))
    assert foe is not None
    assert foe.address == FOE


def test_where_nothing_holds_a_try_up_nothing_is_said() -> None:
    assert find_foe(tries(gate=False)) is None


def test_one_that_was_got_past_with_health_left_is_no_foe() -> None:
    records = tries()
    records += [played(900 + n, gate=False) for n in range(4)]
    assert find_foe(records) is None


def test_what_is_counted_off_when_a_place_is_won_is_no_foe() -> None:
    records = tries(ends=True)
    for record in records:
        record.memory[:, FOE] = 0  # as if it could not be seen
    assert records[0].through
    assert find_foe(records) is None
    assert OWN not in [foe.address for foe in possible(records)]
    unknown = [replace(record, own=None) for record in records]  # no value map says which it is
    assert OWN in [foe.address for foe in possible(unknown)]


def test_nothing_is_said_where_the_players_own_health_is_not_known() -> None:
    for how in ({}, {"ends": True}):  # it could be theirs that comes down
        assert find_foe(tries(**how)) is not None
        assert find_foe([replace(record, own=None) for record in tries(**how)]) is None


def test_a_try_shows_only_what_it_did_itself() -> None:
    """Every try's record begins with the way to where it began, which is the same way."""
    every = [made(n) for n in range(30)]
    way, *others = every
    down = [replace(r, begun=150) for r in others if len(r.ground) == 200]
    held = [r for r in others if len(r.ground) < 200]
    assert find_foe([way, *held, *down]) is None  # not one of them brought it down
    seen = possible([way, *held, *down])
    assert [(foe.past, foe.stood) for foe in seen] == [(1, 12)]
    begun = [replace(r, begun=98) for r in every]  # with some of it gone already
    assert find_foe([way, *begun]) is not None
    late = [replace(r, begun=135) for r in held]
    assert [(f.stood, f.partly) for f in possible([way, *late])] == [(0, 0)]


def made(
    n: int,
    kind: str = "",
    *,
    where: float = 450.0,
    gaps: tuple[int, int] = (9, 14),
    through: bool = False,
    lost: bool = False,
    beyond: float = 100.0,
    cut: int = 140,
) -> Record:
    """One byte, move by move: 40 of it is brought down to 27, 13 and nothing at ``where``. The
    first six in ten tries do it and get past, the others do it only some of the way."""
    wins, begins = n % 10 < 6, 90 + n % 7
    downs = [begins, begins + gaps[0] + n % 3, begins + gaps[0] + gaps[1] + n % 5]
    if gaps[0] == gaps[1]:
        downs = [begins, begins + gaps[0], begins + 2 * gaps[0]]
    ground = np.minimum(np.arange(200) * 10.0, where)
    if kind == "walks":
        ground = np.arange(200) * 0.5 + where - 50
    column = np.full(200, 40, np.uint8)
    for at, left in zip(downs[: 3 if wins else 2], (27, 13, 0), strict=False):
        column[at:] = left
    if kind == "early":  # the first two steps on the way there
        ground = np.where(np.arange(200) < downs[1] + 2, where - 440, where)
    if kind == "returns" and wins:  # something new to count, soon after
        column[downs[2] + 4 :] = 30
    if wins and not through:
        ground[downs[2] + (50 if kind == "waits" else 5) :] = where + beyond
    if not wins:
        column, ground = column[:cut], ground[:cut]
    elif through:  # its record ends with the place
        column, ground = column[: downs[2] + 5], ground[: downs[2] + 5]
    own = np.ones(len(column))
    return Record(column[:, None], ground, wins and through, lost and not wins, own)


def test_each_part_of_the_mark_is_needed() -> None:
    def found(**how: Any) -> bool:
        return find_foe([made(n, **how) for n in range(30)]) is not None

    assert found()
    assert not found(gaps=(10, 10))  # by the clock
    assert not found(kind="walks")  # it comes down as the way goes on
    assert not found(kind="early")  # it comes down on the way there
    assert not found(kind="returns")  # it does not stay down
    # where the place ends there: only if goes were lost with some of it left
    assert found(through=True, lost=True)
    assert not found(through=True)
    # brought down anywhere along the way
    assert find_foe([made(n, where=200.0 + 60 * (n % 6), beyond=900) for n in range(30)]) is None


def test_little_seen_or_an_odd_one_among_them_says_nothing() -> None:
    every = [made(n) for n in range(30)]
    won, lost = (
        [r for r in every if len(r.ground) == 200],
        [r for r in every if len(r.ground) < 200],
    )
    assert find_foe([*won[:4], *lost[:3]]) is not None
    # They got past long after it was down: that may have been anything's doing.
    late = [made(n, where=900) for n in range(30)]
    waited = [made(n, "waits", where=900) for n in range(30) if n % 10 < 6]
    held = [r for r in late if len(r.ground) < 200]
    assert find_foe([*late[:4], *held[:3]]) is not None
    assert find_foe([*late[:3], *held]) is None  # few got past
    ends = [made(n, where=900, through=True, lost=True) for n in range(30)]  # the place does
    lost = [r for r in ends if r.lost]
    assert find_foe([*ends[:4], *lost]) is not None
    assert find_foe([*ends[:3], *lost]) is None
    assert find_foe([*waited[:4], *held[:3]]) is None
    assert find_foe([*waited, *held]) is not None
    assert find_foe([*won, *held[:2]]) is None  # few were held up
    assert find_foe([made(n, where=900) for n in range(30)]) is not None
    assert find_foe([made(n, where=900, cut=110) for n in range(30)]) is None  # and not long
    for record in every[8::10]:
        record.memory[120:, 0] = 30  # it goes up again, by more than any healing
    assert find_foe(every) is None


def test_too_few_tries_say_nothing() -> None:
    assert find_foe(tries()[:3]) is None
    assert find_foe([]) is None


def test_what_may_still_be_one_is_told_from_what_can_not() -> None:
    few = tries()[:7]
    assert find_foe(few) is None  # too little seen to say so
    assert FOE in [foe.address for foe in possible(few)]
    assert WAY not in [foe.address for foe in possible(few)]
    assert possible([*few, played(900, gate=False)]) == []


def test_which_bytes_come_down_on_a_way_and_when() -> None:
    way = tries()[0]
    first = falling(way.memory)
    assert FOE in first
    assert way.memory[first[FOE], FOE] < FULL
    assert way.memory[first[FOE] - 1, FOE] == FULL
    assert 0 not in first  # one that never moves


def test_what_is_left_of_it() -> None:
    foe = FoeHealth(FOE, FULL, 20, 5, 9)
    memory = bytearray(SIZE)
    for byte, left in ((FULL, FULL), (10, 10), (0, 0), (254, 0), (FULL + 8, FULL + 8)):
        memory[FOE] = byte
        assert foe.left(bytes(memory)) == left
    assert foe.left(b"") == 0  # not this game's memory: nothing to go by


def test_records_that_make_no_sense_are_refused() -> None:
    with pytest.raises(InvalidValueError):
        Record(np.zeros((3, 4), np.uint8), np.zeros(2))
    with pytest.raises(InvalidValueError):
        Record(np.zeros((3, 4), np.uint8), np.zeros(3), own=np.zeros(2))
    with pytest.raises(InvalidValueError):
        find_foe([Record(np.zeros((3, n), np.uint8), np.zeros(3)) for n in (4, 5)])
    with pytest.raises(InvalidValueError):
        find_foe([Record(np.zeros((3, 4), np.uint8), np.zeros(3))], [1, 2])
