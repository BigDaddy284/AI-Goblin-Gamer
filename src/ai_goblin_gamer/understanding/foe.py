"""A foe's health the lab finds by itself (T-833): which byte of a game's memory has to come
down before a try gets any further.

A value map says how the player fares and, for most games, nothing about whoever stands in the
way. A fight then shows nothing until it is won. But the health of a foe that bars the way has a
mark of its own, whatever the game: it holds one number, comes down from it in steps while the
way stands still, and nobody gets past that place until it is down to nothing. ``judge``
looks for the byte with that mark in what many tries showed (``Record``). What it finds is
"found by the lab", with what was seen (``FoeHealth``). It says nothing rather than guess: where
nothing bars the way, or where one try got past without it, there is no such byte.

Nothing here knows any game, and nothing is written to one."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ai_goblin_gamer.core import InvalidValueError

__all__ = ["FoeHealth", "Record", "Verdict", "falling", "judge"]

LEAST = 3  # a byte that holds less can't show a fight's going
HOLD = 60  # moves a byte must have held its number for before it comes down
HEAL = 8  # one that rises by up to a HEAL-th of its number at a time heals
NEAR = 32.0  # of ground: this near the place where it was brought down is "there"
FURTHER = 48.0  # and this much further on is past it, not only past whoever stands there
STAND = 30  # moves there make a try one that was held up
# What must have been seen before anything is said: tries that got past (each with the byte down
# first), tries held up there with some of it left, tries that brought it down some of the way.
PAST, STOOD, PARTLY = 4, 3, 3
# And had those got past at any time while they stood there, whatever was left of it, it would
# have been down every time by chance no more often than this.
CHANCE = 0.01
STILL = 0.5  # the least share of its steps down that came while the way stood still
SPREAD = 256.0  # of ground: it is brought down in one place, a screen wide, not all along the way
AFTER = 15  # moves for which nothing is left of it once nothing is
STAYS = 0.9  # of the tries that brought it down
THERE = 0.9  # the least share of its steps down that came there, not on the way to it
ODD = 0.05  # the most tries in which it may have done what no health does
MINE = 0.8  # more of its steps down with the player's own health than this: it shows that
WITH = 1  # move apart is with it
SAME = 1  # move: steps down as far apart as this in every try come by the clock, not by hits


@dataclass(frozen=True, eq=False)
class Record:
    """What one try showed, move by move since the place it is in began: the memory (moves by
    bytes), and how far the way had got. ``through``: it got to the next place; ``lost``: the
    go was lost. ``own``: the share of the player's own health left, where that is known.
    ``begun``: the move the try itself began at; what comes before is the way to there, which
    many tries share, and says nothing more than it did once."""

    memory: npt.NDArray[np.uint8]
    ground: npt.NDArray[np.float64]
    through: bool = False
    lost: bool = False
    own: npt.NDArray[np.float64] | None = None
    begun: int = 0

    def __post_init__(self) -> None:
        moves = self.memory.shape[:1]
        own = moves if self.own is None else self.own.shape
        if self.memory.ndim != 2 or self.ground.shape != moves or own != moves:
            raise InvalidValueError("a record holds the memory and the ground of every move")


@dataclass(frozen=True)
class FoeHealth:
    """A byte of main memory the lab found to be what stands in the way's health, with what it
    saw: ``past`` tries got past, every one with the byte down first; ``stood`` were held up
    there with some of it left; ``partly`` brought it down some of the way."""

    address: int
    full: int
    past: int
    stood: int
    partly: int

    @property
    def evidence(self) -> str:
        return (
            f"memory 0x{self.address:04X} went from {self.full} to nothing first in {self.past} "
            f"of {self.past} tries that got past, and {self.stood} tries were held up while some "
            "of it was left"
        )

    @property
    def undecided(self) -> bool:
        """Whether more tries may still show it is one: enough got past, and none was held up."""
        return self.past < PAST or self.stood > 0 or self.partly > 0

    def left(self, memory: bytes) -> int:
        """What is left of it in this memory. Another foe may have more than ``full``; a number
        too high for that is one that went below zero."""
        value = memory[self.address] if self.address < len(memory) else 0
        return value if value <= max(self.full, 255 - self.full) else 0


@dataclass(frozen=True)
class Verdict:
    """What many tries showed: ``found``, or None where too little was seen to say so, and all
    the bytes that nothing seen speaks against."""

    found: FoeHealth | None
    possible: tuple[FoeHealth, ...]


@dataclass(frozen=True)
class _Fall:
    """How a byte came down in one try: each step down as (move, what was left), and the move at
    which nothing was (None: some was left when the try ended)."""

    steps: tuple[tuple[int, int], ...]
    down: int | None


def _full(column: npt.NDArray[np.uint8]) -> tuple[int, int] | None:
    """The number a byte held before it first came down, and since when; None if it never held
    one for HOLD moves."""
    turns = np.flatnonzero(column[1:] != column[:-1]) + 1
    begins, ends = np.r_[0, turns], np.r_[turns, len(column)]
    for begin, end in zip(begins, ends, strict=True):
        if end - begin >= HOLD and column[begin] >= LEAST:
            return int(column[begin]), int(begin)
    return None


def _fall(column: npt.NDArray[np.uint8], full: int, since: int) -> _Fall | None:
    """How it came down from ``full``, held since the move ``since``; None if it did anything
    that no health does."""
    steps: list[tuple[int, int]] = []
    last = full
    turns = np.flatnonzero(column[since + 1 :] != column[since:-1]) + since + 1
    for at in turns:
        value = int(column[at])
        if value == 0 or value > full:
            return _Fall((*steps, (int(at), 0)), int(at))
        if value == full:
            steps = []  # as it was: whoever it is has got away, or begun again
        elif value < last:
            steps.append((int(at), value))
        elif value - last > max(1, full // HEAL):
            return None
        last = value
    return _Fall(tuple(steps), None)


def falling(way: npt.NDArray[np.uint8]) -> dict[int, int]:
    """The bytes that came down to nothing in steps along a way that got through, each with the
    move it first did."""
    found = {}
    for address in np.flatnonzero((way != way[:1]).any(axis=0)) if len(way) else ():
        held = _full(way[:, address])
        fall = None if held is None else _fall(way[:, address], *held)
        if fall is not None and fall.down is not None and len(fall.steps) > 1:
            found[int(address)] = fall.steps[0][0]
    return found


def _by_the_clock(falls: Sequence[_Fall]) -> bool:
    """Whether it came down in the same steps as far apart in every try, as a count does that
    runs by itself; hits come when they are struck."""
    several = [fall.steps for fall in falls if len(fall.steps) > 1]
    for n in range(1, max(map(len, several), default=1)):
        there = [steps for steps in several if len(steps) > n]
        gaps = [steps[n][0] - steps[n - 1][0] for steps in there]
        if max(gaps) - min(gaps) > SAME or len({steps[n][1] for steps in there}) > 1:
            return False
    return True


def judge(records: Sequence[Record], among: Sequence[int] | None = None) -> Verdict:
    """Which byte is the health of what bars the way. The first record is of a way that got
    through. ``among``: the address of each of the records' bytes, where they hold only some of
    the memory. Of several it is the one brought down some of the way most often. Where nothing
    says what the player's own health is nothing is found: it could be that."""
    seen = _look(records, among)
    known = any(record.own is not None for record in records)
    sure = [foe for foe, sure in seen if sure and known]
    found = max(sure, key=lambda foe: (foe.partly, foe.stood, -foe.address), default=None)
    return Verdict(found, tuple(foe for foe, _ in seen))


def _look(records: Sequence[Record], among: Sequence[int] | None) -> list[tuple[FoeHealth, bool]]:
    if not records:
        return []
    size = records[0].memory.shape[1]
    if any(record.memory.shape[1] != size for record in records):
        raise InvalidValueError("the records of one hunt are of the same bytes")
    addresses = range(size) if among is None else among
    if len(addresses) != size:
        raise InvalidValueError("a record holds as many bytes as there are addresses")
    judged = (_judged(records, byte, addresses[byte]) for byte in falling(records[0].memory))
    return [found for found in judged if found is not None]


def _judged(records: Sequence[Record], byte: int, address: int) -> tuple[FoeHealth, bool] | None:
    """What the records show of this byte, and whether that is enough to say it is one; None if
    something in them speaks against it."""
    held = _full(records[0].memory[:, byte])
    assert held is not None
    full = held[0]
    seen, before = [], 0
    for record in records:
        column = record.memory[:, byte]
        begun = np.flatnonzero(column == full)
        fall = _fall(column, full, int(begun[0])) if len(begun) else None
        if fall is not None and fall.down is not None and fall.down < record.begun:
            before += 1  # it was down before the try began, which so shows nothing of it
        elif fall is not None:
            seen.append((fall, record))
    if len(seen) < (1 - ODD) * (len(records) - before) or _by_the_clock([fall for fall, _ in seen]):
        return None
    where = [float(record.ground[fall.down]) for fall, record in seen if fall.down is not None]
    if not where:
        return None
    first, gate = min(where), max(where)
    if gate - first > SPREAD or not _struck_there(seen, first - SPREAD):
        return None
    if _is_own(seen) or not _stays_down([(fall, r.memory[:, byte]) for fall, r in seen], full):
        return None
    further = through = stood = partly = lost = waited = waited_down = 0
    for fall, record in seen:
        beyond = record.ground > gate + FURTHER
        if beyond[: fall.down].any() or (fall.down is None and record.through):
            return None  # one got past it: it does not bar the way
        there = (record.ground >= first - NEAR) & ~beyond
        there[: record.begun] = False
        waited += int(there.sum())
        waited_down += int(there[fall.down :].sum()) if fall.down is not None else 0
        further += bool(beyond.any())
        through += record.through
        if fall.down is None:
            hit = any(at >= record.begun for at, _ in fall.steps)
            stood += int(there.sum()) >= STAND
            partly += hit
            lost += hit and record.lost
    # Where a place ends right there, games count things off when it is won, which comes down
    # and nobody gets on before it has. But nobody loses a go to that either.
    past, enough = (further, partly) if further >= PAST else (max(further, through), lost)
    foe = FoeHealth(address, full, past, stood, partly)
    by_chance = (waited_down / waited) ** past if waited else 1.0
    sure = past >= PAST and stood >= STOOD and enough >= PARTLY and by_chance <= CHANCE
    return foe, sure


def _struck_there(seen: Sequence[tuple[_Fall, Record]], since: float) -> bool:
    """Whether it came down there, from this much ground on, and mostly while the way stood."""
    steps = [(r.ground, at) for fall, r in seen for at, _ in fall.steps if at >= r.begun]
    there = sum(bool(ground[at] >= since) for ground, at in steps)
    still = sum(bool(at == 0 or ground[at] <= ground[at - 1]) for ground, at in steps)
    return there >= THERE * len(steps) and still >= STILL * len(steps)


def _stays_down(seen: Sequence[tuple[_Fall, npt.NDArray[np.uint8]]], full: int) -> bool:
    """Whether nothing was left of it for a while once nothing was, as far as was seen."""
    after = [col[fall.down : fall.down + AFTER] for fall, col in seen if fall.down is not None]
    stayed = sum(bool(((left == 0) | (left > full)).all()) for left in after)
    return stayed >= STAYS * len(after)


def _is_own(seen: Sequence[tuple[_Fall, Record]]) -> bool:
    """Whether it shows the player's own health: it comes down mostly when that does, and
    mostly whenever that does."""
    steps = with_own = hurts = with_it = 0
    for fall, record in seen:
        if record.own is None:
            continue
        downs = [at for at, _ in fall.steps if at >= record.begun]
        hurt = [at for at in np.flatnonzero(np.diff(record.own) < 0) + 1 if at >= record.begun]
        steps, hurts = steps + len(downs), hurts + len(hurt)
        with_own += sum(any(abs(at - own) <= WITH for own in hurt) for at in downs)
        with_it += sum(any(abs(at - own) <= WITH for at in downs) for own in hurt)
    return with_own > MINE * steps and with_it > MINE * hurts
