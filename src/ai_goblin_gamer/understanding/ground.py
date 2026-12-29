"""Ground the lab finds by itself (T-802): which byte of a game's memory counts how far the
view has moved.

Most value maps say where a game keeps its score and lives and nothing about how far along
the game is. A game that scrolls counts its own view somewhere in its memory, and the picture
shows the view moving. So the lab watches both: ``camera_shift`` says how far the view moved
between two screens, and a ``GroundFinder`` looks for the byte whose count keeps step with
that: it moves when the picture moves, by as much, and rests when the picture rests. What it
finds is "found by the lab", never "from a value map", and carries what was seen
(``GroundCount``). Nothing here knows any game, and nothing is written to one.

A game whose picture never rests (the view moves by itself) or never moves has no such byte
to find: the finder then says nothing rather than guess."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt

from ai_goblin_gamer.adapters.shift import Grey, camera_shift, grey
from ai_goblin_gamer.core import InvalidValueError

__all__ = [
    "LAG",
    "LEAST_STEPS",
    "WAYS",
    "Grey",
    "GroundCount",
    "GroundFinder",
    "GroundPath",
    "camera_shift",
    "grey",
]

WAYS = ("from side to side", "up and down")  # the two ways a view moves, as they are said
LAG = 8  # a game counts a move a frame or two before its picture shows it
WINDOW = 64  # the byte's count and the picture's travel are laid side by side afresh this often
LEAST_STEPS = 60  # steps the picture moved on, and steps it rested on, before anything is said
SHARE = 0.9  # of the moving steps the byte kept step on, and of the still ones it rested on
# A find stays the find while its byte does so on this share (T-804): a find that came and
# went would pay one try for its ground and not the next.
KEEP = 0.75
# The most a find from an earlier run of the app weighs, in steps of each kind (T-811): enough
# that a few bad runs of watching don't lose it, little enough that a wrong one is soon gone.
RECALLED = 300
CHANGED = 0.5  # of the moving steps the byte itself changed on
# A view that only creeps is followed as well by a count within one tile as by the whole
# count. Of the bytes within NEAR_BEST of the best, the one that took the widest spread of
# values is the whole count.
NEAR_BEST = 0.05


@dataclass(frozen=True)
class GroundCount:
    """A byte of main memory the lab found counting the view's place, with what it saw: of the
    ``moving`` steps the picture moved on, the byte kept step on ``agreed``; of the ``still``
    steps it rested on, the byte rested on ``rested``. ``sign`` is 1 where the byte grows as
    the view goes right (or down), -1 where it counts the other way."""

    address: int
    sign: int
    moving: int
    agreed: int
    still: int
    rested: int

    @property
    def evidence(self) -> str:
        return (
            f"memory 0x{self.address:04X} kept step with the picture on {self.agreed:,} of "
            f"{self.moving:,} moving steps and rested on {self.rested:,} of {self.still:,} "
            "still ones"
        )


class GroundFinder:
    """What every copy of one game has seen, added up. Each copy watches through its own
    ``path``; ``counters`` says which byte counts the view's place from side to side, and
    which up and down, once enough has been seen."""

    def __init__(self, size: int) -> None:
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise InvalidValueError("the finder needs the size of the game's main memory")
        self.size = size
        self._lock = threading.Lock()
        self._moving = [0, 0]  # along x, along y
        self._still = [0, 0]
        self._agreed = np.zeros((2, 2, size), dtype=np.int64)  # axis, sign (+, -), byte
        self._changed = np.zeros((2, size), dtype=np.int64)
        self._rested = np.zeros((2, size), dtype=np.int64)
        self._low = np.full(size, 255, dtype=np.uint8)  # the least and the most each byte held
        self._high = np.zeros(size, dtype=np.uint8)
        self._watched = 0
        # the way (0 forwards, 1 backwards) and the byte last answered, along x and along y
        self._answered: list[tuple[int, int] | None] = [None, None]
        # a find from an earlier run of the app, along x and along y (T-811): as it was kept,
        # and the smaller weight of it that is in the sums above
        self._recalled: list[tuple[GroundCount, GroundCount] | None] = [None, None]

    def recall(self, counts: Sequence[GroundCount | None]) -> None:
        """Take up what was found in an earlier run of the app (T-811), each way, before
        anything is watched. It is the answer at once, and is held lightly: it weighs no more
        than ``RECALLED`` steps of each kind, so a byte that no longer keeps step is let go
        within a few hundred. One outside this memory is left out."""
        with self._lock:
            for axis, count in enumerate(counts):
                if count is None or count.address >= self.size:
                    continue
                moving, still = min(count.moving, RECALLED), min(count.still, RECALLED)
                light = GroundCount(
                    count.address,
                    count.sign,
                    moving,
                    round(moving * count.agreed / count.moving),
                    still,
                    round(still * count.rested / count.still),
                )
                self._recalled[axis] = (count, light)
                self._weigh(axis, light, 1)
                self._answered[axis] = (0 if count.sign == 1 else 1, count.address)

    def _weigh(self, axis: int, light: GroundCount, sign: int) -> None:
        """Put a recalled find's weight into the sums (1), or take it out again (-1)."""
        self._moving[axis] += sign * light.moving
        self._still[axis] += sign * light.still
        self._agreed[axis, 0 if light.sign == 1 else 1, light.address] += sign * light.agreed
        self._changed[axis, light.address] += sign * light.agreed
        self._rested[axis, light.address] += sign * light.rested

    @property
    def known(self) -> tuple[int, ...]:
        """The addresses of the bytes found now."""
        return tuple(count.address for count in self.counters() if count is not None)

    @property
    def watched(self) -> int:
        """How many steps have been watched, by every copy together."""
        return self._watched

    def path(self) -> GroundPath:
        """A watcher for one copy of the game."""
        return GroundPath(self)

    def _add(
        self,
        held: npt.NDArray[np.uint8],
        seen: list[tuple[int, npt.NDArray[np.bool_] | None, npt.NDArray[np.bool_]]],
    ) -> None:
        with self._lock:
            self._watched += 1
            np.minimum(self._low, held, out=self._low)
            np.maximum(self._high, held, out=self._high)
            for axis, in_step, other in seen:
                if in_step is None:
                    self._still[axis] += 1
                    self._rested[axis] += other
                else:
                    self._moving[axis] += 1
                    self._agreed[axis] += in_step
                    self._changed[axis] += other

    def counters(self) -> tuple[GroundCount | None, GroundCount | None]:
        """The byte that counts the view's place from side to side, and the one for up and
        down; None for a way nothing is sure of yet. A byte answered before stays the answer
        while it holds up well enough (``KEEP``) and no other is found."""
        with self._lock:
            spread = self._high.astype(np.int64) - self._low
            found = [self._answer(axis, spread) for axis in (0, 1)]
            self._answered = [
                None if count is None else ((0 if count.sign == 1 else 1), count.address)
                for count in found
            ]
        return (found[0], found[1])

    def _answer(self, axis: int, spread: npt.NDArray[np.int64]) -> GroundCount | None:
        def best(answered: tuple[int, int] | None) -> GroundCount | None:
            return _best(
                self._moving[axis],
                self._still[axis],
                self._agreed[axis],
                self._changed[axis],
                self._rested[axis],
                spread,
                answered,
            )

        count, recalled = best(self._answered[axis]), self._recalled[axis]
        if recalled is None:
            return count
        kept, light = recalled
        if count is None or (count.address, count.sign) != (kept.address, kept.sign):
            # let go, and its weight with it: what is left is what was seen since
            self._weigh(axis, light, -1)
            self._recalled[axis] = None
            return best(None)
        # what was seen then, whole, and what was seen since
        return replace(
            count,
            moving=count.moving - light.moving + kept.moving,
            agreed=count.agreed - light.agreed + kept.agreed,
            still=count.still - light.still + kept.still,
            rested=count.rested - light.rested + kept.rested,
        )


def _best(
    moving: int,
    still: int,
    agreed: npt.NDArray[np.int64],
    changed: npt.NDArray[np.int64],
    rested: npt.NDArray[np.int64],
    spread: npt.NDArray[np.int64],
    answered: tuple[int, int] | None,
) -> GroundCount | None:
    if moving < LEAST_STEPS or still < LEAST_STEPS:
        return None
    # A byte whose values never spread beyond what "in step" forgives has shown nothing: one
    # that flickers as the view moves a little keeps step as well as a count would (T-807).
    fit = (changed >= CHANGED * moving) & (rested >= SHARE * still) & (spread > 2 * LAG)
    good = (agreed >= SHARE * moving) & fit[None, :]
    if good.any():
        worth = np.where(good, agreed / moving + rested[None, :] / still, -1.0)
        near = good & (worth >= np.max(worth) - NEAR_BEST)
        reach = np.where(near, spread[None, :], -1)
        found = np.unravel_index(int(np.argmax(reach)), reach.shape)  # the first of the best
        way, address = int(found[0]), int(found[1])
    elif answered is not None and _holds(answered, moving, still, agreed, changed, rested):
        way, address = answered
    else:
        return None
    return GroundCount(
        address, (1, -1)[way], moving, int(agreed[way, address]), still, int(rested[address])
    )


def _holds(
    answered: tuple[int, int],
    moving: int,
    still: int,
    agreed: npt.NDArray[np.int64],
    changed: npt.NDArray[np.int64],
    rested: npt.NDArray[np.int64],
) -> bool:
    """Whether the byte answered before still keeps step well enough to stay the answer."""
    way, address = answered
    return bool(
        agreed[way, address] >= KEEP * moving
        and rested[address] >= KEEP * still
        and changed[address] >= CHANGED * KEEP * moving
    )


class GroundPath:
    """One copy's watching. Each step it is told how far the picture moved and given the
    memory before and after; it keeps, for every byte, how far the byte's count and the
    picture's travel have come apart since the two were last laid side by side."""

    def __init__(self, finder: GroundFinder) -> None:
        self._finder = finder
        self._apart = np.zeros((2, 2, finder.size), dtype=np.int64)  # axis, sign, byte
        self._since = 0

    def begin(self) -> None:
        """A new try began, or the picture could not tell how far it moved: the count and the
        travel start side by side again."""
        self._apart[:] = 0
        self._since = 0

    def watch(self, shift: tuple[int, int], before: bytes, now: bytes) -> None:
        """One step: the view moved by ``shift`` (right, down) as the memory went from
        ``before`` to ``now``."""
        size = self._finder.size
        if len(before) != size or len(now) != size:
            raise InvalidValueError(f"the finder watches a memory of {size} bytes")
        held = np.frombuffer(now, dtype=np.uint8)
        delta = (held - np.frombuffer(before, dtype=np.uint8).astype(np.int64) + 128) % 256 - 128
        self._since += 1
        if self._since > WINDOW:
            self.begin()
            self._since = 1
        seen: list[tuple[int, npt.NDArray[np.bool_] | None, npt.NDArray[np.bool_]]] = []
        for axis in (0, 1):
            moved = int(shift[axis])
            self._apart[axis, 0] += delta - moved
            self._apart[axis, 1] += delta + moved
            if moved == 0:
                seen.append((axis, None, delta == 0))
            else:
                seen.append((axis, np.abs(self._apart[axis]) <= LAG, delta != 0))
        self._finder._add(held, seen)
