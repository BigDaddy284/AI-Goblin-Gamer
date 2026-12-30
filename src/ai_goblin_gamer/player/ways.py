"""The best ways through a game that the lab has found (T-828), as the learner would see them:
at each move the pictures and the move made. They come from the lab's own search
(``player.search``), are kept in memory only, and are what the learner follows
(``Learner.follow``). Nothing here knows anything about a game.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.player.practice_env import Moment

__all__ = ["WAYS_KEPT", "Way", "Ways"]

WAYS_KEPT = 4  # about 40 MB each for two and a half minutes of play

Pictures = npt.NDArray[np.uint8]


@dataclass(frozen=True, eq=False)
class Way:
    """A way from the starting point: the small picture before each move, the move, and how
    good the search held it to be. The learner sees the last ``stack`` pictures at once.
    ``search`` tells which search it is from, and ``moments`` are some of those along it, for
    practice to begin at."""

    pictures: Pictures = field(repr=False)  # (moves, 3, SIDE, SIDE)
    moves: npt.NDArray[np.int64] = field(repr=False)
    worth: float
    search: int = 0
    moments: tuple[Moment, ...] = field(default=(), repr=False)
    stack: int = 4

    def __post_init__(self) -> None:
        if self.moves.ndim != 1 or not len(self.moves) or len(self.moves) != len(self.pictures):
            raise InvalidValueError("a way has a picture for each of its moves, and some moves")

    def seen(self, at: npt.NDArray[np.int64]) -> Pictures:
        """What the learner sees before the moves ``at``."""
        back = np.arange(self.stack - 1, -1, -1)
        stacks = self.pictures[np.maximum(at[:, None] - back, 0)]
        seen: Pictures = stacks.reshape(len(at), 3 * self.stack, *self.pictures.shape[2:])
        return seen


class Ways:
    """The ``keep`` best ways found, for the learner to draw from."""

    def __init__(self, keep: int = WAYS_KEPT) -> None:
        if isinstance(keep, bool) or not isinstance(keep, int) or keep < 1:
            raise InvalidValueError("keep must be a whole number of at least 1")
        self._keep = keep
        self._ways: list[Way] = []

    def __len__(self) -> int:
        return len(self._ways)

    @property
    def best(self) -> Sequence[Way]:
        """The best first."""
        return tuple(self._ways)

    @property
    def moments(self) -> tuple[Moment, ...]:
        """Those along all the ways."""
        return tuple(moment for way in self._ways for moment in way.moments)

    def wants(self, worth: float, search: int) -> bool:
        """Whether a way of ``worth`` from this search would be held: only one of each search
        is, its best."""
        for way in self._ways:
            if way.search == search:
                return worth > way.worth
        return len(self._ways) < self._keep or worth > self._ways[-1].worth

    def add(self, way: Way) -> bool:
        """Hold ``way`` if it is among the best; whether it is."""
        if not isinstance(way, Way):
            raise InvalidValueError("a way to keep is a Way")
        if not self.wants(way.worth, way.search):
            return False
        ways = [way, *(other for other in self._ways if other.search != way.search)]
        self._ways = sorted(ways, key=lambda w: w.worth, reverse=True)[: self._keep]
        return True

    def sample(
        self, rng: np.random.Generator, count: int
    ) -> tuple[Pictures, npt.NDArray[np.int64]]:
        """``count`` moves drawn from all the ways alike, and what is seen before each."""
        if not self._ways:
            raise InvalidValueError("there is no way to draw from yet")
        ends = np.cumsum([len(way.moves) for way in self._ways])
        drawn = np.sort(rng.integers(ends[-1], size=count))
        seen, moves = [], []
        for way, end in zip(self._ways, ends, strict=True):
            at = drawn[(drawn >= end - len(way.moves)) & (drawn < end)] - (end - len(way.moves))
            seen.append(way.seen(at))
            moves.append(way.moves[at])
        return np.concatenate(seen), np.concatenate(moves)
