"""The best ways through a game that the lab's search has found (T-828), as moments along
them for practice to begin at: the game is there as it was on a good way through. They are
kept in memory only. Nothing here knows anything about a game.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, field

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.player.practice_env import Moment
from ai_goblin_gamer.storage.learning import Run

__all__ = ["HIT", "WAYS_KEPT", "Way", "Ways"]

HIT = 1e-6  # of all the health: what a sum of its shares may be out by
WAYS_KEPT = 4  # about 15 MB each for two and a half minutes of play


@dataclass(frozen=True, eq=False)
class Way:
    """A way from the starting point: some moments along it, how good the search held it to
    be, and which search it is from."""

    moments: tuple[Moment, ...] = field(repr=False)
    worth: float
    search: int = 0
    # T-840: where the last floor it came to began, for a search to begin at, and what was paid
    # by then. None if it never left the first.
    floor: Moment | None = field(default=None, repr=False)
    floor_paid: float = 0.0
    # And where each floor before that one began, the starting point first (T-846).
    came_by: tuple[Moment, ...] = field(default=(), repr=False)
    # T-852: what was paid by the beginning of each of those floors, and the health lost: on the
    # way to each, to the last floor, and in all. ``hurt_by`` is empty where the game's map does
    # not say where the health is: then nobody knows of any hit, or of none.
    paid_by: tuple[float, ...] = ()
    hurt_by: tuple[float, ...] = ()
    hurt: float = 0.0
    far: float = 0.0  # the progress at its end
    run: Run | None = field(default=None, repr=False)  # all of it, as a run to keep

    @property
    def unhurt(self) -> int:
        """How many floors, from the first on, it got through without a hit."""
        ends = self.hurt_by[1:]
        return next((n for n, hurt in enumerate(ends) if hurt > HIT), len(ends))

    @property
    def walked(self) -> int | None:
        """On how many of those anything was gained: a game may show a scene between two floors,
        which is a place as well, and not one that the user would count (T-857). None if nobody
        knows, as where floors are counted by the game's own number and no ground is known."""
        if self.floor is None:
            return 0
        all_of_it = [at.progress for at in (*self.came_by, self.floor)]
        if all(progress == all_of_it[0] for progress in (*all_of_it, self.far)):
            return None
        far = all_of_it[: self.unhurt + 1]
        return sum(end != begin for begin, end in itertools.pairwise(far))

    @property
    def floors(self) -> int:
        """How many it got through."""
        return len(self.hurt_by[1:])


class Ways:
    """The ``keep`` best ways found, one of each search."""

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
