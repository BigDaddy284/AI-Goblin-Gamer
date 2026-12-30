"""The search (T-826): save the game, try the next moments many ways, keep the best, go on.

Practice from the start learns from what it happens to meet, and once the policy is sure of
its way it meets nothing new: it takes the same hits at the same places every time. The search
holds the few best moments reached so far instead, and all the copies play on from them side by
side: some as the policy would, the others with its moves drawn hotter and some held at random.
Of the moments that come of it the best are the next to go on from. What it finds is the lab's
own play from the user's starting point, move by move, and can be played in one go.

Nothing here knows anything about a game: a moment's worth is the places passed, what practice
pays for, and the health left where the value map says where that is.
"""

from __future__ import annotations

import itertools
import threading
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass

import numpy as np

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.player.backwards import Backwards
from ai_goblin_gamer.player.practice_env import Moment, PracticeEnv
from ai_goblin_gamer.player.rounds import HEATS, STRAYS, TRIES, Choose, Reached, Strays, share_out

__all__ = [
    "AHEAD_MOST",
    "CLEAN",
    "FLOOR_TRIES",
    "GIVE_UP",
    "KEPT",
    "ROUND_MOVES",
    "TRIES",
    "WORTH_GOING_ON",
    "Reached",
    "Search",
    "best_of",
    "worth",
]

ROUND_MOVES = 24  # how far a round plays on: 1.6 seconds of play
AHEAD_MOST = 384  # and how far at most, when nothing nearer pays
KEPT = 8  # moments gone on from
STAYING = 2  # of those gone on from, how many stay in the running with what a round finds
WORTH_GOING_ON = 1.5  # pay: a round that gains less has gained nothing (12 pixels of ground)
PLACE_WORTH = 1000.0  # one place further is worth more than all that can be got in one
# All of the health, in pay: as much as 1,200 pixels of ground. (With 300 the search kept to its
# healthiest moments and hardly got on in 10 minutes; with 150 it got to the same place with 42
# of 48 health in under 3, and past it.)
HEALTH_WORTH = 150.0
LONGEST = 24_000  # moves: a search whose way is this long is over (27 minutes of play)
GIVE_UP = 8  # times in a row of going back with nothing new to show for it
BACK_MOST = 20  # rounds
ROUNDS_KEPT = 60  # to go back to, and where it began: up to 150 MB
# T-831: a floor (a new place) got through with hits is worked over (``Backwards``). When it has
# then still cost more than CLEAN of all the health it is searched again from its beginning, up
# to FLOOR_TRIES times in all, and the way that lost least is gone on from.
CLEAN = 0.25
FLOOR_TRIES = 3


def worth(reached: Reached) -> float:
    """Places first, then pay, less all the health lost on the way (T-831; it was the health
    left, which says nothing of a floor once it is full again on the next)."""
    moment = reached.moment
    return PLACE_WORTH * moment.passed + reached.paid - HEALTH_WORTH * moment.hurt


def _same(one: Reached, other: Reached) -> bool:
    return one.paid == other.paid and one.moment.memory == other.moment.memory


def best_of(found: Sequence[Reached], keep: int = KEPT) -> list[Reached]:
    """The ``keep`` to go on from: three quarters of them by worth, with no more than a third
    from one parent, the rest by pay alone (a way on may have to cost some health)."""
    kept: list[Reached] = []

    def take(order: list[Reached], until: int, most: int) -> None:
        for reached in order:
            if len(kept) >= until:
                return
            siblings = sum(other.parent == reached.parent for other in kept)
            if siblings < most and not any(_same(reached, other) for other in kept):
                kept.append(reached)

    take(sorted(found, key=worth, reverse=True), max(1, keep * 3 // 4), max(2, keep // 3))
    alive = [reached for reached in found if reached.moment.health != 0]
    for rest in (alive, found):  # one with no health left goes on for a moment, and is lost
        take(sorted(rest, key=lambda reached: reached.paid, reverse=True), keep, keep)
    return kept


@dataclass(frozen=True)
class _Job:
    """One try of a round: from where, and how it strays from the policy."""

    reached: Reached
    rng: np.random.Generator
    heat: float = 1.0
    stray: float = 0.0


class Search:
    def __init__(self, begin: Sequence[Moment], *, seed: int = 0) -> None:
        if not begin or not all(isinstance(moment, Moment) for moment in begin):
            raise InvalidValueError("a search begins from at least one Moment")
        self._rng = np.random.default_rng(seed)
        self._rounds = [[Reached(m, 0.0, n) for n, m in enumerate(begin[:KEPT])]]
        self._numbers = itertools.count(KEPT)
        self.ahead = ROUND_MOVES  # how far the next round plays on
        self.stuck = 0  # times in a row it has gone back with nothing new to show for it
        self.best = max(self._rounds[0], key=worth)  # the best moment of the search so far
        self.moves = 0  # played, by all the copies together
        self._seeds = itertools.count(seed)
        self._back: Backwards | None = None  # the floor being worked over
        self._arrivals: list[Reached] = []  # the ways through this floor found so far
        self._jobs: deque[_Job] = deque()  # of the round under way, still to be played
        self._found: list[Reached] = []  # what it has found so far

    @property
    def over(self) -> bool:
        return self.stuck >= GIVE_UP or len(self.best.moment.moves) >= LONGEST

    @property
    def now(self) -> tuple[Reached, ...]:
        """The moments the next round goes on from."""
        return tuple(self._rounds[-1])

    @property
    def working_back(self) -> bool:
        """Whether a floor that was got through is being worked over."""
        return self._back is not None

    def round(
        self,
        envs: Sequence[PracticeEnv],
        choose: Choose,
        pool: Executor,
        stop: Callable[[], bool] = lambda: False,
        moved: Callable[[int], object] = lambda n: None,
        enough: Callable[[], bool] = lambda: False,
    ) -> list[int]:
        """Play on once from the moments held; which of ``envs`` failed (what the others found
        counts). ``stop`` is asked at every move: told so, nothing more comes of the search.
        ``enough`` is asked before every try: told so, the round is left as it is, and the next
        call goes on with it, with whichever copies there are then (T-830). ``moved`` is told
        which of ``envs`` has made a move."""
        if self._back is not None:
            back, before = self._back, self._back.moves
            failed = back.round(envs, choose, pool, stop, moved, enough)
            self.moves += back.moves - before
            if back.over:
                self._arrived(back.best)
            return failed
        if not self._jobs:
            self._jobs.extend(self._plan(TRIES))
        counting = threading.Lock()

        def play(n: int, job: _Job) -> None:
            reached, played = self._try(envs[n], job, choose, stop, lambda: moved(n))
            with counting:
                self.moves += played
                if reached is not None:
                    self._found.append(reached)

        failed = share_out(self._jobs, envs, play, pool, lambda: stop() or enough())
        if not stop() and not self._jobs:
            found, self._found = self._found, []
            if found or len(failed) < len(envs):
                self._judge(found)
        return failed

    def _plan(self, count: int) -> list[_Job]:
        """The round's tries, from each moment held in turn: first from each of them as the
        policy would play, then ever more ways of its own."""
        held, rng = self._rounds[-1], self._rng
        jobs = []
        for n in range(count):
            reached, own = held[n % len(held)], np.random.default_rng(int(rng.integers(2**63)))
            if n < len(held):
                jobs.append(_Job(reached, own))
            else:
                heat, stray = float(rng.choice(HEATS)), float(rng.choice(STRAYS))
                jobs.append(_Job(reached, own, heat, stray))
        return jobs

    def _try(
        self,
        env: PracticeEnv,
        job: _Job,
        choose: Choose,
        stop: Callable[[], bool],
        moved: Callable[[], object],
    ) -> tuple[Reached | None, int]:
        """Play on from the job's moment: where it got to, or None if it died on the way (or
        was told to stop), and how many moves it played."""
        seen, paid = env.go_to(job.reached.moment), job.reached.paid
        strays = Strays(job.rng, job.stray)
        for played in range(self.ahead):
            if stop():
                return None, played
            seen, pay, over = env.explore(
                strays.next(len(env.moves), lambda seen=seen: choose(seen, job.heat))  # type: ignore[misc]
            )
            paid += pay
            moved()
            if over:
                return None, played + 1
        return Reached(env.moment(), paid, next(self._numbers), job.reached.number), self.ahead

    def _judge(self, found: list[Reached]) -> None:
        """Go on from the best of what a round found, look further ahead, or go back."""
        held = self._rounds[-1]
        most, far = max(map(worth, held)), max(reached.paid for reached in held)
        # The best gone on from stay in the running: a round's luck may be worse than theirs.
        kept = best_of([*found, *sorted(held, key=worth, reverse=True)[:STAYING]])
        gains = max(map(worth, kept)) - most, max(reached.paid for reached in kept) - far
        if max(gains) >= WORTH_GOING_ON:
            self.ahead = ROUND_MOVES
            self._rounds.append(kept)
            if len(self._rounds) > ROUNDS_KEPT:
                del self._rounds[1]
            # One with no health left is most likely lost, only not yet over. It is gone on from
            # all the same (a game may count off what is left as a level ends), but it is no
            # find to keep (T-830).
            alive = [reached for reached in kept if reached.moment.health != 0]
            best = max(alive, key=worth, default=self.best)
            if worth(best) >= worth(self.best) + WORTH_GOING_ON:
                self.best, self.stuck = best, 0
            through = [reached for reached in alive if reached.moment.passed > self._passed]
            if through:
                self._through(max(through, key=worth))
        elif found and self.ahead < AHEAD_MOST:
            self.ahead *= 2
        else:
            self.ahead = ROUND_MOVES
            self.stuck += 1
            if self.stuck >= GIVE_UP and self._arrivals:
                self._go_on()  # this floor is not got through again: as well as it was, then
                return
            back = int(self._rng.integers(1, 2 + min(BACK_MOST, 2 * self.stuck)))
            del self._rounds[max(1, len(self._rounds) - back) :]

    # --- floor by floor (T-831) ---------------------------------------------------------------

    @property
    def _passed(self) -> int:
        """The places passed where the floor under way began."""
        return self._rounds[0][0].moment.passed

    def _begun(self, end: Reached) -> Reached:
        """Of the moments the floor began at, the one that ``end`` was come to from."""
        moves = end.moment.moves
        before = [
            begin
            for begin in self._rounds[0]
            if begin.moment.moves == moves[: len(begin.moment.moves)]
        ]
        return max(before, key=lambda begin: len(begin.moment.moves))

    def _through(self, end: Reached) -> None:
        """The floor was got through: work it over if that took any hits."""
        back = Backwards(self._begun(end), end, seed=next(self._seeds))
        if back.over:
            self._arrived(end)
        else:
            self._back = back

    def _arrived(self, end: Reached) -> None:
        """A way through the floor, as good as it gets: go on from it, or search again."""
        self._back = None
        self._arrivals.append(end)
        lost = end.moment.hurt - self._begun(end).moment.hurt
        if lost > CLEAN and len(self._arrivals) < FLOOR_TRIES:
            del self._rounds[1:]
            self.ahead, self.stuck = ROUND_MOVES, 0
        else:
            self._go_on()

    def _go_on(self) -> None:
        """The next floor, from the way through this one that lost least."""
        best = min(self._arrivals, key=lambda end: (end.moment.hurt, len(end.moment.moves)))
        self._rounds, self._arrivals = [[best]], []
        self.ahead, self.stuck = ROUND_MOVES, 0
        self.best = best
