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

from ai_goblin_gamer.core import GoblinError, InvalidValueError
from ai_goblin_gamer.player.practice_env import Moment, Picture, PracticeEnv

__all__ = [
    "AHEAD_MOST",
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
TRIES = 72  # a round, however many copies play them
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
# How a try strays from the policy: how hot its moves are drawn, and the chance at each move of
# holding one at random for up to STRAY_MOST moves.
HEATS = (1.0, 1.5, 2.0, 3.0)
STRAYS = (0.0, 0.05, 0.1, 0.2, 0.3)
STRAY_MOST = 8

Choose = Callable[[Picture, float], int]


@dataclass(frozen=True, eq=False)
class Reached:
    """A moment the search got to: what was paid on the way there since the search began, and
    the number of the moment it was gone on from (None for one the search began at)."""

    moment: Moment
    paid: float
    number: int = 0
    parent: int | None = None


def worth(reached: Reached) -> float:
    """Places first, then pay, with the health left counted in."""
    moment = reached.moment
    health = 1.0 if moment.health is None else moment.health
    return PLACE_WORTH * moment.passed + reached.paid + HEALTH_WORTH * health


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
        self._jobs: deque[_Job] = deque()  # of the round under way, still to be played
        self._found: list[Reached] = []  # what it has found so far

    @property
    def over(self) -> bool:
        return self.stuck >= GIVE_UP or len(self.best.moment.moves) >= LONGEST

    @property
    def now(self) -> tuple[Reached, ...]:
        """The moments the next round goes on from."""
        return tuple(self._rounds[-1])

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
        if not self._jobs:
            self._jobs.extend(self._plan(TRIES))
        jobs, found = self._jobs, self._found
        handing = threading.Lock()
        failed: list[int] = []

        def work(n: int) -> None:
            try:
                while not stop() and not enough():
                    with handing:
                        job = jobs.popleft() if jobs else None
                    if job is None:
                        return
                    reached, played = self._try(envs[n], job, choose, stop, lambda: moved(n))
                    with handing:
                        self.moves += played
                        if reached is not None:
                            found.append(reached)
            except GoblinError:
                failed.append(n)

        list(pool.map(work, range(len(envs))))
        if not stop() and not jobs:
            self._found = []
            if found or len(failed) < len(envs):
                self._judge(found)
        return sorted(failed)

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
        seen, paid, held, move = env.go_to(job.reached.moment), job.reached.paid, 0, 0
        for played in range(self.ahead):
            if stop():
                return None, played
            if held:
                held -= 1
            elif job.rng.random() < job.stray:
                move = int(job.rng.integers(len(env.moves)))
                held = int(job.rng.integers(STRAY_MOST))
            else:
                move = choose(seen, job.heat)
            seen, pay, over = env.explore(move)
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
        elif found and self.ahead < AHEAD_MOST:
            self.ahead *= 2
        else:
            self.ahead = ROUND_MOVES
            self.stuck += 1
            back = int(self._rng.integers(1, 2 + min(BACK_MOST, 2 * self.stuck)))
            del self._rounds[max(1, len(self._rounds) - back) :]
