"""Working a floor over (T-831): it was got through, but with hits. From its end backwards the
lab goes back a little further each time and tries the rest many ways, for one that gets there
too and loses less health. Close to the end that is a short way and soon found; from further
back the good end is there already. (To search a floor from its beginning for the best way
through leaves the fight at its end to luck: nothing shows, before it is won, that it is going
well.)

Nothing here knows anything about a game: a floor is a new place (T-814), or a level the value
map counts.
"""

from __future__ import annotations

import math
import threading
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, replace

import numpy as np

from ai_goblin_gamer.player.practice_env import PracticeEnv
from ai_goblin_gamer.player.rounds import HEATS, STRAYS, TRIES, Choose, Reached, Strays, share_out

__all__ = ["BACK_STEP", "SPARE", "Backwards"]

BACK_STEP = 24  # moves further back each time: 1.6 seconds of play
SPARE = 120  # moves that a try may take longer than the way it is to better
MOMENTS = 200  # along a way at most; on a very long one the steps back are longer
LESS = 1e-6  # health


@dataclass(frozen=True)
class _Job:
    """One try: as the way went or as the policy would play, and how it strays from that."""

    rng: np.random.Generator
    as_before: bool
    heat: float
    stray: float


class Backwards:
    """``begin`` is where the floor began and ``end`` the moment, further on, that the way from
    there led to. ``best`` is the end of the best way so far. It is over when it is back at the
    beginning, or after a round that brings the moves played to ``most``."""

    def __init__(
        self, begin: Reached, end: Reached, *, seed: int = 0, most: float = math.inf
    ) -> None:
        self._rng = np.random.default_rng(seed)
        self.best = end
        self._most = most
        self._misses = 0  # rounds in a row that found nothing better
        self._begun = len(begin.moment.moves)
        # moments along the best way, BACK_STEP moves apart; and whether there is more of it
        self._along, self._to_play = [begin], True
        self._jobs: deque[_Job] = deque()
        self._found: list[Reached] = []
        self.moves = 0  # played, by all the copies together
        self.over = end.moment.hurt_at_most - begin.moment.hurt < LESS

    def round(
        self,
        envs: Sequence[PracticeEnv],
        choose: Choose,
        pool: Executor,
        stop: Callable[[], bool] = lambda: False,
        moved: Callable[[int], object] = lambda n: None,
        enough: Callable[[], bool] = lambda: False,
    ) -> list[int]:
        """As ``Search.round``: the best way is played to keep moments along it, or the tries
        from the furthest of them that is still to be bettered."""
        if self._to_play:
            return share_out(
                deque([None]),
                envs,
                lambda n, _: self._play(envs[n], n, stop, moved, enough),
                pool,
                stop,
            )
        if not self._jobs:
            self._jobs.extend(self._plan())
        counting = threading.Lock()

        def play(n: int, job: _Job) -> None:
            reached, played = self._try(envs[n], job, choose, stop, lambda: moved(n))
            with counting:
                self.moves += played
                if reached is not None:
                    self._found.append(reached)

        failed = share_out(self._jobs, envs, play, pool, lambda: stop() or enough())
        if not stop() and not self._jobs and (self._found or len(failed) < len(envs)):
            found, self._found = self._found, []
            self._judge(found)
        return failed

    def _play(
        self,
        env: PracticeEnv,
        n: int,
        stop: Callable[[], bool],
        moved: Callable[[int], object],
        enough: Callable[[], bool],
    ) -> None:
        """Play the best way on from the last moment kept along it, and keep more of them. Cut
        short, or if the copy fails, it goes on from the last the next time."""
        last, moves = self._along[-1], self.best.moment.moves
        env.go_to(last.moment)
        paid, step = last.paid, max(BACK_STEP, (len(moves) - self._begun) // MOMENTS)
        for at in range(len(last.moment.moves), len(moves)):
            if stop():
                return
            if at > len(last.moment.moves) and (at - self._begun) % step == 0:
                self._along.append(replace(last, moment=env.moment(), paid=paid))
                if enough():
                    return
            paid += env.explore(moves[at])[1]
            self.moves += 1
            moved(n)
        if env.memory != self.best.moment.memory:
            self.over = True  # it does not play again the same: there is nothing to go by
            return
        self._to_play = False
        self._go_back()

    def _go_back(self) -> None:
        """To the furthest moment from which something can be bettered."""
        best = self.best.moment.hurt_at_most
        while self._along and best - self._along[-1].moment.hurt < LESS:
            self._along.pop()
        self.over = not self._along

    def _plan(self) -> list[_Job]:
        rng, jobs = self._rng, []
        for n in range(TRIES):
            own = np.random.default_rng(int(rng.integers(2**63)))
            heat, stray = float(rng.choice(HEATS)), float(rng.choice(STRAYS))
            jobs.append(_Job(own, n % 2 == 0, heat, stray))
        return jobs

    def _try(
        self,
        env: PracticeEnv,
        job: _Job,
        choose: Choose,
        stop: Callable[[], bool],
        moved: Callable[[], object],
    ) -> tuple[Reached | None, int]:
        """The rest of the floor from the last moment kept: where it got to if it got through
        with less lost than the best way, and how many moves it played."""
        begin, end = self._along[-1], self.best.moment
        seen, paid = env.go_to(begin.moment), begin.paid
        strays = Strays(job.rng, job.stray)
        rest = end.moves[len(begin.moment.moves) :]
        for played in range(len(rest) + SPARE):
            if stop():
                return None, played
            before = rest[played] if job.as_before and played < len(rest) else None
            seen, pay, over = env.explore(
                strays.next(
                    len(env.moves),
                    lambda seen=seen, move=before: choose(seen, job.heat) if move is None else move,  # type: ignore[misc]
                )
            )
            paid += pay
            moved()
            if over or env.surely_hurt > end.hurt_at_most - LESS:
                return None, played + 1
            # (Till it is clear whether the last hit was one it plays on: T-835.)
            bettered = env.hurt_at_most < end.hurt_at_most - LESS
            if env.passed >= end.passed and env.health != 0 and bettered:
                return replace(self.best, moment=env.moment(), paid=paid), played + 1
        return None, len(rest) + SPARE

    def _judge(self, found: list[Reached]) -> None:
        if found:
            self.best = min(found, key=lambda r: (r.moment.hurt_at_most, len(r.moment.moves)))
            self._to_play, self._misses = True, 0
        else:  # ever longer steps back: a floor can be long, and each try is the whole rest
            del self._along[-(1 + self._misses // 2) :]
            self._misses += 1
            self._go_back()
        self.over |= self.moves >= self._most
