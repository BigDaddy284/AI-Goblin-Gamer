"""The hunt for a foe's health (T-833), once the search has got through a floor.

``understanding.foe`` says which byte it is, from what many tries showed. The tries are played
here, by all the copies: the way through the floor once more, to see which bytes came down on
it, and then many tries from moments on the way shortly before they did, each in its own way.
Nothing here knows any game, and nothing is written to one.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ai_goblin_gamer.player.practice_env import Moment, PracticeEnv
from ai_goblin_gamer.player.rounds import (
    HEATS,
    STRAYS,
    TRIES,
    Choose,
    Reached,
    Strays,
    share_out,
)
from ai_goblin_gamer.understanding.foe import FoeHealth, Record, falling, judge

__all__ = ["FoeHunt"]

EVERY = 10  # moves between the moments kept along the way
MOMENTS = 100  # of them at most; on a very long way they are further apart
BEFORE = (15, 75)  # a try begins so many moves before a byte first came down
LONG = 160  # moves a try plays: 11 seconds
ANYWHERE = 0.25  # of the tries begin at any moment of the way
LEAST_ROUNDS = 2  # what one round shows may be chance
ROUNDS = 5  # without a find: then there is none to be found here


def _left(env: PracticeEnv) -> float:
    return 1.0 if env.health is None else env.health


@dataclass(frozen=True)
class _Job:
    at: int  # the moment it begins at, of those along the way
    rng: np.random.Generator
    heat: float
    stray: float


class FoeHunt:
    """``begin`` is where the floor began and ``end`` the moment, further on, that the way from
    there led to. When it is ``over``, ``found`` is the foe's health, or None."""

    def __init__(self, begin: Reached, end: Reached, *, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed)
        self._end = end.moment
        self._begun = len(begin.moment.moves)
        self._along: list[Moment] = [begin.moment]
        self._rows: list[bytes] = []  # the memory after each move of the way
        self._ground: list[float] = []
        self._own: list[float] = []  # the player's own health, all the while
        self._step = max(EVERY, (len(end.moment.moves) - self._begun) // MOMENTS)
        self._among: list[int] = []  # the bytes that came down on the way
        self._came_down: dict[int, int] = {}  # those bytes, with the move each first did
        self._first: list[int] = []  # the moves, of those that may still be it
        self._records: list[Record] = []
        self._jobs: deque[_Job] = deque()
        self._rounds = 0
        self.moves = 0  # played, by all the copies together
        self.found: FoeHealth | None = None
        self.over = False

    def round(
        self,
        envs: Sequence[PracticeEnv],
        choose: Choose,
        pool: Executor,
        stop: Callable[[], bool] = lambda: False,
        moved: Callable[[int], object] = lambda n: None,
        enough: Callable[[], bool] = lambda: False,
    ) -> list[int]:
        """As ``Search.round``: the way is played once more, or a round of tries."""
        if not self._records:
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
            record, played = self._try(envs[n], job, choose, stop, lambda: moved(n))
            with counting:
                self.moves += played
                if record is not None:
                    self._records.append(record)

        failed = share_out(self._jobs, envs, play, pool, lambda: stop() or enough())
        if not stop() and not self._jobs and len(failed) < len(envs):
            self._rounds += 1
            verdict = judge(self._records, self._among)
            if self._rounds >= LEAST_ROUNDS:
                self.found = verdict.found
            left = {foe.address for foe in verdict.possible if foe.undecided}
            self._first = [n for a, n in self._came_down.items() if a in left]
            self.over = self.found is not None or not left or self._rounds >= ROUNDS
        return failed

    def _play(
        self,
        env: PracticeEnv,
        n: int,
        stop: Callable[[], bool],
        moved: Callable[[int], object],
        enough: Callable[[], bool],
    ) -> None:
        """Play the way on from the last moment kept along it. Cut short, or if the copy fails,
        it goes on from there the next time."""
        last = self._along[-1]
        done = len(last.moves) - self._begun
        del self._rows[done:], self._ground[done:], self._own[done:]
        env.go_to(last)
        for at in range(len(last.moves), len(self._end.moves)):
            if stop():
                return
            here = env.passed == self._along[0].passed  # not one past the floor's end
            if here and at > len(last.moves) and (at - self._begun) % self._step == 0:
                self._along.append(env.moment())
                if enough():
                    return
            env.explore(self._end.moves[at])
            self._rows.append(env.memory)
            self._ground.append(env.progress)
            self._own.append(_left(env))
            self.moves += 1
            moved(n)
        way = np.array([np.frombuffer(row, np.uint8) for row in self._rows], np.uint8)
        first = falling(way) if self._rows and env.memory == self._end.memory else {}
        self._among, self._came_down, self._first = list(first), first, list(first.values())
        self._rows = []
        if not first:
            self.over = True  # nothing came down, or it does not play again the same
            return
        ground, own = np.array(self._ground), np.array(self._own)
        self._records.append(Record(way[:, self._among], ground, through=True, own=own))

    def _plan(self) -> list[_Job]:
        rng, jobs = self._rng, []
        for _ in range(TRIES):
            at = int(rng.integers(len(self._along)))
            if rng.random() >= ANYWHERE:
                before = self._first[int(rng.integers(len(self._first)))]
                before -= int(rng.integers(*BEFORE))
                at = min(max(0, before // self._step), len(self._along) - 1)
            own = np.random.default_rng(int(rng.integers(2**63)))
            jobs.append(_Job(at, own, float(rng.choice(HEATS)), float(rng.choice(STRAYS))))
        return jobs

    def _try(
        self,
        env: PracticeEnv,
        job: _Job,
        choose: Choose,
        stop: Callable[[], bool],
        moved: Callable[[], object],
    ) -> tuple[Record | None, int]:
        """What a try from there showed, with the way to it, and how many moves it played. What
        a game does to its memory as a go is lost is left out."""
        begin = self._along[job.at]
        seen, strays = env.go_to(begin), Strays(job.rng, job.stray)
        rows: list[npt.NDArray[np.uint8]] = []
        further: list[float] = []
        own: list[float] = []
        played, over, gone = 0, False, False
        while played < LONG and not (over or env.passed > begin.passed):
            if stop():
                return None, played
            seen, _, over = env.explore(
                strays.next(len(env.moves), lambda seen=seen: choose(seen, job.heat))  # type: ignore[misc]
            )
            played += 1
            moved()
            gone |= over or env.health == 0 or env.passed > begin.passed
            if not gone:
                rows.append(np.frombuffer(env.memory, np.uint8)[self._among])
                further.append(env.progress)
                own.append(_left(env))
        if not rows:
            return None, played
        way, done = self._records[0], len(begin.moves) - self._begun
        memory = np.concatenate([way.memory[:done], np.array(rows)])
        ground = np.concatenate([way.ground[:done], further])
        assert way.own is not None
        mine = np.concatenate([way.own[:done], own])
        through = env.passed > begin.passed and not over
        return Record(memory, ground, through, over, mine, begun=done), played
