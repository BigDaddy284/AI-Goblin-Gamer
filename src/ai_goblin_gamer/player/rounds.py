"""What the search (``search.py``) and the working back from a floor's end (``backwards.py``)
have in common: a round is many tries, shared out between the copies, that play on from a kept
moment in their own ways. Nothing here knows anything about a game.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass
from typing import TypeVar

import numpy as np

from ai_goblin_gamer.core import GoblinError
from ai_goblin_gamer.player.practice_env import Moment, Picture, PracticeEnv

__all__ = ["HEATS", "STRAYS", "STRAY_MOST", "TRIES", "Choose", "Reached", "Strays", "share_out"]

TRIES = 72  # a round, however many copies play them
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


class Strays:
    """The moves of one try: another's, but now and then one held at random."""

    def __init__(self, rng: np.random.Generator, stray: float) -> None:
        self._rng, self._stray = rng, stray
        self._held = self._move = 0

    def next(self, moves: int, usual: Callable[[], int]) -> int:
        """The next move, of so many there are; ``usual`` is asked for it when it is no
        random one."""
        if self._held:
            self._held -= 1
        elif self._rng.random() < self._stray:
            self._move = int(self._rng.integers(moves))
            self._held = int(self._rng.integers(STRAY_MOST))
        else:
            self._move = usual()
        return self._move


Job = TypeVar("Job")


def share_out(
    jobs: deque[Job],
    envs: Sequence[PracticeEnv],
    play: Callable[[int, Job], None],
    pool: Executor,
    done: Callable[[], bool],
) -> list[int]:
    """Have the copies play the jobs side by side, each the next one waiting, until none is
    left or ``done``, which is asked before each; which of ``envs`` failed. Theirs is lost."""
    handing = threading.Lock()
    failed: list[int] = []

    def work(n: int) -> None:
        try:
            while not done():
                with handing:
                    if not jobs:
                        return
                    job = jobs.popleft()
                play(n, job)
        except GoblinError:
            failed.append(n)

    list(pool.map(work, range(len(envs))))
    return sorted(failed)
