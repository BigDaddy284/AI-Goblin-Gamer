"""The lab's memory of its own best moments (T-786): self-imitation.

PPO learns only from what the copies played in the latest rollout. A rare success (in the
user's game, one try in about a thousand got past a hard jump) is learnt from once and then
lost among the failures. Here each copy's try is followed to its end; then each of its steps
whose return beat what the lab expected at the time (the value) is remembered, the bigger
the surprise the longer it stays. The learner moves the policy towards those moves again
(``player.learner``), until it expects as much as they gave.

Only the lab's own moves are kept, from its own practice, and only in memory: nothing is
written to disk. Nothing here knows anything about a game.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import numpy.typing as npt

from ai_goblin_gamer.core import InvalidValueError

__all__ = ["LOOK_BACK", "Memory"]

LOOK_BACK = 300  # the last steps of each copy's try held until it ends: 20 seconds of play

Floats = npt.NDArray[np.float32]


class Memory:
    """At most ``capacity`` remembered steps: a picture, the move, its return, and how much
    the return beat the value (its priority; the smallest makes way first)."""

    def __init__(self, capacity: int, *, gamma: float, look_back: int = LOOK_BACK) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise InvalidValueError("capacity must be a whole number of at least 1")
        if not 0 <= gamma <= 1:
            raise InvalidValueError("gamma must be from 0 to 1")
        if isinstance(look_back, bool) or not isinstance(look_back, int) or look_back < 1:
            raise InvalidValueError("look_back must be a whole number of at least 1")
        self._look_back = look_back
        self.capacity, self.gamma = capacity, gamma
        self._pictures: npt.NDArray[np.uint8] | None = None
        self._moves = np.zeros(capacity, np.int64)
        self._returns = np.zeros(capacity, np.float32)
        self._priorities = np.zeros(capacity, np.float32)
        self._count = 0
        self._open: list[deque[tuple[npt.NDArray[np.uint8], int, float, float]]] = []

    def __len__(self) -> int:
        return self._count

    def add(
        self,
        pictures: npt.NDArray[np.uint8],
        moves: npt.NDArray[np.int64],
        rewards: Floats,
        values: Floats,
        ends: npt.NDArray[np.bool_],
    ) -> None:
        """One rollout, (steps, copies) each: its steps join their copies' tries, and each try
        that ended is looked back over. When the number of copies changes, the unfinished
        tries are dropped. Pictures are copied: the rollout itself is not held on to."""
        steps, copies = moves.shape
        if len(self._open) != copies:
            self._open = [deque(maxlen=self._look_back) for _ in range(copies)]
        for n in range(copies):
            for t in range(steps):
                picture = np.array(pictures[t, n])
                self._open[n].append(
                    (picture, int(moves[t, n]), float(rewards[t, n]), float(values[t, n]))
                )
                if ends[t, n]:
                    self._finish(self._open[n])
                    self._open[n].clear()

    def drop_open(self) -> None:
        """Forget the copies' unfinished tries: what comes next does not follow on from them
        (a rollout was dropped, or the copies changed)."""
        self._open = []

    def _finish(self, steps: deque[tuple[npt.NDArray[np.uint8], int, float, float]]) -> None:
        got = 0.0
        for picture, move, reward, value in reversed(steps):
            got = reward + self.gamma * got
            if got > value:
                self._keep(picture, move, got, got - value)

    def _keep(self, picture: npt.NDArray[np.uint8], move: int, got: float, gap: float) -> None:
        if self._pictures is None:
            self._pictures = np.zeros((self.capacity, *picture.shape), np.uint8)
        if self._count < self.capacity:
            at = self._count
            self._count += 1
        else:
            at = int(np.argmin(self._priorities))
            if self._priorities[at] >= gap:
                return
        self._pictures[at] = picture
        self._moves[at], self._returns[at], self._priorities[at] = move, got, gap

    def sample(
        self, rng: np.random.Generator, count: int
    ) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.int64], Floats, npt.NDArray[np.int64]]:
        """``count`` remembered steps drawn at random: pictures, moves, returns, and where they
        are kept (for ``reprioritise``). Nothing when the memory is empty."""
        if self._count == 0 or self._pictures is None:
            shape = self._pictures.shape[1:] if self._pictures is not None else (12, 84, 84)
            return (
                np.zeros((0, *shape), np.uint8),
                np.zeros(0, np.int64),
                np.zeros(0, np.float32),
                np.zeros(0, np.int64),
            )
        kept = rng.integers(self._count, size=count).astype(np.int64)
        return self._pictures[kept], self._moves[kept], self._returns[kept], kept

    def reprioritise(self, kept: npt.NDArray[np.int64], gaps: Floats) -> None:
        """How much these steps' returns beat what the lab expects now."""
        self._priorities[kept] = np.maximum(gaps, 0.0)
