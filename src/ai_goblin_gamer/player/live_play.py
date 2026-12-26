"""Play (T-766): the lab plays the game in the emulator the user watches, from what it learnt.

Each try starts at the user's starting point and is played by the learnt policy, a move drawn
by its chance as in practice, at the speed the game runs for a person. A try ends as an
attempt does in practice (a life lost, the value map's own end, nothing gained for a long
while) and is kept as a run: the moves made, so that it can be watched again press for press.
The policy is read again before every try, so play gets better while learning goes on beside
it. Nothing is ever written to the game.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.core import GoblinError
from ai_goblin_gamer.player.found import kept_ground
from ai_goblin_gamer.player.policy import Policy, PolicyError
from ai_goblin_gamer.player.practice_env import PracticeEnv, gained, moves_for
from ai_goblin_gamer.storage.busy import is_there
from ai_goblin_gamer.storage.learning import LearningStore, Run
from ai_goblin_gamer.understanding.ground import GroundFinder
from ai_goblin_gamer.understanding.value_maps import ValueMap

__all__ = ["FRAMES_A_SECOND", "LivePlayer", "NothingLearntError", "PlayResult", "replay"]

FRAMES_A_SECOND = 60.0


class NothingLearntError(GoblinError):
    """There is nothing to play from yet, or a run that this pad can't play."""


@dataclass(frozen=True)
class PlayResult:
    tries: int
    best_progress: float
    frames: int


class _Pace:
    """Holds each step to the time it takes on a console."""

    def __init__(self, seconds: float, sleep: Callable[[float], None], clock: Callable[[], float]):
        self._seconds, self._sleep, self._clock = seconds, sleep, clock
        self._began = clock()

    def wait(self) -> None:
        left = self._seconds - (self._clock() - self._began)
        if left > 0:
            self._sleep(left)
        self._began = self._clock()


class LivePlayer:
    def __init__(  # noqa: PLR0913
        self,
        adapter: EmulatorAdapter,
        store: LearningStore,
        value_map: ValueMap,
        *,
        device: str = "cpu",
        hold: int = 4,
        pace: float | None = None,
        seed: int | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        ground: GroundFinder | None = None,
    ) -> None:
        self._adapter = adapter
        self._store = store
        self._map = value_map
        # what practice found of the game's ground (T-805): a try here goes on while ground
        # is gained by it, as a try in practice does
        self._ground = ground
        self._device = device
        self._hold = hold
        self._step_seconds = hold / FRAMES_A_SECOND if pace is None else pace
        # Each Play draws afresh, so two plays of the same learning are not the same presses.
        self._seed = int.from_bytes(os.urandom(4), "little") if seed is None else seed
        self._sleep, self._clock = sleep, clock

    def _policy(self, moves: int, tries: int) -> Policy:
        """The latest saved learning, read again before every try."""
        seed = (self._seed + tries) % 2**31
        return Policy.load(self._store.checkpoint_path, self._device, moves=moves, seed=seed)

    def play(self, should_stop: Callable[[], bool]) -> PlayResult:
        """Play tries until ``should_stop()`` says so (asked before every step)."""
        store = self._store
        if not is_there(store.start_path):
            raise NothingLearntError("there is no starting point yet: take over the game first")
        if not is_there(store.checkpoint_path):
            raise NothingLearntError("the lab has learnt nothing about this game yet: press Learn")
        env = PracticeEnv(
            self._adapter,
            self._map,
            store.start_path,
            hold=self._hold,
            seed=self._seed,
            spots=False,  # every Play try starts at the starting point, so its run plays back
            ground=self._ground,
        )
        if self._ground is None and env.finder is not None:
            env.finder.recall(
                kept_ground(store, wait=True)
            )  # nothing practised yet since the app began
        policy = self._policy(len(env.moves), 0)
        pace = _Pace(self._step_seconds, self._sleep, self._clock)
        put_aside = store.times_put_aside
        tries, frames = 0, 0
        best: float | None = None
        seen = env.reset()
        made = [0] * env.idle_begun
        frames += env.idle_begun * self._hold
        while not should_stop():
            move = int(policy.act(seen[None])[0][0])
            seen, _, ended, attempt = env.step(move)
            made.append(move)
            frames += self._hold
            pace.wait()
            if ended and attempt is not None:
                if store.times_put_aside != put_aside:
                    break  # this try was the earlier learning's (T-812)
                known = () if env.finder is None else env.finder.known
                amount, found = gained(attempt, self._map, known)
                store.save_run(
                    Run(tuple(made), self._hold, amount, attempt.levels, attempt.lost_life, found)
                )
                tries += 1
                best = amount if best is None else max(best, amount)
                made = [0] * env.idle_begun
                frames += env.idle_begun * self._hold
                try:
                    policy = self._policy(len(env.moves), tries)
                except PolicyError:
                    if store.times_put_aside != put_aside:
                        break
                    raise
        return PlayResult(tries, best or 0.0, frames)


def replay(
    adapter: EmulatorAdapter,
    store: LearningStore,
    run: Run,
    should_stop: Callable[[], bool],
    *,
    pace: float | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> bool:
    """Play a kept run again from the starting point, press for press; whether it got to its
    end (False if stopped). Nothing is written to the game."""
    if not is_there(store.start_path):
        raise NothingLearntError("there is no starting point to play the run from")
    moves = moves_for(adapter.capabilities.buttons)
    if any(move >= len(moves) for move in run.moves):
        raise NothingLearntError("the run has a move this pad has not")
    adapter.load_state_file(store.start_path)
    step = _Pace(run.hold / FRAMES_A_SECOND if pace is None else pace, sleep, clock)
    for move in run.moves:
        if should_stop():
            return False
        adapter.play_step(moves[move], run.hold)
        step.wait()
    return True
