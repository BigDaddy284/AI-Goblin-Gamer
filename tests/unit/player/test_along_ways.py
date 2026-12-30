"""T-828: practice also begins at moments along the ways the search found (in the place of
T-821, where a place began). The game is made up."""

from __future__ import annotations

from collections import Counter

import pytest
from spike_game import DOOR_EVERY, MAP, Spikes

from ai_goblin_gamer.adapters import PassedState, StateHandle
from ai_goblin_gamer.player.practice_env import START_SHARE, WAY_SHARE, Moment, PracticeEnv


class Noted(Spikes):
    """Says where the latest try began."""

    began = 0

    def _do_load_state(self, handle: StateHandle) -> None:
        super()._do_load_state(handle)
        self.began = self.x


def copy_of(**settings: int) -> tuple[PracticeEnv, Noted]:
    game = Noted()
    game.connect()
    game.take_over()
    env = PracticeEnv(game, MAP, game.save_state(), **settings)  # type: ignore[arg-type]
    env.reset()
    return env, game


def move(env: PracticeEnv, *names: str) -> int:
    wanted = frozenset(f"P1 {name}" for name in names)
    return next(i for i, m in enumerate(env.moves) if {b.name for b in m} == wanted)


def moments(*steps: int) -> list[Moment]:
    """Moments of another copy's way, after so many moves over the spikes."""
    env, _ = copy_of(seed=9)
    env.reset(at_start=True, idle=0)
    kept = []
    for step in range(1, max(steps) + 1):
        env.explore(move(env, "A", "Right"))
        if step in steps:
            kept.append(env.moment())
    return kept


def test_a_try_begins_at_a_moment_of_a_way_and_is_counted_from_there() -> None:
    env, game = copy_of()
    env.along = moments(10)
    env._played = {True: 10_000, False: 0}
    env.reset()
    assert game.x == 80
    assert (env.progress, env.idle_begun, env.heat, env.health) == (0, 0, 1.0, 1.0)
    done, attempt, steps = False, None, 0
    while not done:
        _, _, done, attempt = env.step(move(env, "Right"))
        steps += 1
    assert attempt is not None
    assert not attempt.from_start
    assert attempt.moves == ()
    assert (attempt.progress, attempt.steps) == (8 * steps, steps)


def test_half_the_moves_stay_from_the_start_and_the_rest_are_shared_with_the_spots() -> None:
    env, game = copy_of(seed=5, max_steps=10**6)
    env.along = moments(10, 20)
    spot = game.save_state()
    game.states[spot.id] = (bytes([*game.ram[:0x10], 200, 0, *game.ram[0x12:]]), 0)
    env._spots.append(spot)
    env._end_try = lambda lost: None  # type: ignore[method-assign] # no spots of its own
    played: Counter[int] = Counter()
    env.reset()
    for _ in range(400):
        began = game.began
        env._max_steps = env._steps + {0: 9, 80: 12, 160: 12, 200: 3}[began]
        done = False
        while not done:  # tries of any length: the shares are by moves
            done = env.step(0)[2]
            played[began] += 1
    along = played[80] + played[160]
    assert abs(played[0] / played.total() - START_SHARE) < 0.02
    assert abs(along / (along + played[200]) - WAY_SHARE) < 0.02
    assert 0.35 < played[80] / along < 0.65  # each moment as often as another


def test_with_no_way_and_no_spot_every_try_is_from_the_start() -> None:
    env, game = copy_of(max_steps=3)
    for _ in range(30):
        env.step(0)
    assert game.began == 0
    env.along = moments(10)
    began = set()
    for _ in range(60):
        env.step(0)
        began.add(game.began)
    assert began == {0, 80}


def test_the_moments_are_only_passed_through_the_copy() -> None:
    env, game = copy_of(max_steps=3)
    held = len(game.states)
    env.along = moments(10, DOOR_EVERY // 8 - 1)
    for _ in range(60):
        env.step(0)
    assert len(game.states) == held
    assert isinstance(env.along[0].state, PassedState)


@pytest.mark.parametrize("steps", [1, 7])
def test_a_try_along_a_way_can_leave_a_trouble_spot(steps: int) -> None:
    env, game = copy_of()
    env.along = moments(steps)
    env._played = {True: 10_000, False: 0}
    env.reset()
    for step in range(200):
        ahead = ("A", "Right") if step < 60 else ("Right",)
        env.step(move(env, *ahead) if game.x % DOOR_EVERY != DOOR_EVERY - 2 else move(env, "Up"))
        if env.spots:
            break
    assert env.spots == 1
