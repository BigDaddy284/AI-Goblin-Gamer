"""T-825: a practice copy goes on from any moment that any copy kept."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from line_game import MAP as LINE_MAP
from line_game import Line
from spike_game import DOOR_EVERY, FULL, HEALTH, LIVES, MAP, Spikes

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.player.practice_env import LIFE_REWARD, Moment, PracticeEnv

RIGHT, UP, OVER, STILL = ("Right",), ("Up",), ("A", "Right"), ()


def copy_of(seed: int = 0, **settings: Any) -> tuple[PracticeEnv, Spikes]:
    game = Spikes()
    game.connect()
    game.take_over()
    env = PracticeEnv(game, MAP, game.save_state(), seed=seed, **settings)
    env.reset()
    return env, game


def move(env: PracticeEnv, names: tuple[str, ...]) -> int:
    wanted = frozenset(f"P1 {name}" for name in names)
    return next(i for i, m in enumerate(env.moves) if {b.name for b in m} == wanted)


def test_another_copy_goes_on_as_the_first_would() -> None:
    env, _ = copy_of(1)
    other, _ = copy_of(2)
    for _ in range(6):
        env.explore(move(env, RIGHT))  # over a spike
    kept = env.moment()
    assert kept.health == pytest.approx(16 / 24)
    assert (kept.progress, kept.levels, kept.passed) == (48, 0, 0)
    assert kept.moves == (*[0] * env.idle_begun, *[move(env, RIGHT)] * 6)
    other.explore(move(env, ("Left",)))
    seen = other.go_to(kept)
    assert np.array_equal(seen, kept.seen)
    assert (other.progress, other.health) == (48, kept.health)
    for names in (RIGHT, OVER, RIGHT, UP):
        one, two = env.explore(move(env, names)), other.explore(move(env, names))
        assert np.array_equal(one[0], two[0])
        assert one[1:] == two[1:]
    assert other.moment().moves == env.moment().moves


def test_a_moment_stays_as_it_was_and_leaves_nothing_in_the_copies() -> None:
    env, game = copy_of()
    held = len(game.states)
    kept = env.moment()
    for _ in range(2):
        seen = env.go_to(kept)
        assert np.array_equal(seen, kept.seen)
        assert (env.progress, env.health) == (0, 1.0)
        for _ in range(9):
            env.explore(move(env, RIGHT))
        assert env.progress == 72
    assert len(game.states) == held


def test_exploring_says_when_the_go_is_lost_and_begins_none_by_itself() -> None:
    env, game = copy_of()
    lives, over, pay = game.ram[LIVES], False, 0.0
    steps = 0
    while not over:
        _, pay, over = env.explore(move(env, RIGHT))
        steps += 1
    assert steps == 20  # the third spike, at 160
    assert pay == pytest.approx(1 + LIFE_REWARD)
    assert game.ram[LIVES] == lives - 1
    assert game.x == 160  # not back at the start


def test_exploring_is_not_ended_for_idling_or_its_length() -> None:
    env, _ = copy_of(max_steps=5, idle_steps=3)
    for _ in range(12):
        assert env.explore(move(env, STILL))[2] is False


def test_a_level_got_to_counts_as_a_place_passed() -> None:
    env, game = copy_of()
    game.x = DOOR_EVERY - 2
    env.explore(move(env, UP))
    kept = env.moment()
    assert (kept.levels, kept.passed) == (1, 1)
    assert game.ram[HEALTH] == FULL


def test_a_search_leaves_no_trouble_spot_or_place_and_practice_begins_anew() -> None:
    env, game = copy_of()
    held = len(game.states)
    for _ in range(30):  # ordinary practice, with moments kept for a trouble spot
        env.step(move(env, STILL))
    assert len(game.states) > held
    kept = env.moment()
    env.go_to(kept)
    assert len(game.states) == held
    for _ in range(50):
        env.explore(move(env, OVER))
    assert (env.spots, env.begins, len(game.states)) == (0, 0, held)
    env.reset()
    assert env.progress == 0
    assert env.moment().moves == (0,) * env.idle_begun


def test_a_try_can_be_asked_to_begin_at_the_starting_point() -> None:
    env, game = copy_of()
    for step in range(200):  # over the spikes for a while, then into them: a trouble spot
        ahead = OVER if step < 60 else RIGHT
        env.step(move(env, ahead if game.x % DOOR_EVERY != DOOR_EVERY - 2 else UP))
        if env.spots:
            break
    assert env.spots
    for _ in range(12):
        env.reset(at_start=True)
        assert game.x == 0
        assert 1 <= env.idle_begun <= 8
    env.reset(at_start=True, idle=0)  # to play a run's moves again from the very first
    assert env.moment().moves == ()
    with pytest.raises(InvalidValueError):
        env.reset(at_start=True, idle=-1)


def test_only_a_copy_that_can_share_its_states_can_be_searched_with() -> None:
    game = Line()
    game.connect()
    game.take_over()
    plain = PracticeEnv(game, LINE_MAP, game.save_state())
    plain.reset()
    env, _ = copy_of()
    assert env.searchable
    assert not plain.searchable
    with pytest.raises(InvalidValueError):
        plain.moment()
    with pytest.raises(InvalidValueError):
        plain.go_to(env.moment())
    with pytest.raises(InvalidValueError):
        env.go_to("a moment")  # type: ignore[arg-type]
    assert isinstance(env.moment(), Moment)


def test_a_moment_needs_a_try_under_way() -> None:
    game = Spikes()
    game.connect()
    game.take_over()
    env = PracticeEnv(game, MAP, game.save_state())
    with pytest.raises(InvalidValueError):
        env.moment()
    with pytest.raises(InvalidValueError):
        env.explore(0)
