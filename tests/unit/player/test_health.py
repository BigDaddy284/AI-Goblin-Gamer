"""T-823: practice knows how much health is left, where the game's value map says where it is
kept. The game is made up for the test, and so is its map."""

from __future__ import annotations

from dataclasses import replace

import pytest
from line_game import MAP, Line

from ai_goblin_gamer.player.practice_env import PracticeEnv
from ai_goblin_gamer.understanding.value_maps import ValueMap, ValueSpec

HEALTH = 0x30


def with_health(kind: str = "|u1", address: int = HEALTH, name: str = "health") -> ValueMap:
    return replace(MAP, values={**MAP.values, name: ValueSpec(address, kind)})


def env_with(the_map: ValueMap, full: int = 40) -> tuple[PracticeEnv, Line]:
    game = Line()
    game.connect()
    game.take_over()
    game.ram[HEALTH] = full
    env = PracticeEnv(game, the_map, game.save_state())
    env.reset()
    return env, game


def left_after(env: PracticeEnv, game: Line, reading: int) -> float | None:
    game.ram[HEALTH] = reading
    env.step(0)
    return env.health


def test_health_is_the_share_left_of_what_the_try_began_with() -> None:
    env, game = env_with(with_health())
    assert env.health == 1.0
    assert left_after(env, game, 30) == 0.75
    assert left_after(env, game, 10) == 0.25
    assert left_after(env, game, 40) == 1.0  # found some
    assert left_after(env, game, 0) == 0.0


def test_a_reading_above_full_leaves_the_share_as_it_was() -> None:
    env, game = env_with(with_health())
    assert left_after(env, game, 5) == 0.125
    assert left_after(env, game, 250) == 0.125  # 5 less a hit of 11, in one byte
    assert left_after(env, game, 0) == 0.0


def test_a_reading_below_nothing_is_no_health() -> None:
    env, game = env_with(with_health("|i1"))
    assert left_after(env, game, 0xFE) == 0.0


def test_a_new_try_from_the_start_begins_with_full_health() -> None:
    env, game = env_with(with_health())
    left_after(env, game, 10)
    env.reset()
    assert env.health == 1.0


@pytest.mark.parametrize(
    ("the_map", "full"),
    [
        (MAP, 40),  # the map says nothing of health
        (with_health(address=0x400), 40),  # beyond the main memory
        (with_health(), 0),  # nothing at the start: it is no health, or not in use yet
        (with_health("|i1"), 0xFF),
    ],
)
def test_health_is_unknown_where_it_can_not_be_told(the_map: ValueMap, full: int) -> None:
    env, game = env_with(the_map, full)
    assert env.health is None
    assert left_after(env, game, 7) is None


def test_health_changes_nothing_of_what_practice_pays() -> None:
    env, game = env_with(with_health())
    plain, other = env_with(MAP)
    for reading in (30, 10, 40):
        game.ram[HEALTH] = other.ram[HEALTH] = reading
        assert env.step(4)[1:3] == plain.step(4)[1:3]
