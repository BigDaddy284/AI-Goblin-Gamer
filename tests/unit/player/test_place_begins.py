"""T-821: practice also begins where a new place (a floor, a level) began, the game then being
as it was on the way in, and not only shortly before a death. The games are made up."""

from __future__ import annotations

from collections import Counter

import numpy as np
from door_game import (
    STEP,
    Doors,
    lose_a_life,
    practice,
    rewards,
    through_the_door,
)
from line_game import LEVEL, Line
from line_game import LIVES as LINE_LIVES
from line_game import MAP as LINE_MAP
from room_game import LIVES, START_X

from ai_goblin_gamer.adapters import StateHandle
from ai_goblin_gamer.player.practice_env import (
    BEGINS_EACH,
    BEGINS_PLACES,
    START_SHARE,
    PracticeEnv,
)

BEHIND = 1000


class Counted(Doors):
    """Says which kept moments are still held, and at which the latest try began."""

    def __init__(self, *args: object, **settings: object) -> None:
        super().__init__(*args, **settings)  # type: ignore[arg-type]
        self.loaded = ""

    def _do_load_state(self, handle: StateHandle) -> None:
        super()._do_load_state(handle)
        self.loaded = handle.id


def let_the_start_have_its_share(env: PracticeEnv) -> None:
    """As if the tries from the start had just had more than their part of the moves."""
    env._played = {True: 10_000, False: 0}


# P1
def test_a_later_try_begins_where_the_new_place_began() -> None:
    game = Doors((BEHIND,))
    env = practice(game, spots=True)
    through_the_door(env)
    assert env.begins == 1
    rewards(env, 5, "Right")
    lives = game.ram[LIVES]
    let_the_start_have_its_share(env)
    lose_a_life(env)
    assert env.spots == 0  # it died too soon after the door for a trouble spot
    assert game.x == BEHIND
    assert game.ram[LIVES] == lives  # as it was on the way in
    assert env.progress == 0
    # the place's ground is counted from its beginning, whichever way
    assert rewards(env, 3, "Left") == [STEP / 8] * 3
    assert env.step(0)[3] is None


def test_such_a_try_is_not_from_the_start_carries_no_moves_and_is_played_as_it_is() -> None:
    env = practice(Doors((BEHIND,)), spots=True)
    through_the_door(env)
    let_the_start_have_its_share(env)
    lose_a_life(env)
    assert env.heat == 1.0
    b = next(i for i, m in enumerate(env.moves) if {x.name for x in m} == {"P1 B"})
    while (attempt := env.step(b)[3]) is None:
        pass
    assert not attempt.from_start
    assert attempt.moves == ()


# P2
def test_half_the_moves_stay_from_the_start_and_the_rest_are_shared_with_the_spots() -> None:
    game = Counted((BEHIND,))
    env = practice(game, spots=True, seed=5)
    through_the_door(env)
    rewards(env, 60, "Right")
    lose_a_life(env)
    assert (env.begins, env.spots) == (1, 1)
    place, spot = env._begins[1][0][0].id, env._spots[0].id
    env._judge_spot = lambda lost: None  # type: ignore[method-assign] # the spot stays, whatever
    played: Counter[str] = Counter()
    tries: Counter[str] = Counter()
    game.behind = []
    for _ in range(300):
        name = {place: "place", spot: "spot"}.get(game.loaded, "start")
        env._spots = env._spots[:1]
        tries[name] += 1
        for _ in range(4):
            env.step(0)
            played[name] += 1
        env._gained_at = 0  # nothing gained: no new spot
        env._end_try(True)
        env.reset()
    assert abs(played["start"] / played.total() - START_SHARE) < 0.05
    assert 0.35 < tries["place"] / (tries["place"] + tries["spot"]) < 0.65


# P3
def test_only_so_many_are_kept_and_the_rest_are_let_go() -> None:
    game = Doors((BEHIND,))
    env = practice(game, spots=True)
    for _ in range(BEGINS_EACH + 2):
        assert game.x == START_X
        through_the_door(env)
        env._played = {True: 0, False: 10_000}  # the next one from the start
        lose_a_life(env)
    assert env.begins == BEGINS_EACH
    env.let_go()
    assert env.begins == 0
    assert set(game.states) == {env._start.id}  # type: ignore[union-attr]


def test_the_places_furthest_on_are_kept() -> None:
    game = Line()
    env = line(game)
    up = next(i for i, m in enumerate(env.moves) if {x.name for x in m} == {"P1 Up"})
    for _ in range(BEGINS_PLACES + 3):
        env.step(up)
        env.step(0)
    assert sorted(env._begins) == list(range(4, BEGINS_PLACES + 4))
    # the start, the places kept and this try's latest moments, nothing else
    assert len(game.states) == 1 + BEGINS_PLACES + len(env._moments)


# P4
def line(game: Line, **settings: object) -> PracticeEnv:
    game.connect()
    game.take_over()
    env = PracticeEnv(game, LINE_MAP, game.save_state(), **settings)  # type: ignore[arg-type]
    env.reset()
    return env


def test_a_level_further_by_the_map_is_a_new_place_too() -> None:
    game = Line()
    env = line(game)
    up, down = (
        next(i for i, m in enumerate(env.moves) if {x.name for x in m} == {f"P1 {name}"})
        for name in ("Up", "Down")
    )
    env.step(up)
    assert env.begins == 1
    env.step(0)
    let_the_start_have_its_share(env)
    assert env.step(down)[2]
    assert game.ram[LEVEL] == 1
    assert game.ram[LINE_LIVES] == 3


# P5
def test_the_place_after_a_kept_one_is_kept_as_the_next() -> None:
    game = Doors((BEHIND, 400))
    env = practice(game, spots=True)
    through_the_door(env)
    let_the_start_have_its_share(env)
    lose_a_life(env)
    assert game.x == BEHIND
    game.door = BEHIND - 80
    through_the_door(env)
    assert sorted(env._begins) == [1, 2]


def test_a_place_that_looks_like_one_before_is_not_kept_again() -> None:
    game = Doors((BEHIND, START_X))
    env = practice(game, spots=True)
    through_the_door(env)
    assert env.begins == 1
    game.door = BEHIND - 80
    through_the_door(env)
    assert game.x == START_X  # back where the try began
    assert env.begins == 1


# P6
def test_nothing_is_kept_where_spots_are_off_or_a_lost_go_cannot_be_seen() -> None:
    env = practice(Doors((BEHIND,)), spots=False)
    through_the_door(env)
    assert env.begins == 0
    env.let_go()


def test_a_try_that_dies_as_the_place_comes_up_keeps_nothing_of_it() -> None:
    game = Doors((BEHIND,))
    env = practice(game, spots=True, max_steps=16)
    kept = []
    for _ in range(16):
        _, _, done, _ = env.step(3)  # left, through the door
        kept.append(env.begins)
        if done:
            break
    assert done
    assert kept[-1] == 0


def test_nothing_is_written() -> None:
    game = Doors((BEHIND,))
    env = practice(game, spots=True)
    draw = np.random.default_rng(821)
    through_the_door(env)
    for _ in range(600):
        env.step(int(draw.integers(len(env.moves))))
    assert not game.wrote
