"""T-821: practice also begins where a new place (a floor, a level) began, the game then being
as it was on the way in, and not only shortly before a death. The games are made up."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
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
    PLACE_SHARE,
    START_SHARE,
    PracticeEnv,
)
from ai_goblin_gamer.understanding.ground import GroundFinder
from ai_goblin_gamer.understanding.value_maps import ValueMap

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


def into_the_next_place(env: PracticeEnv) -> None:
    """Through the door, and the first ground gained behind it."""
    through_the_door(env)
    assert rewards(env, 1, "Left") == [STEP / 8]


def begin_apart(env: PracticeEnv) -> None:
    """End this try at once, and begin one that is not from the start."""
    let_the_start_have_its_share(env)
    env._gained_at = 0  # nothing gained: no new spot
    env._end_try(True)
    let_the_start_have_its_share(env)
    env.reset()


# P1
def test_a_later_try_begins_where_the_new_place_began() -> None:
    game = Doors((BEHIND,))
    env = practice(game, spots=True)
    into_the_next_place(env)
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
    into_the_next_place(env)
    let_the_start_have_its_share(env)
    lose_a_life(env)
    assert env.heat == 1.0
    assert env.idle_begun == 0
    b = next(i for i, m in enumerate(env.moves) if {x.name for x in m} == {"P1 B"})
    while (attempt := env.step(b)[3]) is None:
        pass
    assert not attempt.from_start
    assert attempt.moves == ()


def test_every_try_from_a_kept_moment_is_paid_the_same() -> None:
    env = practice(Doors((BEHIND,)), spots=True)
    into_the_next_place(env)
    begin_apart(env)
    for way in ("Left", "Right", "Left"):
        assert rewards(env, 3, way) == [STEP / 8] * 3
        begin_apart(env)


# P2
def test_half_the_moves_stay_from_the_start_and_the_rest_are_shared_with_the_spots() -> None:
    game = Counted((BEHIND,))
    env = practice(game, spots=True, seed=5)
    into_the_next_place(env)
    rewards(env, 60, "Right")
    lose_a_life(env)
    assert (env.begins, env.spots) == (1, 1)
    place, spot = env._begins[1][0][0].id, env._spots[0].id
    env._judge_spot = lambda lost: None  # type: ignore[method-assign] # the spot stays, whatever
    played: Counter[str] = Counter()
    long = {"start": 9, "place": 12, "spot": 3}  # by moves, however long the tries are
    for _ in range(600):
        name = {place: "place", spot: "spot"}.get(game.loaded, "start")
        for _ in range(long[name]):
            env.step(0)
            played[name] += 1
        env._gained_at = 0  # nothing gained: no new spot
        env._end_try(True)
        env.reset()
    assert abs(played["start"] / played.total() - START_SHARE) < 0.02
    assert abs(played["place"] / (played["place"] + played["spot"]) - PLACE_SHARE) < 0.02


def test_moves_played_before_there_were_both_do_not_count_against_either() -> None:
    game = Counted((BEHIND,))
    env = practice(game, spots=True, seed=5)
    into_the_next_place(env)
    for _ in range(5):
        begin_apart(env)
        rewards(env, 40)
    spot = game.save_state()
    env._spots.append(spot)
    begin_apart(env)
    seen = set()
    for _ in range(10):
        seen.add(game.loaded == spot.id)
        env.step(0)
        begin_apart(env)
    assert seen == {True, False}


def test_each_place_is_begun_at_as_often_as_another_and_so_is_each_of_its_moments() -> None:
    game = Counted((BEHIND, 400))
    env = practice(game, spots=True, seed=5)
    begun: Counter[str] = Counter()
    for _ in range(2):
        into_the_next_place(env)
        game.door = BEHIND - 80
        into_the_next_place(env)
        env._played = {True: 0, False: 10_000}
        lose_a_life(env)
    ids = {n: [handle.id for handle, _ in kept] for n, kept in env._begins.items()}
    assert {n: len(kept) for n, kept in ids.items()} == {1: 2, 2: 2}
    for _ in range(400):
        begin_apart(env)
        begun[game.loaded] += 1
    for kept in ids.values():
        for name in kept:
            assert 70 < begun[name] < 130


# P3
def test_only_so_many_are_kept_and_the_rest_are_let_go() -> None:
    game = Doors((BEHIND,))
    env = practice(game, spots=True)
    latest = []
    for _ in range(BEGINS_EACH + 2):
        assert game.x == START_X
        into_the_next_place(env)
        latest.append(env._begins[1][-1][0].id)
        env._played = {True: 0, False: 10_000}  # the next one from the start
        lose_a_life(env)
    assert [handle.id for handle, _ in env._begins[1]] == latest[-BEGINS_EACH:]
    assert len(set(latest)) == BEGINS_EACH + 2
    through_the_door(env)  # and one that is not yet settled
    env.let_go()
    assert env.begins == 0
    assert set(game.states) == {env._start.id}  # type: ignore[union-attr]


def test_the_places_furthest_on_are_kept() -> None:
    game = Line()
    env = line(game)
    up, right = pressing(env, "Up"), pressing(env, "Right")
    for _ in range(BEGINS_PLACES + 3):
        env.step(up)
        env.step(right)
    assert sorted(env._begins) == list(range(4, BEGINS_PLACES + 4))
    # the start, the places kept and this try's latest moments, nothing else
    assert len(game.states) == 1 + BEGINS_PLACES + len(env._moments)


def test_places_only_tries_from_kept_moments_come_to_do_not_push_out_the_starts_own() -> None:
    env = line(Line())
    up, right = pressing(env, "Up"), pressing(env, "Right")
    for _ in range(2):
        env.step(up)
        env.step(right)  # from the start: as far as the second place
    begin_apart(env)
    for _ in range(3 * BEGINS_PLACES):
        env.step(up)
        env.step(right)
    assert env.begins >= BEGINS_PLACES
    assert sorted(env._begins) == list(range(1, BEGINS_PLACES + 1))


# P4
def pressing(env: PracticeEnv, name: str) -> int:
    return next(i for i, m in enumerate(env.moves) if {x.name for x in m} == {f"P1 {name}"})


# a map that says nothing of ground
LOOKING = replace(
    LINE_MAP,
    values={name: value for name, value in LINE_MAP.values.items() if name != "xscrollLo"},
    reward={"score": 1.0},
)


def line(game: Line, its_map: ValueMap = LINE_MAP, **settings: object) -> PracticeEnv:
    game.connect()
    game.take_over()
    env = PracticeEnv(game, its_map, game.save_state(), **settings)  # type: ignore[arg-type]
    env.reset()
    return env


@pytest.mark.parametrize("looking", [False, True])
def test_a_level_further_by_the_map_is_a_new_place_too(looking: bool) -> None:
    game = Line()
    # with a finder that has found no ground (yet), places are not told by the picture either
    env = line(game, LOOKING, ground=GroundFinder(64)) if looking else line(game)
    assert (env.finder is not None) == looking
    up, down, score = (pressing(env, name) for name in ("Up", "Down", "A"))
    env.step(up)
    env.step(score)
    assert env.begins == 1
    let_the_start_have_its_share(env)
    assert env.step(down)[2]
    assert game.ram[LEVEL] == 1
    assert game.ram[LINE_LIVES] == 3


# P5
def test_the_place_after_a_kept_one_is_kept_as_the_next() -> None:
    game = Doors((BEHIND, 400))
    env = practice(game, spots=True)
    into_the_next_place(env)
    let_the_start_have_its_share(env)
    lose_a_life(env)
    assert game.x == BEHIND
    game.door = BEHIND - 80
    into_the_next_place(env)
    assert sorted(env._begins) == [1, 2]


def test_a_place_that_looks_like_one_before_is_not_kept_again() -> None:
    game = Doors((BEHIND, START_X))
    env = practice(game, spots=True)
    into_the_next_place(env)
    assert env.begins == 1
    game.door = BEHIND - 80
    through_the_door(env)
    assert game.x == START_X  # back where the try began
    rewards(env, 12, "Left")  # more ground than was gained in the first place
    assert env.begins == 1


# P6
def test_nothing_is_kept_where_spots_are_off_or_a_lost_go_cannot_be_seen() -> None:
    env = practice(Doors((BEHIND,)), spots=False)
    into_the_next_place(env)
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


class Stopped(Doors):
    """Behind the door nothing answers to the buttons: a screen that waits for something the
    lab never does. With ``dying``, the go is already lost: the life goes a little later."""

    def __init__(self, dying: bool) -> None:
        super().__init__((BEHIND,))
        self.dying = dying
        self.since = 0

    def _do_advance_frames(self, count: int) -> None:
        if self.x != BEHIND:
            self.since = 0
            super()._do_advance_frames(count)
            return
        held, self.held = self.held, frozenset()
        self.since += count
        super()._do_advance_frames(count)
        self.held = held
        if self.dying and self.since == 80:
            self.ram[LIVES] -= 1


@pytest.mark.parametrize("dying", [False, True])
def test_a_place_in_which_nothing_is_gained_is_let_go(dying: bool) -> None:
    game = Stopped(dying)
    env = practice(game, spots=True, idle_steps=30)
    for _ in range(3):
        through_the_door(env)
        while env.step(2)[3] is None:
            assert env.begins == 0
        assert game.x == START_X
    env.let_go()
    assert set(game.states) == {env._start.id}  # type: ignore[union-attr]


def test_of_two_places_on_end_the_one_with_nothing_to_gain_is_let_go() -> None:
    game = Doors((BEHIND, 400))
    env = practice(game, spots=True)
    through_the_door(env)
    game.door = BEHIND  # straight on: the first place was only shown
    rewards(env, 10, "Left")
    assert list(env._begins) == [2]
    env.let_go()
    assert set(game.states) == {env._start.id}  # type: ignore[union-attr]


def test_nothing_is_written() -> None:
    game = Doors((BEHIND,))
    env = practice(game, spots=True)
    draw = np.random.default_rng(821)
    into_the_next_place(env)
    for _ in range(600):
        env.step(int(draw.integers(len(env.moves))))
    assert not game.wrote
