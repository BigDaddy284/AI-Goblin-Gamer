"""T-862: in a game that only gives points any of them is getting on. Ground is gained with every
step, so a round of little of it has gained nothing; a foe beaten now and then is all there is to
gain in a game on one screen. The game is made up."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from spike_game import LIVES, MAP, NOBODY, Spikes

from ai_goblin_gamer.player.practice_env import PracticeEnv
from ai_goblin_gamer.player.search import (
    ANY_POINTS,
    FURTHER_ON,
    ROUND_MOVES,
    SOONER,
    TRIES,
    WORTH_AHEAD,
    WORTH_GOING_ON,
    Reached,
    Search,
)
from ai_goblin_gamer.understanding.value_maps import ValueMap, ValueSpec

SCORE, HITS_EVERY, POINTS = 0x24, 120, 50
POINTS_MAP = ValueMap(
    values={"score": ValueSpec(SCORE, "<u2"), "lives": ValueSpec(LIVES, "|u1")}, reward={}, done={}
)


class Targets(Spikes):
    """Nothing moves along: whoever holds B as the 120th frame of every 120 goes by has 50
    points more. That is once in 30 moves of 4 frames."""

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self.frame += 1
            held = {button.name for button in self.held}
            if self.frame % HITS_EVERY == 0 and "P1 B" in held:
                score = int.from_bytes(self.ram[SCORE : SCORE + 2], "little") + POINTS
                self.ram[SCORE : SCORE + 2] = score.to_bytes(2, "little")


@pytest.fixture
def pool() -> Iterator[ThreadPoolExecutor]:
    with ThreadPoolExecutor(4) as pool:
        yield pool


@pytest.fixture(autouse=True)
def _it_has_long_looked_for_ground(monkeypatch: pytest.MonkeyPatch) -> None:
    """And found none, as there is none: it no longer walks about for it (T-863)."""
    monkeypatch.setattr("ai_goblin_gamer.player.practice_env.GROUND_SEARCH", 0)


def copy_of(the_map: ValueMap = POINTS_MAP, frame: int = HITS_EVERY // 2) -> PracticeEnv:
    game = Targets()
    game.connect()
    game.take_over()
    game.frame = frame
    env = PracticeEnv(game, the_map, game.save_state())
    env.reset(idle=0)
    return env


def nothing(seen: object, heat: float) -> int:
    return 0


def test_one_foe_beaten_is_getting_on_where_there_is_only_points(pool: ThreadPoolExecutor) -> None:
    envs = [copy_of()]
    search = Search([envs[0].moment()], foe=NOBODY)
    search.round(envs, nothing, pool)
    assert search.best.moment.score == POINTS
    assert search.best.paid < WORTH_GOING_ON  # which is what it takes where ground is gained
    assert search.moves <= TRIES * ROUND_MOVES  # no more tries were asked for, and no longer ones
    assert (search.ahead, search.many) == (ROUND_MOVES, False)


def test_it_goes_on_from_one_foe_to_the_next(pool: ThreadPoolExecutor) -> None:
    envs = [copy_of()]
    search = Search([envs[0].moment()], foe=NOBODY)
    while search.moves < 30 * TRIES * ROUND_MOVES:
        search.round(envs, nothing, pool)
    # There are 30 moves between two: it does not begin again with looks that end before.
    assert search.best.moment.score >= 10 * POINTS, search.ahead


def test_a_hard_place_is_left_behind_by_the_next_points(pool: ThreadPoolExecutor) -> None:
    envs = [copy_of()]
    search = Search([envs[0].moment()], foe=NOBODY)
    search.many = True
    while not search.best.moment.score:
        search.round(envs, nothing, pool)
    assert not search.many


def test_where_there_is_ground_to_gain_a_few_points_are_not_getting_on(
    pool: ThreadPoolExecutor,
) -> None:
    the_map = ValueMap(
        values={**MAP.values, "score": ValueSpec(SCORE, "<u2")}, reward=MAP.reward, done={}
    )
    envs = [copy_of(the_map)]
    assert not envs[0].points_only
    search = Search([envs[0].moment()], foe=NOBODY)
    search.round(envs, nothing, pool)
    assert search.many  # more tries are asked for, as nothing paid


def test_what_only_gives_points() -> None:
    assert copy_of().points_only
    assert not copy_of(MAP).points_only


def after(begin: Reached, moves: int, paid: float, hurt: float = 0.0, number: int = 99) -> Reached:
    """A moment come to from ``begin`` in so many moves, with so much more paid."""
    made = (*begin.moment.moves, *[number % 7] * moves)
    now = replace(begin.moment, moves=made, hurt=begin.moment.hurt + hurt, memory=bytes([number]))
    return Reached(now, begin.paid + paid, number, begin.number)


def points_search(ahead: int = ROUND_MOVES) -> Search:
    env = copy_of()
    search = Search([env.moment()], foe=NOBODY)
    search._see_what_there_is(env)
    search.ahead = ahead
    return search


def test_it_looks_half_as_far_once_points_came_sooner_a_few_times_in_a_row() -> None:
    search = points_search(ahead=96)
    looked = []
    for n in range(SOONER):
        search._judge([after(search.now[0], 48, 0.5, number=20 + n)])
        looked.append(search.ahead)
    assert looked == [*[96] * (SOONER - 1), 48]
    search._judge([after(search.now[0], 48, 0.5, number=40)])
    assert search.ahead == 48  # that was no sooner than it looks now


def test_what_gained_nothing_does_not_say_that_points_came_sooner() -> None:
    search = points_search(ahead=96)
    for n in range(SOONER):
        begin = search.now[0]
        idle = after(begin, 24, 0.0, number=20 + 2 * n)
        search._judge([after(begin, 96, 0.5, number=21 + 2 * n), idle])
    assert search.ahead == 96


def test_a_hit_is_not_taken_lightly_after_a_long_look_paid() -> None:
    # It looks as far again, as points are far apart here. But with that came that any points
    # pay for a hit: in every round from then on. Now only a longer look than that lets them.
    search = points_search(ahead=2 * WORTH_AHEAD)
    search._judge([after(search.now[0], 2 * WORTH_AHEAD, 0.5)])
    assert search.ahead == WORTH_AHEAD
    assert search.care > 1
    begin = search.now[0]
    assert search._pays([after(begin, 24, 0.5, hurt=0.1, number=50)]) is None
    search._judge([after(begin, WORTH_AHEAD, 0.0, number=51)])
    assert (search.ahead, search.care) == (2 * WORTH_AHEAD, 1)


def test_the_best_moment_goes_along_where_points_cost_a_hit() -> None:
    # A foe beaten never makes up for a hit by its worth, so the best stayed behind for good.
    search = points_search(ahead=WORTH_AHEAD)
    hit = after(search.now[0], 24, 0.5, hurt=0.1)
    search._judge([hit])
    assert search.best is hit


def test_what_it_takes_to_get_on_is_told() -> None:
    search = points_search()
    assert search.further == ANY_POINTS
    search._see_what_there_is(copy_of(MAP))
    assert search.further == FURTHER_ON


def test_more_points_on_an_earlier_floor_are_not_further() -> None:
    search = points_search(ahead=WORTH_AHEAD)
    begin = search.now[0]
    there = replace(begin.moment.here, passed=1, sure=1)
    search.best = Reached(replace(begin.moment, here=there), 5.0, 60)
    further = search.best
    search._judge([after(begin, 24, 5.5)])
    assert search.best is further
