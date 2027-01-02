"""T-862: in a game that only gives points any of them is getting on. Ground is gained with every
step, so a round of little of it has gained nothing; a foe beaten now and then is all there is to
gain in a game on one screen. The game is made up."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import pytest
from spike_game import LIVES, MAP, NOBODY, Spikes

from ai_goblin_gamer.player.practice_env import PracticeEnv
from ai_goblin_gamer.player.search import ROUND_MOVES, TRIES, WORTH_GOING_ON, Search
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
