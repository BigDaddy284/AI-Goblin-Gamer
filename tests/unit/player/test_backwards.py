"""T-831: a floor that was got through is worked over, back from its end, for fewer hits. The
corridor is made up (``spike_game``)."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest
from spike_game import DOOR_EVERY, HEALTH, MAP, Spikes

import ai_goblin_gamer.player.backwards as backwards_module
import ai_goblin_gamer.player.search as search_module
from ai_goblin_gamer.player.backwards import Backwards
from ai_goblin_gamer.player.practice_env import Moment, PracticeEnv
from ai_goblin_gamer.player.rounds import Choose, Reached
from ai_goblin_gamer.player.search import HEALTH_WORTH, Search, worth
from ai_goblin_gamer.understanding.value_maps import ValueSpec

SCORE = 0x18
STEPS = DOOR_EVERY // 8  # moves from one door to the next: 32, the last one short of it


@pytest.fixture(autouse=True)
def _a_short_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backwards_module, "BACK_STEP", 4)  # one is only 33 moves long


@pytest.fixture
def pool() -> Iterator[ThreadPoolExecutor]:
    with ThreadPoolExecutor(4) as pool:
        yield pool


def copy_of(seed: int = 0, game: Spikes | None = None) -> PracticeEnv:
    game = Spikes() if game is None else game
    game.connect()
    game.take_over()
    env = PracticeEnv(game, MAP, game.save_state(), seed=seed)
    env.reset(at_start=True, idle=0)
    return env


def move(env: PracticeEnv, *names: str) -> int:
    wanted = frozenset(f"P1 {name}" for name in names)
    return next(i for i, m in enumerate(env.moves) if {b.name for b in m} == wanted)


def plays(env: PracticeEnv, seed: int = 0) -> Choose:
    """A policy that gets through now and then: it walks, jumps, or opens a door."""
    rng = np.random.default_rng(seed)
    some = [move(env, *WALK), move(env, *OVER), move(env, *UP)]
    return lambda seen, heat: some[int(rng.integers(3))]


def way(env: PracticeEnv, begin: Reached, *names: tuple[str, ...]) -> Reached:
    env.go_to(begin.moment)
    paid = begin.paid + sum(env.explore(move(env, *held))[1] for held in names)
    return Reached(env.moment(), paid, 7, begin.number)


WALK, OVER, UP = ("Right",), ("A", "Right"), ("Up",)
BLIND = (*[WALK] * 19, *[OVER] * (STEPS - 19), UP)  # into the first two spikes, not the others


def test_what_was_lost_on_the_way_is_counted() -> None:
    env = copy_of()
    for _ in range(12):
        env.explore(move(env, *WALK))
    assert env.moment().hurt == pytest.approx(16 / 24)
    held = env.moment()
    for _ in range(STEPS - 12):
        env.explore(move(env, *OVER))
    env.explore(move(env, *UP))
    assert env.health == 1.0  # full again, and still it was lost
    assert env.moment().hurt == pytest.approx(16 / 24)
    env.reset(at_start=True, idle=0)
    assert env.moment().hurt == 0
    env.go_to(held)
    assert env.moment().hurt == held.hurt


def test_health_that_is_counted_off_for_points_is_no_hit() -> None:
    game = Spikes()
    env = copy_of(game=game)
    env._map = replace(
        MAP, values={**MAP.values, "score": ValueSpec(SCORE, "|u1")}, reward={"score": 1.0}
    )
    env.reset(at_start=True, idle=0)
    for points, lost in ((1, 0.0), (1, 0.5)):
        game.ram[SCORE] = points
        game.ram[HEALTH] -= 12
        env.explore(0)
        assert env.moment().hurt == lost


def test_the_way_is_worth_less_for_every_hit_on_it_also_those_healed_since() -> None:
    here = copy_of().moment()
    clean, hurt = Reached(here, 50.0), Reached(replace(here, hurt=0.5), 50.0)
    assert worth(clean) - worth(hurt) == pytest.approx(HEALTH_WORTH / 2)


def test_back_from_its_end_a_floor_is_got_through_without_a_hit(pool: ThreadPoolExecutor) -> None:
    envs = [copy_of(seed) for seed in range(4)]
    begin = Reached(envs[0].moment(), 3.0, 1)
    end = way(envs[0], begin, *BLIND)
    assert end.moment.passed == 1
    assert end.moment.hurt == pytest.approx(16 / 24)
    back = Backwards(begin, end, seed=1)
    choose = plays(envs[0])
    rounds = 0
    while not back.over:
        assert back.round(envs, choose, pool) == []
        rounds += 1
        assert rounds < 60
    best = back.best
    assert best.moment.hurt == 0
    assert best.moment.passed == 1
    assert back.moves > 0
    # it is a way from the same beginning, move by move
    again = copy_of()
    paid = begin.paid
    for chosen in best.moment.moves:
        paid += again.explore(chosen)[1]
    assert again.moment().memory == best.moment.memory
    assert paid == pytest.approx(best.paid)


def test_a_way_without_a_hit_or_that_does_not_play_again_is_left_as_it_is(
    pool: ThreadPoolExecutor,
) -> None:
    envs = [copy_of()]
    begin = Reached(envs[0].moment(), 0.0, 1)
    clean = way(envs[0], begin, *[OVER] * STEPS, UP)
    assert Backwards(begin, clean).over
    end = way(envs[0], begin, *BLIND)
    other = replace(end, moment=replace(end.moment, memory=b"another"))
    back = Backwards(begin, other)
    back.round(envs, lambda seen, heat: 0, pool)
    assert back.over
    assert back.best is other


def test_it_can_be_cut_and_goes_on_and_a_failed_copy_is_named(pool: ThreadPoolExecutor) -> None:
    envs = [copy_of(seed) for seed in range(2)]
    begin = Reached(envs[0].moment(), 0.0, 1)
    back = Backwards(begin, way(envs[0], begin, *BLIND), seed=2)
    choose = plays(envs[0])
    calls = 0
    while not back.over:
        before = back.moves
        assert (
            back.round(envs, choose, pool, enough=lambda b=before: back.moves > b)  # type: ignore[misc]
            == []
        )
        calls += 1
        assert calls < 5000
    assert back.best.moment.hurt == 0
    back = Backwards(begin, way(envs[0], begin, *BLIND), seed=2)
    envs[0]._adapter.broken = envs[1]._adapter.broken = True  # type: ignore[attr-defined]
    assert back.round(envs, choose, pool) == [0]  # the way is played by one
    assert not back.over
    moves = back.moves
    assert back.round([copy_of()], choose, pool, lambda: True) == []
    assert back.moves == moves  # told to stop


# --- the search goes floor by floor --------------------------------------------------------------


def arrived(moment: Moment, lost: float, moves: int = 3) -> Reached:
    further = replace(moment.here, passed=moment.here.passed + 1, sure=moment.here.sure + 1)
    return Reached(
        replace(moment, here=further, hurt=moment.hurt + lost, moves=moment.moves + (0,) * moves),
        10.0,
        5,
        0,
    )


def test_a_floor_got_through_with_hits_is_worked_over_and_gone_on_from(
    pool: ThreadPoolExecutor,
) -> None:
    envs = [copy_of(seed) for seed in range(4)]
    walks = move(envs[0], *WALK)
    search = Search([env.moment() for env in envs], seed=3)
    worked = 0
    for _ in range(400):
        search.round(envs, lambda seen, heat: walks, pool)
        worked += search.working_back
        if search.best.moment.passed >= 3 and not search.working_back:
            break
    assert search.best.moment.passed >= 3
    assert search.now[0].moment.hurt <= search_module.CLEAN * 3
    again = copy_of()
    for chosen in search.best.moment.moves:
        assert again.explore(chosen)[2] is False
    assert again.moment().memory == search.best.moment.memory


def test_a_floor_still_full_of_hits_is_searched_again_and_the_best_way_is_taken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(search_module, "FLOOR_TRIES", 3)
    begin = copy_of().moment()
    search = Search([begin])
    search.stuck = 4
    bad, better, worst = arrived(begin, 0.8), arrived(begin, 0.5), arrived(begin, 0.9)
    search._arrived(bad)
    assert [r.moment for r in search.now] == [begin]  # from the floor's beginning again
    assert search.stuck == 0
    search._arrived(better)
    search._arrived(worst)
    assert search.now == (better,)
    assert search.best is better
    clean = arrived(better.moment, 0.1)
    search._arrived(clean)  # good enough at once
    assert search.now == (clean,)


def test_a_floor_that_is_not_got_through_again_is_gone_on_from_as_it_was(
    pool: ThreadPoolExecutor, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(search_module, "GIVE_UP", 1)
    monkeypatch.setattr(search_module, "AHEAD_MOST", 24)
    envs = [copy_of()]
    search = Search([envs[0].moment()])
    bad = way(envs[0], search.now[0], *BLIND)
    search._arrived(bad)
    assert not search.over
    search.round(envs, lambda seen, heat: 0, pool)
    while search.now != (bad,):
        search._judge([])
    assert not search.over
