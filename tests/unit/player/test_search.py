"""T-826: the search. The corridor it is tried in is made up (``spike_game``)."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from spike_game import DOOR_EVERY, MAP, NOBODY, Spikes

import ai_goblin_gamer.player.search as search_module
from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.player.practice_env import Moment, Picture, PracticeEnv
from ai_goblin_gamer.player.search import (
    AHEAD_MOST,
    FURTHER_ON,
    KEPT,
    MANY,
    ROUND_MOVES,
    TRIES,
    Reached,
    Search,
    best_of,
    worth,
)
from ai_goblin_gamer.understanding.value_maps import ValueMap


@pytest.fixture
def pool() -> Iterator[ThreadPoolExecutor]:
    with ThreadPoolExecutor(4) as pool:
        yield pool


def copy_of(seed: int = 0, the_map: ValueMap = MAP) -> PracticeEnv:
    game = Spikes()
    game.connect()
    game.take_over()
    env = PracticeEnv(game, the_map, game.save_state(), seed=seed)
    env.reset()
    return env


def game_of(env: PracticeEnv) -> Spikes:
    assert isinstance(env._adapter, Spikes)
    return env._adapter


def move(env: PracticeEnv, *names: str) -> int:
    wanted = frozenset(f"P1 {name}" for name in names)
    return next(i for i, m in enumerate(env.moves) if {b.name for b in m} == wanted)


def at(moment: Moment, paid: float = 0.0, parent: int | None = None, **now: object) -> Reached:
    changed = replace(moment, **now)  # type: ignore[arg-type]
    return Reached(changed, paid, 99, parent)


def test_it_finds_a_way_past_the_spikes_that_the_policy_walks_into(
    pool: ThreadPoolExecutor,
) -> None:
    envs = [copy_of(seed) for seed in range(12)]
    into_them = move(envs[0], "Right")
    walker = copy_of()
    over = False
    while not over:  # the policy alone: dead at the third spike, before the first door
        _, _, over = walker.explore(into_them)
    assert walker.progress == 160
    search = Search([env.moment() for env in envs], seed=1)
    for _ in range(100):
        assert search.round(envs, lambda seen, heat: into_them, pool) == []
        if search.best.moment.passed >= 3 and search.best.moment.health == 1.0:
            break
    best = search.best.moment
    assert best.passed >= 3
    assert best.health == 1.0
    assert best.progress >= 3 * DOOR_EVERY
    # and it is the lab's own play from the starting point, in one go
    again = copy_of()
    again.reset(at_start=True, idle=0)
    for chosen in best.moves:
        assert again.explore(chosen)[2] is False
    assert again.moment().memory == best.memory


def test_worth_is_places_then_pay_less_the_health_lost_on_the_way() -> None:
    # T-831, was: with the health left, which is full again on the next floor
    here = copy_of().moment()
    further = replace(here.here, passed=1, sure=1)
    healthy, hurt = at(here, 50.0, hurt=0.0), at(here, 50.0, hurt=0.5)
    assert worth(healthy) > worth(hurt)
    assert worth(at(here, 0.0, hurt=0.9, here=further)) > worth(at(here, 500.0))
    assert worth(at(here, 51.0)) > worth(healthy)
    # a game whose map says nothing of health is judged by the rest
    assert worth(at(here, 50.0, health=None)) == worth(healthy)


def test_the_best_are_kept_with_none_twice_and_no_parent_taking_over() -> None:
    here = copy_of().moment()
    favoured = [at(here, 100.0 + n, 0, memory=bytes([n]), health=1.0) for n in range(20)]
    others = [at(here, 10.0 * k, k, memory=bytes([50 + k]), health=1.0) for k in (1, 2, 3)]
    reckless = at(here, 240.0, 1, memory=b"far", health=0.1, hurt=0.9)
    twin = at(here, favoured[-1].paid, 2, memory=favoured[-1].moment.memory, health=1.0)
    kept = best_of([*favoured, *others, reckless, twin])
    assert len(kept) == KEPT
    assert kept[0] is favoured[-1]
    assert twin not in kept
    assert all(other in kept for other in others)
    assert reckless in kept  # further on than any, whatever it cost
    first = kept[: KEPT * 3 // 4]
    assert sum(r.parent == 0 for r in first) == KEPT // 3
    assert best_of([others[0]]) == [others[0]]


def test_one_with_no_health_left_is_gone_on_from_only_if_there_is_no_better() -> None:
    here = copy_of().moment()
    dying = at(here, 60.0, 1, memory=b"dying", health=0.0, hurt=1.0)
    alive = [at(here, float(n), n, memory=bytes([n]), health=0.5, hurt=0.5) for n in range(KEPT)]
    assert dying not in best_of([dying, *alive], KEPT)
    assert dying in best_of([dying, *alive[:3]])


@pytest.fixture
def no_walks(monkeypatch: pytest.MonkeyPatch) -> None:
    """was: nothing. At a hard place some of the tries walk one way, as far as a walk goes
    (T-863): that is counted in ``test_search_walks.py``."""
    monkeypatch.setattr(search_module, "one_ways", lambda env: [])


@pytest.mark.usefixtures("no_walks")
def test_it_looks_further_ahead_when_nothing_pays_then_goes_back_and_gives_up(
    pool: ThreadPoolExecutor, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(search_module, "GIVE_UP", 2)
    monkeypatch.setattr(search_module, "TRIES", 18)  # with MANY of them as quick as it was
    envs = [copy_of()]
    for env in envs:  # a dead end: no move does anything
        game_of(env)._do_advance_frames = lambda count: None  # type: ignore[method-assign]
    search = Search([envs[0].moment()])
    looked = []
    while not search.over:
        looked.append(search.ahead)
        search.round(envs, lambda seen, heat: 0, pool)
    once = [24, 48, 96, 192, 384]
    assert (once[0], once[-1]) == (ROUND_MOVES, AHEAD_MOST)
    # was: once * 2. The first round is asked for more tries, and looks no further yet (T-841).
    assert looked == [ROUND_MOVES, *once * 2]
    assert search.moves == sum(once * 2) * 18 * MANY  # was: * TRIES (T-841)
    assert len(search.now) == 1  # it never goes back beyond where it began


@pytest.mark.usefixtures("no_walks")
def test_where_nothing_pays_more_tries_are_made_before_it_is_judged(
    pool: ThreadPoolExecutor, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T-841: and what the first tries found is judged with what the others did."""
    envs = [copy_of()]
    search = Search([envs[0].moment()], foe=NOBODY)
    judged: list[int] = []
    judge = search._judge

    def judging(found: list[Reached]) -> None:
        judged.append(len(found))
        judge(found)

    monkeypatch.setattr(search, "_judge", judging)
    waits = move(envs[0], "Down")
    monkeypatch.setattr("ai_goblin_gamer.player.search.STRAYS", (0.0,))
    search.round(envs, lambda seen, heat: waits, pool)
    assert (judged, search.moves) == ([], TRIES * ROUND_MOVES)
    search.round(envs, lambda seen, heat: waits, pool)
    assert (judged, search.moves) == ([MANY * TRIES], MANY * TRIES * ROUND_MOVES)
    assert search.ahead == 2 * ROUND_MOVES
    search.round(envs, lambda seen, heat: waits, pool)  # it is a hard place: as many at once
    assert judged == [MANY * TRIES] * 2


def test_a_round_that_pays_is_judged_at_once(pool: ThreadPoolExecutor) -> None:
    envs = [copy_of()]
    walks = move(envs[0], "A", "Right")
    search = Search([envs[0].moment()], foe=NOBODY)
    search.round(envs, lambda seen, heat: walks, pool)
    assert search.moves <= TRIES * ROUND_MOVES
    assert search.now[0].moment.progress > 0


def test_a_place_is_hard_until_it_is_left_behind() -> None:
    begin = copy_of().moment()
    search = Search([begin], foe=NOBODY)
    search.many = True
    search._judge([at(begin, FURTHER_ON - 1, memory=b"1")])
    assert search.many
    search._judge([at(begin, 2 * FURTHER_ON, memory=b"2")])
    assert not search.many
    search.many = True
    search._begin_floor(search.now[0])
    assert not search.many


def test_where_every_try_dies_more_are_made_too(pool: ThreadPoolExecutor) -> None:
    envs = [copy_of()]
    begin = envs[0].moment()
    search = Search([begin], foe=NOBODY)
    envs[0].explore = lambda move: (begin.seen, 0.0, True)  # type: ignore[method-assign]
    search.round(envs, lambda seen, heat: 0, pool)
    assert (search.stuck, search.moves) == (0, TRIES)
    search.round(envs, lambda seen, heat: 0, pool)
    assert (search.stuck, search.moves) == (1, MANY * TRIES)


def test_a_round_with_bad_luck_loses_nothing_that_is_held(pool: ThreadPoolExecutor) -> None:
    envs = [copy_of()]
    over_them, into_them = move(envs[0], "A", "Right"), move(envs[0], "Right")
    search = Search([envs[0].moment()])
    search.round(envs, lambda seen, heat: over_them, pool)
    healthiest = max(search.now, key=worth)
    assert healthiest.moment.health == 1.0
    search.round(envs, lambda seen, heat: into_them, pool)  # further, but not without a hit
    assert max(r.moment.progress for r in search.now) > healthiest.moment.progress
    assert healthiest in search.now


def test_only_so_many_rounds_are_kept_and_where_it_began(
    pool: ThreadPoolExecutor, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(search_module, "ROUNDS_KEPT", 3)
    values = {name: spec for name, spec in MAP.values.items() if name != "level"}
    envs = [copy_of(the_map=replace(MAP, values=values))]  # one floor without an end
    over_them = move(envs[0], "A", "Right")
    begin = envs[0].moment()
    search = Search([begin])
    for _ in range(6):
        search.round(envs, lambda seen, heat: over_them, pool)
    assert len(search._rounds) <= 3
    assert search._rounds[0][0].moment is begin


def test_when_every_try_dies_it_goes_back(pool: ThreadPoolExecutor) -> None:
    envs = [copy_of(seed) for seed in range(2)]
    right = move(envs[0], "A", "Right")
    begin = envs[0].moment()
    search = Search([begin], foe=NOBODY)  # was: none known; now it would look for one (T-833)
    for _ in range(3):
        search.round(envs, lambda seen, heat: right, pool)
    ahead_of = search.now[0].moment.progress
    assert ahead_of > 0
    for env in envs:
        env.explore = lambda move: (begin.seen, 0.0, True)  # type: ignore[method-assign]
    for _ in range(2):  # was: once; the first now asks for more tries (T-841)
        search.round(envs, lambda seen, heat: right, pool)
    assert search.stuck == 1
    assert search.now[0].moment.progress < ahead_of
    assert search.best.moment.progress == ahead_of  # what it has found stays found


def test_something_new_ends_the_count_of_going_back(pool: ThreadPoolExecutor) -> None:
    envs = [copy_of()]
    search = Search([envs[0].moment()])
    search.stuck = 5
    right = move(envs[0], "A", "Right")
    search.round(envs, lambda seen, heat: right, pool)
    assert search.stuck == 0


def test_a_copy_that_fails_is_named_and_the_others_finds_count(pool: ThreadPoolExecutor) -> None:
    envs = [copy_of(seed) for seed in range(3)]
    right = move(envs[0], "A", "Right")
    search = Search([envs[0].moment()])
    game_of(envs[1]).broken = True
    assert search.round(envs, lambda seen, heat: right, pool) == [1]
    assert search.best.moment.progress > 0
    where = search.now
    for env in envs:
        game_of(env).broken = True
    assert search.round(envs, lambda seen, heat: right, pool) == [0, 1, 2]
    assert (search.now, search.stuck) == (where, 0)  # nothing was tried, so nothing is judged


def test_told_to_stop_it_stops_soon_and_judges_nothing(pool: ThreadPoolExecutor) -> None:
    envs = [copy_of(seed) for seed in range(2)]
    search = Search([envs[0].moment()])
    where, asked = search.now, []

    def stop() -> bool:
        asked.append(1)
        return len(asked) > 10

    assert search.round(envs, lambda seen, heat: move(envs[0], "Right"), pool, stop) == []
    assert (search.now, search.ahead, search.stuck) == (where, ROUND_MOVES, 0)
    assert search.moves <= 10


def test_some_tries_are_the_policys_own_and_the_rest_stray(pool: ThreadPoolExecutor) -> None:
    envs = [copy_of()]
    heats: list[float] = []

    def choose(seen: Picture, heat: float) -> int:
        heats.append(heat)
        return move(envs[0], "A", "Right")

    search = Search([envs[0].moment()])
    search.round(envs, choose, pool)
    assert heats[:ROUND_MOVES] == [1.0] * ROUND_MOVES  # the first as the policy would
    assert len(heats) < TRIES * ROUND_MOVES  # some moves were not asked of it


@pytest.mark.parametrize("begin", [[], ["a moment"]])
def test_a_search_needs_a_moment_to_begin_from(begin: list[object]) -> None:
    with pytest.raises(InvalidValueError):
        Search(begin)  # type: ignore[arg-type]
