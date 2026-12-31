"""T-835: the search looks for a way without a hit first, and takes one only where a longer look
has found no other. The corridor is made up (``spike_game``)."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from spike_game import MAP, NOBODY, Spikes

import ai_goblin_gamer.player.search as search_module
from ai_goblin_gamer.player.practice_env import Moment, PracticeEnv
from ai_goblin_gamer.player.search import (
    AHEAD_MOST,
    DEAR,
    FURTHER_ON,
    HEALTH_WORTH,
    OTHER_WAYS,
    ROUND_MOVES,
    WORTH_AHEAD,
    Reached,
    Search,
    best_of,
    worth,
)


@pytest.fixture
def pool() -> Iterator[ThreadPoolExecutor]:
    with ThreadPoolExecutor(4) as pool:
        yield pool


def copy_of() -> PracticeEnv:
    game = Spikes()
    game.connect()
    game.take_over()
    env = PracticeEnv(game, MAP, game.save_state())
    env.reset()
    return env


def move(env: PracticeEnv, *names: str) -> int:
    wanted = frozenset(f"P1 {name}" for name in names)
    return next(i for i, m in enumerate(env.moves) if {b.name for b in m} == wanted)


def at(moment: Moment, paid: float, hurt: float = 0.0, number: int = 1) -> Reached:
    told = bytes([number])  # each another moment
    return Reached(replace(moment, hurt=hurt, memory=told), paid, number, number)


def test_with_care_a_hit_weighs_as_many_times_more() -> None:
    here = copy_of().moment()
    clean, hit = at(here, 10.0), at(here, 10.0, 0.5)
    assert worth(clean, 8.0) == worth(clean)
    assert worth(clean, 8.0) - worth(hit, 8.0) == pytest.approx(HEALTH_WORTH * 8 / 2)


def test_with_care_nobody_is_kept_for_being_furthest_alone() -> None:
    here = copy_of().moment()
    clean = [at(here, 10.0 + n, number=n) for n in range(1, 10)]
    rough = [at(here, 100.0 + n, 0.7, number=20 + n) for n in range(3)]
    assert best_of([*clean, *rough], 8, 8.0) == clean[:0:-1]
    assert set(rough[1:]) <= set(best_of([*clean, *rough], 8))


def test_with_care_nobody_hit_is_kept_while_there_are_others_from_one_moment() -> None:
    here = copy_of().moment()

    def tries(hurt: float, numbers: range) -> list[Reached]:
        return [replace(at(here, 10.0 + n, hurt, n), parent=0) for n in numbers]

    clean, rough = tries(0.0, range(1, 41)), tries(0.7, range(41, 73))
    assert best_of([*clean, *rough], 8, 8.0) == clean[:-9:-1]
    assert sum(reached in rough for reached in best_of([*clean, *rough], 8)) == 6


def test_a_way_through_is_worth_more_than_health_however_careful() -> None:
    begin = copy_of().moment()
    search = Search([begin], foe=NOBODY)
    here = begin.here
    beyond = replace(begin, here=replace(here, passed=here.passed + 1, sure=here.sure + 1))
    through = at(beyond, 10.0, 0.95)
    search._judge([through, *(at(begin, 10.0 + n, number=1 + n) for n in range(1, 11))])
    assert search.best is through


def test_where_no_health_is_known_there_is_nothing_to_be_careful_of() -> None:
    begin = replace(copy_of().moment(), health=None)
    search, looked = Search([begin], foe=NOBODY), []
    while not search.stuck:
        looked.append(search.ahead)
        search._judge([at(begin, 0.0)])
    assert looked == [24, 48, 96, 192, 384]


def test_a_hit_is_taken_only_after_a_longer_look_found_no_other_way() -> None:
    begin = copy_of().moment()
    search = Search([begin], foe=NOBODY)
    # 10 of pay for 15 of health: to get on at all, that too. (Was: 40 for 45, which is more than
    # a way on may cost at first, T-841.)
    rough = at(begin, 10.0, 0.1)
    looked = []
    while rough not in search.now:
        looked.append(search.ahead)
        search._judge([rough])
        assert search.stuck == 0
    near = [ROUND_MOVES, 2 * ROUND_MOVES, 4 * ROUND_MOVES]
    assert looked == [*near * OTHER_WAYS, *near, WORTH_AHEAD]
    assert search.ahead == ROUND_MOVES  # and then with care again
    again = at(rough.moment, 80.0, 0.6, number=2)
    search._judge([again])
    assert again not in search.now


def test_it_comes_at_a_place_another_way_before_it_takes_a_hit() -> None:
    begin = copy_of().moment()
    search = Search([begin], seed=2, foe=NOBODY)
    for n in range(1, 11):
        search._judge([at(begin, 10.0 * n, number=n)])
    past = at(begin, 110.0, 0.5, number=50)  # there is a way on, but one that costs a hit
    held, went = len(search._rounds), []
    for _ in range(OTHER_WAYS):
        for _ in range(3):
            search._judge([past])
        went.append(held - len(search._rounds))
        held = len(search._rounds)
        assert (search.ahead, search.stuck) == (ROUND_MOVES, 0)
    assert min(went) >= 1
    assert held >= 1
    for _ in range(3):
        search._judge([past])
    assert search.ahead == WORTH_AHEAD  # now one with a hit will do
    search._judge([at(begin, 200.0, 0.1, number=60)])  # and it is further than ever:
    for _ in range(3):
        search._judge([at(begin, 210.0, 0.6, number=50)])
    assert search.ahead == ROUND_MOVES  # patient again


def back(reached: Reached, pixels: int) -> Reached:
    """The same, but so far behind the furthest it has been."""
    here = replace(
        reached.moment.here,
        place=[500 - pixels, 0],
        far=[500, 0],
        front=[500, 0],
        placed=[True, False],
    )
    return replace(reached, moment=replace(reached.moment, here=here))


def test_points_got_on_the_way_back_do_not_pay_for_the_ground_given_up() -> None:
    """After a fight the way on is a little way off, and there is nothing new on it; the other
    way there are points."""
    begin = copy_of().moment()
    fought = back(at(begin, 10.0), 80)
    assert worth(fought) == worth(at(begin, 10.0)) - 80 / 8
    search = Search([begin], foe=NOBODY)
    search._judge([back(at(begin, 30.0, number=2), 80)])
    points, nearer = back(at(begin, 34.0, number=3), 160), back(at(begin, 30.0, number=4), 40)
    search._judge([points, nearer])
    assert search.now[0] is nearer
    assert points not in search.now[:2]
    search.ahead = WORTH_AHEAD  # also where a hit would be put up with
    search._judge([points])
    assert search.ahead == 2 * WORTH_AHEAD
    assert search.now[0] is nearer


def test_a_look_without_care_is_not_over_for_points_got_on_the_way_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(search_module, "HEALTH_WORTH", 1000.0)  # it goes by how far it is alone
    env = copy_of()
    into, over = move(env, "Right"), move(env, "A", "Right")
    begin = Reached(env.moment(), 0.0, 1)

    def look(held: Reached, begun: Reached) -> int:
        search = Search([env.moment()], foe=NOBODY)
        search._rounds, search.ahead = [[held]], WORTH_AHEAD
        job = replace(search._plan(1)[0], reached=begun, heat=1.0, stray=0.0)
        chosen = iter([into] * 10)  # one hit, and on: 24 of pay in the first look
        choose = lambda seen, heat: next(chosen, over)  # noqa: E731
        return search._try(env, job, choose, lambda: False, lambda: None)[1]

    assert look(begin, begin) == ROUND_MOVES
    assert look(begin, back(begin, 8 * 30)) > ROUND_MOVES  # 30 of pay behind the one held
    behind = back(replace(begin, paid=30.0), 8 * 30)
    assert look(behind, behind) == ROUND_MOVES  # further than the one held, which is as far back


def test_a_better_way_ends_the_count_of_going_back_too() -> None:
    begin = copy_of().moment()
    search = Search([begin], foe=NOBODY)
    search._judge([at(begin, 100.0, number=2)])
    search.ahead = WORTH_AHEAD
    search._judge([at(begin, 130.0, 0.9, number=3)])
    del search._rounds[-1]  # gone back
    search.stuck = 7
    search._judge([at(begin, 128.0, number=4)])  # hardly as far, but without a hit
    assert search.stuck == 0


def test_what_rushed_on_and_is_lost_is_not_gone_on_from_before_the_longest_look() -> None:
    begin = copy_of().moment()
    search, held = Search([begin], foe=NOBODY), at(begin, 100.0, number=2)
    search._judge([held])
    lost = at(replace(begin, health=0.0), 110.0, 0.8, number=3)
    search.ahead = WORTH_AHEAD
    search._judge([lost, at(begin, 90.0, number=4)])
    assert (search.ahead, search.now[0]) == (AHEAD_MOST, held)
    search._judge([lost, at(begin, 90.0, number=4)])
    assert lost not in search.now
    search.stuck, search.ahead = 3, AHEAD_MOST  # was: at once; it costs more than that (T-841)
    search._judge([lost])
    # A game may count off all the health there is as a level ends: then this is the way on.
    assert search.now == (lost,)


def test_past_a_hit_it_is_further_whatever_that_cost() -> None:
    begin = copy_of().moment()
    search = Search([begin], foe=NOBODY)
    search._judge([at(begin, 100.0, number=2)])
    search.stuck, search._other_ways, search.ahead = 6, OTHER_WAYS, WORTH_AHEAD
    past = at(begin, 100.0 + FURTHER_ON, 0.9, number=3)
    search._judge([past])
    assert search.now == (past,)
    assert (search.stuck, search._other_ways) == (0, 0)
    assert search.best.paid == 100  # that is still by what it cost
    search.stuck = 6
    search._judge([at(begin, 101.0 + FURTHER_ON, 0.9, number=4)])
    assert search.stuck == 6  # but hardly further than that is not


def test_a_way_past_a_hit_that_is_as_long_as_can_be_ends_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(search_module, "LONGEST", 1000)
    begin = copy_of().moment()
    search = Search([begin], foe=NOBODY)
    search._judge([at(begin, 100.0, number=2)])
    search.ahead = WORTH_AHEAD
    search.stuck = 3  # was: at once; now it may cost so much only by then (T-841)
    search._judge([at(replace(begin, moves=(0,) * 1000), 110.0, 0.9, number=3)])
    assert search.over


def test_a_step_further_on_is_the_same_place_still() -> None:
    begin = copy_of().moment()
    search, paid = Search([begin], foe=NOBODY), 0.0

    def careful() -> bool:
        """Whether it goes another way before it takes the hit that bars the way."""
        for _ in range(3):
            search._judge([at(begin, paid + 50, 0.9, number=50)])
        return search.ahead == ROUND_MOVES

    for _ in range(OTHER_WAYS):
        assert careful()
    while paid + 2 < FURTHER_ON:  # it creeps on, and has been careful enough here
        paid += 2
        search._judge([at(begin, paid, number=int(paid))])
        assert search.ahead == ROUND_MOVES
        assert not careful()
        assert search.stuck == 0
    search._judge([at(begin, FURTHER_ON, number=99)])
    paid = FURTHER_ON
    assert careful()


def test_once_a_hit_is_taken_it_goes_on_from_there() -> None:
    """What it cost weighs many times more as soon as it is careful again. Then the moments
    before the hit would be liked better, and what was gained by it lost at once."""
    begin = copy_of().moment()
    search = Search([begin], foe=NOBODY)
    search.ahead = WORTH_AHEAD
    before, past = at(begin, 1.0, number=2), at(begin, 40.0, 0.12, number=3)  # was: 0.2 (T-841)
    search._judge([before, past])
    assert search.now == (past,)
    on = at(begin, 42.0, 0.12, number=4)
    search._judge([on, at(begin, 50.0, 0.3, number=5)])
    assert search.now[0] is on  # and it is careful from there


def test_where_no_hit_bars_the_way_it_looks_further_at_once() -> None:
    """At a level's end all there is to do may be to wait: longer than a careful look is."""
    begin = copy_of().moment()
    search, looked = Search([begin], foe=NOBODY), []
    while not search.stuck:
        looked.append(search.ahead)
        search._judge([at(begin, 0.0), at(begin, 0.0, 0.4, number=2)])  # hit, but no further
    assert looked == [24, 48, 96, 192, 384]


def test_what_gets_on_without_a_hit_is_gone_on_from_at_once() -> None:
    begin = copy_of().moment()
    search = Search([begin], foe=NOBODY)
    rough, clean = at(begin, 60.0, 0.4), at(begin, 5.0, number=2)
    search._judge([rough, clean])
    assert search.now[0] is clean
    assert search.best is clean


def test_a_way_on_may_cost_little_at_first_and_more_each_time_it_went_back() -> None:
    """T-841: what rushed past a foe is further than anything, and has no health to go on with."""
    begin = copy_of().moment()
    for stuck, most in ((0, DEAR), (1, 2 * DEAR), (2, 4 * DEAR)):
        for cost, taken in ((most, True), (most + 0.02, False)):
            search = Search([replace(begin, hurt=0.1)], foe=NOBODY)
            search.stuck, search.ahead = stuck, WORTH_AHEAD
            past = at(begin, 60.0, 0.1 + cost, number=2)
            search._judge([past])
            assert (past in search.now) is taken
            assert search.ahead == (ROUND_MOVES if taken else AHEAD_MOST)


def test_a_hit_that_can_not_be_avoided_is_taken_in_the_end() -> None:
    begin = copy_of().moment()
    search, past = Search([begin], foe=NOBODY), at(begin, 60.0, 0.95, number=2)
    while past not in search.now:
        search._judge([past])
        assert not search.over


def test_a_way_through_is_taken_whatever_it_cost() -> None:
    begin = copy_of().moment()
    search = Search([begin], foe=NOBODY)
    search.ahead = WORTH_AHEAD
    end = at(replace(begin, here=replace(begin.here, sure=1)), 60.0, 0.9, number=2)
    search._judge([end])
    assert search.best is end


def test_a_long_look_stops_where_it_first_pays(pool: ThreadPoolExecutor) -> None:
    """Else one try in a hundred that rushed far on, through all there was to be hit by, is
    what the search goes on from."""
    env = copy_of()
    waits, walks = move(env, "Down"), move(env, "A", "Right")
    search = Search([env.moment()], foe=NOBODY)
    search.ahead = AHEAD_MOST
    begun = 0

    def choose(seen: object, heat: float) -> int:
        nonlocal begun
        begun += 1
        return waits if begun <= ROUND_MOVES + 10 else walks

    job = replace(search._plan(1)[0], heat=1.0, stray=0.0)
    reached, played = search._try(env, job, choose, lambda: False, lambda: None)
    assert reached is not None
    before = len(search.now[0].moment.moves)
    assert played == 2 * ROUND_MOVES == len(reached.moment.moves) - before
    begun, search.ahead = -10_000, 4 * ROUND_MOVES  # nothing pays all the while
    reached, played = search._try(env, job, choose, lambda: False, lambda: None)
    assert reached is not None
    assert played == 4 * ROUND_MOVES


def test_without_care_a_look_stops_as_soon_as_it_is_further(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hit is put up with to get past, and then it is careful again: not one more is taken."""
    monkeypatch.setattr(search_module, "HEALTH_WORTH", 1000.0)
    env = copy_of()
    into, over = move(env, "Right"), move(env, "A", "Right")
    search = Search([env.moment()], foe=NOBODY)
    job = replace(search._plan(1)[0], heat=1.0, stray=0.0)
    search.ahead = AHEAD_MOST
    # Into the first spike, and into all of them later on, which would be its end.
    chosen = iter([into] * 10 + [over] * 14)
    reached, played = search._try(
        env, job, lambda seen, heat: next(chosen, into), lambda: False, lambda: None
    )
    assert reached is not None
    assert played == ROUND_MOVES
    search.stuck = 2  # was: at once; a third of the health is too much at first (T-841)
    search._judge([reached])
    assert reached in search.now


def test_with_care_a_look_goes_on_past_what_cost_a_hit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(search_module, "HEALTH_WORTH", 75.0)
    env = copy_of()
    into, over = move(env, "Right"), move(env, "A", "Right")
    search = Search([env.moment()], foe=NOBODY)
    job = replace(search._plan(1)[0], heat=1.0, stray=0.0)
    # The first spike is walked into: a third of the health, which weighs 25 of pay, or twice
    # that. The way on pays 24 in the first moves, and 31 in all: there the door is. Without
    # care the look is over at once: it is further.
    for ahead, stops in ((4 * ROUND_MOVES, 4 * ROUND_MOVES), (AHEAD_MOST, ROUND_MOVES)):
        search.ahead, chosen = ahead, iter([into] * 10)
        reached, played = search._try(
            env,
            job,
            lambda seen, heat, chosen=chosen: next(chosen, over),  # type: ignore[misc]
            lambda: False,
            lambda: None,
        )
        assert reached is not None
        assert reached.moment.hurt == pytest.approx(1 / 3)
        assert played == stops
