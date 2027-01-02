"""T-852: a clean search gets through every floor without a hit, and lets one hit only where it
has found no other way. The corridor is made up (``spike_game``)."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest
from spike_game import DOOR_EVERY, MAP, NOBODY, Spikes

from ai_goblin_gamer.player.practice_env import PracticeEnv
from ai_goblin_gamer.player.rounds import Reached
from ai_goblin_gamer.player.search import BACK_MOST, GIVE_UP, Search


@pytest.fixture
def pool() -> Iterator[ThreadPoolExecutor]:
    with ThreadPoolExecutor(4) as pool:
        yield pool


class NoWayRound(Spikes):
    """Before its first door nobody gets over the last spike, whatever they hold."""

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            before = self.x
            held = self.held
            if before // DOOR_EVERY == 0 and before >= DOOR_EVERY - 64:
                self.held = frozenset(b for b in held if b.name != "P1 A")
            super()._do_advance_frames(1)
            self.held = held


def copy_of(kind: type[Spikes] = Spikes) -> PracticeEnv:
    game = kind()
    game.connect()
    game.take_over()
    env = PracticeEnv(game, MAP, game.save_state())
    env.reset()
    return env


def chooser(envs: list[PracticeEnv]) -> object:
    """On to the right or up, now and then over a spike: most of its tries are hit."""
    names = [{b.name for b in move} for move in envs[0].moves]
    moves = [names.index(set(way)) for way in (("P1 Right",), ("P1 A", "P1 Right"), ("P1 Up",))]
    rng = np.random.default_rng(5)
    return lambda seen, heat: int(rng.choice(moves, p=[0.5, 0.3, 0.2]))


def searched(
    pool: ThreadPoolExecutor, kind: type[Spikes], floors: int, **settings: bool
) -> tuple[Search, list[PracticeEnv]]:
    envs = [copy_of(kind) for _ in range(4)]
    search = Search([envs[0].moment()], foe=NOBODY, seed=1, **settings)  # type: ignore[arg-type]
    for _ in range(400):
        if search.best.moment.passed >= floors:
            break
        search.round(envs, chooser(envs), pool)  # type: ignore[arg-type]
    return search, envs


def test_it_gets_through_floors_without_a_hit(pool: ThreadPoolExecutor) -> None:
    search, _ = searched(pool, Spikes, 3, clean=True)
    assert search.best.moment.passed >= 3
    assert search.best.moment.hurt == 0
    assert search.unhurt
    assert not search.spoilt


def test_a_try_that_is_hit_is_over(pool: ThreadPoolExecutor) -> None:
    envs = [copy_of()]
    search = Search([envs[0].moment()], foe=NOBODY, clean=True)
    names = [{b.name for b in move} for move in envs[0].moves]
    right = names.index({"P1 Right"})
    search.round(envs, lambda seen, heat: right, pool)
    # those that stray may get over the spike; whoever does not is not gone on from
    assert all(reached.moment.hurt == 0 for reached in search.now)
    assert all(reached.moment.hurt == 0 for reached in search._found)


def test_where_there_is_no_other_way_a_hit_is_let_on_that_floor_alone(
    pool: ThreadPoolExecutor,
) -> None:
    envs = [copy_of(NoWayRound) for _ in range(4)]
    search = Search([envs[0].moment()], foe=NOBODY, seed=1, clean=True)
    for _ in range(8):
        search.round(envs, chooser(envs), pool)  # type: ignore[arg-type]
    assert search.best.moment.passed == search.best.moment.hurt == 0
    search.let_hits()  # as it does by itself, after longer (below)
    for _ in range(200):
        if search.best.moment.passed:
            break
        search.round(envs, chooser(envs), pool)  # type: ignore[arg-type]
    assert search.best.moment.passed == 1
    first = search.best.moment.hurt
    assert first > 0
    for _ in range(200):
        if search.best.moment.passed >= 3:
            break
        search.round(envs, chooser(envs), pool)  # type: ignore[arg-type]
    assert search.best.moment.passed >= 3
    assert search.unhurt  # the floors after it
    assert search.spoilt  # but it is no longer clean from the start
    assert search.best.moment.hurt == first


def test_hits_are_let_once_it_has_given_the_floor_up_without() -> None:
    begin = copy_of().moment()
    search = Search([begin], foe=NOBODY, clean=True)
    gone_back = 0
    while search.unhurt:
        gone_back = max(gone_back, search.stuck)
        search._judge([])
        assert not search.over
    assert gone_back == GIVE_UP - 1
    assert search.stuck == 0
    assert [reached.moment for reached in search.now] == [begin]
    assert search.care < 64


def test_hits_are_let_from_where_the_place_it_is_in_began_even_if_that_is_no_new_one() -> None:
    """T-856: a game that begins again shows the floors it showed before, and they are no further
    places. What was got through of them without a hit is not done again."""
    begin = copy_of().moment()
    picture = begin.frames[-1]

    def at(times: int, steps: int) -> Reached:
        moves = (*begin.moves, *range(steps))
        here = replace(begin.here, begun=[(picture, times)])
        memory = bytes([steps]) * len(begin.memory)
        return Reached(replace(begin, here=here, moves=moves, memory=memory), 100.0 * steps, steps)

    search = Search([begin], foe=NOBODY, clean=True)
    there = at(3, 4)
    for reached in (at(1, 1), at(2, 2), at(2, 3), there, at(3, 5), at(3, 6)):
        search._judge([reached])
    search.let_hits()
    assert search.now == (there,)
    assert search.got == pytest.approx(400)
    assert not search.unhurt
    # It may be lost there already: what led to it is still held, to go back to.
    led = [max(reached.number for reached in kept) for kept in search._led_here]
    assert led == [0, 1, 2, 3]
    assert search._rounds == [*search._led_here, [there]]


def test_the_rounds_that_led_to_a_place_are_held_for_no_longer_than_it_takes() -> None:
    begin = copy_of().moment()
    search = Search([begin], foe=NOBODY, clean=True)
    for n in range(1, 60):
        here = replace(begin.here, begun=[(begin.frames[-1], 1 + n // 50)])
        memory = bytes([n]) * len(begin.memory)
        search._judge([Reached(replace(begin, here=here, memory=memory), 100.0 * n, n)])
    search.let_hits()
    assert [reached.number for reached in search.now] == [50]
    assert len(search._led_here) == 1 + BACK_MOST


def test_health_lost_before_the_floor_is_no_hit_on_it() -> None:
    env = copy_of()
    begin = replace(env.moment(), hurt=0.5)
    search = Search([begin], foe=NOBODY, clean=True)
    env.go_to(begin)
    assert search._hurt_before(search.now[0]) == 0.5
    assert not search._is_hit(env, 0.5)
    assert search._is_hit(env, 0.4)


def test_another_search_lets_hits_as_ever(pool: ThreadPoolExecutor) -> None:
    search, _ = searched(pool, Spikes, 1)
    assert not search.unhurt


def test_what_was_asked_of_the_card_before_hits_were_let_is_dropped() -> None:
    class Looking:
        looking, dropped = True, 0

        def drop(self) -> None:
            self.dropped += 1

    scout = Looking()
    search = Search(
        [copy_of().moment()],
        foe=NOBODY,
        clean=True,
        scout=scout,  # type: ignore[arg-type]
    )
    search._made, search._owed = 5, 72
    search.let_hits()
    assert scout.dropped == 1
    assert search._made == search._owed == 0
