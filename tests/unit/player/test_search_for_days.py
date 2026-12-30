"""T-830: the search as an app that runs for days needs it (what the review of T-823 to T-829
found). The games are made up."""

from __future__ import annotations

import threading
import time
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from spike_farm import Copies, farm_of, stop_every_farm, store_of, wait_for
from spike_game import FULL, HEALTH, LEVEL, LIVES, MAP, Spikes

import ai_goblin_gamer.player.search as search_module
from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage
from ai_goblin_gamer.core import AdapterError
from ai_goblin_gamer.player import farm as farm_module
from ai_goblin_gamer.player.farm import Farm
from ai_goblin_gamer.player.practice_env import (
    PLACE_SURE,
    POINTS_MOST,
    Moment,
    Picture,
    PracticeEnv,
)
from ai_goblin_gamer.player.search import ROUND_MOVES, TRIES, Reached, Search
from ai_goblin_gamer.player.ways import Way
from ai_goblin_gamer.storage.learning import LearningStore, Run
from ai_goblin_gamer.understanding.ground import GroundCount, GroundFinder
from ai_goblin_gamer.understanding.value_maps import ValueMap, ValueSpec

SCORE, WALK = 0x18, 10  # a byte of the points, and the move of A and Right
FOUND = Run((WALK,) * 31 + (0,) * 14, 4, 248.0, 0, False)  # a way to practise along at once


@pytest.fixture
def pool() -> Iterator[ThreadPoolExecutor]:
    with ThreadPoolExecutor(4) as pool:
        yield pool


@pytest.fixture(autouse=True)
def _every_farm_is_stopped() -> Iterator[None]:
    yield
    stop_every_farm()


@pytest.fixture
def store(tmp_path: Path) -> LearningStore:
    return store_of(tmp_path, Spikes())


def env_of(game: Spikes, the_map: ValueMap = MAP, seed: int = 0, **settings: object) -> PracticeEnv:
    game.connect()
    game.take_over()
    env = PracticeEnv(game, the_map, game.save_state(), seed=seed, **settings)  # type: ignore[arg-type]
    env.reset()
    return env


def move(env: PracticeEnv, *names: str) -> int:
    wanted = frozenset(f"P1 {name}" for name in names)
    return next(i for i, m in enumerate(env.moves) if {b.name for b in m} == wanted)


# --- a search ends ---------------------------------------------------------------------------


class Farmed(Spikes):
    """A room with a wall, where B earns points for ever."""

    wall = 40

    def _do_advance_frames(self, count: int) -> None:
        names = {b.name.split()[-1] for b in self.held}
        self.frame += count
        if "Right" in names and self.x < self.wall:
            self.x += 2
        if "B" in names:
            points = int.from_bytes(self.ram[SCORE : SCORE + 4], "little") + 100
            self.ram[SCORE : SCORE + 4] = points.to_bytes(4, "little")


POINTS = replace(
    MAP,
    values={**MAP.values, "score": ValueSpec(SCORE, "<u4")},
    reward={"xscroll": 1.0, "score": 1.0},
)


def test_a_search_that_only_gathers_points_in_one_place_gives_up(
    pool: ThreadPoolExecutor, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(search_module, "GIVE_UP", 2)
    monkeypatch.setattr(search_module, "AHEAD_MOST", 48)
    envs = [env_of(Farmed(), POINTS, seed) for seed in range(4)]
    rng = np.random.default_rng(0)
    search = Search([env.moment() for env in envs], seed=1)
    for _ in range(150):
        search.round(envs, lambda seen, heat: int(rng.integers(len(envs[0].moves))), pool)
        if search.over:
            break
    assert search.over
    assert search.best.paid <= 40 / 8 + POINTS_MOST + 1


def test_points_count_again_once_the_way_goes_on() -> None:
    game = Farmed()
    game.wall = 200
    env = env_of(game, POINTS)
    shoot = move(env, "B")
    first = sum(env.explore(shoot)[1] for _ in range(200))
    assert first == pytest.approx(POINTS_MOST)
    held = env.moment()
    on = sum(env.explore(move(env, "Right"))[1] for _ in range(31))
    assert on == pytest.approx(62 / 8)
    assert env.explore(shoot)[1] == 0
    env.explore(move(env, "Right"))  # 64 pixels on
    assert env.explore(shoot)[1] > 0
    env.go_to(held)  # what had been gathered there is part of the moment
    assert env.explore(shoot)[1] == 0


def test_points_all_count_where_there_is_no_ground() -> None:
    values = {name: POINTS.values[name] for name in ("score", "lives")}
    env = env_of(Farmed(), replace(POINTS, values=values, reward={"score": 1.0}))
    assert sum(env.explore(move(env, "B"))[1] for _ in range(200)) > 2 * POINTS_MOST


def test_what_the_learner_is_paid_for_points_is_as_it_was() -> None:
    env = env_of(Farmed(), POINTS)
    assert sum(env.step(move(env, "B"))[1] for _ in range(200)) > 2 * POINTS_MOST


def test_a_search_is_over_when_its_way_is_as_long_as_can_be(
    pool: ThreadPoolExecutor, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(search_module, "LONGEST", 3 * ROUND_MOVES)
    envs = [env_of(Spikes())]
    search = Search([envs[0].moment()])
    for _ in range(4):
        search.round(envs, lambda seen, heat: move(envs[0], "A", "Right"), pool)
    assert search.over


# --- moments that are as good as lost ----------------------------------------------------------


def at(moment: Moment, paid: float = 0.0, parent: int | None = None, **now: object) -> Reached:
    return Reached(replace(moment, **now), paid, 99, parent)  # type: ignore[arg-type]


def test_a_moment_with_no_health_left_is_gone_on_from_but_is_no_find() -> None:
    here = env_of(Spikes()).moment()
    search = Search([here])
    dying = at(here, 900.0, 1, health=0.0)
    # was: hurt told by what is left; since T-831 it is what was lost on the way
    alive = at(here, 10.0, 2, health=0.1, hurt=0.9)
    search._judge([dying])
    assert search.now[0] is dying
    assert search.best.moment is here
    search._judge([at(here, 950.0, 1, memory=b"on", health=0.0), alive])
    assert search.now[0].paid == 950.0
    assert search.best.moment is here  # worth more than the one that is alive but hurt
    better = at(here, 200.0, 2, health=0.9)
    search._judge([better, at(here, 1200.0, 1, health=0.0)])
    assert search.best is better


def shown(game: Spikes, shade: int) -> ScreenImage:
    """A picture of a place: its own stripes."""
    rows = [bytes([(shade * (y + 1)) % 251] * 3) * 16 for y in range(12)]
    return ScreenImage(16, 12, b"".join(rows))


class Pit(Spikes):
    """A pit at 80: the picture goes blank, another screen says how many lives are left, and
    only then is a life gone. No value says anything of health."""

    def __init__(self) -> None:
        super().__init__()
        self.fell = 0

    def _do_advance_frames(self, count: int) -> None:
        self.frame += count
        if self.fell:
            self.fell += count
            if self.fell == 1 + 40 * 4:
                self.ram[LIVES] -= 1
            return
        if "Right" in {b.name.split()[-1] for b in self.held}:
            self.x += 2 * count
        if self.x >= 80:
            self.fell = 1

    def _do_screen(self) -> ScreenImage:
        if 0 < self.fell <= 20:
            return ScreenImage(16, 12, bytes(16 * 12 * 3))
        return shown(self, 7 if self.fell else 90)


def found_ground() -> GroundFinder:
    finder = GroundFinder(64)
    finder.recall((GroundCount(0x10, 1, 5000, 5000, 5000, 5000), None))
    return finder


BARE = ValueMap(values={"lives": ValueSpec(LIVES, "|u1")}, reward={}, done={})


def test_a_screen_that_is_put_up_as_a_life_is_lost_is_no_place_further() -> None:
    env = env_of(Pit(), BARE, ground=found_ground())
    over, passed = False, []
    while not over:
        over = env.explore(move(env, "Right"))[2]
        passed.append(env.moment().passed)
    assert env._here.passed == 1  # a new place it was
    assert set(passed) == {0}  # but not one it was sure to have got to


class Door(Pit):
    """The same, but it is a door: the game goes on behind it."""

    def _do_advance_frames(self, count: int) -> None:
        if 0 < self.fell <= 20:
            self.frame, self.fell = self.frame + count, self.fell + count
        else:
            walks = "Right" in {b.name.split()[-1] for b in self.held}
            self.frame += count
            self.x += 2 * count * walks
            if not self.fell and self.x >= 80:
                self.fell = 1


@pytest.mark.parametrize("walks", [True, False])
def test_a_place_counts_once_ground_was_gained_in_it_or_it_has_lasted(walks: bool) -> None:
    env = env_of(Door(), BARE, ground=found_ground())
    while not env._here.passed:
        env.explore(move(env, "Right"))
    assert env.moment().passed == 0
    steps = 0
    while not env.moment().passed:
        env.explore(move(env, "Right") if walks else 0)
        steps += 1
    assert steps == (2 if walks else PLACE_SURE - 1)  # the move that brought it there counts
    held = env.moment()
    env.go_to(held)
    assert env.moment().passed == 1


def test_going_back_and_forth_between_levels_is_not_a_place_each_time() -> None:
    game = Spikes()
    env = env_of(game, replace(MAP, reward={"level": 1.0}))
    for level in (1, 2, 1, 2, 1, 2, 3):
        game.ram[LEVEL] = level
        env.explore(0)
    assert env.moment().passed == 3


def test_an_empty_bar_on_the_first_picture_is_not_what_is_full() -> None:
    game = Spikes()
    env = env_of(game)
    start = game.states[env._start.id]  # type: ignore[union-attr]
    empty = bytearray(start[0])
    empty[HEALTH] = 0
    game.states[env._start.id] = (bytes(empty), 0)  # type: ignore[union-attr]
    env.reset(at_start=True, idle=0)
    game.ram[HEALTH] = FULL // 2
    env.explore(0)
    assert env.health == 0.5


def test_what_is_full_goes_with_the_moment() -> None:
    env, other = env_of(Spikes()), env_of(Spikes())
    for _ in range(6):
        env.explore(move(env, "Right"))
    other._full = 0
    other.go_to(env.moment())
    assert other.health == pytest.approx(16 / 24)


# --- rounds can be cut -------------------------------------------------------------------------


def test_a_round_told_that_it_is_enough_goes_on_the_next_time(pool: ThreadPoolExecutor) -> None:
    envs = [env_of(Spikes(), seed=seed) for seed in range(2)]
    search = Search([envs[0].moment()])
    where, calls = search.now, 0
    walk = move(envs[0], "A", "Right")
    while search.now == where:
        began = search.moves
        search.round(envs, lambda s, h: walk, pool, enough=lambda b=began: search.moves > b)  # type: ignore[misc]
        calls += 1
        assert calls <= TRIES
    assert calls > 5
    assert search.moves == TRIES * ROUND_MOVES  # every try of the round was played, and once


# --- the farm ----------------------------------------------------------------------------------


def test_copies_that_can_not_share_moments_do_not_begin_along_a_way(
    store: LearningStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class NoShare(Spikes):
        pass

    able = property(lambda self: not isinstance(self._adapter, NoShare))
    monkeypatch.setattr(PracticeEnv, "searchable", able)
    kind: list[type[Spikes]] = [Spikes]
    copies = Copies(lambda: kind[0]())  # noqa: PLW0108 -- whichever it is by then
    store.save_best(FOUND)
    farm = farm_of(store, copies, search_seconds=0.1, max_steps=30, retry_seconds=0.1)
    farm.start()
    wait_for(lambda: farm._ways.moments)
    kind[0] = NoShare
    for _, game in list(copies.made):
        game.broken = True  # type: ignore[attr-defined]
    wait_for(lambda: [type(c.adapter) for c in farm._copies.values()] == [NoShare] * 3)
    made, updates, tries = len(copies.made), farm.updates, farm.status().attempts
    wait_for(lambda: farm.updates > updates + 8 and farm.status().attempts > tries + 6)
    assert len(copies.made) == made


def test_a_copy_that_dies_in_a_replay_and_stays_away_stops_nothing(
    store: LearningStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    copies, dead = Copies(), threading.Event()

    def make(index: int) -> EmulatorAdapter:
        if dead.is_set() and index == 0:
            raise AdapterError("would not start")
        return copies(index)

    again = Farm._played_again

    def dies(self: Farm, moves: tuple[int, ...], search: int, end: Moment | None = None) -> object:
        dead.set()
        self._copies[min(self._copies)].adapter.broken = True  # type: ignore[attr-defined]
        return again(self, moves, search, end)

    monkeypatch.setattr(Farm, "_played_again", dies)
    farm = farm_of(store, make, search_seconds=0.5)  # type: ignore[arg-type]
    farm.start()
    wait_for(dead.is_set)
    updates = farm.updates
    wait_for(lambda: farm.updates > updates + 3 or farm.status().state == "failed")
    assert farm.status().state == "learning"


def test_with_every_copy_gone_at_the_end_of_a_turn_it_waits_for_them(
    store: LearningStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    copies, dead, gone = Copies(), threading.Event(), threading.Event()

    def make(index: int) -> EmulatorAdapter:
        if dead.is_set():
            raise AdapterError("would not start")
        return copies(index)

    keep = Farm._keep_found

    def all_die(self: Farm, *args: object, **settings: object) -> None:
        if not gone.is_set():
            dead.set()
            gone.set()
            for copy in self._copies.values():
                copy.adapter.broken = True  # type: ignore[attr-defined]
        keep(self, *args, **settings)  # type: ignore[arg-type]

    monkeypatch.setattr(Farm, "_keep_found", all_die)
    farm = farm_of(store, make, search_seconds=0.5, retry_seconds=0.1)  # type: ignore[arg-type]
    farm.start()
    wait_for(gone.is_set)
    wait_for(lambda: farm.status().copies == 0 or farm.status().state == "failed")
    dead.clear()
    updates = farm.updates
    wait_for(lambda: farm.updates > updates + 2 or farm.status().state == "failed")
    assert farm.status().state == "learning"


def test_a_try_that_a_search_comes_between_goes_on_after_it() -> None:
    env, other = env_of(Spikes(), max_steps=30), env_of(Spikes(), max_steps=30)
    env.reset(at_start=True, idle=2)
    other.reset(at_start=True, idle=2)
    walk = move(env, "A", "Right")
    for n in range(28):
        if n == 25:
            before = env.put_by()
            for _ in range(9):
                env.explore(move(env, "Right"))
            env.reset(at_start=True)
            env.explore(move(env, "Left"))
            assert np.array_equal(env.take_up(), before)
        one, two = env.step(walk), other.step(walk)
        assert np.array_equal(one[0], two[0])
        assert one[1:] == two[1:]
    assert env._gained_at == other._gained_at
    assert [step for step, _, _ in env._moments] == [step for step, _, _ in other._moments]
    ends = [env.step(walk)[3], env.step(walk)[3]]
    assert ends[0] is None
    assert ends[1] is not None
    assert (ends[1].from_start, len(ends[1].moves), ends[1].steps) == (True, 32, 30)


def test_a_try_put_by_leaves_nothing_behind() -> None:
    game = Spikes()
    env = env_of(game)
    for _ in range(25):
        env.step(0)
    env.put_by()
    env.put_by()  # nothing was taken up in between: the first is let go
    env.take_up()
    env.let_go()
    env.put_by()
    env.let_go()
    assert len(game.states) == 1  # the starting point
    assert env.take_up().shape == env.reset().shape  # nothing put by: a new try


def test_tries_longer_than_a_turn_end_and_the_shares_are_kept(
    store: LearningStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    begun: Counter[str] = Counter()
    along = PracticeEnv._begin_along

    def noted(self: PracticeEnv, moment: Moment) -> Picture:
        begun["along"] += 1
        return along(self, moment)

    monkeypatch.setattr(PracticeEnv, "_begin_along", noted)
    store.save_best(FOUND)
    # A turn of learning is one rollout of 8 moves; a try lasts 40 or more.
    farm = farm_of(store, Copies(), search_seconds=0.02, learn_seconds=0.0, max_steps=40)
    farm.start()
    wait_for(lambda: begun["along"] >= 3)
    farm.stop()
    assert farm.status().attempts > 0


def test_a_long_round_makes_way_for_what_the_user_asks(
    store: LearningStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(farm_module, "SLICE", 0.2)
    monkeypatch.setattr(search_module, "TRIES", 5000)  # a round of minutes
    farm = farm_of(store, Copies(), search_seconds=1e9)
    farm.start()
    wait_for(lambda: farm.status().frames > 0)
    frames = farm.status().frames
    wait_for(lambda: farm.status().frames > frames)
    farm.set_copies(1)
    wait_for(lambda: farm.status().copies == 1)


def test_what_a_turn_ran_over_is_made_up_for(store: LearningStore) -> None:
    farm = farm_of(store, Copies(), search_seconds=10.0, learn_seconds=5.0)
    farm._turn_left = -4.0
    farm._recalled = True
    assert farm._takes_turns() is False
    assert farm._turn_left == 9.0
    farm._turn_left = -1.0
    assert farm._takes_turns() is True
    assert farm._turn_left == 11.0


class Slow(Spikes):
    """Slow when the farm's own thread plays it: a replay."""

    def _do_advance_frames(self, count: int) -> None:
        if threading.current_thread().name.startswith("practice farm"):
            time.sleep(0.01)
        super()._do_advance_frames(count)


def test_a_replay_can_be_paused_and_counts_as_practice(store: LearningStore) -> None:
    store.save_best(Run((WALK,) * 31 + (0,) * 300, 4, 248.0, 0, False))
    farm = farm_of(store, Copies(Slow), search_seconds=1e9)
    farm.start()
    wait_for(lambda: farm._recalled)
    farm.pause()
    wait_for(lambda: farm.status().state == "paused")
    time.sleep(0.5)
    assert farm._search is None
    farm.resume()
    wait_for(lambda: farm.status().frames > 0)
    assert farm.status().frames >= 331 * 4
    assert farm.status().seconds >= 3.0


def test_a_find_is_played_again_once_and_not_more_often_than_it_is_worth(
    store: LearningStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[int] = []

    def refused(self: Farm, moves: tuple[int, ...], *args: object) -> None:
        asked.append(len(moves))

    monkeypatch.setattr(Farm, "_played_again", refused)
    farm = farm_of(store, Copies())
    farm._fit_copies()
    farm._recalled = True
    search = farm._the_search()
    assert search is not None
    env = farm._copies[0].env

    def finds(paid: float) -> None:
        env.explore(WALK)
        search.best = Reached(env.moment(), paid, 9, 0)

    finds(100.0)
    farm._keep_found(search)
    farm._keep_found(search)
    assert len(asked) == 1  # it did not play again the same, and will not the next time
    farm._replayed = (30.0, farm._seconds)  # the last took half a minute, and just now
    finds(200.0)
    farm._keep_found(search)
    assert len(asked) == 1
    farm._keep_found(search, last=True)  # the search is over: now or never
    assert len(asked) == 2
    for index in list(farm._copies):
        farm._close(index)


def test_a_long_way_has_no_more_moments_than_a_shorter_one(
    store: LearningStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(farm_module, "WAY_MOMENTS", 5)
    farm = farm_of(store, Copies())
    farm._fit_copies()
    way = farm._played_again((WALK,) * 31 + (0,) * 400, 1)
    assert way is not None
    assert len(way.moments) == 4
    for index in list(farm._copies):
        farm._close(index)


def test_when_the_ground_is_counted_otherwise_search_and_ways_begin_anew(
    store: LearningStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    farm = farm_of(store, Copies())
    farm._fit_copies()
    farm._recalled = True
    first = farm._the_search()
    assert farm._the_search() is first
    farm._practise_along(Way((farm._copies[0].env.moment(),), 5.0, 1))
    monkeypatch.setattr(farm, "_known", lambda: (0x10,))
    second = farm._the_search()
    assert second is not first
    assert farm._ways.moments == ()
    assert all(copy.env.along == () for copy in farm._copies.values())
    assert farm._the_search() is second
    for index in list(farm._copies):
        farm._close(index)
