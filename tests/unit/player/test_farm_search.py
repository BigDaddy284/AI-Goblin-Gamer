"""T-827: the practice farm takes turns of searching and learning, and what the search finds is
the best run. The copies here are a made-up game (``spike_game``)."""

from __future__ import annotations

import itertools
import logging
import threading
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from line_game import MAP as LINE_MAP
from line_game import Line
from made_card import MadeCard
from spike_farm import HOLD, ROLLOUT, Copies, farm_of, stop_every_farm, store_of, wait_for
from spike_game import MAP as SPIKES
from spike_game import Spikes

from ai_goblin_gamer.core import AdapterError
from ai_goblin_gamer.player.farm import PATIENCE, Farm
from ai_goblin_gamer.player.practice_env import (
    SPOT_KEEP,
    SPOTS_MOST,
    Moment,
    PracticeEnv,
    moves_for,
)
from ai_goblin_gamer.player.scout import Scout
from ai_goblin_gamer.player.search import ANY_POINTS, FURTHER_ON, Search
from ai_goblin_gamer.player.self_imitation import Memory
from ai_goblin_gamer.storage.learning import CleanRun, LearningStore, Run


@pytest.fixture(autouse=True)
def _every_farm_is_stopped() -> Iterator[None]:
    yield
    stop_every_farm()


@pytest.fixture
def store(tmp_path: Path) -> LearningStore:
    return store_of(tmp_path, Spikes())


def test_it_searches_and_learns_in_turns_and_the_best_run_plays_again(
    store: LearningStore,
) -> None:
    copies = Copies()
    farm = farm_of(store, copies)
    farm.start()

    def far() -> bool:
        best = store.best()
        return best is not None and best.levels >= 2

    wait_for(lambda: far() and farm.updates >= 3)
    farm.stop()
    assert farm.status().message == ""
    best = store.best()
    assert best is not None
    game = Spikes()
    game.connect()
    game.load_state_file(store.start_path)
    moves = moves_for(game.capabilities.buttons)
    for move in best.moves:
        game.play_step(moves[move], best.hold)
    assert game.x == best.progress
    assert game.ram[0x21] == best.levels
    # of the thousands of moments passed on none is left; only what the try put by has kept (T-830)
    kept = [len(game.states) for _, game in copies.made if isinstance(game, Spikes)]
    assert max(kept) <= 2 * SPOT_KEEP + SPOTS_MOST


def test_time_and_frames_searched_count_as_practice(store: LearningStore) -> None:
    farm = farm_of(store, Copies(), search_seconds=1e9)
    farm.start()
    wait_for(lambda: farm.status().frames > 3 * 24 * HOLD * 3)
    assert farm.updates == 0
    assert farm.status().seconds > 0
    farm.stop()
    assert farm.status().state == "stopped"


@pytest.mark.parametrize("off", ["the emulator", "the setting"])
def test_without_shared_moments_it_practises_as_before(
    tmp_path: Path, off: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    if off == "the emulator":
        farm = farm_of(store_of(tmp_path, Line()), Copies(Line), LINE_MAP)
    else:
        farm = farm_of(store_of(tmp_path, Spikes()), Copies(), search_seconds=0.0)
    farm.start()
    wait_for(lambda: farm.updates >= 4)
    farm.stop()
    status = farm.status()
    assert status.frames == farm.updates * ROLLOUT * 3 * HOLD
    assert "Search" not in caplog.text


def test_the_search_goes_on_in_its_next_turn(
    store: LearningStore, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    farm = farm_of(store, Copies(), search_seconds=0.05, learn_seconds=0.01)
    farm.start()
    wait_for(lambda: farm.updates >= 6)
    search = farm._search
    farm.stop()
    assert search is not None
    said = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Search ")]
    assert said
    assert "% of its health left and " in said[-1]
    assert "% of a full bar lost on the way" in said[-1]
    begun = {line.split(":")[0] for line in said}
    assert begun == {f"Search {n}" for n in range(1, farm._searches + 1)}
    assert farm._searches < farm.updates  # not one a turn


def test_the_log_tells_the_points_of_a_game_that_gives_some(
    store: LearningStore, caplog: pytest.LogCaptureFixture
) -> None:
    # T-862: "0 far, 0 new places on" was all it said of a game with nothing but points
    caplog.set_level(logging.INFO)
    farm, game = farm_of(store, Copies()), Spikes()
    game.connect()
    game.take_over()
    env = PracticeEnv(game, SPIKES, game.save_state())
    env.reset()
    farm._search = Search([replace(env.moment(), score=12500.0)])
    farm._say_search()
    assert "0 new places on, 12,500 points, 100% of its health left" in caplog.text
    farm._search = Search([env.moment()])
    caplog.clear()
    farm._say_search()
    assert "points" not in caplog.text


def test_a_new_search_begins_when_one_is_over(store: LearningStore) -> None:
    farm = farm_of(store, Copies(), search_seconds=1e9)
    farm.start()
    wait_for(lambda: farm._search is not None and farm._search.moves > 0)
    first = farm._search
    assert first is not None

    def over() -> bool:
        first.stuck = 99  # again, should a round just then have found something new
        return farm._search is not first

    wait_for(over)
    assert farm._searches == 2
    assert farm._search is not None
    # From the starting point, or where the last floor it had come to began (T-840, was: always
    # the first).
    begun = farm._search._rounds[0][0].moment
    assert begun.passed == farm._begun_on
    assert begun.progress == 0 or begun.passed > 0


def test_a_way_that_does_not_play_again_the_same_is_not_kept(
    store: LearningStore, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    kept: list[Run] = []
    monkeypatch.setattr(store, "save_best", kept.append)

    class Drifts(Spikes):
        """Each go from the starting point is another: one walks a little less far."""

        def _do_load_state_file(self, path: Path) -> None:
            super()._do_load_state_file(path)
            self.gone = getattr(self, "gone", 0) + 1
            self.ram[0x3F] = self.gone

    farm = farm_of(store, Copies(Drifts), max_steps=10**6, idle_steps=10**6)
    farm.start()
    wait_for(lambda: farm.updates >= 3)
    farm.stop()
    # was: ``kept == []``; but a try of the learner's own may end by a lost life in its turn, and
    # is kept rightly, as it was played like that. What a search finds is always still alive.
    assert [run for run in kept if not run.lost_life] == []
    assert "did not play again the same" in caplog.text


def test_a_copy_that_fails_in_a_search_is_made_again(store: LearningStore) -> None:
    copies = Copies()
    farm = farm_of(store, copies, search_seconds=1e9)
    farm.start()
    wait_for(lambda: farm.status().frames > 0)
    broken = copies.made[1][1]
    assert isinstance(broken, Spikes)
    broken.broken = True
    wait_for(lambda: sum(index == 1 for index, _ in copies.made) == 2)
    frames = farm.status().frames
    wait_for(lambda: farm.status().frames > frames and farm.status().copies == 3)
    assert farm.status().message == "Copy 1 stopped and was started again."


def test_a_search_can_be_paused_resumed_and_stopped(store: LearningStore) -> None:
    farm = farm_of(store, Copies(), search_seconds=1e9)
    farm.start()
    wait_for(lambda: farm.status().frames > 0)
    farm.pause()
    wait_for(lambda: farm.status().state == "paused")
    time.sleep(0.2)
    assert farm._search is not None
    moves = farm._search.moves
    time.sleep(0.2)
    assert farm._search.moves == moves
    farm.resume()
    wait_for(lambda: farm._search is not None and farm._search.moves > moves)
    assert farm.status().state == "learning"
    farm.pause()
    farm.stop()  # also while it is paused
    assert farm.status().state == "stopped"


def test_the_picture_is_of_a_copy_that_searches(store: LearningStore) -> None:
    farm = farm_of(store, Copies(), search_seconds=1e9)
    farm.start()
    wait_for(lambda: farm.picture() is not None)


def test_after_a_search_no_half_try_is_learnt_from(
    store: LearningStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    dropped = threading.Event()
    drop_open = Memory.drop_open

    def noted(self: Memory) -> None:
        dropped.set()
        drop_open(self)

    monkeypatch.setattr(Memory, "drop_open", noted)
    farm = farm_of(store, Copies())
    farm.start()
    wait_for(lambda: farm.updates >= 2)
    farm.stop()
    assert dropped.is_set()


def test_a_find_is_kept_only_if_it_got_further(store: LearningStore) -> None:
    far = Run((1, 2, 3), HOLD, 1e6, 99, False)
    assert store.save_best(far)
    farm = farm_of(store, Copies())
    farm.start()
    wait_for(lambda: farm.updates >= 3)
    farm.stop()
    assert store.best() == far


def test_whether_a_run_is_better_can_be_asked(store: LearningStore) -> None:
    run = Run((1, 2, 3), HOLD, 10.0, 0, False)
    assert store.is_better(run)
    store.save_best(run)
    assert not store.is_better(run)
    assert store.is_better(Run((1,), HOLD, 11.0, 0, False))
    store._best_known = False
    store.best_path.unlink()
    store.best_path.mkdir()  # can't be read
    try:
        assert not store.is_better(Run((1,), HOLD, 11.0, 0, False))
    finally:
        store.best_path.rmdir()


def test_a_copy_that_can_not_be_brought_to_the_start_is_made_again(store: LearningStore) -> None:
    class Late(Spikes):
        asked = 0

        def _do_give_state(self, handle: object) -> object:  # type: ignore[override]
            Late.asked += 1
            if Late.asked == 1:
                raise AdapterError("lost the emulator")
            return super()._do_give_state(handle)  # type: ignore[arg-type]

    copies = Copies(Late)
    farm = farm_of(store, copies, search_seconds=1e9)
    farm.start()
    wait_for(lambda: farm._search is not None and farm._search.moves > 0)
    assert [index for index, _ in copies.made] == [0, 1, 2, 0]


# --- T-828: practice begins along what is found ---------------------------------------------


def test_what_is_found_is_kept_as_a_way_to_practise_along(store: LearningStore) -> None:
    farm = farm_of(store, Copies())
    farm.start()
    wait_for(lambda: farm._ways.moments and farm.updates > 2)
    farm.stop()
    way = farm._ways.best[0]
    assert way.search >= 1
    assert [len(moment.moves) for moment in way.moments] == [
        40 * n for n in range(1, len(way.moments) + 1)
    ]
    for earlier, later in itertools.pairwise(way.moments):
        assert later.moves[: len(earlier.moves)] == earlier.moves


def test_every_copy_begins_along_the_ways_also_one_made_later(store: LearningStore) -> None:
    copies = Copies()
    farm = farm_of(store, copies, search_seconds=0.5, learn_seconds=0.5)
    farm.start()
    wait_for(lambda: farm._ways.moments)
    broken = copies.made[1][1]
    assert isinstance(broken, Spikes)
    broken.broken = True
    wait_for(lambda: sum(index == 1 for index, _ in copies.made) == 2)
    wait_for(lambda: farm.status().copies == 3)
    farm.pause()
    wait_for(lambda: farm.status().state == "paused")
    held = farm._ways.moments
    assert held
    assert all(copy.env.along == held for copy in farm._copies.values())


@pytest.mark.parametrize("ended", ["whole", "in a lost life"])
def test_the_best_run_is_followed_again_after_the_app_is_started_again(
    store: LearningStore, ended: str
) -> None:
    jump = 10  # A and Right, over the spikes
    run = Run((jump,) * 31 + (0,) * 14, HOLD, 248.0, 0, ended != "whole")
    store.save_best(run)
    farm = farm_of(store, Copies(), search_seconds=1e9)
    farm.start()
    wait_for(lambda: farm._search is not None)
    ways = farm._ways.best
    if ended != "whole":
        assert ways == ()
        return
    assert [way.search for way in ways] == [0]
    assert len(ways[0].moments) == 1
    assert ways[0].worth == pytest.approx(248 / 8)  # T-831, was: and all the health left


# T-840: a new search begins at the furthest floor a kept way has come to.

JUMP, UP = 10, 1  # A and Right, over the spikes; Up, which opens a door
FLOOR = (JUMP,) * 32 + (UP,)  # 256 of ground, and through the door


def wait_for_another_search(farm: Farm) -> Search:
    """The one under way is given up on; the next."""
    wait_for(lambda: farm._search is not None and farm._search.moves > 0)
    old = farm._search
    assert old is not None

    def over() -> bool:
        old._again, old.stuck = 99, 99  # again, should a round just then have found something
        return farm._search is not old and farm._search is not None

    wait_for(over)
    assert farm._search is not None
    return farm._search


def begun_at(search: Search) -> Moment:
    return search._rounds[0][0].moment


def test_a_search_begins_at_the_last_floor_of_the_best_run_kept(store: LearningStore) -> None:
    moves = FLOOR * 2 + (JUMP,) * 10  # through two doors, and a bit
    store.save_best(Run(moves, HOLD, 592.0, 2, False))
    farm = farm_of(store, Copies(), search_seconds=1e9)
    farm.start()
    wait_for(lambda: farm._search is not None)
    assert farm._search is not None
    begun = begun_at(farm._search)
    assert begun.passed == 2
    assert begun.moves == moves[: len(begun.moves)]
    assert len(FLOOR) * 2 <= len(begun.moves) < len(moves)
    # and it knows where the floors before began, to hunt on them (T-846)
    assert [m.passed for m in farm._search.came_by] == [0, 1]
    assert farm._search.came_by[0].moves == ()
    # what was paid on the way there counts, or what it finds would look worse than the way kept
    way = farm._ways.best[0]
    assert 0 < farm._search._rounds[0][0].paid < way.worth


def test_the_next_search_is_from_the_starting_point_and_then_in_turns(
    store: LearningStore,
) -> None:
    store.save_best(Run(FLOOR + (JUMP,) * 10, HOLD, 336.0, 1, False))
    farm = farm_of(store, Copies(), search_seconds=1e9)
    farm.start()
    wait_for(lambda: farm._search is not None)
    assert farm._search is not None
    assert begun_at(farm._search).passed == 1
    farm._ways.wants = lambda worth, search: False  # type: ignore[method-assign]  # no other way is found
    farm._store.is_better = lambda run: False  # type: ignore[method-assign]
    assert begun_at(wait_for_another_search(farm)).passed == 0
    assert begun_at(wait_for_another_search(farm)).passed == 1


def test_a_floor_no_search_began_at_yet_has_its_turn_at_once(store: LearningStore) -> None:
    farm = farm_of(store, Copies(), search_seconds=1e9)
    farm.start()
    wait_for(lambda: farm._search is not None and farm._search.best.moment.passed >= 1)
    first = farm._search
    assert first is not None
    assert begun_at(first).passed == 0
    second = begun_at(wait_for_another_search(farm))
    assert second.passed >= 1
    assert second.moves[0] == first.best.moment.moves[0]


def test_what_is_found_from_a_later_floor_is_a_whole_run(store: LearningStore) -> None:
    store.save_best(Run(FLOOR + (JUMP,) * 10, HOLD, 336.0, 1, False))
    farm = farm_of(store, Copies())
    farm.start()

    def further() -> bool:
        best = store.best()
        return best is not None and best.levels >= 2

    wait_for(further)
    farm.stop()
    best = store.best()
    assert best is not None
    game = Spikes()
    game.connect()
    game.load_state_file(store.start_path)
    moves = moves_for(game.capabilities.buttons)
    for move in best.moves:
        game.play_step(moves[move], best.hold)
    assert (game.x, game.ram[0x21]) == (best.progress, best.levels)


def test_a_search_that_has_got_nowhere_leaves_no_way(store: LearningStore) -> None:
    class Stuck(Spikes):
        def _do_advance_frames(self, count: int) -> None:
            self.frame += count

    farm = farm_of(store, Copies(Stuck), search_seconds=0.1)
    farm.start()
    wait_for(lambda: farm.updates >= 3)
    farm.stop()
    assert len(farm._ways) == 0
    best = store.best()
    assert best is None or best.lost_life is False


# --- T-852: clean runs ---------------------------------------------------------------------------


def close_copies(farm: Farm) -> None:
    """Of a farm that was not started."""
    for index in list(farm._copies):
        farm._close(index)


def test_once_a_way_is_known_the_search_from_the_start_is_a_clean_one(
    store: LearningStore,
) -> None:
    farm = farm_of(store, Copies(), search_seconds=1e9)
    farm.start()
    wait_for(lambda: farm._search is not None and farm._search.best.moment.passed >= 1)
    assert farm._search is not None
    assert not farm._search.clean  # the way on is not known yet
    later = wait_for_another_search(farm)
    assert begun_at(later).passed >= 1
    assert not later.clean
    farm._ways.wants = lambda worth, search: False  # type: ignore[method-assign]
    farm._store.is_better = lambda run: False  # type: ignore[method-assign]
    farm._cleanest = None
    again = wait_for_another_search(farm)
    assert begun_at(again).passed == 0
    assert again.clean


def test_the_cleanest_run_is_kept_and_plays_again_without_a_hit(store: LearningStore) -> None:
    farm = farm_of(store, Copies(), search_seconds=3.0)
    farm.start()

    def clean() -> bool:
        known = farm._search is not None and farm._search.best.moment.passed >= 1
        if farm._search is not None and known and not farm._search.clean:
            farm._search.stuck, farm._search._again = 99, 99
            farm._begun_on = 99  # no floor is so far that it has its turn first
        kept = store.cleanest()
        return kept is not None and kept.unhurt >= 2

    wait_for(clean)
    farm.stop()
    kept = store.cleanest()
    assert kept is not None
    game = Spikes()
    game.connect()
    game.load_state_file(store.start_path)
    moves = moves_for(game.capabilities.buttons)
    health = []
    for move in kept.run.moves:
        game.play_step(moves[move], kept.run.hold)
        health.append(game.ram[0x30])
        if game.ram[0x21] == kept.unhurt:
            break
    assert game.ram[0x21] == kept.unhurt
    assert set(health) == {24}


def test_the_floors_of_a_run_without_a_hit_are_counted_from_the_first(
    store: LearningStore,
) -> None:
    farm = farm_of(store, Copies(), search_seconds=1e9)
    farm.start()
    wait_for(lambda: farm._search is not None and farm._search.moves > 0)
    farm.pause()
    env = next(iter(farm._copies.values())).env
    walk = next(i for i, m in enumerate(env.moves) if {b.name for b in m} == {"P1 Right"})
    farm.stop()
    other = farm_of(store, Copies(), search_seconds=1e9)
    other._fit_copies()
    rough = (*FLOOR, *(JUMP,) * 3, walk, *(JUMP,) * 28, UP, *FLOOR, *(JUMP,) * 8)
    way = other._played_again((*FLOOR, *(walk,) * 32, UP, *FLOOR, *(JUMP,) * 8), 0)
    assert way is None  # four spikes cost a life
    way = other._played_again(rough, 0)
    assert way is not None
    assert (way.unhurt, way.floors) == (1, 3)
    assert way.hurt > 0
    other._cleanest = way
    begun = []
    for other._cleans in (1, 2, 3, 4):
        at = other._clean_from()
        begun.append(None if at is None else (at[0].passed, len(at[2])))
        assert at is None or at[1] > 0
    assert begun == [(3, 3), (1, 1), None, (3, 3)]
    other._cleans, other._begun_on = 1, 3  # the search before began there
    at = other._clean_from()
    assert at is not None
    assert at[0].passed == 1
    close_copies(other)


def test_the_cleanest_run_is_gone_on_from_after_the_app_is_started_again(
    store: LearningStore,
) -> None:
    clean = FLOOR * 2 + (JUMP,) * 10
    store.save_best(Run(FLOOR * 3 + (JUMP,) * 12, HOLD, 900.0, 3, False))
    store.save_cleanest(CleanRun(Run(clean, HOLD, 592.0, 2, False), 2, 2, 0.0))
    farm = farm_of(store, Copies(), search_seconds=1e9)
    farm._store.save_cleanest = lambda run: False  # type: ignore[method-assign]
    farm.start()
    wait_for(lambda: farm._search is not None)
    assert farm._cleanest is not None
    assert (farm._cleanest.unhurt, farm._cleanest.floors) == (2, 2)
    farm._ways.wants = lambda worth, search: False  # type: ignore[method-assign]
    farm._store.is_better = lambda run: False  # type: ignore[method-assign]
    later = wait_for_another_search(farm)
    assert later.clean
    assert begun_at(later).passed == 2


def test_a_search_for_points_gets_on_with_every_foe(store: LearningStore) -> None:
    # T-862: it was over after 45 minutes with a foe beaten every three of them
    farm = farm_of(store, Copies())
    farm._fit_copies()
    farm._scout = Scout(MadeCard(), Path("a game"))
    farm._scout.fits = True
    search = Search([farm._copies[0].env.moment()])
    search._further = ANY_POINTS
    for _ in range(3):
        assert not farm._out_of_patience(search)
        farm._seconds += PATIENCE * 0.9
        search._most += 2 * ANY_POINTS
    assert not farm._out_of_patience(search)
    farm._seconds += PATIENCE
    assert farm._out_of_patience(search)


def test_a_search_that_comes_to_no_further_floor_makes_room_for_another(
    store: LearningStore,
) -> None:
    farm = farm_of(store, Copies())
    farm._fit_copies()
    env = next(iter(farm._copies.values())).env
    env.reset(at_start=True)
    begin = env.moment()
    farm._scout = Scout(MadeCard(), Path("a game"))
    farm._scout.fits = True
    search = Search([begin])
    assert not farm._out_of_patience(search)
    farm._seconds += PATIENCE - 1
    assert not farm._out_of_patience(search)
    farm._seconds += 1
    assert farm._out_of_patience(search)
    farm._scout.fits = False  # the copies alone are slower: theirs has the time it needs
    assert not farm._out_of_patience(search)

    farm._scout.fits = True
    clean = Search([begin], clean=True)
    farm._out_of_patience(clean)
    farm._seconds += PATIENCE
    assert not farm._out_of_patience(clean)
    assert not clean.unhurt  # first it lets hits
    farm._seconds += PATIENCE
    assert farm._out_of_patience(clean)

    again = replace(begin, here=replace(begin.here, share=0.1))  # the tenth place to look so
    seen = Search([again])
    farm._out_of_patience(seen)
    farm._seconds += PATIENCE / 10
    assert farm._out_of_patience(seen)

    # T-856: it has all that time again whenever it gets on, in a place that is not new too. A
    # round of a game that begins again is one such place after another, and no further floor.
    for care in (False, True):
        going = Search([again], clean=care)
        farm._out_of_patience(going)
        for _ in range(5):
            farm._seconds += PATIENCE / 10 - 1
            going._most += FURTHER_ON / 10 + 0.1  # twenty of its ground, which pays a tenth
            assert not farm._out_of_patience(going)
            assert going.unhurt is care
        going._most += FURTHER_ON / 10 - 0.1  # too little to count
        farm._seconds += PATIENCE / 10
        far = going.got
        assert farm._out_of_patience(going) is not care
        assert not going.unhurt
    # Begun again on a floor where hits are let it is measured from there.
    farm._seconds += PATIENCE / 10 - 1
    going._most += FURTHER_ON / 10 + 0.1
    assert going.got < far
    assert not farm._out_of_patience(going)
    farm._seconds += PATIENCE / 10 - 1
    assert not farm._out_of_patience(going)
    farm._seconds += 1
    assert farm._out_of_patience(going)
    farm._scout.close()
    close_copies(farm)


def test_a_search_that_lets_hits_by_itself_is_measured_from_there(store: LearningStore) -> None:
    """T-856: with all its time again, and not by what it had got on the floor it gave up on."""
    farm = farm_of(store, Copies())
    farm._fit_copies()
    env = next(iter(farm._copies.values())).env
    env.reset(at_start=True)
    begin = env.moment()
    again = replace(begin, here=replace(begin.here, share=0.1))
    farm._scout = Scout(MadeCard(), Path("a game"))
    farm._scout.fits = True
    barred = Search([again], clean=True)
    farm._out_of_patience(barred)
    barred._most += 50.0
    assert not farm._out_of_patience(barred)
    farm._seconds += PATIENCE / 10 - 1
    barred.let_hits()
    assert not farm._out_of_patience(barred)
    farm._seconds += PATIENCE / 10 - 1
    assert not farm._out_of_patience(barred)
    farm._scout.close()
    close_copies(farm)


def test_where_no_health_can_be_seen_no_run_is_said_to_be_clean(store: LearningStore) -> None:
    unseen = replace(SPIKES, values={n: v for n, v in SPIKES.values.items() if n != "health"})
    farm = farm_of(store, Copies(), unseen, search_seconds=1e9)
    farm._fit_copies()
    way = farm._played_again(FLOOR * 2 + (JUMP,) * 10, 0)
    assert way is not None
    assert way.floor is not None
    assert (way.unhurt, way.floors) == (0, 0)
    run = Run(FLOOR, HOLD, 1.0, 2, False)
    farm._keep_cleanest(way, run)
    assert store.cleanest() is None
    farm._practise_along(way)
    farm._begun_on = way.floor.passed
    search = farm._the_search()
    assert search is not None
    assert not search.clean
    close_copies(farm)


def test_before_a_way_past_the_first_floor_is_known_no_search_is_a_clean_one(
    store: LearningStore,
) -> None:
    farm = farm_of(store, Copies(), search_seconds=1e9)
    farm._fit_copies()
    way = farm._played_again((JUMP,) * 10, 0)
    assert way is not None
    assert way.floor is None
    farm._practise_along(way)
    search = farm._the_search()
    assert search is not None
    assert not search.clean
    close_copies(farm)


def test_runs_that_can_not_be_played_again_do_not_end_practice(store: LearningStore) -> None:
    clean = Run(FLOOR * 2 + (JUMP,) * 10, HOLD, 592.0, 2, False)
    store.save_best(Run(FLOOR * 3, HOLD, 900.0, 3, False))
    store.save_cleanest(CleanRun(clean, 2, 2, 0.0))

    class Broken(Spikes):
        """Its first copy breaks as soon as it is played."""

        made = 0

        def __init__(self) -> None:
            super().__init__()
            Broken.made += 1
            self.fails = Broken.made == 1

        def _do_advance_frames(self, count: int) -> None:
            if self.fails and self.frame > 100:
                raise AdapterError("this copy broke")
            super()._do_advance_frames(count)

    farm = farm_of(store, Copies(Broken), search_seconds=1e9, retry_seconds=0.1)
    farm.set_copies(1)

    def close(failed: list[int]) -> None:  # and can't be made again at once
        for index in failed:
            farm._close(index)

    farm._remake = close  # type: ignore[method-assign]
    farm.start()
    wait_for(lambda: farm.status().state == "failed" or farm.status().frames > 0)
    assert farm.status().state == "learning"


def test_a_cleanest_run_that_plays_otherwise_now_is_put_right(store: LearningStore) -> None:
    run = Run(FLOOR * 2 + (JUMP,) * 10, HOLD, 592.0, 2, False)
    # How far it gets, too, may have been told by other ground then.
    store.save_cleanest(CleanRun(replace(run, progress=12000.0, levels=0), 5, 6, 0.5))
    farm = farm_of(store, Copies(), search_seconds=1e9)
    farm._fit_copies()
    farm._recall_cleanest()
    # was: without the floors walked, which an earlier version did not count (T-857)
    assert store.cleanest() == CleanRun(run, 2, 2, 0.0, 2)
    assert farm._cleanest is not None
    assert farm._cleanest.unhurt == 2
    close_copies(farm)


def test_a_clean_search_that_was_hit_ends_where_the_cleanest_run_has_been(
    store: LearningStore,
) -> None:
    farm = farm_of(store, Copies())
    farm._fit_copies()
    way = farm._played_again(FLOOR * 3 + (JUMP,) * 10, 0)
    assert way is not None
    farm._cleanest = way  # three floors
    begin, *_, second = [*way.came_by, way.floor]
    assert second is not None
    search = farm._new_search([begin], farm._search_known, clean=True)
    search.best = replace(search.best, moment=way.came_by[2])
    assert not farm._no_cleaner(search)  # nothing has hit it
    search.spoilt = True
    assert farm._no_cleaner(search)  # two floors, and the run has three
    search.best = replace(search.best, moment=replace(second, here=replace(second.here, sure=4)))
    assert not farm._no_cleaner(search)  # further than it: on with it

    farm._cleanest = None  # where the best run was hit at once, its floors are known all the same
    farm._practise_along(way)
    search = farm._new_search([begin], farm._search_known, clean=True)
    search.best, search.spoilt = replace(search.best, moment=way.came_by[2]), True
    assert farm._no_cleaner(search)
    close_copies(farm)


def test_a_cleanest_run_whose_health_can_not_be_seen_now_is_left_as_it_is(
    store: LearningStore,
) -> None:
    kept = CleanRun(Run(FLOOR * 2 + (JUMP,) * 10, HOLD, 592.0, 2, False), 2, 2, 0.0)
    store.save_cleanest(kept)
    unseen = replace(SPIKES, values={n: v for n, v in SPIKES.values.items() if n != "health"})
    farm = farm_of(store, Copies(), unseen)
    farm._fit_copies()
    farm._recall_cleanest()
    assert store.cleanest() == kept
    close_copies(farm)


def test_a_run_that_can_not_be_the_cleanest_is_not_played_again(store: LearningStore) -> None:
    farm = farm_of(store, Copies())
    farm._fit_copies()
    way = farm._played_again(FLOOR * 3 + (JUMP,) * 10, 0)
    assert way is not None
    assert way.floor is not None
    farm._cleanest = replace(way, hurt_by=(0.0, 0.0, 0.5, 0.5), hurt=0.5)  # one, of three
    at = replace(way.floor, hurt=0.6)
    farm._clean_on = 3
    assert not farm._may_be_cleanest(at)  # as far, with more hits
    assert farm._may_be_cleanest(replace(at, hurt=0.4))
    farm._clean_on = 1
    assert farm._may_be_cleanest(at)  # it may have got past the first hit without one
    farm._clean_on, farm._cleanest = 3, replace(way, hurt_by=(0.0,) * 4, hurt=0.0)
    end = replace(way.floor, hurt=0.0)
    run = farm._run_of(end.attempt)
    assert run is not None
    farm._cleanest = replace(farm._cleanest, run=run)
    assert not farm._may_be_cleanest(end)
    farm._cleanest = replace(farm._cleanest, run=replace(run, progress=run.progress - 1))
    assert farm._may_be_cleanest(end)  # T-856: as clean, and further
    close_copies(farm)
