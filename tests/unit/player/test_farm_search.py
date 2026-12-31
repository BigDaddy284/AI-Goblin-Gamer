"""T-827: the practice farm takes turns of searching and learning, and what the search finds is
the best run. The copies here are a made-up game (``spike_game``)."""

from __future__ import annotations

import itertools
import logging
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from line_game import MAP as LINE_MAP
from line_game import Line
from spike_farm import HOLD, ROLLOUT, Copies, farm_of, stop_every_farm, store_of, wait_for
from spike_game import Spikes

from ai_goblin_gamer.core import AdapterError
from ai_goblin_gamer.player.farm import Farm
from ai_goblin_gamer.player.practice_env import SPOT_KEEP, SPOTS_MOST, Moment, moves_for
from ai_goblin_gamer.player.search import Search
from ai_goblin_gamer.player.self_imitation import Memory
from ai_goblin_gamer.storage.learning import LearningStore, Run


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
