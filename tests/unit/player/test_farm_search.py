"""T-827: the practice farm takes turns of searching and learning, and what the search finds is
the best run. The copies here are a made-up game (``spike_game``)."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest
from line_game import MAP as LINE_MAP
from line_game import Line
from spike_game import MAP, Spikes

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.core import AdapterError, GameId
from ai_goblin_gamer.player.farm import Farm
from ai_goblin_gamer.player.search import HEALTH_WORTH
from ai_goblin_gamer.player.self_imitation import Memory
from ai_goblin_gamer.storage.learning import LearningStore, Run
from ai_goblin_gamer.understanding.value_maps import ValueMap

ROLLOUT, HOLD, GB = 8, 4, 1 << 30
_MADE: list[Farm] = []


@pytest.fixture(autouse=True)
def _every_farm_is_stopped() -> Iterator[None]:
    yield
    while _MADE:
        _MADE.pop().stop()


@pytest.fixture
def store(tmp_path: Path) -> LearningStore:
    return store_of(tmp_path, Spikes())


def store_of(folder: Path, game: EmulatorAdapter) -> LearningStore:
    game.connect()
    game.take_over()
    store = LearningStore(folder, GameId("TEST", "crc32", "825a0001"))
    game.save_state_file(store.start_path)
    return store


class Copies:
    def __init__(self, kind: Callable[[], EmulatorAdapter] = Spikes) -> None:
        self.kind = kind
        self.made: list[tuple[int, EmulatorAdapter]] = []

    def __call__(self, index: int) -> EmulatorAdapter:
        game = self.kind()
        game.connect()
        self.made.append((index, game))
        return game


def farm_of(
    store: LearningStore, copies: Copies, the_map: ValueMap = MAP, **settings: object
) -> Farm:
    chosen = {
        "rollout": ROLLOUT,
        "checkpoint_seconds": 0.0,
        "search_seconds": 1.0,
        "learn_seconds": 0.2,
        "free_memory": lambda: 64 * GB,
        **settings,
    }
    farm = Farm(copies, 3, store, the_map, **chosen)  # type: ignore[arg-type]
    _MADE.append(farm)
    return farm


def wait_for(what: Callable[[], object], seconds: float = 120.0) -> None:
    end = time.monotonic() + seconds
    while not what():
        assert time.monotonic() < end, "waited too long"
        time.sleep(0.01)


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
    from ai_goblin_gamer.player.practice_env import moves_for  # noqa: PLC0415

    moves = moves_for(game.capabilities.buttons)
    for move in best.moves:
        game.play_step(moves[move], best.hold)
    assert game.x == best.progress
    assert game.ram[0x21] == best.levels
    assert all(len(game.states) == 0 for _, game in copies.made if isinstance(game, Spikes))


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
    assert "% of its health left" in said[-1]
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
    assert farm._search._rounds[0][0].moment.progress == 0  # from the starting point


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
    assert kept == []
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


# --- T-828: what is found is learnt from ----------------------------------------------------


def test_the_learner_follows_what_was_found_and_practice_begins_along_it(
    store: LearningStore,
) -> None:
    farm = farm_of(store, Copies())
    farm.start()
    wait_for(lambda: farm._learner is not None and len(farm._learner.ways) and farm.updates > 2)
    farm.stop()
    learner = farm._learner
    assert learner is not None
    way = learner.ways.best[0]
    assert way.search >= 1
    assert way.pictures.shape == (len(way.moves), 3, 84, 84)
    assert len(way.moments) == (len(way.moves) - 1) // 40
    for n, moment in enumerate(way.moments, 1):
        assert moment.moves == tuple(way.moves[: 40 * n])
        # what the learner is shown is what it sees there
        assert (way.seen(np.array([40 * n]))[0] == moment.seen).all()


def test_every_copy_begins_along_the_ways_also_one_made_later(store: LearningStore) -> None:
    copies = Copies()
    farm = farm_of(store, copies, search_seconds=0.5, learn_seconds=0.5)
    farm.start()
    wait_for(lambda: farm._learner is not None and farm._learner.ways.moments)
    broken = copies.made[1][1]
    assert isinstance(broken, Spikes)
    broken.broken = True
    wait_for(lambda: sum(index == 1 for index, _ in copies.made) == 2)
    wait_for(lambda: farm.status().copies == 3)
    farm.pause()
    wait_for(lambda: farm.status().state == "paused")
    assert farm._learner is not None
    held = farm._learner.ways.moments
    assert held
    assert all(copy.env.along == held for copy in farm._copies.values())


@pytest.mark.parametrize("ended", ["whole", "in a lost life"])
def test_the_best_run_is_followed_again_after_the_app_is_started_again(
    store: LearningStore, ended: str
) -> None:
    jump = 10  # A and Right, over the spikes
    run = Run((jump,) * 31, HOLD, 248.0, 0, ended != "whole")
    store.save_best(run)
    farm = farm_of(store, Copies(), search_seconds=1e9)
    farm.start()
    wait_for(lambda: farm._search is not None)
    assert farm._learner is not None
    ways = farm._learner.ways.best
    if ended != "whole":
        assert ways == ()
        return
    assert [way.search for way in ways] == [0]
    assert tuple(ways[0].moves) == run.moves
    assert ways[0].worth == pytest.approx(248 / 8 + HEALTH_WORTH)


def test_a_search_that_has_got_nowhere_leaves_no_way(store: LearningStore) -> None:
    class Stuck(Spikes):
        def _do_advance_frames(self, count: int) -> None:
            self.frame += count

    farm = farm_of(store, Copies(Stuck), search_seconds=0.1)
    farm.start()
    wait_for(lambda: farm.updates >= 3)
    farm.stop()
    assert farm._learner is not None
    assert len(farm._learner.ways) == 0
    best = store.best()
    assert best is None or best.lost_life is False
