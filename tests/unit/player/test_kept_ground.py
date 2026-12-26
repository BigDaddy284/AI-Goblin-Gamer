"""T-811: what the lab found of a game's ground is kept in the game's folder, and known again
when the game is next practised, played or looked at. The game is made up (``room_game``)."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from room_game import ROOM_MAP, SIZE, VIEW_X, VIEW_Y, Rooms

from ai_goblin_gamer.core import GameId
from ai_goblin_gamer.player.farm import Farm
from ai_goblin_gamer.player.found import keep_ground, kept_ground
from ai_goblin_gamer.storage.learning import LearningStore
from ai_goblin_gamer.understanding.ground import GroundCount

GAME = GameId("TEST", "crc32", "802a0001")
ALONG = GroundCount(VIEW_X, 1, 500, 495, 800, 800)
UP_DOWN = GroundCount(VIEW_Y, 1, 300, 300, 900, 899)
_MADE: list[Farm] = []


@pytest.fixture(autouse=True)
def _every_farm_is_stopped() -> Iterator[None]:
    yield
    while _MADE:
        _MADE.pop().stop()


def wait_for(what: Callable[[], bool], seconds: float = 300.0) -> None:
    end = time.monotonic() + seconds
    while not what():
        assert time.monotonic() < end, "waited too long"
        time.sleep(0.01)


@pytest.fixture
def store(tmp_path: Path) -> LearningStore:
    made = LearningStore(tmp_path, GAME)
    game = Rooms()
    game.connect()
    game.take_over()
    game.save_state_file(made.start_path)
    return made


def farm_of(store: LearningStore, **settings: object) -> Farm:
    def a_room(_index: int) -> Rooms:
        game = Rooms()
        game.connect()
        return game

    chosen = {"rollout": 32, "checkpoint_seconds": 0.0, "max_steps": 200, **settings}
    farm = Farm(a_room, 2, store, ROOM_MAP, free_memory=lambda: 64 << 30, **chosen)  # type: ignore[arg-type]
    _MADE.append(farm)
    return farm


def test_what_is_kept_is_read_back_whole(store: LearningStore) -> None:
    keep_ground(store, (ALONG, None))
    assert kept_ground(store) == (ALONG, None)
    keep_ground(store, (None, UP_DOWN))
    assert kept_ground(LearningStore(store.root.parent.parent, GAME)) == (None, UP_DOWN)


def test_with_nothing_kept_nothing_is_known(store: LearningStore) -> None:
    assert kept_ground(store) == (None, None)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "{",
        "3",
        "[]",
        "[null]",
        '["a", "b"]',
        '[{"address": 8}, null]',
        '[{"address": -1, "sign": 1, "moving": 9, "agreed": 9, "still": 9, "rested": 9}, null]',
        '[{"address": 8, "sign": 2, "moving": 9, "agreed": 9, "still": 9, "rested": 9}, null]',
        '[{"address": 8, "sign": 1, "moving": 0, "agreed": 0, "still": 9, "rested": 9}, null]',
        '[{"address": 8, "sign": 1, "moving": 9, "agreed": 10, "still": 9, "rested": 9}, null]',
        '[{"address": 8, "sign": 1, "moving": 9, "agreed": 9, "still": 9, "rested": "9"}, null]',
    ],
)
def test_a_damaged_file_is_no_find_and_no_error(store: LearningStore, text: str) -> None:
    store.found_path.write_text(text)
    assert kept_ground(store) == (None, None)


def test_a_find_outside_the_games_memory_is_left_out_by_practice(store: LearningStore) -> None:
    keep_ground(store, (GroundCount(SIZE, 1, 500, 500, 500, 500), UP_DOWN))
    farm = farm_of(store)
    farm.start()
    wait_for(lambda: farm.updates >= 1)
    farm.stop()
    assert farm.finder is not None
    along, up_down = farm.finder.counters()
    assert along is None or along.address < SIZE
    assert up_down is not None


def test_a_farm_writes_what_it_found_with_its_save(store: LearningStore) -> None:
    farm = farm_of(store)
    farm.start()
    wait_for(lambda: None not in farm.ground)
    farm.stop()
    along, up_down = kept_ground(store)
    assert along is not None
    assert up_down is not None
    assert farm.finder is not None
    assert (along, up_down) == farm.finder.counters()
    assert len(json.loads(store.found_path.read_text())) == 2


def test_a_new_farm_goes_by_what_was_kept_from_its_first_try(store: LearningStore) -> None:
    keep_ground(store, (ALONG, UP_DOWN))
    farm = farm_of(store, max_steps=20)
    farm.start()
    wait_for(lambda: len(store.curve()) >= 1)
    farm.stop()
    assert store.curve()[0].found is True
    assert all(run.found for run in [store.best()] if run is not None)
    assert store.best() is not None


def test_a_find_that_was_let_go_is_no_longer_kept(
    store: LearningStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    keep_ground(store, (ALONG, UP_DOWN))
    farm = farm_of(store)
    farm.start()
    wait_for(lambda: None not in farm.ground)
    farm.stop()
    assert farm.finder is not None
    monkeypatch.setattr(farm.finder, "counters", lambda: (None, UP_DOWN))
    updates = farm.updates
    farm.start()
    wait_for(lambda: farm.updates >= updates + 2)
    farm.stop()
    assert kept_ground(store) == (None, UP_DOWN)
