"""T-811: what the lab found of a game's ground is kept in the game's folder, and known again
when the game is next practised, played or looked at. The game is made up (``room_game``)."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from line_game import MAP as LINE_MAP
from line_game import PAD as LINE_PAD
from line_game import Line
from room_game import PAD, ROOM_MAP, SIZE, VIEW_X, VIEW_Y, Rooms

from ai_goblin_gamer.core import Button, GameId, StorageError
from ai_goblin_gamer.player.farm import Farm
from ai_goblin_gamer.player.found import keep_ground, kept_ground
from ai_goblin_gamer.player.learner import Learner
from ai_goblin_gamer.player.policy import Policy
from ai_goblin_gamer.player.practice_env import moves_for
from ai_goblin_gamer.storage.learning import CurvePoint, LearningStore, Run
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


@pytest.mark.parametrize("left", [(None, UP_DOWN), (None, None)])
def test_a_find_that_was_let_go_is_no_longer_kept_nor_the_best_run_by_it(
    store: LearningStore,
    monkeypatch: pytest.MonkeyPatch,
    left: tuple[GroundCount | None, GroundCount | None],
) -> None:
    keep_ground(store, (ALONG, UP_DOWN))
    store.save_best(Run((1, 2), 4, 99_999.0, 0, lost_life=True, found=True))
    farm = farm_of(store)
    farm.start()
    wait_for(lambda: len(store.curve()) >= 1)
    farm.stop()
    best = store.best()
    assert best is not None
    assert best.progress == 99_999.0  # the same find: still the best
    assert farm.finder is not None
    monkeypatch.setattr(farm.finder, "counters", lambda: left)
    updates = farm.updates
    farm.start()
    wait_for(lambda: farm.updates >= updates + 2)
    farm.stop()
    assert kept_ground(store) == left
    best = store.best()
    assert best is None or best.progress != 99_999.0


# --- T-812: a learner taught by the old rules (points, never the ground) begins afresh --------


def taught_before(store: LearningStore, moves: int, **farm: object) -> bytes:
    """A learner's file as 0.2.0rc16 left it, with a curve and a best run in points."""
    learner = Learner(Policy(moves, seed=1), seed=1)
    kept = {"frames": 9000, "seconds": 500.0, "attempts": 70, **farm}
    learner.save(store.checkpoint_path, {"farm": kept})
    store.append_curve(CurvePoint(9000, 500.0, 11000.0, 0.0))
    store.save_run(Run((1, 2), 4, 13300.0, 0, lost_life=True))
    return store.checkpoint_path.read_bytes()


def test_a_learner_taught_by_points_is_put_aside_and_a_new_one_begins(
    store: LearningStore, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer.player.farm")
    old = taught_before(store, len(moves_for(tuple(Button(name) for name in PAD))))
    farm = farm_of(store)
    farm.start()
    wait_for(lambda: farm.updates >= 1)
    assert "before-1" in farm.status().message
    assert "getting further" in farm.status().message
    farm.stop()
    assert (store.root / "before-1" / "learning.pt").read_bytes() == old
    assert farm.status().frames == farm.updates * 32 * 2 * 4  # counted from nothing
    assert all(point.frames < 9000 or point.progress != 11000.0 for point in store.curve())
    best = store.best()
    assert best is None or best.progress != 13300.0
    assert any("before-1" in r.getMessage() for r in caplog.records)


def test_a_learner_taught_by_the_new_rules_is_carried_on(store: LearningStore) -> None:
    first = farm_of(store)
    first.start()
    wait_for(lambda: first.updates >= 2)
    first.stop()
    farm = farm_of(store)
    farm.start()
    wait_for(lambda: farm.updates > first.updates)
    farm.stop()
    assert farm.status().frames > first.status().frames
    assert not (store.root / "before-1").exists()
    assert "before-1" not in farm.status().message


def test_a_game_whose_map_has_its_own_ground_is_never_begun_afresh(tmp_path: Path) -> None:
    store = LearningStore(tmp_path, GAME)
    game = Line()
    game.connect()
    game.take_over()
    game.save_state_file(store.start_path)
    taught_before(store, len(moves_for(tuple(Button(name) for name in LINE_PAD))))

    def a_line(_index: int) -> Line:
        made = Line()
        made.connect()
        return made

    farm = Farm(a_line, 1, store, LINE_MAP, rollout=8, max_steps=5)
    _MADE.append(farm)
    farm.start()
    wait_for(lambda: farm.updates >= 1)
    farm.stop()
    assert farm.status().frames > 9000
    assert not (store.root / "before-1").exists()


def test_while_the_old_learning_cannot_be_put_aside_nothing_is_lost(
    store: LearningStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = taught_before(store, len(moves_for(tuple(Button(name) for name in PAD))))
    real = store.put_aside

    def held() -> Path:
        raise StorageError("the learning can't be put aside: in use")

    monkeypatch.setattr(store, "put_aside", held)
    farm = farm_of(store, retry_seconds=0.05)
    farm.start()
    wait_for(lambda: "in use" in farm.status().message)
    assert store.checkpoint_path.read_bytes() == old
    monkeypatch.setattr(store, "put_aside", real)
    wait_for(lambda: farm.updates >= 1)
    farm.stop()
    assert (store.root / "before-1" / "learning.pt").read_bytes() == old
