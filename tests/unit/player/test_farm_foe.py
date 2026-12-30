"""T-833: practice says what it found of a foe's health, keeps it for the next run of the app,
and goes by it from the first try then. The game is made up (``foe_game``)."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path

import pytest
from foe_game import FOE, FOE_FULL, Guards
from spike_farm import Copies, farm_of, stop_every_farm, store_of, wait_for

from ai_goblin_gamer.core import StorageError
from ai_goblin_gamer.player.found import keep_foe, keep_ground, kept_foe, kept_ground
from ai_goblin_gamer.storage.learning import LearningStore
from ai_goblin_gamer.understanding.foe import FoeHealth
from ai_goblin_gamer.understanding.ground import GroundCount

FOUND = FoeHealth(FOE, FOE_FULL, 12, 5, 4)


@pytest.fixture(autouse=True)
def _every_farm_is_stopped() -> Iterator[None]:
    yield
    stop_every_farm()


@pytest.fixture
def store(tmp_path: Path) -> LearningStore:
    return store_of(tmp_path, Guards())


def test_what_is_kept_is_read_back_whole_beside_the_ground(store: LearningStore) -> None:
    assert kept_foe(store) is None
    ground = (GroundCount(16, 1, 500, 495, 800, 800), None)
    keep_ground(store, ground)
    keep_foe(store, FOUND)
    assert kept_foe(store) == FOUND
    assert kept_ground(store) == ground


@pytest.mark.parametrize(
    "change",
    [
        {"address": -1},
        {"address": True},
        {"full": 2},
        {"full": 256},
        {"past": 0},
        {"stood": 1.5},
        {"partly": "4"},
        {"more": 1},
    ],
)
def test_a_damaged_record_is_no_find(store: LearningStore, change: dict[str, object]) -> None:
    keep_foe(store, FOUND)
    record = json.loads(store.foe_path.read_text())
    store.foe_path.write_text(json.dumps({**record, **change}))
    assert kept_foe(store) is None
    store.foe_path.write_text("{")
    assert kept_foe(store) is None


def test_a_find_is_said_kept_and_known_by_every_copy(
    store: LearningStore, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    farm = farm_of(store, Copies(Guards))
    farm.start()
    wait_for(lambda: farm._search is not None)
    assert farm.foe is None
    search = farm._search
    assert search is not None
    search.foe = FOUND  # as the hunt leaves it (test_foe_hunt.py)
    wait_for(lambda: farm.foe == FOUND)
    wait_for(lambda: all(copy.env.foe == FOUND for copy in farm._copies.values()))
    farm.stop()
    assert kept_foe(store) == FOUND
    said = [r.getMessage() for r in caplog.records if "health of who bars the way" in r.message]
    assert len(said) == 1
    assert said[0].startswith("Found by the lab")
    assert FOUND.evidence in said[0]


def test_a_new_farm_goes_by_what_was_kept_from_its_first_try(
    store: LearningStore, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    keep_foe(store, FOUND)
    farm = farm_of(store, Copies(Guards))
    farm.start()
    wait_for(lambda: farm._search is not None)
    assert farm.foe == FOUND
    assert farm._search is not None
    assert farm._search.foe == FOUND
    assert all(copy.env.foe == FOUND for copy in farm._copies.values())
    farm.stop()
    assert "Known from before, found by the lab, the health of who bars the way" in caplog.text


def test_a_find_that_is_let_go_is_forgotten(
    store: LearningStore, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    keep_foe(store, FOUND)
    farm = farm_of(store, Copies(Guards))
    farm.start()
    wait_for(lambda: farm._search is not None)
    assert farm.foe == FOUND
    assert farm._search is not None
    farm._search.foe = None  # as the search leaves it (test_foe_hunt.py)
    wait_for(lambda: farm.foe is None)
    wait_for(lambda: kept_foe(store) is None)
    farm.stop()
    assert "was not the health of who bars the way after all" in caplog.text


def test_one_kept_that_lies_outside_the_games_memory_is_not_gone_by(store: LearningStore) -> None:
    keep_foe(store, FoeHealth(5000, FOE_FULL, 12, 5, 4))
    farm = farm_of(store, Copies(Guards))
    farm.start()
    wait_for(lambda: farm._search is not None)
    assert farm.foe is None
    farm.stop()


def test_practice_goes_on_when_a_find_can_not_be_kept(
    store: LearningStore, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def full(record: object) -> None:
        raise StorageError("the disk is full")

    monkeypatch.setattr(store, "save_foe", full)
    farm = farm_of(store, Copies(Guards))
    farm.start()
    wait_for(lambda: farm._search is not None)
    assert farm._search is not None
    farm._search.foe = FOUND
    wait_for(lambda: farm.foe == FOUND)
    before = farm.updates
    wait_for(lambda: farm.updates > before + 1)
    farm.stop()
    assert "the disk is full" in caplog.text
