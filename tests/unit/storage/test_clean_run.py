"""T-852: the run with the most floors cleared one after another without a hit is kept beside the
one that got furthest."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from ai_goblin_gamer.core import GameId, InvalidValueError
from ai_goblin_gamer.storage.learning import CleanRun, LearningStore, Run

RUN = Run((1, 2, 3), 4, 30.0, 0, False)
ONE = CleanRun(RUN, 2, 3, 0.25)


def store_in(folder: Path) -> LearningStore:
    return LearningStore(folder, GameId("TEST", "crc32", "825a0001"))


def test_it_is_kept_and_read_again_by_the_next_run_of_the_app(tmp_path: Path) -> None:
    store = store_in(tmp_path)
    assert store.cleanest() is None
    assert store.save_cleanest(ONE)
    assert store.cleanest() == ONE
    assert store_in(tmp_path).cleanest() == ONE
    assert store.best() is None  # it is not the best run for that


@pytest.mark.parametrize(
    ("other", "better"),
    [
        (replace(ONE, unhurt=3, floors=3, hurt=0.9), True),
        (replace(ONE, unhurt=1, floors=9, hurt=0.1), False),
        (replace(ONE, floors=4, hurt=0.9), True),
        (replace(ONE, hurt=0.2), True),
        (replace(ONE, hurt=0.3), False),
        (replace(ONE, run=replace(ONE.run, progress=ONE.run.progress + 1)), True),
        (replace(ONE, hurt=0.9, run=replace(ONE.run, progress=ONE.run.progress + 1)), False),
        (ONE, False),
    ],
)
def test_floors_without_a_hit_come_first_then_how_far_then_the_hits(
    tmp_path: Path, other: CleanRun, better: bool
) -> None:
    store = store_in(tmp_path)
    store.save_cleanest(ONE)
    assert store.is_cleaner(other) is better
    assert store.save_cleanest(other) is better
    assert store.cleanest() == (other if better else ONE)


def test_how_many_of_its_floors_were_walked_is_kept_but_makes_it_no_cleaner(
    tmp_path: Path,
) -> None:
    """T-857. One that an earlier version kept does not say."""
    store = store_in(tmp_path)
    assert ONE.walked is None
    store.save_cleanest(replace(ONE, walked=1))
    assert store_in(tmp_path).cleanest() == replace(ONE, walked=1)
    assert not store.is_cleaner(replace(ONE, walked=2))
    record = json.loads(store.cleanest_path.read_text(encoding="utf-8"))
    del record["walked"]
    store.cleanest_path.write_text(json.dumps(record), encoding="utf-8")
    assert store_in(tmp_path).cleanest() == ONE


def test_one_with_a_hit_on_the_first_floor_is_none(tmp_path: Path) -> None:
    store = store_in(tmp_path)
    assert not store.save_cleanest(replace(ONE, unhurt=0))
    assert store.cleanest() is None


@pytest.mark.parametrize(
    "wrong",
    [
        {"walked": -1},
        {"walked": 3},
        {"walked": 1.5},
        {"unhurt": -1},
        {"unhurt": 4},
        {"floors": 1.5},
        {"hurt": -0.1},
        {"run": None},
    ],
)
def test_a_record_that_can_not_be_is_refused(wrong: dict[str, object]) -> None:
    with pytest.raises(InvalidValueError):
        replace(ONE, **wrong)  # type: ignore[arg-type]


@pytest.mark.parametrize("text", ["", "null", "[]", "{}", '{"unhurt": 1}', "{"])
def test_a_damaged_file_is_none(tmp_path: Path, text: str) -> None:
    store = store_in(tmp_path)
    store.cleanest_path.write_text(text, encoding="utf-8")
    assert store.cleanest() is None
    assert store.save_cleanest(ONE)


def test_with_another_starting_point_or_ground_it_is_gone(tmp_path: Path) -> None:
    store = store_in(tmp_path)
    for forget in (store.forget_best, store.forget_found):
        store.save_cleanest(ONE)
        forget()
        assert store.cleanest() is None
        assert store_in(tmp_path).cleanest() is None


def test_it_goes_aside_with_the_learning_it_is_from(tmp_path: Path) -> None:
    store = store_in(tmp_path)
    store.save_cleanest(ONE)
    store.checkpoint_path.write_bytes(b"learnt")
    aside = store.put_aside()
    assert store.cleanest() is None
    kept = json.loads((aside / store.cleanest_path.name).read_text(encoding="utf-8"))
    assert kept["unhurt"] == 2
