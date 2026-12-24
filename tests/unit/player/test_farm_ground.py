"""T-802: the copies of a farm add to one finder of the game's ground, and what they find is
written in the log, marked as found by the lab. The game is made up (``room_game``)."""

from __future__ import annotations

import itertools
import logging
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from line_game import MAP, Line
from room_game import MIRROR, ROOM_MAP, VIEW_X, VIEW_Y, Rooms

import ai_goblin_gamer.player.farm as farm_module
from ai_goblin_gamer.core import GameId
from ai_goblin_gamer.player.farm import Farm
from ai_goblin_gamer.player.practice_env import PracticeEnv
from ai_goblin_gamer.storage.learning import LearningStore
from ai_goblin_gamer.understanding.value_maps import ValueMap

GAME = GameId("TEST", "crc32", "802a0001")
GB = 1 << 30
FOUND = "Found by the lab"

_MADE: list[Farm] = []


@pytest.fixture(autouse=True)
def _every_farm_is_stopped() -> Iterator[None]:
    """A test that fails half way must not leave its farm running."""
    yield
    while _MADE:
        _MADE.pop().stop()


def wait_for(what: Callable[[], bool], seconds: float = 300.0) -> None:
    end = time.monotonic() + seconds
    while not what():
        assert time.monotonic() < end, "waited too long"
        time.sleep(0.01)


def a_room() -> Rooms:
    game = Rooms()
    game.connect()
    return game


def a_line() -> Line:
    game = Line()
    game.connect()
    return game


def farm_of(tmp_path: Path, make: Callable[[], Rooms | Line], a_map: ValueMap = ROOM_MAP) -> Farm:
    store = LearningStore(tmp_path, GAME)
    first = make()
    first.take_over()
    first.save_state_file(store.start_path)
    farm = Farm(
        lambda index: make(),
        3,
        store,
        a_map,
        rollout=32,
        checkpoint_seconds=0.0,
        max_steps=200,
        free_memory=lambda: 64 * GB,
    )
    _MADE.append(farm)
    return farm


def found_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if FOUND in r.getMessage()]


def test_before_anything_is_found_the_farm_says_nothing_is(tmp_path: Path) -> None:
    farm = farm_of(tmp_path, a_room)
    assert farm.ground == (None, None)
    assert farm.finder is None  # no copy has been opened yet


def test_every_copy_of_a_farm_adds_to_one_finder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    made: list[PracticeEnv] = []

    class Seen(PracticeEnv):
        def __init__(self, *args: object, **settings: object) -> None:
            super().__init__(*args, **settings)  # type: ignore[arg-type]
            made.append(self)

    monkeypatch.setattr(farm_module, "PracticeEnv", Seen)
    farm = farm_of(tmp_path, a_room)
    farm.start()
    wait_for(lambda: farm.updates >= 1)
    farm.stop()
    assert len(made) == 3
    assert made[0].finder is not None
    assert all(env.finder is made[0].finder for env in made)
    assert farm.finder is made[0].finder  # and Play can be handed it (T-805)


def test_what_the_copies_find_is_said_by_the_farm_and_written_in_the_log(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer.player.farm")
    farm = farm_of(tmp_path, a_room)
    farm.start()
    wait_for(lambda: None not in farm.ground)
    wait_for(lambda: len(found_lines(caplog)) >= 2)
    updates = farm.updates
    wait_for(lambda: farm.updates >= updates + 3)
    farm.stop()
    along, up_down = farm.ground
    assert along is not None
    assert up_down is not None
    # the made-up room counts its view from side to side twice over: forwards and backwards
    assert along.address in (VIEW_X, MIRROR)
    assert up_down.address == VIEW_Y
    lines = found_lines(caplog)
    side = [line for line in lines if line.count("from side to side")]
    up = [line for line in lines if line.count("up and down")]
    assert len(side) + len(up) == len(lines)
    # the latest line of each way is what the farm says now, with what was seen
    assert f"memory 0x{along.address:04X} kept step with the picture on " in side[-1]
    assert f"memory 0x{up_down.address:04X} kept step with the picture on " in up[-1]
    # and how far practice goes by it (T-806; was: "Practice now pays for getting further
    # that way.", which a game whose own points pay in every try would make untrue)
    assert all("as far as the game's own points tell it little." in line for line in lines)
    # and a line is written when what is found changes, never again for the same find
    for said in (side, up):
        named = [line.split(" kept step")[0] for line in said]
        assert all(one != next_one for one, next_one in itertools.pairwise(named))


def test_what_was_found_is_kept_when_practice_is_stopped_and_started_again(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer.player.farm")
    farm = farm_of(tmp_path, a_room)
    farm.start()
    wait_for(lambda: None not in farm.ground)
    farm.stop()
    found = farm.ground
    said = len(found_lines(caplog))
    farm.start()
    updates = farm.updates
    wait_for(lambda: farm.updates >= updates + 2)
    farm.stop()
    assert farm.ground == found
    assert len(found_lines(caplog)) == said


def test_a_game_whose_map_has_its_own_ground_has_none_found_for_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer.player.farm")
    farm = farm_of(tmp_path, a_line, MAP)
    farm.start()
    wait_for(lambda: farm.updates >= 3)
    farm.stop()
    assert farm.ground == (None, None)
    assert farm.finder is None
    assert found_lines(caplog) == []


def test_a_find_the_finder_lets_go_is_no_longer_said_by_the_farm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T-807, from the fresh review: the page went on listing a find practice no longer
    went by."""
    farm = farm_of(tmp_path, a_room)
    farm.start()
    wait_for(lambda: None not in farm.ground)
    farm.stop()
    assert farm.finder is not None
    monkeypatch.setattr(farm.finder, "counters", lambda: (None, None))
    updates = farm.updates
    farm.start()
    wait_for(lambda: farm.updates >= updates + 2)
    farm.stop()
    assert farm.ground == (None, None)
