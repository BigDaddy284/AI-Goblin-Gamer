"""T-802: what the lab finds of a game's ground by itself is listed with what it knows, marked
as found by the lab, beside the values that came from the map. The game is made up
(``room_game``), and so are its file and its value map."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from room_game import ROOM_MAP, VIEW_Y, Rooms

from ai_goblin_gamer.player import live_play
from ai_goblin_gamer.player.found import keep_foe, keep_ground
from ai_goblin_gamer.storage.learning import CurvePoint, Run
from ai_goblin_gamer.ui.learn_session import SOURCE_LAB, SOURCE_MAP, LearnSession
from ai_goblin_gamer.understanding.foe import FoeHealth
from ai_goblin_gamer.understanding.ground import GroundCount, GroundFinder

BODY = b"a made-up game with rooms" * 20
FARM = {
    "rollout": 32,
    "checkpoint_seconds": 0.0,
    "max_steps": 200,
    "free_memory": lambda: 64 << 30,
}


def a_room(path: Path, index: int = 0) -> Rooms:
    game = Rooms()
    game.connect()
    return game


def wait_for(what: Callable[[], bool], seconds: float = 600.0) -> None:
    end = time.monotonic() + seconds
    while not what():
        assert time.monotonic() < end, "waited too long"
        time.sleep(0.01)


@pytest.fixture
def session(tmp_path: Path) -> Iterator[LearnSession]:
    maps = tmp_path / "maps"
    maps.mkdir()
    info = {n: {"address": s.address, "type": s.kind} for n, s in ROOM_MAP.values.items()}
    scenario = {"reward": {"variables": {"score": {"reward": 1.0}}}, "done": {"variables": {}}}
    games = {hashlib.sha1(BODY).hexdigest(): {"data": {"info": info}, "scenario": scenario}}
    (maps / "test.json").write_text(json.dumps({"games": games}))
    made = LearnSession(
        tmp_path / "data",
        a_room,
        a_room,
        maps_folder=maps,
        cpus=8,
        device="cpu",
        farm_settings=FARM,
    )
    yield made
    made.close()


def test_ground_the_lab_finds_is_listed_as_found_by_the_lab(
    session: LearnSession, tmp_path: Path
) -> None:
    game_file = tmp_path / "game.bin"
    game_file.write_bytes(BODY)
    session.choose_game(game_file)
    wait_for(lambda: not session.view().busy)
    session.take_over()
    wait_for(lambda: session.view().can_learn)
    # before anything is found, only what the map says is listed
    assert [(fact.title, fact.source) for fact in session.view().facts] == [
        ("Score", SOURCE_MAP),
        ("Lives", SOURCE_MAP),
    ]
    session.learn()
    wait_for(lambda: len(session.view().facts) == 4)
    session.pause()
    facts = session.view().facts
    assert SOURCE_LAB == "Found by the lab"
    assert [(fact.title, fact.source) for fact in facts] == [
        ("Score", SOURCE_MAP),
        ("Lives", SOURCE_MAP),
        ("How far it has got, from side to side", SOURCE_LAB),
        ("How far it has got, up and down", SOURCE_LAB),
    ]
    # each comes with what was seen
    assert facts[2].detail.startswith("memory 0x00")
    assert " kept step with the picture on " in facts[2].detail
    assert facts[3].detail.startswith(f"memory 0x{VIEW_Y:04X} kept step with the picture on ")
    assert " moving steps and rested on " in facts[3].detail


def test_play_is_handed_the_finder_that_practice_added_to(
    session: LearnSession, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    handed: list[object] = []

    class Seen(live_play.LivePlayer):
        def __init__(self, *args: Any, **settings: Any) -> None:
            handed.append(settings.get("ground"))
            super().__init__(*args, **settings)

    monkeypatch.setattr(live_play, "LivePlayer", Seen)
    game_file = tmp_path / "game.bin"
    game_file.write_bytes(BODY)
    session.choose_game(game_file)
    wait_for(lambda: not session.view().busy)
    session.take_over()
    wait_for(lambda: session.view().can_learn)
    session.learn()
    wait_for(lambda: session.view().can_play)
    session.pause()
    session.try_new()
    wait_for(lambda: bool(handed))
    session.stop_play()
    wait_for(lambda: not session.view().playing)
    finder = handed[0]
    assert isinstance(finder, GroundFinder)
    assert finder.watched > 0  # the one the practice copies added to, not a new one


def test_the_window_goes_by_distance_once_the_ground_is_found(
    session: LearnSession, tmp_path: Path
) -> None:
    """T-810: practice pays for getting further, so that is what the average, the line and the
    best run say."""
    game_file = tmp_path / "game.bin"
    game_file.write_bytes(BODY)
    session.choose_game(game_file)
    wait_for(lambda: not session.view().busy)
    session.take_over()
    wait_for(lambda: session.view().can_learn)
    store = session._store
    assert store is not None
    store.append_curve(CurvePoint(100, 1.0, 900.0, 0.0))
    store.append_curve(CurvePoint(200, 2.0, 1100.0, 0.0))
    store.save_run(Run((1, 2), 4, 1100.0, 0, lost_life=True))
    view = session.view()
    assert view.headline == ("Gets on average", "1,100 points")
    assert view.best == "Its best run got 1,100."
    assert len(view.curve) == 2
    store.append_curve(CurvePoint(300, 3.0, 40.0, 0.0, found=True))
    store.append_curve(CurvePoint(400, 4.0, 60.0, 0.0, found=True))
    store.save_run(Run((3, 4), 4, 75.0, 0, lost_life=True, found=True))
    view = session.view()
    assert view.headline == ("Gets on average", "60 far")
    assert [point.progress for point in view.curve] == [40.0, 60.0]  # never two units in a line
    assert view.best == "Its best run got 75 far."
    assert [row.text for row in view.runs] == [
        "Run 2: got 75 far, lost a life",
        "Run 1: got 1,100, lost a life",
    ]


def test_what_was_found_before_is_listed_before_learn_is_pressed(
    session: LearnSession, tmp_path: Path
) -> None:
    game_file = tmp_path / "game.bin"
    game_file.write_bytes(BODY)
    session.choose_game(game_file)
    wait_for(lambda: not session.view().busy)
    assert session._store is not None
    keep_ground(session._store, (None, GroundCount(VIEW_Y, 1, 300, 299, 900, 900)))
    fact = session.view().facts[-1]
    assert (fact.title, fact.source) == ("How far it has got, up and down", SOURCE_LAB)
    assert fact.detail.startswith(f"memory 0x{VIEW_Y:04X} kept step with the picture on 299 of 300")


def test_a_bosss_health_found_by_the_lab_is_listed_with_its_evidence(
    session: LearnSession, tmp_path: Path
) -> None:
    game_file = tmp_path / "game.bin"
    game_file.write_bytes(BODY)
    session.choose_game(game_file)
    wait_for(lambda: not session.view().busy)
    assert session._store is not None
    before = session.view().facts
    foe = FoeHealth(0x31, 40, 12, 5, 4)
    keep_foe(session._store, foe)
    new = [fact for fact in session.view().facts if fact not in before]
    assert [(fact.title, fact.detail, fact.source) for fact in new] == [
        ("A boss's health", foe.evidence, SOURCE_LAB)
    ]


def test_while_practising_the_window_lists_what_practice_says(
    session: LearnSession, tmp_path: Path
) -> None:
    game_file = tmp_path / "game.bin"
    game_file.write_bytes(BODY)
    session.choose_game(game_file)
    wait_for(lambda: not session.view().busy)
    session.take_over()
    wait_for(lambda: session.view().can_learn)
    session.learn()
    wait_for(lambda: len(session.view().facts) == 4)
    assert session._store is not None
    session.pause()
    wait_for(lambda: session.view().paused)
    keep_ground(session._store, (None, None))  # the file says otherwise; practice is asked
    assert len(session.view().facts) == 4
