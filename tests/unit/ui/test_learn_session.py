"""T-767: what the new window drives: choose a game, take over, learn, play. The game here is
made up (``line_game``), and so are its file and its value map."""

from __future__ import annotations

import hashlib
import json
import os
import time
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from line_game import LIVES, MAP, Line, X
from made_card import MadeCard

from ai_goblin_gamer.adapters.card_meter import CardLoad
from ai_goblin_gamer.core import (
    AdapterError,
    Button,
    GameId,
    InvalidValueError,
    StorageError,
)
from ai_goblin_gamer.storage.learning import RUNS_KEPT, CleanRun, CurvePoint, Run
from ai_goblin_gamer.ui.learn_session import (
    CARD_LEAST,
    CARD_SHARES,
    SOURCE_MAP,
    STUCK,
    LearnSession,
    SessionView,
    _row,
    stuck,
)

BODY = b"a made-up game file" * 20
FARM = {  # the memory is said to be free whatever this computer has (T-793)
    "rollout": 8,
    "checkpoint_seconds": 0.0,
    "max_steps": 5,
    "free_memory": lambda: 64 << 30,
}


class Timed(Line):
    """Its clock runs out every 800 frames, which costs a life: a try ends however good the
    lab has become at it (T-797)."""

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            super()._do_advance_frames(1)
            if self.frame % 800 == 0:
                self.ram[LIVES] = (self.ram[LIVES] - 1) % 256


class Maker:
    def __init__(self) -> None:
        self.shown: list[Line] = []
        self.copies: list[tuple[int, Line]] = []
        self.closed = 0
        self.fail = False
        self.kind: type[Line] = Timed  # was: Line

    def open_game(self, path: Path) -> Line:
        if self.fail:
            raise AdapterError("EmuHawk did not answer")
        game = self.kind()
        game.connect()
        game.ram[X] = 10
        self.shown.append(game)
        return game

    def make_copy(self, path: Path, index: int) -> Line:
        game = self.kind()
        game.connect()
        self.copies.append((index, game))
        return game

    def close_copies(self) -> None:
        self.closed += 1


def wait_for(what: Callable[[], bool], seconds: float = 120.0) -> None:
    end = time.monotonic() + seconds
    while not what():
        assert time.monotonic() < end, "waited too long"
        time.sleep(0.01)


@pytest.fixture
def game_file(tmp_path: Path) -> Path:
    path = tmp_path / "game.bin"
    path.write_bytes(BODY)
    return path


@pytest.fixture
def maps(tmp_path: Path) -> Path:
    folder = tmp_path / "maps"
    folder.mkdir()
    info = {name: {"address": spec.address, "type": spec.kind} for name, spec in MAP.values.items()}
    scenario = {"reward": {"variables": {"xscrollLo": {"reward": 1.0}}}, "done": {"variables": {}}}
    games = {hashlib.sha1(BODY).hexdigest(): {"data": {"info": info}, "scenario": scenario}}
    (folder / "test.json").write_text(json.dumps({"games": games}))
    return folder


@pytest.fixture
def maker() -> Maker:
    return Maker()


@pytest.fixture
def session(tmp_path: Path, maps: Path, maker: Maker) -> Iterator[LearnSession]:
    made = LearnSession(
        tmp_path / "data",
        maker.open_game,
        maker.make_copy,
        close_copies=maker.close_copies,
        maps_folder=maps,
        cpus=8,
        device="cpu",
        farm_settings=FARM,
        play_settings={"pace": 0.0},
    )
    yield made
    made.close()


def opened(session: LearnSession, game_file: Path) -> SessionView:
    session.choose_game(game_file)
    wait_for(lambda: not session.view().busy)
    return session.view()


def test_before_a_game_is_chosen_nothing_can_be_pressed(session: LearnSession) -> None:
    view = session.view()
    assert view.game == ""
    assert (view.can_take_over, view.can_learn, view.can_play) == (False, False, False)
    assert view.status == "Choose a game to begin."
    assert view.mode == "pc"


def test_choosing_a_game_opens_it_and_names_it_by_its_fingerprint(
    session: LearnSession, game_file: Path
) -> None:
    session.choose_game(game_file)
    assert session.view().busy or session.view().game
    view = opened(session, game_file)
    assert view.game == "TEST game 763a0001"
    assert view.can_take_over is True
    assert (view.can_learn, view.can_play, view.has_start) == (False, False, False)
    assert "Take over" in view.status


def test_what_it_knows_lists_the_maps_values_and_says_where_they_came_from(
    session: LearnSession, game_file: Path
) -> None:
    view = opened(session, game_file)
    assert [fact.title for fact in view.facts] == [
        "How far it has got",
        "Score",
        "Lives",
        "Level",
        "over",
    ]
    assert all(fact.source == SOURCE_MAP == "From a value map" for fact in view.facts)
    assert view.facts[2].detail == "lives, at 0x0020 in the game's memory"


def test_a_game_with_no_value_map_says_so_and_cannot_be_learnt(
    session: LearnSession, tmp_path: Path, maker: Maker
) -> None:
    other = tmp_path / "other.bin"
    other.write_bytes(b"another made-up game file")
    view = opened(session, other)
    assert view.game == "TEST game 763a0001"
    assert "no value map" in view.status
    session.take_over()
    assert session.view().can_learn is False
    assert "no value map" in session.view().status
    assert session.view().facts == ()


def test_an_emulator_that_does_not_open_is_said_and_nothing_changes(
    session: LearnSession, game_file: Path, maker: Maker
) -> None:
    maker.fail = True
    view = opened(session, game_file)
    assert view.game == ""
    assert "EmuHawk did not answer" in view.status


def test_take_over_saves_the_starting_point_and_unlocks_learn(
    session: LearnSession, game_file: Path, maker: Maker
) -> None:
    opened(session, game_file)
    session.take_over()
    view = session.view()
    assert view.has_start is True
    assert view.can_learn is True
    assert view.can_play is False  # nothing learnt yet
    assert "Learn" in view.status
    assert maker.shown[0].history.handed_over is True


def test_learn_starts_the_copies_for_the_way_of_working_and_pause_holds_them(
    session: LearnSession, game_file: Path, maker: Maker
) -> None:
    opened(session, game_file)
    session.take_over()
    session.learn()
    wait_for(lambda: session.view().frames > 0)
    view = session.view()
    assert (view.learning, view.paused, view.copies) == (True, False, 2)
    assert "2 hidden copies" in view.status
    session.pause()
    wait_for(lambda: session.view().paused)
    assert "Paused" in session.view().status
    session.resume()
    wait_for(lambda: not session.view().paused)
    session.set_mode("away")
    wait_for(lambda: session.view().copies == 6)
    assert session.view().mode == "away"
    session.set_mode("pc")
    wait_for(lambda: session.view().copies == 2)


def test_learning_fills_the_curve_and_unlocks_play(session: LearnSession, game_file: Path) -> None:
    opened(session, game_file)
    session.take_over()
    session.learn()
    wait_for(lambda: len(session.view().curve) >= 2)
    view = session.view()
    assert view.can_play is True
    assert view.seconds > 0
    # was: == "Clears level one in"; the headline now names the level it is working on (T-776)
    assert view.headline[0].startswith("Clears level ")
    assert view.headline[1].endswith("of 10 tries")
    assert view.picture is not None
    assert view.disk.startswith("Disk used: ")
    assert view.disk.endswith("of 5 GB · old runs are deleted automatically")


def test_play_runs_tries_in_the_shown_game_and_lists_them(
    session: LearnSession, game_file: Path, maker: Maker
) -> None:
    opened(session, game_file)
    session.take_over()
    session.learn()
    wait_for(lambda: session.view().can_play)
    session.try_new()  # was: session.play(), which now shows the best run (T-796)
    wait_for(lambda: len(session.view().runs) >= 5)
    assert session.view().playing is True
    assert "Playing" in session.view().status
    session.stop_play()
    wait_for(lambda: not session.view().playing)
    # was: waited for exactly 5, from when only the last 5 were kept. With 100 kept a
    # sixth try that ends before the stop is listed too, and the wait never ended (T-822).
    store = session._store
    assert store is not None
    kept = store.runs()
    assert 5 <= len(kept) <= RUNS_KEPT
    wait_for(lambda: len(session.view().runs) == len(kept))
    assert all(row.text.startswith("Run ") for row in session.view().runs)
    assert [row.run_id for row in session.view().runs] == [run_id for run_id, _ in kept]
    assert len(store.runs()) == len(kept)  # stopped: no more are added
    assert maker.shown[0].wrote is False


def test_a_run_can_be_watched_again_and_kept(
    session: LearnSession, game_file: Path, tmp_path: Path
) -> None:
    opened(session, game_file)
    session.take_over()
    session.learn()
    wait_for(lambda: session.view().can_play)
    session.try_new()  # was: session.play() (T-796)
    wait_for(lambda: len(session.view().runs) >= 1)
    session.stop_play()
    wait_for(lambda: not session.view().playing)
    run_id = session.view().runs[0].run_id
    session.watch(run_id)
    wait_for(lambda: "Watching" in session.view().status or not session.view().playing)
    wait_for(lambda: not session.view().playing)
    kept = session.keep(run_id, tmp_path / "mine")
    assert kept is not None
    assert kept.is_file()
    assert "Kept" in session.view().status
    assert session.keep("999999", tmp_path / "mine") is None
    assert "no run" in session.view().status


def test_closing_stops_everything_and_closes_the_copies(
    session: LearnSession, game_file: Path, maker: Maker
) -> None:
    opened(session, game_file)
    session.take_over()
    session.learn()
    wait_for(lambda: session.view().can_play)
    session.play()
    session.close()
    view = session.view()
    assert (view.learning, view.playing) == (False, False)
    assert maker.closed >= 1
    assert all(not game.is_connected for _, game in maker.copies)
    assert not maker.shown[0].is_connected


def test_what_was_learnt_is_there_again_next_time(
    tmp_path: Path, maps: Path, maker: Maker, game_file: Path
) -> None:
    def new() -> LearnSession:
        return LearnSession(
            tmp_path / "data",
            maker.open_game,
            maker.make_copy,
            maps_folder=maps,
            cpus=8,
            device="cpu",
            farm_settings=FARM,
        )

    first = new()
    opened(first, game_file)
    first.take_over()
    first.learn()
    wait_for(lambda: len(first.view().curve) >= 1)
    first.close()
    second = new()
    view = opened(second, game_file)
    assert view.has_start is True
    assert (view.can_learn, view.can_play) == (True, True)
    assert view.frames > 0
    assert len(view.curve) >= 1
    assert "Play" in view.status
    second.close()


def test_pressing_things_out_of_turn_changes_nothing(
    session: LearnSession, game_file: Path
) -> None:
    session.take_over()
    session.learn()
    session.play()
    session.pause()
    session.watch("000001")
    assert session.view().status == "Choose a game to begin."
    opened(session, game_file)
    session.learn()
    session.play()
    view = session.view()
    assert (view.learning, view.playing) == (False, False)
    with pytest.raises(ValueError, match="way of working"):
        session.set_mode("asleep")


# --- a starting point where nothing can be done (T-768) -------------------------------------


class Frozen(Line):
    """A game handed over on a pause or a menu: nothing pressed does anything."""

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        super()._do_set_buttons(frozenset())


def points(*progress: float) -> list[CurvePoint]:
    return [CurvePoint(1000 * (i + 1), 10.0 * (i + 1), far, 0.0) for i, far in enumerate(progress)]


def test_three_checks_in_a_row_with_nothing_gained_is_stuck() -> None:
    assert stuck(tuple(points(0.0, 0.0, 0.0)))
    assert stuck(points(40.0, 0.0, 0.0, 0.0))
    assert not stuck(points(0.0, 0.0))  # too soon to say
    assert not stuck(points(0.0, 0.0, 0.5))
    assert not stuck(points(0.0, 3.0, 0.0))
    assert not stuck([])


def test_learning_from_a_frozen_moment_says_so(tmp_path: Path, maps: Path, game_file: Path) -> None:
    maker = Maker()
    maker.kind = Frozen
    session = LearnSession(
        tmp_path / "data",
        maker.open_game,
        maker.make_copy,
        close_copies=maker.close_copies,
        maps_folder=maps,
        cpus=8,
        device="cpu",
        farm_settings=FARM,
    )
    try:
        opened(session, game_file)
        session.take_over()
        session.learn()
        wait_for(lambda: len(session.view().curve) >= 3)
        status = session.view().status
        assert status.endswith(STUCK), status
        assert "hidden copies of the game are practising." in status
        assert STUCK == (
            "No try has got anywhere yet. If the game was paused or on a menu when you took "
            "over, choose the game again and take over where the player can move."
        )
    finally:
        session.close()


def test_learning_that_gets_somewhere_does_not_say_stuck(
    session: LearnSession, game_file: Path
) -> None:
    opened(session, game_file)
    session.take_over()
    session.learn()
    wait_for(lambda: len(session.view().curve) >= 3 and not stuck(session.view().curve))
    for _ in range(20):  # the words and the curve are of the same moment
        view = session.view()
        assert view.status.endswith(STUCK) == stuck(view.curve), view.status


# --- found by the review of stage 1 (T-768) -------------------------------------------------


def test_a_copy_let_go_of_while_learning_is_closed(
    tmp_path: Path, maps: Path, game_file: Path
) -> None:
    maker = Maker()
    closed: list[int] = []
    session = LearnSession(
        tmp_path / "data",
        maker.open_game,
        maker.make_copy,
        close_copies=maker.close_copies,
        close_copy=closed.append,
        maps_folder=maps,
        cpus=8,
        device="cpu",
        farm_settings=FARM,
    )
    try:
        opened(session, game_file)
        session.take_over()
        session.set_mode("away")  # 6 copies on 8 processors
        session.learn()
        wait_for(lambda: session.view().copies == 6)
        session.set_mode("pc")  # 2 copies
        wait_for(lambda: session.view().copies == 2)
        assert sorted(closed) == [2, 3, 4, 5]
    finally:
        session.close()


def test_play_that_breaks_in_a_way_nobody_foresaw_says_so(
    session: LearnSession, game_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai_goblin_gamer.player import live_play  # noqa: PLC0415

    def broken(self: object, should_stop: object) -> None:
        raise KeyError("score")

    opened(session, game_file)
    session.take_over()
    session.learn()
    wait_for(lambda: session.view().can_play)
    session.pause()
    monkeypatch.setattr(live_play.LivePlayer, "play", broken)
    session.try_new()  # was: session.play(), which shows the best run (T-796)
    wait_for(lambda: not session.view().playing and "Play stopped" in session.view().status)
    assert session.view().status == "Play stopped: KeyError: 'score'"


def test_play_says_what_to_do_when_emuhawk_has_let_go(
    session: LearnSession, game_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A movie that the user plays in the shown EmuHawk ends the app's link to it (T-858)."""
    from ai_goblin_gamer.player import live_play  # noqa: PLC0415

    def lost(self: object, should_stop: object) -> None:
        adapter = session._adapter
        assert adapter is not None
        monkeypatch.setattr(type(adapter), "link_lost", True)
        raise AdapterError("the link to EmuHawk was lost")

    opened(session, game_file)
    session.take_over()
    session.learn()
    wait_for(lambda: session.view().can_play)
    session.pause()
    monkeypatch.setattr(live_play.LivePlayer, "play", lost)
    session.try_new()
    wait_for(lambda: not session.view().playing and "Play stopped" in session.view().status)
    assert "lost. Choose the game again" in session.view().status


# --- T-776: the headline moves on level by level ------------------------------------------

from ai_goblin_gamer.ui.learn_session import level_headline  # noqa: E402


@pytest.mark.parametrize(
    ("by_level", "cleared", "said"),
    [
        ((0.9,), 0.9, ("Clears level 1 in", "9 of 10 tries")),
        ((1.0, 0.6), 1.0, ("Clears level 2 in", "6 of 10 tries")),
        ((1.0,), 1.0, ("Clears level 2 in", "0 of 10 tries")),
        ((0.96, 0.94), 0.96, ("Clears level 2 in", "9 of 10 tries")),
        ((), 0.0, ("Clears level 1 in", "0 of 10 tries")),
        ((), 0.7, ("Clears level 1 in", "7 of 10 tries")),  # a point from before T-776
    ],
)
def test_the_headline_names_the_first_level_not_cleared_ten_times_in_ten(
    by_level: tuple[float, ...], cleared: float, said: tuple[str, str]
) -> None:
    point = CurvePoint(100, 2.0, 5.0, cleared, by_level=by_level)
    assert level_headline(point) == said


def reading(*by_level: float) -> CurvePoint:
    return CurvePoint(100, 2.0, 5.0, by_level[0], by_level=by_level)


def test_once_a_level_is_reached_the_headline_stays_on_it() -> None:
    """The user (20 December 2026), seeing it go back from level 2 to level 1 at 9 of 10:
    "yes please or all i'll ever see is Level one"."""
    # was: one point was enough to move on (T-801: ten together are)
    mastered, wobble = [reading(1.0, 0.1)] * 10, [reading(0.9, 0.2)] * 10
    assert level_headline(wobble[-1], wobble) == ("Clears level 1 in", "9 of 10 tries")
    kept = [*mastered, *wobble]
    assert level_headline(kept[-1], kept) == ("Clears level 2 in", "2 of 10 tries")
    beyond = [*[reading(1.0, 1.0)] * 10, *wobble]
    assert level_headline(beyond[-1], beyond) == ("Clears level 3 in", "0 of 10 tries")


def test_one_lucky_reading_does_not_move_the_headline_on() -> None:
    # T-801: a point can stand on a single whole try. The user's window said "level 7" for a
    # night because of one, while level 5 was cleared in 2 tries of 10.
    usual, lucky = reading(1.0, 1.0, 0.2), reading(1.0, 1.0, 1.0, 1.0, 1.0)
    curve = [*[usual] * 9, lucky, *[usual] * 10]
    assert level_headline(curve[-1], curve) == ("Clears level 3 in", "2 of 10 tries")
    started = [reading(1.0, 1.0, 1.0), reading(0.0)]  # nor at the start of a new game
    assert level_headline(started[-1], started) == ("Clears level 1 in", "5 of 10 tries")


def test_the_headlines_share_is_of_the_last_ten_readings_together() -> None:
    curve = [*[reading(0.0)] * 5, *[reading(0.2), reading(0.8)] * 5]
    assert level_headline(curve[-1], curve) == ("Clears level 1 in", "5 of 10 tries")


def test_play_shows_the_best_run_once_and_says_how_far_it_got(
    session: LearnSession, game_file: Path, maker: Maker
) -> None:
    # T-796, the user: "when i click play what it has learnt can it play only it's best run?"
    opened(session, game_file)
    session.take_over()
    store = session._store
    assert store is not None
    store.checkpoint_path.touch()  # something is learnt; showing a run does not read it
    # right for 3 moves (8 a move, from 10), then a life lost
    store.save_run(Run((0, 4, 4, 4, 2), 4, 24.0, 0, True))
    store.save_run(Run((0, 4, 2), 4, 8.0, 0, True))
    assert session.view().best == "Its best run got 24."
    session.play()
    wait_for(lambda: not session.view().playing)
    game = maker.shown[0]
    assert (game.ram[X], game.ram[LIVES]) == (34, 2)
    assert len(session.view().runs) == 2  # a run shown again is not a new one
    assert game.wrote is False


def test_the_best_run_comes_from_practice_too(
    session: LearnSession, game_file: Path, maker: Maker
) -> None:
    opened(session, game_file)
    session.take_over()
    assert session.view().best == ""
    session.learn()
    wait_for(lambda: session.view().best != "" and session.view().can_play)
    session.pause()
    wait_for(lambda: session.view().paused)
    game = maker.shown[0]
    before = game.frame
    session.play()
    wait_for(lambda: not session.view().playing)
    assert game.frame != before  # it was played in the shown game,
    assert session.view().runs == ()  # and is not a new run


def test_a_starting_point_that_cannot_be_saved_keeps_the_best_run(
    session: LearnSession, game_file: Path, maker: Maker, monkeypatch: pytest.MonkeyPatch
) -> None:
    # T-796 review: the best run belongs to the starting point that is on disk.
    opened(session, game_file)
    session.take_over()
    store = session._store
    assert store is not None
    store.save_run(Run((0, 4, 2), 4, 8.0, 0, True))
    clean = CleanRun(Run((0, 4), 4, 6.0, 0, False), 1, 1, 0.0)
    store.save_cleanest(clean)

    def full(self: Line, path: Path) -> None:
        raise AdapterError("the disk is full")

    monkeypatch.setattr(Line, "_do_save_state_file", full)
    session.take_over()
    assert "could not be saved" in session.view().status
    assert store.best() == Run((0, 4, 2), 4, 8.0, 0, True)
    assert store.cleanest() == clean
    assert not (store.root / "start-1").exists()  # it is the starting point still


@pytest.mark.parametrize("writes", [None, b"half of"])
def test_a_save_that_fails_silently_or_half_way_harms_nothing(
    session: LearnSession,
    game_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    writes: bytes | None,
) -> None:
    opened(session, game_file)
    session.take_over()
    store = session._store
    assert store is not None
    best = Run((0, 4, 2), 4, 8.0, 0, True)
    store.save_best(best)
    was = store.start_path.read_bytes()

    def save(self: Line, path: Path) -> None:
        if writes is not None:
            path.write_bytes(writes)
            raise AdapterError("the link was lost")
        if not path.is_file():  # as EmuHawk's adapter looks whether one was written
            raise AdapterError("EmuHawk did not write the state file")

    monkeypatch.setattr(Line, "_do_save_state_file", save)
    session.take_over()
    assert "could not be saved" in session.view().status
    assert store.start_path.read_bytes() == was
    assert store.best() == best
    assert not (store.root / "start-1").exists()
    assert not list(store.root.glob("new*"))


def test_another_starting_point_keeps_the_one_before_and_its_best_runs(
    session: LearnSession, game_file: Path
) -> None:
    opened(session, game_file)
    session.take_over()
    store = session._store
    assert store is not None
    was = store.start_path.read_bytes()
    store.save_best(Run((0, 4, 2), 4, 8.0, 0, True))
    game = session._adapter
    assert isinstance(game, Line)
    game.ram[X] = 99
    session.take_over()
    assert store.start_path.read_bytes() != was
    assert store.best() is None
    assert (store.root / "start-1" / "start.State").read_bytes() == was
    assert (store.root / "start-1" / "best.json").is_file()
    assert "start-1" in session.view().status


def test_learning_begins_afresh_from_another_starting_point(
    session: LearnSession, game_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A farm that had stopped holds ways, a search and a cleanest run from the one before."""
    opened(session, game_file)
    session.take_over()
    session.learn()
    wait_for(lambda: session.view().can_play)
    old = session._farm
    assert old is not None
    old.stop()
    monkeypatch.setattr(session, "_learning", lambda: False)
    session.take_over()
    assert session._farm is None
    monkeypatch.undo()
    session.learn()
    assert session._farm is not None
    assert session._farm is not old


def test_the_best_and_the_cleanest_run_are_saved_as_movies(
    session: LearnSession, game_file: Path, tmp_path: Path
) -> None:
    to = tmp_path / "mine.bk2"
    session.save_movie("best", to)  # no game is open
    assert session.movie_name("best") == "game - best run.bk2"
    opened(session, game_file)
    assert session.movie_name("cleanest") == f"{game_file.stem} - cleanest run.bk2"
    session.take_over()
    session.save_movie("best", to)
    assert "no best run" in session.view().status
    store = session._store
    assert store is not None
    store.save_best(Run((0, 1, 2), 4, 8.0, 0, True))
    store.save_cleanest(CleanRun(Run((1, 1), 4, 6.0, 0, False), 1, 1, 0.0))
    session.save_movie("best", to)  # this made-up game's file is not EmuHawk's
    assert "could not be saved" in session.view().status
    assert not to.exists()
    with zipfile.ZipFile(store.start_path, "w") as start:
        start.writestr("BizVersion.txt", "Version 2.11.1")
        start.writestr("Core.bin", b"state")
    session._core = lambda system: f"an engine for {system}"
    for which, steps in (("best", 3), ("cleanest", 2)):
        session.save_movie(which, to)
        assert "mine.bk2" in session.view().status
        with zipfile.ZipFile(to) as movie:
            lines = movie.read("Input Log.txt").decode().splitlines()
            assert len(lines) == 3 + 4 * steps
            assert b"Core an engine for" in movie.read("Header.txt")
    store.replace_cleanest(CleanRun(Run((99,), 4, 6.0, 0, False), 1, 1, 0.0))
    session.save_movie("cleanest", to)
    assert "could not be saved" in session.view().status


def test_the_best_run_is_forgotten_before_a_new_starting_point_is_saved(
    session: LearnSession, game_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened(session, game_file)
    session.take_over()
    store = session._store
    assert store is not None
    was = store.start_path.read_bytes()

    def busy() -> None:
        raise StorageError("the best run can't be saved: in use")

    monkeypatch.setattr(store, "forget_best", busy)
    game = session._adapter
    assert isinstance(game, Line)
    game.ram[X] = 99
    session.take_over()
    assert "could not be saved" in session.view().status
    assert store.start_path.read_bytes() == was


def test_with_no_best_run_yet_play_makes_a_try(
    session: LearnSession, game_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened(session, game_file)
    session.take_over()
    assert session._store is not None
    monkeypatch.setattr(session._store, "best", lambda: None)
    session.learn()
    wait_for(lambda: session._store is not None and session._store.checkpoint_path.is_file())
    session.play()
    wait_for(lambda: len(session.view().runs) >= 1)
    session.stop_play()
    wait_for(lambda: not session.view().playing)


def test_a_new_starting_point_forgets_the_best_run(session: LearnSession, game_file: Path) -> None:
    opened(session, game_file)
    session.take_over()
    assert session._store is not None
    session._store.save_run(Run((0, 4, 2), 4, 8.0, 0, True))
    assert session.view().best
    session.take_over()
    assert session.view().best == ""


@pytest.mark.parametrize(
    ("levels", "text"),
    [
        (0, "Run 7: got 1,234, lost a life"),
        (1, "Run 7: got 1,234, cleared a level, lost a life"),
        (4, "Run 7: got 1,234, cleared 4 levels, lost a life"),  # was: "cleared a level"
    ],
)
def test_a_run_says_how_many_levels_it_cleared(levels: int, text: str) -> None:
    assert _row("000007", Run((1,), 4, 1234.0, levels, True)).text == text


def test_a_learning_file_that_is_busy_is_still_something_to_play(
    session: LearnSession, game_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # T-797: a file being replaced at that moment must not make the button do nothing.
    opened(session, game_file)
    session.take_over()
    store = session._store
    assert store is not None
    store.checkpoint_path.write_bytes(b"x")
    real = os.stat

    def busy(path: Any, *args: Any, **options: Any) -> os.stat_result:
        if str(path).endswith("learning.pt"):
            raise PermissionError("in use")
        return real(path, *args, **options)

    monkeypatch.setattr(os, "stat", busy)
    assert session._can_play() is True


# --- the graphics card's help (T-845) -------------------------------------------------------


def test_practice_is_given_the_card_with_the_games_file(
    tmp_path: Path, maps: Path, maker: Maker, game_file: Path
) -> None:
    cards: list[MadeCard] = []

    def card() -> MadeCard:
        cards.append(MadeCard())
        return cards[-1]

    for given in (card, None):
        session = LearnSession(
            tmp_path / f"data{given is None}",
            maker.open_game,
            maker.make_copy,
            close_copies=maker.close_copies,
            maps_folder=maps,
            cpus=8,
            device="cpu",
            farm_settings=FARM,
            card=given,
        )
        opened(session, game_file)
        session.take_over()
        wait_for(lambda s=session: not s.view().busy)  # type: ignore[misc]
        farm = session._new_farm()
        if given is None:
            assert farm._make_scout is None
        else:
            assert farm._make_scout is not None
            assert not cards  # it is not started before a search can use it
            scout = farm._make_scout()
            assert (scout._game, scout._card) == (game_file, cards[0])
            scout.close()
        session.close()


# --- T-852, T-853: the cleanest run, and how much of the graphics card is used --------------------


class Meter:
    def __init__(self, load: CardLoad | None) -> None:
        self.load = load

    def read(self) -> CardLoad | None:
        return self.load


def with_card(tmp_path: Path, maps: Path, maker: Maker, load: CardLoad | None) -> LearnSession:
    return LearnSession(
        tmp_path / "data",
        maker.open_game,
        maker.make_copy,
        close_copies=maker.close_copies,
        maps_folder=maps,
        cpus=8,
        device="cpu",
        farm_settings=FARM,
        play_settings={"pace": 0.0},
        card=MadeCard,
        meter=Meter(load),  # type: ignore[arg-type]
    )


def test_the_share_of_the_card_goes_to_the_farm_at_once_for_each_way_of_working(
    tmp_path: Path, maps: Path, maker: Maker, game_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = with_card(tmp_path, maps, maker, CardLoad(63, 71))
    try:
        assert session.view().card_share == CARD_SHARES["pc"]
        session.set_card_share(30)
        opened(session, game_file)
        session.take_over()
        session.learn()
        farm = session._farm
        assert farm is not None
        assert farm._card_rest == pytest.approx(0.7)
        session.set_card_share(80)
        assert farm._card_rest == pytest.approx(0.2)
        assert farm._rest == 0.5  # the processor is another matter
        told: list[float] = []
        monkeypatch.setattr(farm, "set_card_rest", told.append)
        session.set_card_share(80)  # as it was: a drag says so many times
        assert told == []
        monkeypatch.undo()
        session.set_mode("away")
        assert (farm._card_rest, session.view().card_share) == (0.0, 100)
        session.set_card_share(60)
        session.set_card_share(40, "pc")
        assert farm._card_rest == pytest.approx(0.4)
        assert session.card_shares == {"pc": 40, "away": 60}
        session.set_mode("pc")
        assert farm._card_rest == pytest.approx(0.6)
    finally:
        session.close()


def test_the_share_stays_within_what_can_be(session: LearnSession) -> None:
    session.set_card_share(3)
    assert session.view().card_share == CARD_LEAST
    session.set_card_share(400)
    assert session.view().card_share == 100
    for wrong in (True, 0.5, "60"):
        with pytest.raises(InvalidValueError):
            session.set_card_share(wrong)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        session.set_card_share(50, "asleep")


def test_how_busy_the_card_is_is_shown_and_goes_to_the_log(
    tmp_path: Path, maps: Path, maker: Maker
) -> None:
    session = with_card(tmp_path, maps, maker, CardLoad(63, 71))
    assert session.view().card == CardLoad(63, 71)
    assert session.view().card_used
    session._game = GameId("SNES", "sha1", "00" * 20)  # its games can't go to the card
    assert not session.view().card_used
    session._game = None
    assert "The graphics card is 63% busy, at 71 °C." in session._pc_note()
    session.close()


def test_without_a_card_there_is_nothing_to_show(
    session: LearnSession, tmp_path: Path, maps: Path, maker: Maker
) -> None:
    assert (session.view().card, session.view().card_used) == (None, False)
    other = with_card(tmp_path, maps, maker, None)  # it may have one, but nobody knows yet
    assert (other.view().card, other.view().card_used) == (None, False)
    other.close()


def test_the_cleanest_run_is_shown_in_words_and_played(
    session: LearnSession, game_file: Path, maker: Maker
) -> None:
    opened(session, game_file)
    session.play_clean()  # there is none
    assert session.view().clean == ""
    session.take_over()
    session.learn()
    wait_for(lambda: session.view().can_play)
    store = session._store
    assert store is not None
    store.save_cleanest(CleanRun(Run((1, 2, 1), 4, 5.0, 1, False), 1, 1, 0.0))
    assert session.view().clean == "Cleanest run: first floor with no hits, got 5"
    store.save_cleanest(CleanRun(Run((1, 2, 1), 4, 5.0, 1, False), 3, 4, 0.2))  # hit on the fourth
    assert session.view().clean == "Cleanest run: first 3 floors with no hits"
    # T-857: scenes between the floors are none to the user
    store.save_cleanest(CleanRun(Run((1, 2, 1), 4, 5.0, 1, False), 4, 4, 0.0, 2))
    assert session.view().clean == "Cleanest run: first 2 floors with no hits, got 5"
    store.save_cleanest(CleanRun(Run((1, 2, 1), 4, 5.0, 1, False), 5, 5, 0.0, 0))
    assert session.view().clean == ""  # was "first 5 floors": it came through scenes alone
    further = Run((1, 2, 1), 4, 9000.0, 1, False, found=True)
    store.save_cleanest(CleanRun(further, 5, 5, 0.0, 3))  # a game that began again
    assert session.view().clean == "Cleanest run: first 3 floors with no hits, got 9,000 far"
    session.play_clean()
    wait_for(lambda: not session.view().playing)
    assert session._note == ""


def test_the_status_says_that_the_card_helps(
    tmp_path: Path, maps: Path, maker: Maker, game_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai_goblin_gamer.player.farm import Farm  # noqa: PLC0415

    session = with_card(tmp_path, maps, maker, None)
    try:
        opened(session, game_file)
        session.take_over()
        session.learn()
        wait_for(lambda: session.view().copies == 2)
        assert "graphics card" not in session.view().status
        monkeypatch.setattr(Farm, "card_plays", property(lambda _self: True))
        assert "practising, and your graphics card plays it too." in session.view().status
        assert session.view().card_used  # though it does not say how busy it is
    finally:
        session.close()
