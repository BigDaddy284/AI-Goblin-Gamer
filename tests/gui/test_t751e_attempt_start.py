"""T-751e: the Challenges tab's attempts start from the user's starting point, never a power-on.

Against the scripted side-scroller of ``tests/helpers/scroller_game.py`` (no game facts). The
test stands in for the user who hands the game over, and for the lab's demonstration that saved
that starting point (the window hears its result as it hears a real one).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from hand_over import bring_to_play
from PySide6.QtWidgets import QApplication
from qt_wait import WAIT_S, wait_until
from scroller_game import GAME, NO_DAMAGE, Gated, lab_notebook

from ai_goblin_gamer.adapters import StateHandle
from ai_goblin_gamer.challenges import USER_START, load_counted_runs
from ai_goblin_gamer.challenges.runs import GONE
from ai_goblin_gamer.cheats import CheatEngine
from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.player.demonstration import Demonstration, DemoSettings
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.ui.attempt_view import NOT_YET, AttemptJob
from ai_goblin_gamer.ui.main_window import NEED_CHALLENGE, NEED_START, MainWindow
from ai_goblin_gamer.ui.runs_view import details
from practice_adapter import PracticeAdapter


class Recorded(Gated):
    """The gated scroller, recording every state loaded and every power-on asked for."""

    def __init__(self) -> None:
        super().__init__()
        self.loaded: list[str] = []
        self.powered = 0

    def _do_load_state(self, handle: StateHandle) -> None:
        self.loaded.append(handle.id)
        super()._do_load_state(handle)

    def _do_power_on(self) -> None:
        self.powered += 1
        super()._do_power_on()


@pytest.fixture
def game() -> Recorded:
    return Recorded()  # connected by the window


@pytest.fixture
def window(qapp: QApplication, game: Recorded) -> Iterator[MainWindow]:
    win = MainWindow(adapter_factory=lambda: game)
    win.worker.update_ms = 0
    win.show()
    yield win
    if win.worker.busy:
        game.go.set()
        win.worker.wait(WAIT_S)
    win.close()


def connected_with_a_challenge(window: MainWindow, game: Recorded) -> None:
    """Connect, learn, and set a challenge (a level, no cheats): everything but a start."""
    window.game_view.connect_emulator()
    window.show_notebook(lab_notebook(game))
    window.challenge_builder.set_button.click()


def demonstrated(window: MainWindow, game: Recorded, *, saved: bool = True) -> StateHandle:
    """The user hands the game over at its power-on; the lab's demonstration saved that
    starting point (``saved``) or none, and the window hears its result."""
    game.power_on()
    game.take_over()
    start = game.save_state()
    heard = window.lab_view.on_result
    assert heard is not None
    heard(Demonstration((), start=start if saved else None))
    return start


def start_offered(window: MainWindow) -> bool:
    return window.attempt_view.start_button.isEnabled() and window.attempt_view.job is not None


# --- AC 4: when "Start attempt" is offered ------------------------------------------------------


def test_ac4_no_demonstration_yet_no_start_attempt(window: MainWindow, game: Recorded) -> None:
    window.game_view.connect_emulator()
    window.show_notebook(lab_notebook(game))
    view = window.attempt_view
    assert view.ready_label.text() == NOT_YET + NEED_CHALLENGE  # the challenge is asked first
    window.challenge_builder.set_button.click()
    assert NEED_START == "hand the game over first (Game tab: Take over from here)"
    assert view.ready_label.text() == NOT_YET + NEED_START
    assert not start_offered(window)
    assert window.start is None


def test_ac4_a_demonstration_that_saved_no_starting_point_offers_none(
    window: MainWindow, game: Recorded
) -> None:
    connected_with_a_challenge(window, game)
    demonstrated(window, game, saved=False)
    assert window.attempt_view.ready_label.text() == NOT_YET + NEED_START
    assert not start_offered(window)


def test_ac4_after_a_demonstration_the_attempt_starts_from_its_starting_point(
    qapp: QApplication, window: MainWindow, game: Recorded, tmp_path: Path
) -> None:
    connected_with_a_challenge(window, game)
    start = demonstrated(window, game)
    assert window.start == start
    assert start_offered(window)
    assert window.attempt_view.ready_label.text() == ""
    job = window.attempt_view.job
    assert job is not None
    assert job.start == start
    powered, loaded = game.powered, len(game.loaded)
    with GameStore(tmp_path, GAME) as store:
        window.attach_store(store)
        assert window.attempt_view.start_button.isEnabled()
        window.attempt_view.start_button.click()
        wait_until(qapp, lambda: not window.attempt_view.busy)
        assert window.attempt_view.report is not None
        assert game.powered == powered  # no power-on asked for
        assert game.loaded[loaded] == start.id  # the attempt began by loading the start
        kept = load_counted_runs(store)
        assert kept
        assert all(run.start == start.id for run in kept.values())
        assert all(run.origin == USER_START for run in kept.values())
        words = f"your starting point (save state {start.id})"
        # AC 2: the Runs list and a run's details say so, word for word
        rows = window.runs_view.rows()
        assert rows
        assert all(row[-1] == words for row in rows)
        first = next(iter(kept.values()))
        assert any(line.startswith(f"Started from {words} at frame ") for line in details(first))
        window.runs_view.choose("000001")
        assert any(
            line.startswith(f"Started from {words} at frame ")
            for line in window.runs_view.detail_lines()
        )
        window.attach_store(None)


def test_ac4_a_new_connection_forgets_the_starting_point(
    window: MainWindow, game: Recorded
) -> None:
    connected_with_a_challenge(window, game)
    demonstrated(window, game)
    assert start_offered(window)
    window.game_view.disconnect_emulator()
    assert window.start is None
    connected_with_a_challenge(window, game)  # the same game, connected again
    assert window.start is None
    assert window.attempt_view.ready_label.text() == NOT_YET + NEED_START
    assert not start_offered(window)


def test_ac4_a_result_heard_after_the_link_went_keeps_no_starting_point(
    window: MainWindow, game: Recorded
) -> None:
    connected_with_a_challenge(window, game)
    game.power_on()
    game.take_over()
    start = game.save_state()
    window.game_view.disconnect_emulator()
    heard = window.lab_view.on_result
    assert heard is not None
    heard(Demonstration((), start=start))
    assert window.start is None


# --- AC 3: the Runs tab, when a run's starting point is gone --------------------------------------


def test_ac3_a_run_whose_starting_point_is_gone_says_so_and_the_tab_stays_usable(
    qapp: QApplication, game: Recorded, tmp_path: Path
) -> None:
    window = MainWindow(adapter_factory=lambda: game, store_folder=tmp_path)  # kept per game
    window.worker.update_ms = 0
    window.show()
    try:
        connected_with_a_challenge(window, game)
        demonstrated(window, game)
        window.attempt_view.start_button.click()
        wait_until(qapp, lambda: not window.attempt_view.busy)
        window.game_view.disconnect_emulator()  # EmuHawk closed: the starting point is gone
        connected_with_a_challenge(window, game)
        assert window.store is not None
        kept = load_counted_runs(window.store)
        assert kept
        runs = window.runs_view
        runs.choose("000001")
        assert runs.replay_button.isEnabled()
        powered, loaded, frame = game.powered, len(game.loaded), game.frame
        assert runs.replay()
        wait_until(qapp, lambda: not runs.busy)
        assert runs.status_label.text() == f"Couldn't finish the replay: InvalidValueError: {GONE}"
        assert runs.result_label.text() == ""
        assert runs.frames == 0
        assert (game.powered, len(game.loaded), game.frame) == (powered, loaded, frame)
        assert runs.replay_button.isEnabled()  # usable: it can be asked again, and says so again
        assert runs.replay()
        wait_until(qapp, lambda: not runs.busy)
        assert runs.status_label.text() == f"Couldn't finish the replay: InvalidValueError: {GONE}"
        assert load_counted_runs(window.store) == kept  # nothing kept was changed
    finally:
        window.close()


# --- check round 1 (AC 4, C12; C20): a real demonstration in the window; the job's start ----------

SHORT = DemoSettings(
    explore_frames=60,
    limit_frames=20,
    reach_frames=60,
    attempt_frames=60,
    tries=1,
    practise_frames=200,
    reach_most=60,
    setback_rounds=(1_000,),
)


def test_ac4_after_a_real_demonstration_start_attempt_is_offered_from_its_starting_point(
    qapp: QApplication,
) -> None:
    game = PracticeAdapter(7)
    window = MainWindow(adapter_factory=lambda: game, demo_settings=SHORT)
    window.show()
    try:
        window.game_view.connect_emulator()
        bring_to_play(game)  # the test stands in for the user (T-751b's helper)
        assert window.lab_view.start()  # the window's own "Take over from here"
        wait_until(qapp, lambda: not window.lab_view.busy, 600.0)
        result = window.lab_view.result
        assert result is not None
        assert result.start is not None
        assert game.state_history(result.start).origin == USER_START
        assert window.start == result.start
        # "finish a level", chosen though the lab hasn't seen one end yet (it can't be judged
        # yet; what is offered here is the start)
        window.challenge_builder.finish.setCurrentIndex(0)
        window.challenge_builder.set_button.click()
        assert window.attempt_view.ready_label.text() == ""
        assert start_offered(window)
        job = window.attempt_view.job
        assert job is not None
        assert job.start == result.start
    finally:
        window.close()


@pytest.mark.parametrize("start", ["s1", 3, object()])
def test_c20_an_attempt_jobs_start_must_be_a_save_state(start: object) -> None:
    game = Recorded()
    game.connect()
    book = lab_notebook(game)
    with pytest.raises(InvalidValueError, match="expected a StateHandle or None"):
        AttemptJob(game, CheatEngine(game), book, NO_DAMAGE, start=start)  # type: ignore[arg-type]
