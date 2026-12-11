"""Attempting a challenge from the window (T-605b), on the scripted side-scroller."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from qt_wait import WAIT_S, wait_until
from scroller_game import (
    GAME,
    HEALTH,
    NO_DAMAGE,
    Gated,
    Scroller,
    connected,
    gated,
    lab_notebook,
)

from ai_goblin_gamer.challenges import Challenge, Finish, Rule, RuleKind, load_counted_runs
from ai_goblin_gamer.cheats import Cheat, CheatEngine, CheatKind, make_cheat
from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.player import AttemptSettings, PlayerSettings, attempt
from ai_goblin_gamer.player.demonstration import Demonstration
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.ui.attempt_view import (
    DONE_TEXT,
    NOT_COUNTED,
    NOT_YET,
    PLAYING_TEXT,
    PROVEN,
    STOPPED_TEXT,
    AttemptJob,
    AttemptView,
    headline,
)
from ai_goblin_gamer.ui.end_card import end_card
from ai_goblin_gamer.ui.main_window import (
    NEED_CHALLENGE,
    NEED_CONNECTION,
    NEED_ENGINE,
    NEED_NOTEBOOK,
    NEED_START,
    MainWindow,
)
from ai_goblin_gamer.ui.wording import Wording
from ai_goblin_gamer.understanding import Evidence, EvidenceKind, Role

pytestmark = pytest.mark.gui


SHALLOW = AttemptSettings(
    player=PlayerSettings(move_frames=4, depth=1, beam=1, pairs=False), tries=4, max_frames=900
)


@pytest.fixture
def view(qapp: QApplication) -> Iterator[AttemptView]:
    busy: list[bool] = []
    shown = AttemptView(on_busy=busy.append, update_ms=0)
    shown.busy_calls = busy  # type: ignore[attr-defined]
    shown.show()
    yield shown
    if shown.busy:
        shown.stop()
        shown.wait(WAIT_S)


def job_for(game: Scroller, challenge: Challenge = NO_DAMAGE, **kwargs: object) -> AttemptJob:
    notebook = lab_notebook(game)
    if isinstance(game, Gated):
        game.arm()
    return AttemptJob(game, CheatEngine(game), notebook, challenge, **kwargs)  # type: ignore[arg-type]


def finish(qapp: QApplication, view: AttemptView) -> None:
    wait_until(qapp, lambda: not view.busy)


# --- the attempt view on its own ------------------------------------------------------------


def test_a_proven_pass_is_shown_with_its_proof_as_attempt_gives_it(
    qapp: QApplication, view: AttemptView, tmp_path: Path
) -> None:
    game = connected()
    with GameStore(tmp_path / "window", GAME) as store:
        job = job_for(game, store=store)
        view.set_ready(job)
        assert view.ready_label.text() == ""
        assert view.start()
        assert view.busy
        assert view.status_label.text() == PLAYING_TEXT
        assert not view.start_button.isEnabled()
        assert view.stop_button.isEnabled()
        finish(qapp, view)
        stored = load_counted_runs(store)
    same = connected()
    direct = attempt(same, CheatEngine(same), lab_notebook(same), NO_DAMAGE)
    report = view.report
    assert report is not None
    assert [r.inputs for r in report.runs] == [r.inputs for r in direct.runs]
    assert [r.verdict for r in report.runs] == [r.verdict for r in direct.runs]
    assert report.lines == direct.lines
    wording = Wording(job.notebook)
    assert view.line_texts() == tuple(wording.plain(line) for line in direct.lines)
    run = direct.runs[-1]
    assert run.proven
    assert run.proof is not None
    assert view.verdict_lines() == (
        PROVEN,
        wording.plain(run.verdict.reason),
        f"Replay: {wording.plain(run.proof.reason)}",
    )
    assert "#2e7d32" in view.verdict_label.styleSheet()  # green
    assert view.end_card.isVisible()  # T-616c: the end card, for the proven pass
    assert view.end_card.card == end_card(run, job.notebook)
    assert view.end_card.title.text() == f"You have mastered {NO_DAMAGE.name}"
    assert len(stored) == len(report.runs)  # every attempt kept
    # Every real frame of the run and its replay was watched, and the screen was shown.
    assert view.frames == 2 * len(run.inputs)
    assert view.frames_label.text() == f"Frames played: {view.frames}"
    assert view.screen_label.pixmap() is not None
    assert not view.screen_label.pixmap().isNull()
    assert view.status_label.text() == DONE_TEXT
    assert view.start_button.isEnabled()
    assert not view.stop_button.isEnabled()
    assert view.busy_calls == [True, False]  # type: ignore[attr-defined]
    assert game.held == frozenset()


def test_it_plays_off_the_window_thread_and_lines_come_as_made(
    qapp: QApplication, view: AttemptView
) -> None:
    game = gated(at_power_on=2)  # hold at the start of the second attempt's run
    job = job_for(game, settings=SHALLOW)
    view.set_ready(job)
    view.start()
    assert game.held_up.wait(WAIT_S)  # the lab's thread is held; this one is free
    handled: list[bool] = []
    QTimer.singleShot(0, lambda: handled.append(True))
    wait_until(qapp, lambda: bool(handled) and view.lines.count() == 1)
    assert view.busy
    assert view.line_texts()[0].startswith("attempt 1 (looking 1 moves ahead, keeping 1): failed")
    assert view.frames > 0
    assert view.frames_label.text().startswith(f"Frames played: {view.frames} (game frame ")
    game.go.set()
    finish(qapp, view)
    assert threading.main_thread() not in game.threads
    assert len(game.threads) == 1  # one worker played every frame
    report = view.report
    assert report is not None
    assert report.proven is report.runs[-1]
    assert len(view.line_texts()) == len(report.runs) >= 2
    assert view.verdict_lines()[0] == PROVEN


def test_stop_part_way_keeps_nothing_of_the_unfinished_attempt(
    qapp: QApplication, view: AttemptView, tmp_path: Path
) -> None:
    game = gated(at_step=2000)
    with GameStore(tmp_path, GAME) as store:
        job = job_for(game, store=store)
        engine_listened: list[bool] = []
        job.engine.add_listener(engine_listened.append)
        view.set_ready(job)
        view.start()
        assert game.held_up.wait(WAIT_S)
        wait_until(qapp, lambda: view.frames > 0)
        view.stop()
        assert view.status_label.text() == "Stopping at the next frame."
        assert not view.stop_button.isEnabled()
        game.go.set()
        finish(qapp, view)
        assert load_counted_runs(store) == {}
    assert view.status_label.text() == STOPPED_TEXT
    assert view.report is None
    assert view.line_texts() == ()
    assert view.verdict_lines() == ()
    assert game.held == frozenset()  # no button left held
    assert game.write_log.records == ()  # and nothing written
    assert engine_listened == []
    assert view.busy_calls == [True, False]  # type: ignore[attr-defined]
    assert view.start_button.isEnabled()


def test_stop_before_the_first_frame(qapp: QApplication, view: AttemptView) -> None:
    game = gated(at_power_on=1)
    view.set_ready(job_for(game))
    view.start()
    assert game.held_up.wait(WAIT_S)
    view.stop()
    game.go.set()
    finish(qapp, view)
    assert view.status_label.text() == STOPPED_TEXT
    assert view.frames == 0
    assert view.line_texts() == ()


def test_stop_and_start_when_idle_do_nothing(view: AttemptView) -> None:
    view.stop()
    assert view.status_label.text() == ""
    assert not view.start()  # nothing ready
    assert view.wait(0)


def test_a_failed_and_a_cant_be_judged_verdict(qapp: QApplication, view: AttemptView) -> None:
    game = connected()
    game.doom = 40  # every future loses health from frame 40: the lab can't pass
    one_try = AttemptSettings(tries=1, max_frames=300)
    view.set_ready(job_for(game, settings=one_try))
    view.start()
    finish(qapp, view)
    report = view.report
    assert report is not None
    (run,) = report.runs
    assert headline(run) == "Failed"
    lines = view.verdict_lines()
    assert lines[0] == "Failed"
    assert lines[-1] == "No replay: only a pass is replayed to prove it."
    assert "#c62828" in view.verdict_label.styleSheet()
    assert not view.end_card.isVisible()  # no card for a failed run
    assert view.end_card.card is None

    lives = Challenge("no continues", Finish.LEVEL, (Rule(RuleKind.NO_CONTINUES),))
    view.set_ready(job_for(connected(), lives, settings=one_try))
    view.start()
    finish(qapp, view)
    assert view.verdict_lines()[0] == "Can't be judged"
    assert not view.end_card.isVisible()
    assert view.line_texts()[0].startswith("attempt 1")  # the earlier attempt's lines went


def test_a_pass_the_replay_does_not_agree_with_is_not_counted() -> None:
    game = connected()
    run = attempt(game, CheatEngine(game), lab_notebook(game), NO_DAMAGE).runs[-1]
    assert run.proof is not None
    unproven = replace(run, proof=replace(run.proof, holds=False))
    assert headline(unproven) == NOT_COUNTED
    assert headline(replace(run, proof=None)) == NOT_COUNTED


def test_an_error_is_shown_and_the_view_recovers(qapp: QApplication, view: AttemptView) -> None:
    game = gated()
    game.fail_at_step = 50
    job = job_for(game)
    view.set_ready(job)
    view.start()
    finish(qapp, view)
    assert view.status_label.text() == (
        "Couldn't finish the attempt: AdapterError: the emulator stopped answering"
    )
    assert view.report is None
    assert view.start_button.isEnabled()
    assert game.held == frozenset()
    game.fail_at_step = None
    view.start()  # and it can try again
    finish(qapp, view)
    assert view.verdict_lines()[0] == PROVEN
    assert view.end_card.isVisible()
    view.start()
    assert not view.end_card.isVisible()  # a new start hides the last card
    assert view.end_card.card is None
    finish(qapp, view)


def test_invalid_input_refused(qapp: QApplication, view: AttemptView) -> None:
    game = connected()
    notebook = lab_notebook(game)
    engine = CheatEngine(game)
    with pytest.raises(InvalidValueError):
        AttemptView(on_busy="yes")  # type: ignore[arg-type]
    for bad in (-1, 1.5, True):
        with pytest.raises(InvalidValueError):
            AttemptView(update_ms=bad)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        view.set_ready("job")  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        view.set_ready(None, " ")
    for args in (
        ("game", engine, notebook, NO_DAMAGE),
        (game, "engine", notebook, NO_DAMAGE),
        (game, engine, "notebook", NO_DAMAGE),
        (game, engine, notebook, "challenge"),
    ):
        with pytest.raises(InvalidValueError):
            AttemptJob(*args)
    with pytest.raises(InvalidValueError):
        AttemptJob(game, engine, notebook, NO_DAMAGE, store="store")  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        AttemptJob(game, engine, notebook, NO_DAMAGE, settings="deep")  # type: ignore[arg-type]
    view.set_ready(None, "connect first")
    assert view.ready_label.text() == NOT_YET + "connect first"
    assert not view.start_button.isEnabled()


# --- in the window --------------------------------------------------------------------------


@pytest.fixture
def scroller() -> Gated:
    return Gated()  # connected by the window


@pytest.fixture
def lab_window(qapp: QApplication, scroller: Gated) -> Iterator[MainWindow]:
    win = MainWindow(adapter_factory=lambda: scroller)
    win.attempt_view.update_ms = 0
    win.show()
    yield win
    if win.attempt_view.busy:
        scroller.go.set()
    win.close()


def handed_over(window: MainWindow, game: Gated) -> None:
    """T-751e: the user hands the game over and the lab's demonstration saved that starting
    point, which the window's attempts start from. The test stands in for the user as T-751b's
    helper does, but hands over at the moment of the power-on itself, where these tests'
    attempts started before T-751e (the way-in search would move the game on)."""
    game.power_on()  # the user's own reset, before the hand-over
    game.take_over()
    heard = window.lab_view.on_result  # what the window hears of a finished demonstration
    assert heard is not None
    heard(Demonstration((), start=game.save_state()))


def ready(window: MainWindow, game: Gated) -> CheatEngine:
    """Connect, learn, attach the cheats engine and set "no damage" through the form; then a
    demonstration's starting point (T-751e)."""
    window.game_view.connect_emulator()
    window.show_notebook(lab_notebook(game))
    engine = CheatEngine(game)
    window.attach_engine(engine)
    window.challenge_builder.rule_boxes[RuleKind.NO_DAMAGE].setChecked(True)
    window.challenge_builder.set_button.click()
    handed_over(window, game)
    game.arm()
    return engine


def test_start_is_offered_only_when_the_lab_is_ready(
    lab_window: MainWindow, scroller: Gated
) -> None:
    view = lab_window.attempt_view
    challenges = lab_window.tabs.widget(lab_window.tab_names().index("Challenges"))
    assert challenges is not None
    assert view in challenges.findChildren(AttemptView)
    assert lab_window.challenge_builder in challenges.children()
    assert view.ready_label.text() == NOT_YET + NEED_CONNECTION
    lab_window.game_view.connect_emulator()
    assert view.ready_label.text() == NOT_YET + NEED_NOTEBOOK
    connected_engine = lab_window.engine  # connecting attaches the connection's own (T-607b)
    assert connected_engine is not None
    assert connected_engine.serves(scroller)
    lab_window.attach_engine(None)
    notebook = lab_notebook(scroller)
    lab_window.show_notebook(notebook)
    assert view.ready_label.text() == NOT_YET + NEED_ENGINE
    lab_window.attach_engine(CheatEngine(connected()))  # another connection's cheats
    assert view.ready_label.text() == NOT_YET + NEED_ENGINE
    engine = CheatEngine(scroller)
    lab_window.attach_engine(engine)
    assert view.ready_label.text() == NOT_YET + NEED_CHALLENGE
    assert not view.start_button.isEnabled()
    lab_window.challenge_builder.set_button.click()  # no cheats only: a level, no rule else
    assert view.ready_label.text() == NOT_YET + NEED_START  # T-751e: no starting point yet
    assert not view.start_button.isEnabled()
    handed_over(lab_window, scroller)
    assert view.start_button.isEnabled()
    job = view.job
    assert job is not None
    assert (job.adapter, job.engine, job.notebook) == (scroller, engine, notebook)
    assert job.start == lab_window.start
    assert job.challenge == lab_window.challenge_builder.challenge
    assert job.store is None
    lab_window.challenge_builder.finish.setCurrentIndex(-1)  # a challenge with no finish
    lab_window.challenge_builder.set_button.click()  # is refused, and nothing is set
    assert lab_window.challenge_builder.challenge is None
    assert view.ready_label.text() == NOT_YET + NEED_CHALLENGE
    assert view.job is None
    lab_window.challenge_builder.finish.setCurrentIndex(0)
    lab_window.challenge_builder.set_button.click()
    assert view.job is not None
    lab_window.show_notebook(notebook)  # a new notebook clears the set challenge
    assert view.ready_label.text() == NOT_YET + NEED_CHALLENGE
    lab_window.show_notebook(None)
    assert view.ready_label.text() == NOT_YET + NEED_NOTEBOOK
    lab_window.game_view.disconnect_emulator()
    assert view.ready_label.text() == NOT_YET + NEED_CONNECTION
    assert view.job is None


def test_attempts_are_kept_in_the_attached_store(
    qapp: QApplication, lab_window: MainWindow, scroller: Gated, tmp_path: Path
) -> None:
    ready(lab_window, scroller)

    def kept_in() -> GameStore | None:
        job = lab_window.attempt_view.job
        assert job is not None
        return job.store

    with GameStore(tmp_path, GAME) as store:
        lab_window.attach_store(store)
        assert kept_in() is store
        lab_window.attempt_view.start_button.click()
        finish(qapp, lab_window.attempt_view)
        assert len(load_counted_runs(store)) == 1
    lab_window.attach_store(None)
    assert kept_in() is None
    with pytest.raises(InvalidValueError):
        lab_window.attach_store("store")  # type: ignore[arg-type]


def test_while_the_lab_plays_nothing_else_touches_the_emulator(
    qapp: QApplication, lab_window: MainWindow, scroller: Gated
) -> None:
    ready(lab_window, scroller)
    game_view = lab_window.game_view
    assert game_view.timer.isActive()
    scroller.at_step = 100
    lab_window.attempt_view.start_button.click()
    assert scroller.held_up.wait(WAIT_S)
    assert game_view.paused
    assert not game_view.timer.isActive()
    assert not game_view.connect_button.isEnabled()
    assert not game_view.disconnect_button.isEnabled()
    assert not lab_window.cheats_view.isEnabled()
    assert not lab_window.challenge_builder.isEnabled()
    screens_before = game_view.last_image
    game_view.refresh()  # even asked, the Game tab doesn't read the screen now
    game_view.connect_emulator()  # nor connect
    assert game_view.last_image is screens_before
    assert threading.main_thread() not in scroller.threads
    scroller.go.set()
    finish(qapp, lab_window.attempt_view)
    assert not game_view.paused
    assert game_view.timer.isActive()
    assert game_view.disconnect_button.isEnabled()
    assert not game_view.connect_button.isEnabled()  # still connected
    assert lab_window.cheats_view.isEnabled()
    assert lab_window.challenge_builder.isEnabled()
    assert lab_window.attempt_view.verdict_lines()[0] == PROVEN


def test_closing_while_the_lab_plays_stops_it_first(
    qapp: QApplication, lab_window: MainWindow, scroller: Gated
) -> None:
    ready(lab_window, scroller)
    scroller.at_step = 100
    lab_window.attempt_view.start_button.click()
    assert scroller.held_up.wait(WAIT_S)
    threading.Timer(0.2, scroller.go.set).start()  # the lab's thread moves on during close
    lab_window.close()
    assert lab_window.attempt_view.wait(0)  # it ended before the connection closed
    assert lab_window.game_view.adapter is None
    assert scroller.held == frozenset()
    assert not scroller.is_connected


def test_cheats_switched_off_by_the_lab_reach_the_window(
    qapp: QApplication, lab_window: MainWindow, scroller: Gated, monkeypatch: pytest.MonkeyPatch
) -> None:
    told_on: list[threading.Thread] = []  # the threads the window's widgets heard on
    banner, sync = lab_window.set_cheats_active, lab_window.cheats_view._sync

    def set_banner(active: bool) -> None:
        told_on.append(threading.current_thread())
        banner(active)

    def sync_switches() -> None:
        told_on.append(threading.current_thread())
        sync()

    monkeypatch.setattr(lab_window, "set_cheats_active", set_banner)
    monkeypatch.setattr(lab_window.cheats_view, "_sync", sync_switches)
    engine = ready(lab_window, scroller)
    health = lab_window.notebook.get(Role.HEALTH.subject)  # type: ignore[union-attr]
    assert health is not None
    tried = Evidence(EvidenceKind.EXPERIMENT, "held it", trials=2, supports=True)
    cheat: Cheat = make_cheat(
        health,
        id="keep-health",
        kind=CheatKind.HOLD,
        region="RAM",
        address=HEALTH,
        data=b"\x03",
        description="keep health at 3",
    ).with_result(True, (tried,))
    lab_window.show_cheats([cheat], lab_window.notebook)
    engine.switch_on(cheat)
    assert lab_window.cheats_banner.isVisible()
    switch = lab_window.cheats_view.switches["keep-health"]
    assert switch.isChecked()
    lab_window.attempt_view.start_button.click()
    finish(qapp, lab_window.attempt_view)
    assert not engine.any_on  # the run switched it off, on the lab's thread
    assert told_on
    assert set(told_on) == {threading.main_thread()}  # the widgets heard on the window's
    assert not lab_window.cheats_banner.isVisible()  # and the window heard, on its own
    assert not switch.isChecked()
    assert lab_window.attempt_view.verdict_lines()[0] == PROVEN  # verified off: it counts
