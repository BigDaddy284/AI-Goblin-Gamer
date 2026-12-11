"""The kept runs and replaying any of them (T-606), on the scripted side-scroller."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication
from qt_wait import WAIT_S, wait_until
from scroller_game import GAME, NO_DAMAGE, Gated, Scroller, connected, gated, lab_notebook

from ai_goblin_gamer.challenges import (
    Challenge,
    CountedRun,
    Finish,
    Rule,
    RuleKind,
    Score,
    load_counted_runs,
    save_counted_run,
)
from ai_goblin_gamer.challenges.runs import GONE, RUNS
from ai_goblin_gamer.cheats import CheatEngine
from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.player import AttemptSettings, attempt
from ai_goblin_gamer.player.demonstration import Demonstration
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.ui.attempt_view import NOT_COUNTED, NOT_YET, PROVEN, AttemptView
from ai_goblin_gamer.ui.lab_worker import LabJob, LabWorker
from ai_goblin_gamer.ui.main_window import NEED_CONNECTION, MainWindow
from ai_goblin_gamer.ui.runs_view import (
    NO_RUNS_TEXT,
    NO_STORE_TEXT,
    NOT_SAME,
    SAME,
    STOPPED_TEXT,
    ReplayParts,
    RunsView,
    details,
)
from ai_goblin_gamer.ui.wording import Wording

pytestmark = pytest.mark.gui

ONE_TRY = AttemptSettings(tries=1, max_frames=300)
NO_CONTINUES = Challenge("no continues", Finish.LEVEL, (Rule(RuleKind.NO_CONTINUES),))


@pytest.fixture
def store(tmp_path: Path) -> Iterator[GameStore]:
    """Four kept runs: proven, failed, can't be judged, and a pass whose replay didn't agree."""
    with GameStore(tmp_path, GAME) as opened:
        game = connected()
        attempt(game, CheatEngine(game), lab_notebook(game), NO_DAMAGE, store=opened)
        doomed = connected()
        doomed.doom = 40  # every future loses health from frame 40
        notebook = lab_notebook(doomed)
        attempt(doomed, CheatEngine(doomed), notebook, NO_DAMAGE, settings=ONE_TRY, store=opened)
        other = connected()
        notebook = lab_notebook(other)
        attempt(other, CheatEngine(other), notebook, NO_CONTINUES, settings=ONE_TRY, store=opened)
        proven = load_counted_runs(opened)["000001"]
        assert proven.proof is not None
        save_counted_run(opened, replace(proven, proof=replace(proven.proof, holds=False)))
        yield opened


@pytest.fixture
def view(qapp: QApplication) -> Iterator[RunsView]:
    shown = RunsView(update_ms=0)
    shown.show()
    yield shown
    if shown.busy:
        shown.stop()
        shown.worker.wait(WAIT_S)


def parts_for(game: Scroller) -> ReplayParts:
    return ReplayParts(game, CheatEngine(game), lab_notebook(game))


def finish(qapp: QApplication, view: RunsView) -> None:
    wait_until(qapp, lambda: not view.busy)


# --- listing ------------------------------------------------------------------------------------


def test_no_store_and_no_runs_say_so(view: RunsView, tmp_path: Path) -> None:
    assert view.message.text() == NO_STORE_TEXT
    assert view.rows() == ()
    with GameStore(tmp_path, GAME) as empty:
        view.show_runs(empty)
        assert view.message.text() == NO_RUNS_TEXT
    assert view.rows() == ()


def test_every_kept_run_is_listed_with_its_verdict(view: RunsView, store: GameStore) -> None:
    view.show_runs(store)
    kept = load_counted_runs(store)
    assert view.message.isHidden()
    assert view.rows() == tuple(
        (str(n), run.challenge.name, headline, str(len(run.inputs)), "power-on")
        for n, run, headline in zip(
            (1, 2, 3, 4),
            kept.values(),
            (PROVEN, "Failed", "Can't be judged", NOT_COUNTED),
            strict=True,
        )
    )


def test_a_damaged_store_says_so(view: RunsView, store: GameStore) -> None:
    record = store.get(RUNS, "000002")
    assert record is not None
    record["fresh_notebook"] = "yes"
    store.put(RUNS, "000002", record)
    view.show_runs(store)
    assert view.message.text().startswith("The kept runs can't be read: ")
    assert view.rows() == ()


def test_a_chosen_run_is_shown_in_plain_words(view: RunsView, store: GameStore) -> None:
    game = connected()
    parts = parts_for(game)
    view.set_ready(parts)
    view.show_runs(store)
    assert view.detail_lines() == ()
    view.choose("000001")
    run = load_counted_runs(store)["000001"]
    assert run.proof is not None
    wording = Wording(parts.notebook)
    lines = details(run, wording)
    assert view.detail_lines() == lines
    assert lines[0] == f"Challenge: {run.challenge.name}"
    assert lines[1] == "Finish: Finish a level"
    assert f"Started from power-on at frame 0; {len(run.inputs)} frames of inputs" in lines
    assert f"Verdict: {PROVEN}: {wording.plain(run.verdict.reason)}" in lines
    assert f"Replay when kept: {wording.plain(run.proof.reason)}" in lines
    view.choose("000003")
    judged = view.detail_lines()
    assert any(line.startswith("Can't be judged because: ") for line in judged)
    assert "Not replayed when it was kept (only a pass is)" in judged
    view.show_runs(store)  # a refresh keeps the choice
    assert view.chosen() == "000003"
    with pytest.raises(InvalidValueError):
        view.choose("000099")


def test_a_score_is_part_of_the_details(store: GameStore) -> None:
    run = load_counted_runs(store)["000001"]
    score = Score("health as high as possible", True, ((10, 3), (20, 2)))
    scored = replace(run, verdict=replace(run.verdict, score=score))
    assert f"Score: {score.describe()}" in details(scored)
    assert not any(line.startswith("Score: ") for line in details(run))


# --- replaying ----------------------------------------------------------------------------------


def test_a_replay_that_matches_what_was_kept(
    qapp: QApplication, view: RunsView, store: GameStore
) -> None:
    game = connected()
    parts = parts_for(game)
    view.set_ready(parts)
    view.show_runs(store)
    view.choose("000001")
    before = store.all(RUNS)
    assert view.replay()
    assert view.busy
    assert not view.replay_button.isEnabled()
    assert view.stop_button.isEnabled()
    finish(qapp, view)
    run = load_counted_runs(store)["000001"]
    assert view.result_label.text() == SAME
    assert "#2e7d32" in view.result_label.styleSheet()
    replayed = view.replayed
    assert replayed is not None
    assert replayed.proof is not None
    assert replayed.proof.holds
    assert view.result_reason.text() == Wording(parts.notebook).plain(replayed.proof.reason)
    assert view.frames == len(run.inputs)
    assert view.frames_label.text() == f"Frames replayed: {len(run.inputs)}"
    assert view.screen_label.pixmap() is not None
    assert store.all(RUNS) == before  # nothing kept was changed
    assert game.write_log.records == ()  # and nothing was written
    assert game.held == frozenset()
    assert view.replay_button.isEnabled()
    assert not view.stop_button.isEnabled()


def test_a_replay_that_does_not_match(qapp: QApplication, view: RunsView, store: GameStore) -> None:
    game = connected()
    game.enemy_width = 40  # the enemies are wider now: the kept inputs walk into one
    view.set_ready(parts_for(game))
    view.show_runs(store)
    view.choose("000001")
    view.replay()
    finish(qapp, view)
    assert view.result_label.text() == NOT_SAME
    assert view.result_reason.text().startswith("the replay's verdict differs: failed")


def test_a_start_that_cant_be_made_again_says_why(
    qapp: QApplication, view: RunsView, store: GameStore
) -> None:
    kept: CountedRun = load_counted_runs(store)["000001"]
    save_counted_run(store, replace(kept, start="s-from-another-session"))
    view.set_ready(parts_for(connected()))
    view.show_runs(store)
    view.choose("000005")
    assert view.rows()[-1][-1] == "save state s-from-another-session"
    view.replay()
    finish(qapp, view)
    # was: the result NOT_SAME, "can't start the replay the same way: " (T-751e: a start that
    # is gone is the replay's error, before anything is asked of the game)
    assert view.result_label.text() == ""
    assert view.status_label.text() == f"Couldn't finish the replay: InvalidValueError: {GONE}"
    assert view.frames == 0


def test_stop_part_way_changes_nothing(
    qapp: QApplication, view: RunsView, store: GameStore
) -> None:
    game = gated(at_step=60)
    parts = parts_for(game)
    game.arm()
    view.set_ready(parts)
    view.show_runs(store)
    view.choose("000001")
    before = store.all(RUNS)
    view.replay()
    assert game.held_up.wait(WAIT_S)
    wait_until(qapp, lambda: view.frames > 0)
    view.stop()
    assert view.status_label.text() == "Stopping at the next frame."
    game.go.set()
    finish(qapp, view)
    assert view.status_label.text() == STOPPED_TEXT
    assert view.replayed is None
    assert view.result_label.text() == ""
    assert store.all(RUNS) == before
    assert game.held == frozenset()
    assert game.write_log.records == ()


def test_replay_is_offered_only_when_ready_and_the_worker_is_free(
    qapp: QApplication, store: GameStore
) -> None:
    worker = LabWorker(update_ms=0)
    view = RunsView(worker)
    assert view.ready_label.text() == NOT_YET + "connect to the emulator first"
    assert not view.replay_button.isEnabled()
    assert not view.replay()
    view.set_ready(parts_for(connected()))
    view.show_runs(store)
    assert view.ready_label.text() == NOT_YET + "choose a run to replay"
    assert not view.replay_button.isEnabled()
    view.choose("000002")
    assert view.ready_label.text() == ""
    assert view.replay_button.isEnabled()
    game = gated(at_step=1)
    game.arm()
    other = LabJob()
    worker.start(other, game, lambda watch, _say: game.advance_frames(1))
    assert not view.replay_button.isEnabled()  # another job holds the emulator
    assert not view.replay()
    game.go.set()
    wait_until(qapp, lambda: not worker.busy)
    assert view.replay_button.isEnabled()
    view.set_ready(None, "the lab hasn't learned anything about this game yet")
    assert not view.replay_button.isEnabled()
    view.stop()  # nothing playing: nothing happens
    assert view.status_label.text() == ""


def test_invalid_input_refused(view: RunsView) -> None:
    game = connected()
    with pytest.raises(InvalidValueError):
        RunsView("worker")  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        view.show_runs("store")  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        view.set_ready("parts")  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        view.set_ready(None, "")
    notebook = lab_notebook(game)
    for args in (
        ("game", CheatEngine(game), notebook),
        (game, "engine", notebook),
        (game, CheatEngine(game), "notebook"),
    ):
        with pytest.raises(InvalidValueError):
            ReplayParts(*args)


# --- in the window ------------------------------------------------------------------------------


@pytest.fixture
def scroller() -> Gated:
    return Gated()  # connected by the window


@pytest.fixture
def lab_window(qapp: QApplication, scroller: Gated) -> Iterator[MainWindow]:
    win = MainWindow(adapter_factory=lambda: scroller)
    win.worker.update_ms = 0
    win.show()
    yield win
    if win.worker.busy:
        scroller.go.set()
    win.close()


def test_the_window_lists_runs_and_replays_them_one_job_at_a_time(
    qapp: QApplication, lab_window: MainWindow, scroller: Gated, tmp_path: Path
) -> None:
    runs = lab_window.runs_view
    attempts = lab_window.attempt_view
    assert runs.worker is lab_window.worker
    assert attempts.worker is lab_window.worker
    challenges = lab_window.tabs.widget(lab_window.tab_names().index("Challenges"))
    assert challenges is not None
    assert runs in challenges.findChildren(RunsView)
    assert attempts in challenges.findChildren(AttemptView)
    assert runs.ready_label.text() == NOT_YET + NEED_CONNECTION
    lab_window.game_view.connect_emulator()
    lab_window.show_notebook(lab_notebook(scroller))
    lab_window.attach_engine(CheatEngine(scroller))
    lab_window.challenge_builder.rule_boxes[RuleKind.NO_DAMAGE].setChecked(True)
    lab_window.challenge_builder.set_button.click()
    # T-751e: attempts start from a demonstration's starting point; the test hands the game
    # over at the power-on, where the attempt started before T-751e.
    scroller.power_on()
    scroller.take_over()
    heard = lab_window.lab_view.on_result
    assert heard is not None
    heard(Demonstration((), start=scroller.save_state()))
    with GameStore(tmp_path, GAME) as kept:
        lab_window.attach_store(kept)
        assert runs.message.text() == NO_RUNS_TEXT
        attempts.start_button.click()
        wait_until(qapp, lambda: not attempts.busy)
        assert [row[2] for row in runs.rows()] == [PROVEN]  # listed once the attempt ended
        runs.choose("000001")
        assert runs.replay_button.isEnabled()
        scroller.at_step = 30
        scroller.arm()
        runs.replay_button.click()
        assert scroller.held_up.wait(WAIT_S)
        assert lab_window.game_view.paused  # the window leaves the emulator alone
        assert not attempts.start_button.isEnabled()  # and no attempt can start meanwhile
        assert not lab_window.challenge_builder.isEnabled()
        scroller.go.set()
        wait_until(qapp, lambda: not runs.busy)
        assert runs.result_label.text() == SAME
        assert not lab_window.game_view.paused
        assert attempts.start_button.isEnabled()
        lab_window.attach_store(None)
        assert runs.message.text() == NO_STORE_TEXT
    lab_window.game_view.disconnect_emulator()
    assert runs.ready_label.text() == NOT_YET + NEED_CONNECTION
