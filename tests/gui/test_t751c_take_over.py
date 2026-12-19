"""T-751c, AC 2 to 7: "Take over from here" on the Game tab.

The user plays to the starting moment in EmuHawk, pauses and presses the button: the lab takes
the game at that press (``take_over``, before anything else is asked of the emulator), then
runs as before. The window says how (a hint while a game is connected and the lab is idle), and
a refusal says why and starts nothing.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from by_hand import ByHand, Clock
from hand_over import bring_to_play
from PySide6.QtWidgets import QAbstractButton, QApplication, QLabel
from qt_wait import wait_until

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.core import AdapterError, Button, Frame
from ai_goblin_gamer.player.demonstration import TITLES, DemoSettings
from ai_goblin_gamer.ui import game_view, lab_view
from ai_goblin_gamer.ui.game_view import REFRESH_MS
from ai_goblin_gamer.ui.lab_view import (
    CANT_TAKE_OVER,
    COULDNT_TAKE_OVER,
    HAND_OVER_HINT,
    START_LAB,
    WORKING_TEXT,
    LabView,
)
from ai_goblin_gamer.ui.lab_worker import LabJob, LabWorker, Work
from ai_goblin_gamer.ui.main_window import MainWindow
from practice_adapter import PracticeAdapter

pytestmark = pytest.mark.gui

LONG = 240.0
SHORT = DemoSettings(
    explore_frames=60,
    limit_frames=20,
    reach_frames=60,
    attempt_frames=60,
    tries=1,
    practise_frames=200,
    reach_most=60,
)
README = Path(__file__).resolve().parents[2] / "packaging" / "README.txt"


class Asked(PracticeAdapter):
    """The practice game, recording in order what the emulator is asked once ``recording``."""

    def __init__(self, seed: int = 13) -> None:
        super().__init__(seed)
        self.recording = False
        self.asked: list[str] = []

    def _note(self, name: str) -> None:
        if self.recording:
            self.asked.append(name)

    def _do_take_over(self) -> None:
        self._note("take_over")
        super()._do_take_over()

    def _do_set_speed(self, percent: int) -> None:
        self._note("speed")
        super()._do_set_speed(percent)

    def _do_current_frame(self) -> Frame:
        self._note("frame")
        return super()._do_current_frame()

    def _do_advance_frames(self, count: int) -> None:
        self._note("advance")
        super()._do_advance_frames(count)

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        self._note("read")
        return super()._do_read_memory(region, address, length)

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self._note("buttons")
        super()._do_set_buttons(pressed)

    def _do_save_state(self) -> StateHandle:
        self._note("save")
        return super()._do_save_state()

    def _do_load_state(self, handle: StateHandle) -> None:
        self._note("load")
        super()._do_load_state(handle)

    def _do_screen(self) -> ScreenImage:
        self._note("screen")
        return super()._do_screen()


class Lost(PracticeAdapter):
    """The link to the emulator is lost when the lab takes the game over."""

    def _do_take_over(self) -> None:
        raise AdapterError("EmuHawk stopped answering")


def idle_view(game: PracticeAdapter, worker: LabWorker | None = None) -> LabView:
    view = LabView(worker if worker is not None else LabWorker(), settings=SHORT, clock=Clock())
    game.connect()
    view.set_ready(game)
    return view


def hint(view: LabView) -> QLabel:
    shown = view.findChild(QLabel, "labHint")
    assert shown is view.hint_label
    assert shown.wordWrap()
    return shown


# --- AC 2: the Game tab's screen ---------------------------------------------------------------


def test_ac2_the_game_tab_asks_for_the_screen_every_250_ms_while_idle(
    qapp: QApplication,
) -> None:
    assert REFRESH_MS == 250  # was: REFRESH_MS = 50
    game = Asked()
    window = MainWindow(adapter_factory=lambda: game)
    try:
        window.show()
        window.game_view.connect_emulator()
        view = window.game_view
        assert view.timer.isActive()
        assert view.timer.interval() == 250
        game.recording = True
        began = time.monotonic()
        wait_until(qapp, lambda: time.monotonic() - began >= 2.0, 5.0)
        screens = game.asked.count("screen")
        assert 6 <= screens <= 10  # four a second for two seconds, give or take a tick
    finally:
        window.close()


def test_ac2_not_at_all_while_the_lab_works(qapp: QApplication) -> None:
    game = Asked()
    window = MainWindow(adapter_factory=lambda: game)
    window.lab_view.settings = SHORT
    try:
        window.show()
        window.game_view.connect_emulator()
        bring_to_play(game)
        ticks: list[bool] = []  # the tab's refresh ticks, and whether the lab was at work
        window.game_view.timer.timeout.connect(lambda: ticks.append(window.lab_view.busy))
        wait_until(qapp, lambda: len(ticks) >= 2, 5.0)  # idle: it ticks
        assert window.lab_view.start()
        assert window.game_view.paused
        assert not window.game_view.timer.isActive()
        wait_until(qapp, lambda: not window.lab_view.busy, LONG)
        assert True not in ticks  # not one tick while the lab worked
        assert not window.game_view.paused
        assert window.game_view.timer.isActive()
    finally:
        window.close()


# --- AC 3: the button and the hint -------------------------------------------------------------


def test_ac3_the_button_says_take_over_from_here(qapp: QApplication) -> None:
    view = idle_view(PracticeAdapter(3))
    assert START_LAB == "Take over from here"
    assert view.start_button.text() == "Take over from here"
    assert view.start_button.objectName() == "startLab"  # the object's name stays


def test_ac3_the_hint_words() -> None:
    assert HAND_OVER_HINT == (
        "EmuHawk is paused while the lab is connected. In EmuHawk, unpause (the Pause key), play "
        "to the moment the lab should start from, pause there, then press Take over from here "
        "and leave the game to the lab. To start the game again, use Emulation > Hard Reset in "
        "EmuHawk (Reboot Core breaks the connection)."
    )


def test_ac3_the_hint_is_shown_with_a_game_and_the_lab_idle(qapp: QApplication) -> None:
    view = LabView(ByHand(), clock=Clock())
    label = hint(view)
    assert label.text() == HAND_OVER_HINT
    assert label.isHidden()  # no game
    game = PracticeAdapter(3)
    game.connect()
    view.set_ready(game)
    assert not label.isHidden()
    view.set_ready(None, "connect to the emulator first")
    assert label.isHidden()  # the game went


@pytest.mark.parametrize("ending", ["finished", "stopped", "failed"])
def test_ac3_hidden_while_the_lab_works_and_shown_again_however_it_ends(
    qapp: QApplication, ending: str
) -> None:
    worker = ByHand()
    view = idle_view(PracticeAdapter(3), worker)
    label = hint(view)
    bring_to_play(view.adapter)
    assert view.start()
    assert label.isHidden()
    job = view.running
    assert job is not None
    job.line.emit(f"1. {TITLES[0]}: done")
    assert label.isHidden()
    if ending == "finished":
        job.finished.emit(None)
    elif ending == "stopped":
        view.stop()
        assert label.isHidden()
        job.stopped.emit()
    else:
        job.failed.emit("the emulator went away")
    assert label.isHidden()  # the worker is still busy until it says so
    worker.end()
    assert not label.isHidden()


def test_ac3_the_hint_with_the_real_worker(qapp: QApplication) -> None:
    view = idle_view(PracticeAdapter(13))
    label = hint(view)
    bring_to_play(view.adapter)
    assert view.start()
    assert label.isHidden()
    wait_until(qapp, lambda: not view.busy and not view.worker.busy, LONG)
    assert not label.isHidden()


# --- plan change 1: the longer text needs no more room ------------------------------------------


@pytest.mark.parametrize("lay_out_sections", [False, True])
def test_pc1_the_lab_view_needs_no_more_width_than_with_the_old_text(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch, lay_out_sections: bool
) -> None:
    new = LabView(ByHand(), clock=Clock(), lay_out_sections=lay_out_sections)
    new.show()
    qapp.processEvents()
    assert new.start_button.text() == "Take over from here"
    monkeypatch.setattr(lab_view, "START_LAB", "Start the lab")
    old = LabView(ByHand(), clock=Clock(), lay_out_sections=lay_out_sections)
    old.show()
    qapp.processEvents()
    assert old.start_button.text() == "Start the lab"
    assert new.minimumSizeHint().width() <= old.minimumSizeHint().width()
    new.close()
    old.close()


def test_pc1_the_button_text_is_whole_at_the_windows_usual_size(qapp: QApplication) -> None:
    window = MainWindow(adapter_factory=lambda: PracticeAdapter(3))
    try:
        window.show()
        qapp.processEvents()
        button = window.lab_view.start_button
        assert button.text() == "Take over from here"
        assert button.width() >= button.sizeHint().width()
    finally:
        window.close()


# --- AC 4: the press takes the game over first --------------------------------------------------


def test_ac4_take_over_is_asked_before_the_speed_and_the_lab(qapp: QApplication) -> None:
    game = Asked()
    view = idle_view(game)
    bring_to_play(game)  # the user, playing to the moment
    game.recording = True
    started: list[list[str]] = []
    original = view.worker.start

    def start(job: LabJob, adapter: EmulatorAdapter, work: Work, *, fast: bool = True) -> bool:
        started.append(list(game.asked))  # what was asked when the worker started
        return original(job, adapter, work, fast=fast)

    view.worker.start = start  # type: ignore[method-assign]
    assert view.start()
    assert started == [["take_over"]]  # on the window's thread, before the worker started
    wait_until(qapp, lambda: not view.busy, LONG)
    asked = game.asked
    assert asked[0] == "take_over"
    assert asked[1] == "speed"  # the worker's top speed, after the game is stopped
    assert len(asked) > 2  # then the lab's own requests
    assert asked.count("take_over") == 2  # the press's and step 2's own (as T-751b)
    assert view.result is not None
    assert len(view.result.steps) == len(TITLES)  # the lab then runs as before


# --- AC 5: a refusal starts nothing -------------------------------------------------------------


def busy_before(view: LabView) -> tuple[tuple[str, ...], tuple[str, ...], str]:
    return view.step_texts(), view.console.lines(), view.frames_label.text()


def test_ac5_a_write_before_the_press_is_refused_and_nothing_starts(qapp: QApplication) -> None:
    game = PracticeAdapter(13)
    view = idle_view(game)
    bring_to_play(game)
    value = game.read_memory("RAM", 0, 1)
    game.write_memory("RAM", 0, value, source="cheat-test")  # the moment is not the user's
    status = view.status_label.text()
    before = busy_before(view)
    assert not view.start()
    assert view.status_label.text() == CANT_TAKE_OVER.format(
        "memory was written on this connection before the hand-over"
    )
    assert view.status_label.text() != status
    assert view.status_label.text() == (
        "The lab can't take the game over: memory was written on this connection before the "
        "hand-over. A starting point must be a moment nothing has changed. Close EmuHawk, start "
        "it again from the Game tab, play to the moment and press Take over from here."
    )
    assert view.running is None
    assert not view.busy
    assert not view.worker.busy
    assert busy_before(view) == before
    assert view.start_button.isEnabled()
    assert not view.stop_button.isEnabled()
    assert not hint(view).isHidden()
    assert not game.history.handed_over


def test_ac5_a_lost_link_is_said_and_nothing_starts(qapp: QApplication) -> None:
    game = Lost(13)
    view = idle_view(game)
    bring_to_play(game)
    before = busy_before(view)
    assert not view.start()
    assert COULDNT_TAKE_OVER == "The lab couldn't take the game over: {}"
    assert view.status_label.text().startswith("The lab couldn't take the game over: ")
    assert "EmuHawk stopped answering" in view.status_label.text()
    assert view.status_label.text() != WORKING_TEXT
    assert view.running is None
    assert not view.busy
    assert not view.worker.busy
    assert busy_before(view) == before
    assert view.start_button.isEnabled()


def test_ac5_the_refusal_keeps_the_last_run_on_show(qapp: QApplication) -> None:
    """After a run, a refused press leaves its steps and console as they were."""
    game = PracticeAdapter(13)
    view = idle_view(game)
    bring_to_play(game)
    assert view.start()
    wait_until(qapp, lambda: not view.busy, LONG)
    value = game.read_memory("RAM", 0, 1)
    game.write_memory("RAM", 0, value, source="cheat-test")
    before = busy_before(view)
    assert before[0]
    assert before[1]
    assert not view.start()
    assert busy_before(view) == before
    assert view.status_label.text().startswith("The lab can't take the game over: ")


# --- AC 6: a whole run in the window, and a second press ----------------------------------------


def test_ac6_two_runs_from_the_same_moment(qapp: QApplication) -> None:
    game = PracticeAdapter(13)
    window = MainWindow(adapter_factory=lambda: game)
    window.lab_view.settings = SHORT
    try:
        window.show()
        window.game_view.connect_emulator()
        lab = window.lab_view
        bring_to_play(game)  # the test stands in for the user (T-751b's helper)
        frame = game.current_frame().number
        memory = game.read_memory("RAM", 0, game.capabilities.region("RAM").size)
        handed = f"   started where the user handed the game over (frame {frame})"
        assert lab.start()
        wait_until(qapp, lambda: not lab.busy, LONG)
        first = lab.result
        assert first is not None
        assert first.steps[1].text().splitlines()[1] == handed
        assert lab.step_texts()[1].splitlines()[1] == handed
        # back at the starting point
        assert game.current_frame().number == frame
        assert game.read_memory("RAM", 0, len(memory)) == memory
        assert game.history.handed_over
        assert game.history.clean_start
        wait_until(qapp, lambda: not lab.worker.busy, LONG)
        assert lab.start()  # a second press: no refusal
        assert lab.status_label.text() == WORKING_TEXT
        wait_until(qapp, lambda: not lab.busy, LONG)
        second = lab.result
        assert second is not None
        assert second is not first
        assert second.steps[1].text().splitlines()[1] == handed  # the same moment
        assert game.current_frame().number == frame
    finally:
        window.close()


# --- AC 7: no "Start the lab" anywhere ---------------------------------------------------------


def test_ac7_the_window_never_says_start_the_lab(qapp: QApplication) -> None:
    window = MainWindow(adapter_factory=lambda: PracticeAdapter(3))
    try:
        texts = [b.text() for b in window.findChildren(QAbstractButton)]
        texts += [label.text() for label in window.findChildren(QLabel)]
        texts += [label.toolTip() for label in window.findChildren(QLabel)]
        assert "Take over from here" in texts
        assert not any("Start the lab" in text for text in texts)
        for module in (lab_view, game_view):
            for name, value in vars(module).items():
                if isinstance(value, str):
                    assert "Start the lab" not in value, name
    finally:
        window.close()


def test_ac7_the_readme_steps(qapp: QApplication) -> None:
    text = README.read_text(encoding="ascii")
    assert "Start the lab" not in text
    lines = text.replace("\r\n", "\n").split("\n")
    five = lines.index(next(line for line in lines if line.startswith("5. ")))
    seven = lines.index(next(line for line in lines if line.startswith("7. ")))
    steps = " ".join(line.strip() for line in lines[five:seven])
    assert "EmuHawk is paused while the app is connected." in steps
    # was (T-751c, the old window): also "Pause there.", "goes back to your moment whenever a
    # go ends", "can't steer the game there", "Emulation > Hard Reset", "Reboot Core breaks
    # the connection", '"Start EmuHawk" again', "Your moment lasts while EmuHawk stays open.",
    # "leave EmuHawk's window and menus alone" and "as fast as EmuHawk can go". The README now
    # describes the learn-then-play window (T-768): the moment is kept as the game's starting
    # point, so those steps are gone.
    for words in (
        '"Take over from here"',
        "unpause (the Pause key)",
        "past the title and menus",
        "where you can move the player",
        "leave the game alone",
        "every input comes from the lab",
        "you only do this once for each game",
    ):
        assert words in steps, words
