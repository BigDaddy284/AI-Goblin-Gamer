"""The step label, the session clock and the rules checklist on the Game tab (T-612).

The lab's job is played by hand here: a worker that starts nothing, and the job's own
signals sent on the window's thread, as the real worker's arrive.
"""

from __future__ import annotations

import pytest
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.core import GameId, InvalidValueError
from ai_goblin_gamer.player.demonstration import (
    CHALLENGE,
    TITLES,
    Demonstration,
    DemoStep,
    StepOutcome,
)
from ai_goblin_gamer.ui.lab_view import CLOCK_MS, MET_COLOUR, NOT_YET_TICKED, TICKED, LabView
from ai_goblin_gamer.ui.lab_worker import LabJob, LabWorker, Work
from ai_goblin_gamer.ui.session_view import NOT_LOOKED_YET, rule_lines, step_label
from ai_goblin_gamer.understanding import Notebook
from practice_adapter import PracticeAdapter

pytestmark = pytest.mark.gui


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class ByHand(LabWorker):
    """Takes the job and starts nothing: the test sends what the job would."""

    def start(self, job: LabJob, adapter: EmulatorAdapter, work: Work) -> bool:
        if self.busy:
            return False
        self.job = job
        self.busy_changed.emit(True)
        return True

    def end(self) -> None:
        self.job = None
        self.busy_changed.emit(False)


@pytest.fixture
def lab(qapp: QApplication) -> tuple[LabView, ByHand, Clock]:
    clock, worker = Clock(), ByHand()
    view = LabView(worker, clock=clock)
    game = PracticeAdapter(3)
    game.connect()
    view.set_ready(game)
    return view, worker, clock


def rules(view: LabView) -> list[tuple[str, str, bool]]:
    out = []
    for i in range(view.rules.count()):
        item = view.rules.item(i)
        assert item is not None
        out.append((item.text(), item.toolTip(), item.foreground().color() == QColor(MET_COLOUR)))
    return out


def said(view: LabView, count: int) -> None:
    job = view.running
    assert job is not None
    for n in range(view.steps.count() + 1, view.steps.count() + count + 1):
        job.line.emit(f"{n}. {TITLES[n - 1]}: done")


def test_before_start_the_rules_wait(lab: tuple[LabView, ByHand, Clock]) -> None:
    view, _, _ = lab
    assert view.step_label.text() == ""
    assert view.clock_label.text() == ""
    assert view.rules_title.text() == f"The rules: {CHALLENGE.name}"
    assert rules(view) == [
        (f"{NOT_YET_TICKED} Finish a level", NOT_LOOKED_YET, False),
        (f"{NOT_YET_TICKED} No lives lost", NOT_LOOKED_YET, False),
        (f"{NOT_YET_TICKED} No cheats", NOT_LOOKED_YET, False),
    ]


def test_the_step_label_and_clock_follow_the_lab(lab: tuple[LabView, ByHand, Clock]) -> None:
    view, worker, clock = lab
    assert view.start()
    assert view.step_label.text() == step_label(0)
    assert view.clock_label.text() == "00:00"
    assert view.timer.isActive()
    assert view.timer.interval() == CLOCK_MS
    clock.now += 75.4
    view.timer.timeout.emit()  # each second while it works
    assert view.clock_label.text() == "01:15"
    for done in range(1, len(TITLES)):
        said(view, 1)
        assert view.step_label.text() == step_label(done)
    said(view, 1)  # the last step is done: the label waits for the result
    assert view.step_label.text() == step_label(len(TITLES) - 1)
    clock.now += 3600
    view.tick()
    assert view.clock_label.text() == "1:01:15"
    result = Demonstration(
        tuple(DemoStep(n, t, StepOutcome.DONE, ()) for n, t in enumerate(TITLES, start=1)),
        None,
        None,
        None,
        None,
    )
    assert view.running is not None
    view.running.finished.emit(result)
    worker.end()
    assert view.step_label.text() == "Finished: all 7 steps done."
    assert not view.timer.isActive()
    clock.now += 500
    view.tick()
    assert view.clock_label.text() == "1:01:15"  # it stands still once the lab has ended


def test_stopped_and_failed_say_where(lab: tuple[LabView, ByHand, Clock]) -> None:
    view, worker, clock = lab
    assert view.start()
    said(view, 2)
    assert view.running is not None
    view.running.console.emit("RAM 0x0010 goes up (medium, 1 piece of evidence)")
    assert view.console.lines() == ("RAM 0x0010 goes up (medium, 1 piece of evidence)",)
    clock.now += 30
    assert view.running is not None
    view.running.stopped.emit()
    worker.end()
    assert view.step_label.text() == f"Stopped in step 3 of 7: {TITLES[2]}."
    assert view.clock_label.text() == "00:30"
    assert not view.timer.isActive()
    assert view.start()  # a new start: the step and clock start again
    assert view.step_label.text() == step_label(0)
    assert view.clock_label.text() == "00:00"
    assert view.console.lines() == ()  # a new start: a clean console (T-613a)
    clock.now += 10
    view.tick()
    assert view.clock_label.text() == "00:10"  # running again, not standing at the last end
    said(view, 4)
    assert view.running is not None
    view.running.failed.emit("AdapterError: gone")
    worker.end()
    assert view.step_label.text() == f"An error stopped the lab in step 5 of 7: {TITLES[4]}."


def test_the_rules_are_ticked_as_the_lab_can_judge_them(
    lab: tuple[LabView, ByHand, Clock],
) -> None:
    view, worker, _ = lab
    assert view.start()
    job = view.running
    assert job is not None
    lines = rule_lines(CHALLENGE, Notebook(GameId("TEST", "crc32", "06120001")))
    job.rules.emit(lines)
    assert rules(view) == [
        (f"{TICKED if line.met else NOT_YET_TICKED} {line.text}", line.reason, line.met)
        for line in lines
    ]
    assert [met for _, _, met in rules(view)] == [False, False, True]
    job.rules.emit("not a checklist")  # ignored
    job.rules.emit(("not", "lines"))
    assert [met for _, _, met in rules(view)] == [False, False, True]
    job.stopped.emit()
    worker.end()
    assert view.start()  # a new start: nothing ticked until the lab has looked again
    assert [reason for _, reason, _ in rules(view)] == [NOT_LOOKED_YET] * 3


def test_invalid_clock_refused(qapp: QApplication) -> None:
    with pytest.raises(InvalidValueError):
        LabView(clock=5.0)  # type: ignore[arg-type]
