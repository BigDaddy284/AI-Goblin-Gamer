"""The window survives many findings at once (T-712, AC 1).

The user's run of 0.1.0rc8 recorded 23,645 findings within three seconds; the window, handed
each one as its own signal and writing each in a transaction of its own, stopped responding.
Here a job records 20,000 findings as fast as it can, in the real worker thread, with the real
window and a real game file, while a timer on the window's thread notes how long it waits.
"""

from __future__ import annotations

import gc
import itertools
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from hand_over import bring_to_play
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from qt_wait import wait_until
from scroller_game import GAME, Scroller

from ai_goblin_gamer.core import Frame
from ai_goblin_gamer.player.demonstration import TITLES, Demonstration, DemoStep, StepOutcome
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.ui import lab_view
from ai_goblin_gamer.ui.lab_worker import BATCH
from ai_goblin_gamer.ui.main_window import MainWindow
from ai_goblin_gamer.understanding import Confidence, Evidence, EvidenceKind, Finding, Notebook

pytestmark = pytest.mark.gui

MANY = 20_000
TICK_MS = 50  # the window's timer
MOST_WAIT_S = 1.0  # the longest the timer may wait between two firings
MOST_TOTAL_S = 60.0  # the whole, in CI
KINDS = ("", "event: ", "input copy: ", "relationship: ")  # as the user's run had


def many(count: int) -> tuple[Finding, ...]:
    """``count`` findings of the kinds the user's run recorded, each with its own subject."""
    made = []
    for n in range(count):
        kind = KINDS[n % len(KINDS)]
        subject = f"{kind}Work 0x{n:05X}"
        evidence = Evidence(
            EvidenceKind.RECORDING,
            f"at frame {n}: Work 0x{n:05X} 0 to 1",
            frames=(Frame(n),),
            details={"region": "Work", "address": n, "size": 1, "order": None},
        )
        made.append(Finding(subject, f"Work 0x{n:05X} changes", Confidence.MEDIUM, (evidence,)))
    return tuple(made)


def recording(
    findings: tuple[Finding, ...], until: Callable[[], bool]
) -> Callable[..., Demonstration]:
    """Stands in for the lab's demonstration: records ``findings`` one after another, as fast
    as it can, in the notebook it looks at, then goes on playing until ``until()`` (the window
    has taken them all in), and ends."""

    def demonstrate(
        adapter: Scroller, *, look: Callable[[Notebook], object], **_parts: object
    ) -> Demonstration:
        book = Notebook(GAME)
        look(book)  # as the lab does once step 1 is done
        for found in findings:
            book.record(found)
        end = time.monotonic() + MOST_TOTAL_S
        while not until() and time.monotonic() < end:
            adapter.advance_frames(1)  # the job runs on, as the lab does after step 2
            time.sleep(0.001)
        step = DemoStep(1, TITLES[0], StepOutcome.DONE, ())
        return Demonstration((step,), book, None, None, None)

    return demonstrate


@pytest.fixture(autouse=True)
def _only_its_own_objects() -> Iterator[None]:
    """What earlier tests left in memory (1.9 million objects after the window tests before
    this one) is set aside: one clean-up of Python's memory went through all of it and held
    this test's window. The app has none of it. (T-794 deleted the earlier tests' windows
    instead, which now and then crashed a later test.)"""
    gc.collect()
    gc.freeze()
    yield
    gc.unfreeze()


@pytest.fixture
def window(tmp_path: Path) -> Iterator[MainWindow]:
    game = Scroller()
    made = MainWindow(adapter_factory=lambda: game, store_folder=tmp_path)
    made.show()
    made.game_view.connect_emulator()
    yield made
    made.close()


def test_t1_the_window_keeps_responding_through_20000_findings(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch, window: MainWindow, tmp_path: Path
) -> None:
    findings = many(MANY)
    taken: list[int] = []  # how many findings each batch the window was handed held
    monkeypatch.setattr(lab_view, "demonstrate", recording(findings, lambda: sum(taken) == MANY))
    view = window.lab_view
    passed_on = view.on_findings
    assert passed_on is not None

    def note(batch: tuple[Finding, ...], game: object) -> None:
        taken.append(len(batch))
        passed_on(batch, game)  # type: ignore[arg-type]

    view.on_findings = note
    timer = QTimer()
    timer.setInterval(TICK_MS)
    began = time.monotonic()
    fired = [began]  # from the start: the first firing's wait counts too
    timer.timeout.connect(lambda: fired.append(time.monotonic()))
    timer.start()
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    try:
        # While the job runs and its findings are taken in: until the window has every one (the
        # job is still running then; its end is heard after).
        wait_until(qapp, lambda: sum(taken) == MANY, MOST_TOTAL_S)
        fired.append(time.monotonic())  # the wait up to now counts too
        timer.stop()
        assert view.busy
        waits = [b - a for a, b in itertools.pairwise(fired)]
        assert len(fired) > 2  # it fired while the job ran and its findings were taken in
        print("WAITS", sorted(round(w, 2) for w in waits)[-8:])
        assert max(waits) <= MOST_WAIT_S, f"the window's timer waited {max(waits):.2f} s"
        assert all(n <= BATCH for n in taken)  # handed over in batches
        wait_until(qapp, lambda: not view.busy, MOST_TOTAL_S)  # then the job's end is heard
        took = time.monotonic() - began
    finally:  # a failure above leaves no job running into the next test
        timer.stop()
        view.stop()
        wait_until(qapp, lambda: not view.busy, MOST_TOTAL_S)

    expected = {f.subject: f for f in findings}
    held = window.notebook
    assert held is not None
    assert {f.subject: f for f in held} == expected  # in the window's notebook
    with GameStore(tmp_path, GAME) as again:  # and in the file, read back
        assert {f.subject: f for f in Notebook.load(again)} == expected

    assert took < MOST_TOTAL_S, f"took {took:.1f} s"
