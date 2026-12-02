"""Attempting a challenge from the window: start, watch it live, stop, see the verdict (§6).

The lab plays on one worker thread (A-019). While it plays, the window touches the emulator
for nothing else; the worker sends what it sees to the window through Qt signals, at most
every ``update_ms`` milliseconds. Stop is honoured at the run's next real frame.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import QObject, Qt, Signal, Slot
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage
from ai_goblin_gamer.challenges import Challenge, CountedRun, Outcome
from ai_goblin_gamer.cheats import CheatEngine
from ai_goblin_gamer.core import Capability, GoblinError, InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord
from ai_goblin_gamer.player import AttemptReport, AttemptSettings, attempt
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.ui.game_view import to_qimage
from ai_goblin_gamer.ui.wording import Wording
from ai_goblin_gamer.understanding import Notebook

UPDATE_MS = 50
START = "Start attempt"
STOP = "Stop"
PLAYING_TEXT = "Playing. Every input comes from the lab."
STOPPING_TEXT = "Stopping at the next frame."
STOPPED_TEXT = "Stopped. The attempt that was playing wasn't judged or kept."
DONE_TEXT = "Finished."
NOT_YET = "Not yet: "

# The headline for the last attempt's verdict, and its colours (background, text).
PROVEN = "Passed, proven by replay"
NOT_COUNTED = "Not counted: the replay didn't reach the same verdict"
HEADLINES = {Outcome.FAILED: "Failed", Outcome.CANT_BE_JUDGED: "Can't be judged"}
HEADLINE_COLOURS = {
    PROVEN: ("#2e7d32", "#ffffff"),
    NOT_COUNTED: ("#f9a825", "#000000"),
    "Failed": ("#c62828", "#ffffff"),
    "Can't be judged": ("#9e9e9e", "#000000"),
}


class StopAttemptError(GoblinError):
    """Stop was pressed: the unfinished run ends here, not judged and not kept."""


@dataclass(frozen=True, slots=True)
class AttemptJob:
    """Everything an attempt needs: the connection, its cheats, what the lab knows, the goal."""

    adapter: EmulatorAdapter
    engine: CheatEngine
    notebook: Notebook
    challenge: Challenge
    store: GameStore | None = None  # where every attempt is kept
    settings: AttemptSettings | None = None

    def __post_init__(self) -> None:
        for value, kind in (
            (self.adapter, EmulatorAdapter),
            (self.engine, CheatEngine),
            (self.notebook, Notebook),
            (self.challenge, Challenge),
        ):
            if not isinstance(value, kind):
                raise InvalidValueError(f"expected a {kind.__name__}, got {value!r}")
        if self.store is not None and not isinstance(self.store, GameStore):
            raise InvalidValueError(f"expected a GameStore or None, got {self.store!r}")
        if self.settings is not None and not isinstance(self.settings, AttemptSettings):
            raise InvalidValueError(f"expected AttemptSettings or None, got {self.settings!r}")


def headline(run: CountedRun) -> str:
    """The verdict of one attempt in a few words; a pass counts only once its replay agrees."""
    if run.passed:
        return PROVEN if run.proven else NOT_COUNTED
    return HEADLINES[run.verdict.outcome]


class _Signals(QObject):
    """What the worker tells the window; queued to the window's thread."""

    frame = Signal(int, int, object)  # frames watched, the game's frame, a ScreenImage or None
    line = Signal(str)
    finished = Signal(object)  # the AttemptReport
    stopped = Signal()
    failed = Signal(str)


class AttemptView(QWidget):
    """Start and stop the lab's attempt at the set challenge, watch it, see the verdict.

    Offers Start and Stop only; every input to the game comes from the lab.
    """

    def __init__(
        self,
        on_busy: Callable[[bool], None] | None = None,
        *,
        update_ms: int = UPDATE_MS,
    ) -> None:
        super().__init__()
        if on_busy is not None and not callable(on_busy):
            raise InvalidValueError("on_busy must be a function that takes True or False")
        if isinstance(update_ms, bool) or not isinstance(update_ms, int) or update_ms < 0:
            raise InvalidValueError(f"update_ms must be a whole number >= 0, got {update_ms!r}")
        self.on_busy = on_busy
        self.update_ms = update_ms
        self.job: AttemptJob | None = None  # the attempt Start would begin, when ready
        self.report: AttemptReport | None = None  # the last finished attempt
        self.frames = 0
        self.busy = False
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._wording: Wording | None = None
        self._signals = _Signals()
        self._signals.frame.connect(self._on_frame)
        self._signals.line.connect(self._on_line)
        self._signals.finished.connect(self._on_finished)
        self._signals.stopped.connect(self._on_stopped)
        self._signals.failed.connect(self._on_failed)
        self._build()
        self.set_ready(None, "set a challenge first")

    def _build(self) -> None:
        self.start_button = QPushButton(START)
        self.start_button.setObjectName("startAttempt")
        self.start_button.clicked.connect(self.start)
        self.stop_button = QPushButton(STOP)
        self.stop_button.setObjectName("stopAttempt")
        self.stop_button.clicked.connect(self.stop)
        self.stop_button.setEnabled(False)
        self.ready_label = QLabel()
        self.ready_label.setObjectName("attemptReady")
        self.ready_label.setWordWrap(True)
        self.status_label = QLabel()
        self.status_label.setObjectName("attemptStatus")
        self.status_label.setWordWrap(True)
        self.screen_label = QLabel()
        self.screen_label.setObjectName("attemptScreen")
        self.screen_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.screen_label.setMinimumSize(256, 192)
        self.frames_label = QLabel()
        self.frames_label.setObjectName("attemptFrames")
        self.lines = QListWidget()
        self.lines.setObjectName("attemptLines")
        self.lines.setWordWrap(True)
        self.verdict_label = QLabel()
        self.verdict_label.setObjectName("attemptVerdict")
        self.reason_label = QLabel()
        self.reason_label.setObjectName("attemptReason")
        self.reason_label.setWordWrap(True)
        self.score_label = QLabel()
        self.score_label.setObjectName("attemptScore")
        self.proof_label = QLabel()
        self.proof_label.setObjectName("attemptProof")
        self.proof_label.setWordWrap(True)

        buttons = QHBoxLayout()
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.stop_button)
        buttons.addWidget(self.ready_label, stretch=1)
        layout = QVBoxLayout(self)
        layout.addLayout(buttons)
        layout.addWidget(self.status_label)
        live = QHBoxLayout()
        live.addWidget(self.screen_label, stretch=1)
        live.addWidget(self.lines, stretch=1)
        layout.addLayout(live, stretch=1)
        layout.addWidget(self.frames_label)
        for label in (self.verdict_label, self.reason_label, self.score_label, self.proof_label):
            layout.addWidget(label)
        self._clear_verdict()

    # --- readiness ----------------------------------------------------------------------------

    def set_ready(self, job: AttemptJob | None, reason: str = "") -> None:
        """The attempt Start would begin, or None with why the lab can't start one yet."""
        if job is not None and not isinstance(job, AttemptJob):
            raise InvalidValueError(f"expected an AttemptJob or None, got {job!r}")
        if job is None and (not isinstance(reason, str) or not reason.strip()):
            raise InvalidValueError("say why the lab can't start an attempt yet")
        self.job = job
        self.ready_label.setText("" if job is not None else NOT_YET + reason)
        self.start_button.setEnabled(job is not None and not self.busy)

    # --- actions ------------------------------------------------------------------------------

    def start(self) -> bool:
        """Begin the attempt on the worker thread. False if it can't start now."""
        job = self.job
        if job is None or self.busy:
            return False
        self.busy = True
        self._stop.clear()
        self.report = None
        self.frames = 0
        self._wording = Wording(job.notebook)
        self.lines.clear()
        self.screen_label.clear()
        self.frames_label.setText("")
        self._clear_verdict()
        self.status_label.setText(PLAYING_TEXT)
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        if self.on_busy is not None:
            self.on_busy(True)
        self._thread = threading.Thread(
            target=self._work, args=(job,), name="goblin-attempt", daemon=True
        )
        self._thread.start()
        return True

    def stop(self) -> None:
        """Stop at the next real frame; the unfinished attempt isn't judged or kept."""
        if not self.busy:
            return
        self._stop.set()
        self.stop_button.setEnabled(False)
        self.status_label.setText(STOPPING_TEXT)

    def wait(self, timeout: float) -> bool:
        """Wait up to ``timeout`` seconds for the worker to end. True once it has."""
        thread = self._thread
        if thread is None:
            return True
        thread.join(timeout)
        return not thread.is_alive()

    # --- the worker thread --------------------------------------------------------------------

    def _work(self, job: AttemptJob) -> None:
        signals, stop, every = self._signals, self._stop, self.update_ms / 1000
        screen = job.adapter.capabilities.supports(Capability.SCREEN)
        watched = 0
        last = float("-inf")

        def watch(record: FrameRecord) -> None:
            nonlocal watched, last
            if stop.is_set():
                raise StopAttemptError("stopped")
            watched += 1
            now = time.monotonic()
            if now - last >= every:
                last = now
                image = job.adapter.screen() if screen else None
                signals.frame.emit(watched, record.frame.number, image)

        try:
            report = attempt(
                job.adapter,
                job.engine,
                job.notebook,
                job.challenge,
                settings=job.settings,
                store=job.store,
                watch=watch,
                say=signals.line.emit,
            )
        except StopAttemptError:
            signals.stopped.emit()
        except Exception as error:  # shown in the window, never hidden
            signals.failed.emit(f"{type(error).__name__}: {error}")
        else:
            signals.frame.emit(watched, -1, None)
            signals.finished.emit(report)

    # --- on the window's thread ---------------------------------------------------------------

    @Slot(int, int, object)
    def _on_frame(self, watched: int, frame: int, image: object) -> None:
        self.frames = watched
        text = f"Frames played: {watched}"
        if frame >= 0:
            text += f" (game frame {frame})"
        self.frames_label.setText(text)
        if isinstance(image, ScreenImage):
            pixmap = QPixmap.fromImage(to_qimage(image))
            self.screen_label.setPixmap(
                pixmap.scaled(
                    self.screen_label.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.FastTransformation,
                )
            )

    @Slot(str)
    def _on_line(self, line: str) -> None:
        self.lines.addItem(self._plain(line))

    @Slot(object)
    def _on_finished(self, report: object) -> None:
        if isinstance(report, AttemptReport):
            self.report = report
            if report.runs:  # the last attempt: a proven pass ends the attempts
                self._show_verdict(report.runs[-1])
        self._done(DONE_TEXT)

    @Slot()
    def _on_stopped(self) -> None:
        self._done(STOPPED_TEXT)

    @Slot(str)
    def _on_failed(self, error: str) -> None:
        self._done(f"Couldn't finish the attempt: {error}")

    def _done(self, status: str) -> None:
        if self._thread is not None:
            self._thread.join()  # it has sent its last word; this returns at once
            self._thread = None
        self.busy = False
        self.status_label.setText(status)
        self.stop_button.setEnabled(False)
        self.start_button.setEnabled(self.job is not None)
        if self.on_busy is not None:
            self.on_busy(False)

    # --- the verdict --------------------------------------------------------------------------

    def _plain(self, text: str) -> str:
        return self._wording.plain(text) if self._wording is not None else text

    def _clear_verdict(self) -> None:
        for label in (self.verdict_label, self.reason_label, self.score_label, self.proof_label):
            label.setText("")
        self.verdict_label.setStyleSheet("")

    def _show_verdict(self, run: CountedRun) -> None:
        words = headline(run)
        background, text = HEADLINE_COLOURS[words]
        self.verdict_label.setText(words)
        self.verdict_label.setStyleSheet(
            f"background: {background}; color: {text}; font-weight: bold; padding: 4px;"
        )
        self.reason_label.setText(self._plain(run.verdict.reason))
        score = run.verdict.score
        self.score_label.setText("" if score is None else f"Score: {self._plain(score.describe())}")
        if run.proof is None:
            self.proof_label.setText("No replay: only a pass is replayed to prove it.")
        else:
            self.proof_label.setText(f"Replay: {self._plain(run.proof.reason)}")
        for label in (self.reason_label, self.score_label, self.proof_label):
            label.setVisible(bool(label.text()))

    def verdict_lines(self) -> tuple[str, ...]:
        """What the verdict panel says, in order, leaving out what it doesn't show."""
        labels = (self.verdict_label, self.reason_label, self.score_label, self.proof_label)
        return tuple(label.text() for label in labels if label.text())

    def line_texts(self) -> tuple[str, ...]:
        return tuple(item.text() for i in range(self.lines.count()) if (item := self.lines.item(i)))
