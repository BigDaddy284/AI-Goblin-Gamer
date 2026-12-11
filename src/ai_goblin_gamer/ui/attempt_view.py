"""Attempting a challenge from the window: start, watch it live, stop, see the verdict (§6).

The lab plays on the window's lab worker (A-019, ``ui/lab_worker.py``). Stop is honoured at
the run's next real frame.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import Qt, Slot
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle
from ai_goblin_gamer.challenges import Challenge, CountedRun, Outcome
from ai_goblin_gamer.cheats import CheatEngine
from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.player import AttemptReport, AttemptSettings, attempt
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.ui.end_card import end_card
from ai_goblin_gamer.ui.end_card_view import EndCardView
from ai_goblin_gamer.ui.game_view import show_screen
from ai_goblin_gamer.ui.lab_worker import UPDATE_MS, LabJob, LabWorker, Say, Watch
from ai_goblin_gamer.ui.wording import Wording
from ai_goblin_gamer.understanding import Notebook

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


@dataclass(frozen=True, slots=True)
class AttemptJob:
    """Everything an attempt needs: the connection, its cheats, what the lab knows, the goal."""

    adapter: EmulatorAdapter
    engine: CheatEngine
    notebook: Notebook
    challenge: Challenge
    store: GameStore | None = None  # where every attempt is kept
    settings: AttemptSettings | None = None
    # The save state every run starts from (T-751e: the user's starting point); None: power-on.
    start: StateHandle | None = None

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
        if self.start is not None and not isinstance(self.start, StateHandle):
            raise InvalidValueError(f"expected a StateHandle or None, got {self.start!r}")


def headline(run: CountedRun) -> str:
    """The verdict of one attempt in a few words; a pass counts only once its replay agrees."""
    if run.passed:
        return PROVEN if run.proven else NOT_COUNTED
    return HEADLINES[run.verdict.outcome]


class AttemptView(QWidget):
    """Start and stop the lab's attempt at the set challenge, watch it, see the verdict.

    Offers Start and Stop only; every input to the game comes from the lab.
    """

    def __init__(
        self,
        on_busy: Callable[[bool], None] | None = None,
        *,
        update_ms: int = UPDATE_MS,
        worker: LabWorker | None = None,
    ) -> None:
        super().__init__()
        if on_busy is not None and not callable(on_busy):
            raise InvalidValueError("on_busy must be a function that takes True or False")
        if worker is not None and not isinstance(worker, LabWorker):
            raise InvalidValueError(f"expected a LabWorker or None, got {worker!r}")
        self.on_busy = on_busy
        # Shared with the window's other lab jobs, so only one plays at a time.
        self.worker = worker if worker is not None else LabWorker(update_ms)
        if worker is None:
            self.worker.update_ms = update_ms
        self.job: AttemptJob | None = None  # the attempt Start would begin, when ready
        self.report: AttemptReport | None = None  # the last finished attempt
        self.frames = 0
        self.busy = False  # this view's attempt is playing
        self.running: LabJob | None = None
        self._wording: Wording | None = None
        self.worker.busy_changed.connect(self._worker_busy)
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
        self.end_card = EndCardView()  # "You have mastered …", once a pass is proven
        self._notebook: Notebook | None = None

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
        layout.addWidget(self.end_card)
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
        self.start_button.setEnabled(job is not None and not self.worker.busy)

    @property
    def update_ms(self) -> int:
        return self.worker.update_ms

    @update_ms.setter
    def update_ms(self, value: int) -> None:
        self.worker.update_ms = value

    @Slot(bool)
    def _worker_busy(self, busy: bool) -> None:
        """Another job (a replay) holds the emulator: no attempt can start meanwhile."""
        self.start_button.setEnabled(self.job is not None and not busy)

    # --- actions ------------------------------------------------------------------------------

    def start(self) -> bool:
        """Begin the attempt on the worker thread. False if it can't start now."""
        job = self.job
        if job is None or self.worker.busy:
            return False
        self.busy = True
        self.report = None
        self.frames = 0
        self._wording = Wording(job.notebook)
        self._notebook = job.notebook  # the attempt's, whatever is set ready while it plays
        self.lines.clear()
        self.screen_label.clear()
        self.frames_label.setText("")
        self._clear_verdict()
        self.status_label.setText(PLAYING_TEXT)
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        if self.on_busy is not None:
            self.on_busy(True)
        running = LabJob()
        running.frame.connect(self._on_frame)
        running.line.connect(self._on_line)
        running.finished.connect(self._on_finished)
        running.stopped.connect(self._on_stopped)
        running.failed.connect(self._on_failed)
        self.running = running

        def work(watch: Watch, say: Say) -> AttemptReport:
            return attempt(
                job.adapter,
                job.engine,
                job.notebook,
                job.challenge,
                settings=job.settings,
                start=job.start,
                store=job.store,
                watch=watch,
                say=say,
            )

        self.worker.start(running, job.adapter, work)
        return True

    def stop(self) -> None:
        """Stop at the next real frame; the unfinished attempt isn't judged or kept."""
        if not self.busy:
            return
        self.worker.stop()
        self.stop_button.setEnabled(False)
        self.status_label.setText(STOPPING_TEXT)

    def wait(self, timeout: float) -> bool:
        """Wait up to ``timeout`` seconds for the worker to end. True once it has."""
        return self.worker.wait(timeout)

    # --- on the window's thread ---------------------------------------------------------------

    @Slot(int, int, object)
    def _on_frame(self, watched: int, frame: int, image: object) -> None:
        self.frames = watched
        text = f"Frames played: {watched}"
        if frame >= 0:
            text += f" (game frame {frame})"
        self.frames_label.setText(text)
        show_screen(self.screen_label, image)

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
        self.running = None
        self.busy = False
        self.status_label.setText(status)
        self.stop_button.setEnabled(False)
        self.start_button.setEnabled(self.job is not None and not self.worker.busy)
        if self.on_busy is not None:
            self.on_busy(False)

    # --- the verdict --------------------------------------------------------------------------

    def _plain(self, text: str) -> str:
        return self._wording.plain(text) if self._wording is not None else text

    def _clear_verdict(self) -> None:
        for label in (self.verdict_label, self.reason_label, self.score_label, self.proof_label):
            label.setText("")
        self.verdict_label.setStyleSheet("")
        self.end_card.clear()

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
        notebook = self._notebook
        card = end_card(run, notebook) if notebook is not None else None
        if card is not None:
            self.end_card.show_card(card)

    def verdict_lines(self) -> tuple[str, ...]:
        """What the verdict panel says, in order, leaving out what it doesn't show."""
        labels = (self.verdict_label, self.reason_label, self.score_label, self.proof_label)
        return tuple(label.text() for label in labels if label.text())

    def line_texts(self) -> tuple[str, ...]:
        return tuple(item.text() for i in range(self.lines.count()) if (item := self.lines.item(i)))
