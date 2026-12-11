"""The recorded runs, and replaying any of them (DESIGN.md §6).

Every counted run kept in the game's store is listed with its verdict. Replay plays the run's
inputs again from the same start, with no state loaded and nothing written, on the window's lab
worker (A-019), and shows whether the referee gave the same verdict. A replay from the window
changes nothing kept.
"""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import Qt, Slot
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.challenges import (
    CountedRun,
    load_counted_runs,
    prove_counted_run,
    started_from,
)
from ai_goblin_gamer.cheats import CheatEngine
from ai_goblin_gamer.core import InvalidValueError, StorageError
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.ui.attempt_view import NOT_YET, STOP, headline
from ai_goblin_gamer.ui.challenge_options import FINISH_TEXT
from ai_goblin_gamer.ui.game_view import show_screen
from ai_goblin_gamer.ui.lab_worker import UPDATE_MS, LabJob, LabWorker, Say, Watch
from ai_goblin_gamer.ui.wording import Wording
from ai_goblin_gamer.understanding import Notebook

REPLAY = "Replay"
COLUMNS = ("Run", "Challenge", "Verdict", "Frames", "Start")
NO_STORE_TEXT = "Runs are kept once the lab has somewhere to keep them for this game."
NO_RUNS_TEXT = "No runs kept yet. Each attempt is kept here."
CHOOSE_TEXT = "Choose a run to replay"
REPLAYING_TEXT = "Replaying the kept inputs: no state loaded, nothing written."
STOPPING_TEXT = "Stopping at the next frame."
STOPPED_TEXT = "Stopped. Nothing kept was changed."
SAME = "Replayed: the same verdict as kept"
NOT_SAME = "Replayed: not the same as kept"
SAME_COLOURS = {SAME: ("#2e7d32", "#ffffff"), NOT_SAME: ("#c62828", "#ffffff")}


@dataclass(frozen=True, slots=True)
class ReplayParts:
    """What a replay needs: the connection, its cheats (to verify them off), what the lab knows."""

    adapter: EmulatorAdapter
    engine: CheatEngine
    notebook: Notebook

    def __post_init__(self) -> None:
        for value, kind in (
            (self.adapter, EmulatorAdapter),
            (self.engine, CheatEngine),
            (self.notebook, Notebook),
        ):
            if not isinstance(value, kind):
                raise InvalidValueError(f"expected a {kind.__name__}, got {value!r}")


def start_text(run: CountedRun) -> str:
    """Where a kept run started: the words of ``started_from`` (T-751e)."""
    return started_from(run)


def details(run: CountedRun, wording: Wording | None = None) -> tuple[str, ...]:
    """A kept run in plain words: its challenge, start, verdict, proof and what it did."""
    plain = wording.plain if wording is not None else str
    verdict = run.verdict
    lines = [
        f"Challenge: {run.challenge.name or '(no name)'}",
        f"Finish: {FINISH_TEXT[run.challenge.finish]}",
        *(f"Rule: {plain(rule.describe())}" for rule in run.challenge.rules),
        f"Started from {start_text(run)} at frame {run.start_frame}; "
        f"{len(run.inputs)} frames of inputs",
        f"Verdict: {headline(run)}: {plain(verdict.reason)}",
    ]
    if verdict.unmet:
        lines.append("Can't be judged because: " + "; ".join(plain(u) for u in verdict.unmet))
    if verdict.score is not None:
        lines.append(f"Score: {plain(verdict.score.describe())}")
    if run.proof is None:
        lines.append("Not replayed when it was kept (only a pass is)")
    else:
        lines.append(f"Replay when kept: {plain(run.proof.reason)}")
    lines.append(
        f"Thought ahead at {len(run.looked_ahead)} moments; taken back {len(run.rewinds)} "
        f"times; {'a fresh notebook' if run.fresh_notebook else 'with what the lab knew'}"
    )
    return tuple(lines)


class RunsView(QWidget):
    """The kept runs and a Replay of any of them. Offers Replay and Stop only."""

    def __init__(self, worker: LabWorker | None = None, *, update_ms: int = UPDATE_MS) -> None:
        super().__init__()
        if worker is not None and not isinstance(worker, LabWorker):
            raise InvalidValueError(f"expected a LabWorker or None, got {worker!r}")
        self.worker = worker if worker is not None else LabWorker(update_ms)
        self.store: GameStore | None = None
        self.runs: dict[str, CountedRun] = {}
        self.parts: ReplayParts | None = None
        self.replayed: CountedRun | None = None  # the last replay's result, with its proof
        self.frames = 0
        self.busy = False  # this view's replay is playing
        self.running: LabJob | None = None
        self._reason = "connect to the emulator first"
        self.worker.busy_changed.connect(self._worker_busy)
        self._build()
        self.show_runs(None)

    def _build(self) -> None:
        self.message = QLabel()
        self.message.setObjectName("runsMessage")
        self.message.setWordWrap(True)
        self.list = QTreeWidget()
        self.list.setObjectName("runsList")
        self.list.setColumnCount(len(COLUMNS))
        self.list.setHeaderLabels(list(COLUMNS))
        self.list.setRootIsDecorated(False)
        self.list.currentItemChanged.connect(self._chosen)
        self.details = QListWidget()
        self.details.setObjectName("runDetails")
        self.details.setWordWrap(True)
        self.replay_button = QPushButton(REPLAY)
        self.replay_button.setObjectName("replayRun")
        self.replay_button.clicked.connect(self.replay)
        self.stop_button = QPushButton(STOP)
        self.stop_button.setObjectName("stopReplay")
        self.stop_button.clicked.connect(self.stop)
        self.stop_button.setEnabled(False)
        self.ready_label = QLabel()
        self.ready_label.setObjectName("replayReady")
        self.ready_label.setWordWrap(True)
        self.status_label = QLabel()
        self.status_label.setObjectName("replayStatus")
        self.status_label.setWordWrap(True)
        self.screen_label = QLabel()
        self.screen_label.setObjectName("replayScreen")
        self.screen_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.screen_label.setMinimumSize(192, 144)
        self.frames_label = QLabel()
        self.frames_label.setObjectName("replayFrames")
        self.result_label = QLabel()
        self.result_label.setObjectName("replayResult")
        self.result_reason = QLabel()
        self.result_reason.setObjectName("replayReason")
        self.result_reason.setWordWrap(True)

        buttons = QHBoxLayout()
        buttons.addWidget(self.replay_button)
        buttons.addWidget(self.stop_button)
        buttons.addWidget(self.ready_label, stretch=1)
        body = QHBoxLayout()
        body.addWidget(self.list, stretch=3)
        body.addWidget(self.details, stretch=2)
        body.addWidget(self.screen_label, stretch=1)
        layout = QVBoxLayout(self)
        layout.addWidget(self.message)
        layout.addLayout(body, stretch=1)
        layout.addLayout(buttons)
        for label in (self.status_label, self.frames_label, self.result_label):
            layout.addWidget(label)
        layout.addWidget(self.result_reason)

    # --- what is kept -------------------------------------------------------------------------

    def show_runs(self, store: GameStore | None) -> None:
        """List the runs kept in ``store`` (None: nowhere to keep them). Keeps the choice."""
        if store is not None and not isinstance(store, GameStore):
            raise InvalidValueError(f"expected a GameStore or None, got {store!r}")
        chosen = self.chosen()
        self.store = store
        self.runs = {}
        self.list.clear()
        self.details.clear()
        if store is None:
            self.message.setText(NO_STORE_TEXT)
        else:
            try:
                self.runs = load_counted_runs(store)
            except StorageError as error:
                self.message.setText(f"The kept runs can't be read: {error}")
            else:
                self.message.setText("" if self.runs else NO_RUNS_TEXT)
        self.message.setVisible(bool(self.message.text()))
        for key, run in self.runs.items():
            item = QTreeWidgetItem(
                [
                    str(int(key)) if key.isdigit() else key,
                    run.challenge.name,
                    headline(run),
                    str(len(run.inputs)),
                    start_text(run),
                ]
            )
            item.setData(0, Qt.ItemDataRole.UserRole, key)
            self.list.addTopLevelItem(item)
        if chosen in self.runs:
            self.choose(chosen)
        self._update_replay()

    def choose(self, key: str) -> None:
        """Choose the kept run ``key`` and show its details."""
        if key not in self.runs:
            raise InvalidValueError(f"no kept run {key!r}")
        for i in range(self.list.topLevelItemCount()):
            item = self.list.topLevelItem(i)
            if item is not None and item.data(0, Qt.ItemDataRole.UserRole) == key:
                self.list.setCurrentItem(item)

    def chosen(self) -> str | None:
        item = self.list.currentItem()
        if item is None:
            return None
        key = item.data(0, Qt.ItemDataRole.UserRole)
        return key if isinstance(key, str) else None

    def _chosen(self, *_items: object) -> None:
        self.details.clear()
        key = self.chosen()
        if key is not None:
            wording = Wording(self.parts.notebook) if self.parts is not None else None
            self.details.addItems(list(details(self.runs[key], wording)))
        self._update_replay()

    # --- readiness ----------------------------------------------------------------------------

    def set_ready(self, parts: ReplayParts | None, reason: str = "") -> None:
        """What a replay needs, or None with why the lab can't replay yet."""
        if parts is not None and not isinstance(parts, ReplayParts):
            raise InvalidValueError(f"expected ReplayParts or None, got {parts!r}")
        if parts is None and (not isinstance(reason, str) or not reason.strip()):
            raise InvalidValueError("say why the lab can't replay yet")
        self.parts = parts
        self._reason = reason
        self._update_replay()

    def _update_replay(self) -> None:
        if self.parts is None:
            why = self._reason
        elif self.chosen() is None:
            why = CHOOSE_TEXT.lower()
        else:
            why = ""
        self.ready_label.setText(NOT_YET + why if why else "")
        self.replay_button.setEnabled(not why and not self.worker.busy)

    @Slot(bool)
    def _worker_busy(self, _busy: bool) -> None:
        self._update_replay()

    # --- replaying ----------------------------------------------------------------------------

    def replay(self) -> bool:
        """Replay the chosen run on the lab worker. False if it can't start now."""
        parts, key = self.parts, self.chosen()
        if parts is None or key is None or self.worker.busy:
            return False
        run = self.runs[key]
        self.busy = True
        self.replayed = None
        self.frames = 0
        self.screen_label.clear()
        self.frames_label.setText("")
        self.result_label.setText("")
        self.result_label.setStyleSheet("")
        self.result_reason.setText("")
        self.status_label.setText(REPLAYING_TEXT)
        self.stop_button.setEnabled(True)
        running = LabJob()
        running.frame.connect(self._on_frame)
        running.finished.connect(self._on_finished)
        running.stopped.connect(self._on_stopped)
        running.failed.connect(self._on_failed)
        self.running = running

        def work(watch: Watch, _say: Say) -> CountedRun:
            return prove_counted_run(parts.adapter, parts.engine, parts.notebook, run, watch=watch)

        self.worker.start(running, parts.adapter, work)
        return True

    def stop(self) -> None:
        """Stop the replay at its next real frame."""
        if not self.busy:
            return
        self.worker.stop()
        self.stop_button.setEnabled(False)
        self.status_label.setText(STOPPING_TEXT)

    @Slot(int, int, object)
    def _on_frame(self, watched: int, frame: int, image: object) -> None:
        self.frames = watched
        text = f"Frames replayed: {watched}"
        if frame >= 0:
            text += f" (game frame {frame})"
        self.frames_label.setText(text)
        show_screen(self.screen_label, image)

    @Slot(object)
    def _on_finished(self, result: object) -> None:
        if isinstance(result, CountedRun) and result.proof is not None:
            self.replayed = result
            proof = result.proof
            words = SAME if proof.holds else NOT_SAME
            background, text = SAME_COLOURS[words]
            self.result_label.setText(words)
            self.result_label.setStyleSheet(
                f"background: {background}; color: {text}; font-weight: bold; padding: 4px;"
            )
            wording = Wording(self.parts.notebook) if self.parts is not None else None
            self.result_reason.setText(wording.plain(proof.reason) if wording else proof.reason)
        self._done("Finished.")

    @Slot()
    def _on_stopped(self) -> None:
        self._done(STOPPED_TEXT)

    @Slot(str)
    def _on_failed(self, error: str) -> None:
        self._done(f"Couldn't finish the replay: {error}")

    def _done(self, status: str) -> None:
        self.running = None
        self.busy = False
        self.status_label.setText(status)
        self.stop_button.setEnabled(False)
        self._update_replay()

    def detail_lines(self) -> tuple[str, ...]:
        return tuple(
            item.text() for i in range(self.details.count()) if (item := self.details.item(i))
        )

    def rows(self) -> tuple[tuple[str, ...], ...]:
        """The listed runs, as shown."""
        return tuple(
            tuple(item.text(c) for c in range(len(COLUMNS)))
            for i in range(self.list.topLevelItemCount())
            if (item := self.list.topLevelItem(i)) is not None
        )
