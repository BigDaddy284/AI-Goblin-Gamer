"""The lab at work on the Game tab (DESIGN.md §6 and §10).

"Start the lab" runs the demonstration (DESIGN.md §10) on the connected game, on the window's
lab worker (A-019): it connects, maps the game, makes and tests a cheat, turns every cheat
off, attempts a challenge from a clean start, shows the verdict and replays the pass. Every
frame it plays shows on the Game tab's screen, with the values it has named read out live and a
speed badge (AI vision, DESIGN.md §6.1), and each step appears as it is done beside the page of
the game's memory that holds the values it has named. What it
learned is handed to the window when it ends.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt, Slot
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.core import Capability, InvalidValueError
from ai_goblin_gamer.player.demonstration import (
    TITLES,
    Demonstration,
    DemoSettings,
    StepOutcome,
    demonstrate,
)
from ai_goblin_gamer.ui.attempt_view import NOT_YET, STOP
from ai_goblin_gamer.ui.lab_worker import LabJob, LabWorker, Say, Watch
from ai_goblin_gamer.ui.memory_grid_view import MemoryGridView
from ai_goblin_gamer.ui.vision import Vision
from ai_goblin_gamer.ui.vision_view import show_vision

START_LAB = "Start the lab"
WORKING_TEXT = "The lab is at work. Every input comes from the lab."
STOPPING_TEXT = "Stopping at the next frame."
STOPPED_TEXT = "Stopped. Every cheat is off; what the unfinished run learned wasn't kept."
STEP_COLOURS = {
    StepOutcome.DONE: "#2e7d32",
    StepOutcome.NOT_DONE: "#c62828",
    StepOutcome.SKIPPED: "#757575",
}


def summary(result: Demonstration) -> str:
    """How the demonstration ended, in a line."""
    if result.complete:
        return f"Finished: all {len(TITLES)} steps done."
    stuck = next((s for s in result.steps if s.outcome is not StepOutcome.DONE), None)
    if stuck is None:
        return "Finished."
    return f"Finished: step {stuck.number} ({stuck.title}) wasn't done."


class LabView(QWidget):
    """Start and stop the lab's demonstration and see what it is doing. Start and Stop only."""

    def __init__(
        self,
        worker: LabWorker | None = None,
        *,
        screen: QLabel | None = None,
        on_result: Callable[[Demonstration], None] | None = None,
        settings: DemoSettings | None = None,
    ) -> None:
        super().__init__()
        if worker is not None and not isinstance(worker, LabWorker):
            raise InvalidValueError(f"expected a LabWorker or None, got {worker!r}")
        if screen is not None and not isinstance(screen, QLabel):
            raise InvalidValueError(f"expected a QLabel or None, got {screen!r}")
        if on_result is not None and not callable(on_result):
            raise InvalidValueError("on_result must be a function that takes the Demonstration")
        if settings is not None and not isinstance(settings, DemoSettings):
            raise InvalidValueError(f"expected DemoSettings or None, got {settings!r}")
        self.worker = worker if worker is not None else LabWorker()
        self.on_result = on_result
        self.settings = settings
        self.adapter: EmulatorAdapter | None = None
        self.result: Demonstration | None = None
        self.frames = 0
        self.vision: Vision | None = None  # what the lab sees now (AI vision)
        self.busy = False  # this view's demonstration is running
        self.running: LabJob | None = None
        self._reason = "connect to the emulator first"
        self._build(screen)
        self.worker.busy_changed.connect(self._worker_busy)
        self._update_start()

    def _build(self, screen: QLabel | None) -> None:
        self.start_button = QPushButton(START_LAB)
        self.start_button.setObjectName("startLab")
        self.start_button.clicked.connect(self.start)
        self.stop_button = QPushButton(STOP)
        self.stop_button.setObjectName("stopLab")
        self.stop_button.clicked.connect(self.stop)
        self.stop_button.setEnabled(False)
        self.ready_label = QLabel()
        self.ready_label.setObjectName("labReady")
        self.ready_label.setWordWrap(True)
        self.status_label = QLabel()
        self.status_label.setObjectName("labStatus")
        self.status_label.setWordWrap(True)
        self.frames_label = QLabel()
        self.frames_label.setObjectName("labFrames")
        self.steps = QListWidget()
        self.steps.setObjectName("labSteps")
        self.steps.setWordWrap(True)
        self.screen_label = screen if screen is not None else QLabel()
        self.memory = MemoryGridView()  # the game's memory, the named values picked out

        buttons = QHBoxLayout()
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.stop_button)
        buttons.addWidget(self.ready_label, stretch=1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(buttons)
        layout.addWidget(self.status_label)
        layout.addWidget(self.frames_label)
        side = QSplitter(Qt.Orientation.Horizontal)
        side.setObjectName("labSide")
        side.addWidget(self.steps)
        side.addWidget(self.memory)
        side.setStretchFactor(0, 3)
        side.setStretchFactor(1, 2)
        layout.addWidget(side, stretch=1)
        if screen is None:
            layout.addWidget(self.screen_label)

    # --- readiness ----------------------------------------------------------------------------

    def set_ready(self, adapter: EmulatorAdapter | None, reason: str = "") -> None:
        """The connected game, or None with why the lab can't start yet."""
        if adapter is not None and not isinstance(adapter, EmulatorAdapter):
            raise InvalidValueError(f"expected an EmulatorAdapter or None, got {adapter!r}")
        if adapter is None and (not isinstance(reason, str) or not reason.strip()):
            raise InvalidValueError("say why the lab can't start yet")
        self.adapter = adapter
        self._reason = reason
        self._update_start()

    def _update_start(self) -> None:
        self.ready_label.setText("" if self.adapter is not None else NOT_YET + self._reason)
        self.start_button.setEnabled(self.adapter is not None and not self.worker.busy)

    @Slot(bool)
    def _worker_busy(self, _busy: bool) -> None:
        self._update_start()

    # --- running ------------------------------------------------------------------------------

    def start(self) -> bool:
        """Start the demonstration on the lab worker. False if it can't start now."""
        adapter, settings = self.adapter, self.settings
        if adapter is None or self.worker.busy:
            return False
        self.busy = True
        self.result = None
        self.frames = 0
        self.vision = None
        self.steps.clear()
        if adapter.capabilities.supports(Capability.READ_MEMORY):
            self.memory.clear()
        else:
            self.memory.show_unreadable()
        self.frames_label.setText("")
        self.status_label.setText(WORKING_TEXT)
        self.stop_button.setEnabled(True)
        running = LabJob()
        running.vision.connect(self._on_vision)
        running.frame.connect(self._on_frame)
        running.line.connect(self._on_step)
        running.finished.connect(self._on_finished)
        running.stopped.connect(self._on_stopped)
        running.failed.connect(self._on_failed)
        self.running = running

        def work(watch: Watch, say: Say) -> Demonstration:
            adapter.watch_frames(watch.frames)  # every frame the lab plays, whatever plays it
            try:
                return demonstrate(adapter, settings=settings, say=say, look=watch.look)
            finally:
                adapter.watch_frames(None)

        self.worker.start(running, adapter, work)
        return True

    def stop(self) -> None:
        """Stop at the next frame the lab plays."""
        if not self.busy:
            return
        self.worker.stop()
        self.stop_button.setEnabled(False)
        self.status_label.setText(STOPPING_TEXT)

    @Slot(int, int, object)
    def _on_frame(self, watched: int, frame: int, image: object) -> None:
        self.frames = watched
        text = f"Frames the lab has played: {watched}"
        if frame >= 0:
            text += f" (game frame {frame})"
        self.frames_label.setText(text)
        show_vision(self.screen_label, image, self.vision)

    @Slot(object)
    def _on_vision(self, vision: object) -> None:
        if isinstance(vision, Vision):
            self.vision = vision
            if vision.memory is not None:
                self.memory.show_grid(vision.memory)

    @Slot(str)
    def _on_step(self, text: str) -> None:
        item = QListWidgetItem(text)
        self.steps.addItem(item)
        self.steps.scrollToItem(item)

    @Slot(object)
    def _on_finished(self, result: object) -> None:
        if isinstance(result, Demonstration):
            self.result = result
            self._colour(result)
            self._done(summary(result))
            if self.on_result is not None:
                self.on_result(result)
        else:
            self._done("Finished.")

    @Slot()
    def _on_stopped(self) -> None:
        self._done(STOPPED_TEXT)

    @Slot(str)
    def _on_failed(self, error: str) -> None:
        self._done(f"The lab couldn't go on: {error}")

    def _colour(self, result: Demonstration) -> None:
        for step in result.steps:
            item = self.steps.item(step.number - 1)
            if item is not None:
                item.setForeground(QBrush(QColor(STEP_COLOURS[step.outcome])))

    def _done(self, status: str) -> None:
        self.running = None
        self.busy = False
        self.status_label.setText(status)
        self.stop_button.setEnabled(False)
        self._update_start()

    def step_texts(self) -> tuple[str, ...]:
        return tuple(item.text() for i in range(self.steps.count()) if (item := self.steps.item(i)))
