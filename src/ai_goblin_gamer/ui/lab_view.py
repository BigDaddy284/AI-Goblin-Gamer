"""The lab at work on the Game tab (DESIGN.md §6 and §10).

"Take over from here" is the hand-over (CLAUDE.md §6, the user's decision of 10 December 2026):
the user brings the game to its starting moment in EmuHawk with the emulator's own controls,
pauses there and presses it; the lab takes the game at that press (``take_over``, before
anything else is asked of the emulator) and the user does not touch the game after it. It then
runs the demonstration (DESIGN.md §10) on the connected game, on the window's lab worker
(A-019): it connects, maps the game, makes and tests a cheat, turns every cheat
off, attempts a challenge from a clean start, shows the verdict and replays the pass. Every
frame it plays shows on the Game tab's screen, with the values it has named read out live and a
speed badge (AI vision, DESIGN.md §6.1), and each step appears as it is done beside the page of
the game's memory that holds the values it has named. What it
learned is handed to the window when it ends.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Slot
from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle
from ai_goblin_gamer.challenges import Challenge, CountedRun, watching_runs
from ai_goblin_gamer.core import Capability, GameId, GoblinError, InvalidValueError
from ai_goblin_gamer.player import watching_thoughts
from ai_goblin_gamer.player.demonstration import (
    TITLES,
    Demonstration,
    DemoSettings,
    StepOutcome,
    demonstrate,
    run_plan,
)
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.ui.attempt_view import NOT_YET, STOP
from ai_goblin_gamer.ui.cards import Card
from ai_goblin_gamer.ui.chart_view import ChartView
from ai_goblin_gamer.ui.charts import Chart, charts
from ai_goblin_gamer.ui.console_view import LabConsole
from ai_goblin_gamer.ui.end_card import end_card
from ai_goblin_gamer.ui.end_card_view import EndCardView
from ai_goblin_gamer.ui.lab_worker import LabJob, LabWorker, Say, Watch
from ai_goblin_gamer.ui.memory_grid_view import MemoryGridView
from ai_goblin_gamer.ui.run_strip import Strip
from ai_goblin_gamer.ui.run_strip_view import RunStripView
from ai_goblin_gamer.ui.sections import BELOW, RIGHT, Section
from ai_goblin_gamer.ui.session_view import (
    RuleLine,
    clock_text,
    rule_lines,
    step_label,
    stopped_label,
    summary,
)
from ai_goblin_gamer.ui.show_recorder import ShowRecorder, free_path, video_name
from ai_goblin_gamer.ui.thinking_tree import Thought
from ai_goblin_gamer.ui.thinking_view import ThinkingView
from ai_goblin_gamer.ui.vision import Vision
from ai_goblin_gamer.ui.vision_view import show_vision
from ai_goblin_gamer.understanding import Finding, Notebook

START_LAB = "Take over from here"
# Shown under the buttons while a game is connected and the lab is not at work (T-751c).
HAND_OVER_HINT = (
    "EmuHawk is paused while the lab is connected. In EmuHawk, unpause (the Pause key), play "
    "to the moment the lab should start from, pause there, then press Take over from here and "
    "leave the game to the lab. To start the game again, use Emulation > Hard Reset in EmuHawk "
    "(Reboot Core breaks the connection)."
)
CANT_TAKE_OVER = (
    "The lab can't take the game over: {}. A starting point must be a moment nothing has "
    "changed. Close EmuHawk, start it again from the Game tab, play to the moment and press "
    "Take over from here."
)
COULDNT_TAKE_OVER = "The lab couldn't take the game over: {}"
WORKING_TEXT = "The lab is at work. Every input comes from the lab."
STOPPING_TEXT = "Stopping at the next frame."
STOPPED_TEXT = "Stopped. Every cheat is off; what the unfinished run learned wasn't kept."
STEP_COLOURS = {
    StepOutcome.DONE: "#2e7d32",
    StepOutcome.NOT_DONE: "#c62828",
    StepOutcome.SKIPPED: "#757575",
}


TICKED = "\u2713"  # a check mark
NOT_YET_TICKED = "\u25cb"  # an open circle
MET_COLOUR = "#2e7d32"
# What the rules panel's lines mean: whether the lab can judge each part, not whether it is kept.
CAN_JUDGE = ": the lab can judge this"
CANT_JUDGE_YET = ": the lab can't judge this yet"
RULES_KEY = f"{TICKED} the lab can judge this   {NOT_YET_TICKED} it can't yet (hover for why)"
# Whether the challenge is being played, from the steps finished (T-703).
NOT_PLAYED_YET = (
    "Not being played yet: the lab is still learning the game. This is the challenge it will try."
)
BEING_PLAYED = "Being played now, with no cheats."
PLAYED = "Played. The verdict is in the steps."
STOPPED_WHILE_PLAYED = "Stopped while it was being played: there is no verdict."
# Step 5, the counted run, was skipped: the lab stopped before it (T-703b).
NOT_PLAYED = "Not played: the lab stopped before the challenge. The steps say why."
PLAYING_AFTER = 4  # steps finished when step 5, the counted run, is under way
CHALLENGE_STEP = PLAYING_AFTER + 1  # the step that plays the counted run
CLOCK_MS = 1000
RECORD = "Record a video"
NO_VIDEOS_FOLDER = "There is no folder to keep videos in."
RECORDING = "Recording a video to "
VIDEO_SAVED = "Video saved: "
NOT_RECORDED = "Couldn't record a video (the lab runs anyway): "
RECORDING_STOPPED = "The video stopped recording: "
END_HOLD_S = 3.0  # how long a video goes on after a finish, on the end card
CARD_SECONDS = 4.0  # how long the newest card stays drawn on the screen
CARD_STYLE = "background: #19193c; color: white; padding: 6px; border-radius: 6px;"
# T-756a: the proved run shown again in the emulator at normal speed, from the starting point.
WATCH_RUN = "Watch the run"
WATCH_READY = (
    "Show the proved run in the emulator at normal speed, from your starting point. It counts "
    "for nothing."
)
WATCH_OFF = "Can't show the run yet: {}."
NEED_PROVED_RUN = "there is no proved run (the lab's seven steps give one when they prove it)"
NEED_STARTING_POINT = "there is no starting point (Take over from here gives one)"
NEED_CONNECTED = "the emulator isn't connected"
NEED_IDLE = "a job is running"
WATCH_CHEAT_ON = "a cheat is on: the run is shown with none"
SHOWING_TEXT = "Showing the proved run at normal speed: frame {} of {}"
SHOWN_TEXT = (
    "The run ended here, at frame {} ({} min {} s of play). Press Watch the run to see it again."
)
SHOWN_STOPPED_TEXT = "Stopped showing the run at frame {} of {}."
WATCH_FAILED = "The lab couldn't go on: {}"
FRAMES_A_SECOND = 60  # as step 5's line counts its minutes and seconds of play


@dataclass(frozen=True, slots=True)
class Shown:
    """What the job that shows the proved run did (T-756a): the run's frames it played, or
    refused (a cheat on), having played none."""

    frames: int
    refused: bool = False


def show_run(
    adapter: EmulatorAdapter,
    run: CountedRun,
    start: StateHandle,
    watch: Watch,
    at: list[int] | None = None,
) -> Shown:
    """Play ``run``'s inputs on ``adapter`` from ``start``, one a frame, in order (T-756a).

    Refused, with nothing played, while anything runs before frames (a cheat on). Otherwise it
    loads ``start``, then for each input holds those buttons and advances one frame, each frame
    told to ``watch`` (which stops it at the next frame once Stop is pressed); at the end, or
    however it ends, no button is held and the game is left where it is. It writes nothing and
    judges nothing. ``at[0]``, if given, is kept as the run's frames played so far.
    """
    if adapter.frame_hooks:
        return Shown(0, refused=True)
    named = {b.name: b for b in adapter.capabilities.buttons}
    unknown = sorted({name for step in run.inputs for name in step} - set(named))
    if unknown:
        raise InvalidValueError(
            f"the run holds buttons this emulator doesn't have ({', '.join(unknown)})"
        )
    played = at if at is not None else [0]
    played[0] = 0
    adapter.watch_frames(watch.frames)  # each frame to the window; Stop at the next one
    try:
        adapter.load_state(start)
        for number, step in enumerate(run.inputs, start=1):
            adapter.set_buttons(named[name] for name in step)
            played[0] = number  # the frame is played even if Stop is heard just after it
            adapter.advance_frames(1)
    finally:
        with contextlib.suppress(GoblinError):
            adapter.set_buttons(frozenset())  # nothing left held, however it ended
        adapter.watch_frames(None)
    return Shown(played[0])


def play_time(frames: int) -> tuple[int, int]:
    """Minutes and seconds of play in ``frames`` (whole seconds, rounded down), as step 5's
    line says them."""
    minutes, seconds = divmod(frames // FRAMES_A_SECOND, 60)
    return minutes, seconds


def rules_phase(finished: int, *, ended: bool = False, skipped: bool = False) -> str:
    """Whether the challenge is being played, once ``finished`` steps are done.

    ``ended``: the job was stopped or failed with that many steps done. ``skipped``: step 5,
    the counted run, was skipped, so it was never played: ``NOT_PLAYED`` from there on. (A job
    that finished goes by its result instead.)
    """
    if isinstance(finished, bool) or not isinstance(finished, int) or finished < 0:
        raise InvalidValueError(f"finished must be a whole number >= 0, got {finished!r}")
    if finished < PLAYING_AFTER:
        return NOT_PLAYED_YET
    if skipped:
        return NOT_PLAYED
    if finished == PLAYING_AFTER:
        return STOPPED_WHILE_PLAYED if ended else BEING_PLAYED
    return PLAYED


class LabView(QWidget):
    """Start and stop the lab's demonstration and see what it is doing. Start and Stop only."""

    def __init__(  # noqa: PLR0913 - the view's parts, each a keyword after the worker
        self,
        worker: LabWorker | None = None,
        *,
        screen: QLabel | None = None,
        on_result: Callable[[Demonstration], None] | None = None,
        on_findings: Callable[[tuple[Finding, ...], GameId], None] | None = None,
        kept: Callable[[], Notebook | None] | None = None,
        settings: DemoSettings | None = None,
        clock: Callable[[], float] = time.monotonic,
        lay_out_sections: bool = True,
        store: Callable[[], GameStore | None] | None = None,
    ) -> None:
        """``lay_out_sections``: False leaves the sections (``sections()``) for the owner to
        place, and this view is then only Start, Stop and the lab's own lines. ``store`` gives
        the game's store, where the lab keeps its network between runs (T-734)."""
        super().__init__()
        if worker is not None and not isinstance(worker, LabWorker):
            raise InvalidValueError(f"expected a LabWorker or None, got {worker!r}")
        if screen is not None and not isinstance(screen, QLabel):
            raise InvalidValueError(f"expected a QLabel or None, got {screen!r}")
        if on_result is not None and not callable(on_result):
            raise InvalidValueError("on_result must be a function that takes the Demonstration")
        if on_findings is not None and not callable(on_findings):
            raise InvalidValueError(
                "on_findings must be a function that takes a batch of findings and a game"
            )
        if kept is not None and not callable(kept):
            raise InvalidValueError("kept must be a function that gives the notebook kept")
        if store is not None and not callable(store):
            raise InvalidValueError("store must be a function that gives the game's store")
        if settings is not None and not isinstance(settings, DemoSettings):
            raise InvalidValueError(f"expected DemoSettings or None, got {settings!r}")
        if not callable(clock):
            raise InvalidValueError("clock must be a function that gives seconds")
        if not isinstance(lay_out_sections, bool):
            raise InvalidValueError("lay_out_sections must be True or False")
        self.worker = worker if worker is not None else LabWorker()
        self.clock = clock
        self.started_at: float | None = None
        self.ended_at: float | None = None
        self.on_result = on_result
        # Told each batch of findings the lab records, in order, with their game (T-712).
        self.on_findings = on_findings
        self.kept = kept  # gives what is kept for the game, for the lab to pick up from
        self.store = store  # gives the game's store, where the network is kept (T-734)
        self.settings = settings
        self.adapter: EmulatorAdapter | None = None
        self.result: Demonstration | None = None
        self.frames = 0
        self.vision: Vision | None = None  # what the lab sees now (AI vision)
        self.busy = False  # this view's demonstration is running
        self.running: LabJob | None = None
        self.stopping = False  # Stop was pressed and the job hasn't ended yet
        self.skipped = False  # this job said step 5, the counted run, as skipped (T-703b)
        self._reason = "connect to the emulator first"
        self.videos_folder: Path | None = None  # where show-mode videos are kept, if anywhere
        self.recorder: ShowRecorder | None = None  # the video being recorded, while it is
        self.end_hold_s = END_HOLD_S
        # Ends a video that has gone on through the end card. Precise: never early.
        self.ending = QTimer(self)
        self.ending.setSingleShot(True)
        self.ending.setTimerType(Qt.TimerType.PreciseTimer)
        self.ending.timeout.connect(self.end_video)
        self.now: Callable[[], datetime] = datetime.now  # for a video's name
        self._build(screen, lay_out_sections)
        self._may_narrow(self.start_button)
        self.worker.busy_changed.connect(self._worker_busy)
        self._update_start()

    @property
    def titles(self) -> tuple[str, ...]:
        """The steps' titles the runner uses with the view's settings (T-755b)."""
        return run_plan(self.settings)[0]

    @property
    def challenge(self) -> Challenge:
        """The challenge step 5 plays with the view's settings (T-755b)."""
        return run_plan(self.settings)[1]

    def _build(self, screen: QLabel | None, lay_out_sections: bool) -> None:
        self.start_button = QPushButton(START_LAB)
        self.start_button.setObjectName("startLab")
        self.start_button.clicked.connect(self.start)
        self.stop_button = QPushButton(STOP)
        self.stop_button.setObjectName("stopLab")
        self.stop_button.clicked.connect(self.stop)
        self.stop_button.setEnabled(False)
        self._build_watch()
        self._build_recording()
        self.ready_label = QLabel()
        self.ready_label.setObjectName("labReady")
        self.ready_label.setWordWrap(True)
        self.hint_label = self._label("labHint", HAND_OVER_HINT)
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
        self.console = LabConsole()  # what the lab records, as it records it
        self._build_session()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(self._buttons())
        layout.addLayout(self._watch_row())
        layout.addWidget(self.hint_label)
        layout.addWidget(self.status_label)
        layout.addWidget(self.frames_label)
        layout.addWidget(self.video_label)
        session = QHBoxLayout()
        session.addWidget(self.step_label, stretch=1)
        session.addWidget(self.clock_label)
        layout.addLayout(session)
        layout.addWidget(self.run_strip)
        layout.addWidget(self.end_card)
        layout.addWidget(self.card_banner)
        if not lay_out_sections:  # the owner places them (T-629b)
            return
        layout.addWidget(self._panels(), stretch=1)
        if screen is None:  # on its own: the screen with the thinking-ahead tree beside it
            seen = QSplitter(Qt.Orientation.Horizontal)
            seen.addWidget(self.screen_label)
            seen.addWidget(self.thinking)
            layout.addWidget(seen)

    def _buttons(self) -> QHBoxLayout:
        """Take over, Stop, the record switch and the ready line."""
        buttons = QHBoxLayout()
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.stop_button)
        buttons.addWidget(self.record_box)
        buttons.addWidget(self.ready_label, stretch=1)
        return buttons

    def _watch_row(self) -> QHBoxLayout:
        """Watch the run, on a short row of its own right under Take over and Stop (T-756a,
        plan change 2): in the buttons' row it made the window's least width larger."""
        row = QHBoxLayout()
        row.addWidget(self.watch_button)
        row.addStretch(1)
        return row

    def _may_narrow(self, button: QPushButton) -> None:
        """The start button's text is longer than its old "Start the lab" (T-751c, plan change
        1): it gives up width when the window is narrow, down to the Stop button's, so the
        window needs no more room than before. Whole at the window's usual size."""
        policy = button.sizePolicy()
        policy.setHorizontalPolicy(QSizePolicy.Policy.Preferred)
        button.setSizePolicy(policy)
        button.setMinimumWidth(self.stop_button.minimumSizeHint().width())

    @staticmethod
    def _label(name: str, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName(name)
        label.setWordWrap(True)
        return label

    def sections(self) -> tuple[Section, ...]:
        """What this view shows besides its own lines, for an owner that places them itself:
        beside the screen from the top, then below it from the left."""
        return (
            Section("thinking", "Thinking ahead", self.thinking, RIGHT, 2),
            Section("rules", "The rules", self.rules_panel, RIGHT, 1),
            Section("cards", "Discoveries and decisions", self.cards, RIGHT, 1),
            Section("memory", "The game's memory", self.memory, RIGHT, 3),
            Section("steps", "Steps", self.steps, BELOW),
            Section("console", "Console", self.console, BELOW),
            Section("charts", "Charts", self.charts, BELOW),
        )

    def _panels(self) -> QSplitter:
        """The steps, the console and the charts on the left; the rules, cards and memory right."""
        right = QWidget()
        column = QVBoxLayout(right)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.rules_panel, stretch=1)
        column.addWidget(self.cards, stretch=1)
        column.addWidget(self.memory, stretch=3)
        side = QSplitter(Qt.Orientation.Horizontal)
        side.setObjectName("labSide")
        left = QSplitter(Qt.Orientation.Vertical)
        left.setObjectName("labLeft")
        left.addWidget(self.steps)
        left.addWidget(self.console)
        left.addWidget(self.charts)
        side.addWidget(left)
        side.addWidget(right)
        side.setStretchFactor(0, 3)
        side.setStretchFactor(1, 2)
        return side

    def _build_watch(self) -> None:
        """Watch the run, beside Stop (T-756a), and what it keeps while it shows the run."""
        self.watching = False  # the proved run is being shown
        self._shown_at = [0]  # the run's frames shown so far, kept by the showing job
        self.watch_button = QPushButton(WATCH_RUN)
        self.watch_button.setObjectName("watchRun")
        self.watch_button.clicked.connect(self.watch_run)
        self.watch_button.setEnabled(False)

    def _build_recording(self) -> None:
        """The record switch and the line that says where the video is (T-620b)."""
        self.record_box = QCheckBox(RECORD)
        self.record_box.setObjectName("labRecord")
        self.record_box.setEnabled(False)
        self.record_box.setToolTip(NO_VIDEOS_FOLDER)
        self.video_label = QLabel()
        self.video_label.setObjectName("labVideo")
        self.video_label.setWordWrap(True)
        self.video_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

    def _build_session(self) -> None:
        """The step label, the session clock and the rules checklist (DESIGN.md §6.1)."""
        self.step_label = QLabel()
        self.step_label.setObjectName("labStep")
        bigger = QFont(self.step_label.font())
        bigger.setBold(True)
        bigger.setPointSizeF(bigger.pointSizeF() * 1.3)
        self.step_label.setFont(bigger)
        self.clock_label = QLabel()
        self.clock_label.setObjectName("labClock")
        self.clock_label.setFont(bigger)
        self.rules_title = QLabel(f"The rules: {self.challenge.name}")
        self.rules_title.setObjectName("labRulesTitle")
        self.rules_title.setWordWrap(True)
        self.rules_phase = QLabel(rules_phase(0))
        self.rules_phase.setObjectName("labRulesPhase")
        self.rules_phase.setWordWrap(True)
        self.rules = QListWidget()
        self.rules.setObjectName("labRules")
        self._show_rules(rule_lines(self.challenge, None))
        self.rules_key = QLabel(RULES_KEY)
        self.rules_key.setObjectName("labRulesKey")
        self.rules_panel = QWidget()  # the rules under their title: one section
        titled = QVBoxLayout(self.rules_panel)
        titled.setContentsMargins(0, 0, 0, 0)
        titled.addWidget(self.rules_title)
        titled.addWidget(self.rules_phase)
        titled.addWidget(self.rules, stretch=1)
        titled.addWidget(self.rules_key)
        self.card_banner = QLabel()
        self.card_banner.setObjectName("labCard")
        self.card_banner.setWordWrap(True)
        self.card_banner.setStyleSheet(CARD_STYLE)
        self.card_banner.hide()
        self.cards = QListWidget()
        self.cards.setObjectName("labCards")
        self.cards.setWordWrap(True)
        self.charts = ChartView()
        self.thinking = ThinkingView()
        self.run_strip = RunStripView()  # the counted run being played: its route and counters
        self.end_card = EndCardView()  # "You have mastered …", once a pass is proven
        self.card: Card | None = None  # the newest card, and when it came
        self.card_at = 0.0
        self.timer = QTimer(self)
        self.timer.setInterval(CLOCK_MS)
        self.timer.timeout.connect(self.tick)

    def _show_rules(self, lines: tuple[RuleLine, ...]) -> None:
        self.rules.clear()
        for line in lines:
            mark, ending = (TICKED, CAN_JUDGE) if line.met else (NOT_YET_TICKED, CANT_JUDGE_YET)
            item = QListWidgetItem(f"{mark} {line.text}{ending}")
            item.setToolTip(line.reason)
            if line.met:
                item.setForeground(QBrush(QColor(MET_COLOUR)))
            self.rules.addItem(item)

    @Slot()
    def tick(self) -> None:
        """Bring the session clock up to date (each second while the lab works)."""
        if self.started_at is None:
            self.clock_label.setText("")
            return
        now = self.ended_at if self.ended_at is not None else self.clock()
        self.clock_label.setText(clock_text(max(0.0, now - self.started_at)))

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

    def set_videos_folder(self, folder: Path | None) -> None:
        """Where show-mode videos are kept (made when the first is recorded); None: nowhere,
        so the record switch is off."""
        if folder is not None and not isinstance(folder, Path):
            raise InvalidValueError(f"expected a folder Path or None, got {folder!r}")
        self.videos_folder = folder
        self.record_box.setEnabled(folder is not None)
        self.record_box.setToolTip(NO_VIDEOS_FOLDER if folder is None else f"Kept in {folder}")
        if folder is None:
            self.record_box.setChecked(False)

    def _start_recording(self, adapter: EmulatorAdapter) -> None:
        folder = self.videos_folder
        self.video_label.setText("")
        if folder is None or not self.record_box.isChecked():
            return
        try:
            folder.mkdir(parents=True, exist_ok=True)
            path = free_path(folder, video_name(adapter.game_id(), self.now()))
            recorder = ShowRecorder(self.window(), on_error=self._recording_failed)
            recorder.start(path)
        except (OSError, GoblinError) as error:  # the lab runs anyway
            self.video_label.setText(f"{NOT_RECORDED}{type(error).__name__}: {error}")
            return
        self.recorder = recorder
        self.video_label.setText(f"{RECORDING}{path}")

    def _recording_failed(self, why: str) -> None:
        recorder, self.recorder = self.recorder, None
        kept = ", ".join(str(p) for p in recorder.paths) if recorder is not None else ""
        self.video_label.setText(f"{RECORDING_STOPPED}{why}. What was recorded: {kept}")

    @Slot()
    def end_video(self) -> None:
        """End the video being recorded, if one is: now, with the window as it is."""
        self.ending.stop()
        recorder, self.recorder = self.recorder, None
        if recorder is None:
            return
        paths = recorder.stop()
        saved = ", ".join(str(p) for p in paths)
        if recorder.error is not None:
            self.video_label.setText(f"{RECORDING_STOPPED}{recorder.error}. Kept: {saved}")
        else:
            self.video_label.setText(f"{VIDEO_SAVED}{saved}")

    def _update_start(self) -> None:
        self.ready_label.setText("" if self.adapter is not None else NOT_YET + self._reason)
        self.start_button.setEnabled(self.adapter is not None and not self.worker.busy)
        # How to hand the game over: while a game is connected and the lab is not at work.
        self.hint_label.setHidden(self.adapter is None or self.busy or self.worker.busy)
        missing = self.watch_missing()
        self.watch_button.setEnabled(not missing)
        self.watch_button.setToolTip(
            WATCH_OFF.format("; ".join(missing)) if missing else WATCH_READY
        )

    def watch_missing(self) -> tuple[str, ...]:
        """What Watch the run waits for (T-756a): nothing when it can be pressed."""
        result, adapter = self.result, self.adapter
        missing = []
        if result is None or result.run is None or not result.run.proven:
            missing.append(NEED_PROVED_RUN)
        if result is None or result.start is None:
            missing.append(NEED_STARTING_POINT)
        if adapter is None or not adapter.is_connected:
            missing.append(NEED_CONNECTED)
        if self.worker.busy or self.busy or self.watching:
            missing.append(NEED_IDLE)
        return tuple(missing)

    @Slot(bool)
    def _worker_busy(self, _busy: bool) -> None:
        self._update_start()

    # --- running ------------------------------------------------------------------------------

    def _job(self) -> LabJob:
        """A new job, its messages connected to this view."""
        running = LabJob()
        running.vision.connect(self._on_vision)
        running.frame.connect(self._on_frame)
        running.line.connect(self._on_step)
        running.now.connect(self._on_now)
        running.rules.connect(self._on_rules)
        running.charts.connect(self._on_charts)
        running.thinking.connect(self._on_thinking)
        running.strip.connect(self._on_strip)
        running.consoles.connect(self._on_consoles)
        running.findings.connect(self._on_findings)
        running.card.connect(self._on_card)
        running.finished.connect(self._on_finished)
        running.stopped.connect(self._on_stopped)
        running.failed.connect(self._on_failed)
        return running

    def start(self) -> bool:
        """Start the demonstration on the lab worker. False if it can't start now."""
        adapter, settings = self.adapter, self.settings
        if adapter is None or self.worker.busy:
            return False
        if not self._take_over(adapter):
            return False
        self.end_video()  # one still going on through the last run's end card
        self.busy = True
        self.stopping = False
        self.skipped = False
        self.result = None
        self.frames = 0
        self.vision = None
        self.steps.clear()
        self.console.clear()
        self.cards.clear()
        self.card = None
        self.card_banner.hide()
        self.charts.clear()
        self.thinking.clear()
        self.run_strip.clear()
        self.end_card.clear()
        self.started_at, self.ended_at = self.clock(), None
        self.step_label.setText(step_label(0, self.titles))
        self.rules_phase.setText(rules_phase(0))
        self._show_rules(rule_lines(self.challenge, None))
        self.tick()
        self.timer.start()
        if adapter.capabilities.supports(Capability.READ_MEMORY):
            self.memory.clear()
        else:
            self.memory.show_unreadable()
        self.frames_label.setText("")
        self.status_label.setText(WORKING_TEXT)
        self.stop_button.setEnabled(True)
        running = self._job()
        self.running = running
        self._start_recording(adapter)
        known = self._known()
        store = self._store(adapter)

        def work(watch: Watch, say: Say, now: Say) -> Demonstration:
            def look(notebook: Notebook) -> None:  # after each step, on the worker thread
                watch.look(notebook)
                running.rules.emit(rule_lines(self.challenge, notebook))
                running.charts.emit(charts(notebook))

            adapter.watch_frames(watch.frames)  # every frame the lab plays, whatever plays it
            try:
                # every plan it makes for the tree, each real frame of a counted run for the strip
                with watching_thoughts(watch.thought), watching_runs(watch.run):
                    return demonstrate(
                        adapter,
                        settings=settings,
                        say=say,
                        look=look,
                        decide=watch.decide,
                        known=known,
                        now=now,
                        store=store,
                    )
            finally:
                adapter.watch_frames(None)

        self.worker.start(running, adapter, work)
        return True

    def _take_over(self, adapter: EmulatorAdapter) -> bool:
        """The hand-over, here at the press, on the window's thread: the game stops where the
        user left it before anything else is asked of the emulator (the speed the worker sets
        can't move the moment). Refused: the status line says why and nothing else changes."""
        try:
            adapter.take_over()
        except InvalidValueError as error:
            self.status_label.setText(CANT_TAKE_OVER.format(error))
            return False
        except GoblinError as error:
            self.status_label.setText(COULDNT_TAKE_OVER.format(error))
            return False
        return True

    def _store(self, adapter: EmulatorAdapter) -> GameStore | None:
        """The game's store, for the network (T-734): only when it is this game's."""
        held = self.store() if self.store is not None else None
        if held is None or held.game != adapter.game_id():
            return None
        return held

    def _known(self) -> Notebook | None:
        """A copy of what is kept for the game, for the lab to pick up from. Its own copy: the
        window's notebook goes on changing on the window's thread while the lab works."""
        held = self.kept() if self.kept is not None else None
        if held is None:
            return None
        copy = Notebook(held.game)
        for finding in held:
            copy.record(finding)
        return copy

    def stop(self) -> None:
        """Stop at the next frame the lab plays."""
        if self.watching:  # the proved run being shown (T-756a): stopped at its next frame
            self.worker.stop()
            self.stop_button.setEnabled(False)
            return
        if not self.busy:
            return
        self.worker.stop()
        self.stop_button.setEnabled(False)
        self.stopping = True  # from here on it says it is stopping, as before
        self.status_label.setText(STOPPING_TEXT)

    @Slot(int, int, object)
    def _on_frame(self, watched: int, frame: int, image: object) -> None:
        self.frames = watched
        text = f"Frames the lab has played: {watched}"
        if frame >= 0:
            text += f" (game frame {frame})"
        self.frames_label.setText(text)
        show_vision(self.screen_label, image, self.vision, self.card_on_screen())

    def card_on_screen(self) -> str | None:
        """The newest card, for a few seconds after it came."""
        if self.card is None or self.clock() - self.card_at >= CARD_SECONDS:
            return None
        return self.card.title

    @Slot(object)
    def _on_card(self, card: object) -> None:
        if not isinstance(card, Card):
            return
        self.card, self.card_at = card, self.clock()
        self.card_banner.setText(card.title)
        self.card_banner.show()
        item = QListWidgetItem(card.title)
        self.cards.addItem(item)
        self.cards.scrollToItem(item)

    @Slot(object)
    def _on_consoles(self, lines: object) -> None:
        if isinstance(lines, tuple) and all(isinstance(line, str) for line in lines):
            self.console.add_many(lines)

    @Slot(object, object)
    def _on_findings(self, findings: object, game: object) -> None:
        """A batch of findings the job recorded: passed on, then acknowledged to the job, which
        hands over the next only then (T-712)."""
        told = self.on_findings
        try:
            if (
                told is not None
                and isinstance(findings, tuple)
                and findings
                and all(isinstance(f, Finding) for f in findings)
                and isinstance(game, GameId)
            ):
                told(findings, game)
        finally:
            job = self.sender()
            if isinstance(job, LabJob):
                job.acknowledge()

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
        done = self.steps.count()
        if done == CHALLENGE_STEP and text.split("\n", 1)[0].endswith(
            f": {StepOutcome.SKIPPED.value}"
        ):
            self.skipped = True
        self.rules_phase.setText(rules_phase(done, skipped=self.skipped))
        if done < len(TITLES):
            self.step_label.setText(step_label(done, self.titles))

    @Slot(str)
    def _on_now(self, text: str) -> None:
        """What the lab is doing right now, while it works (T-702)."""
        if self.busy and not self.stopping:
            self.status_label.setText(text)

    @Slot(object)
    def _on_rules(self, lines: object) -> None:
        if isinstance(lines, tuple) and all(isinstance(line, RuleLine) for line in lines):
            self._show_rules(lines)

    @Slot(object)
    def _on_thinking(self, thought: object) -> None:
        if isinstance(thought, Thought):
            self.thinking.show_thought(thought)

    @Slot(object)
    def _on_strip(self, strip: object) -> None:
        if isinstance(strip, Strip):
            self.run_strip.show_strip(strip)

    @Slot(object)
    def _on_charts(self, made: object) -> None:
        if isinstance(made, tuple) and all(isinstance(c, Chart) for c in made):
            self.charts.show_charts(made)

    @Slot(object)
    def _on_finished(self, result: object) -> None:
        if isinstance(result, Demonstration):
            self.result = result
            self._colour(result)
            self.step_label.setText(summary(result))
            card = (
                end_card(result.run, result.notebook)
                if result.run is not None and result.notebook is not None
                else None
            )
            if card is not None:
                self.end_card.show_card(card)
            # From the result itself: not played if it ended before step 5 or skipped it.
            steps = result.steps
            skipped = (
                len(steps) < CHALLENGE_STEP
                or steps[CHALLENGE_STEP - 1].outcome is StepOutcome.SKIPPED
            )
            self._done(summary(result), NOT_PLAYED if skipped else PLAYED)
            if self.on_result is not None:
                self.on_result(result)
        else:
            self.step_label.setText("Finished.")
            self._done("Finished.", NOT_PLAYED if self.skipped else PLAYED)

    @Slot()
    def _on_stopped(self) -> None:
        self.step_label.setText(stopped_label(self.steps.count(), titles=self.titles))
        self._done(STOPPED_TEXT, rules_phase(self.steps.count(), ended=True, skipped=self.skipped))

    @Slot(str)
    def _on_failed(self, error: str) -> None:
        self.step_label.setText(stopped_label(self.steps.count(), error=True, titles=self.titles))
        phase = rules_phase(self.steps.count(), ended=True, skipped=self.skipped)
        self._done(f"The lab couldn't go on: {error}", phase)

    def _colour(self, result: Demonstration) -> None:
        for step in result.steps:
            item = self.steps.item(step.number - 1)
            if item is not None:
                item.setForeground(QBrush(QColor(STEP_COLOURS[step.outcome])))

    def _done(self, status: str, phase: str) -> None:
        self.ended_at = self.clock()
        self.rules_phase.setText(phase)
        self.timer.stop()
        self.tick()  # the clock stands still from here
        self.running = None
        self.busy = False
        self.stopping = False
        self.status_label.setText(status)
        self.stop_button.setEnabled(False)
        self._update_start()
        if self.recorder is not None and self.end_card.card is not None and self.end_hold_s > 0:
            # The video goes on through the end card: the window as the user sees it, making
            # room for the card and then standing still, not one picture repeated.
            self.ending.start(round(self.end_hold_s * 1000))
        else:
            self.end_video()

    # --- watching the proved run (T-756a) ------------------------------------------------------

    def watch_run(self) -> bool:
        """Show the proved run in the emulator at normal speed from the starting point, on the
        lab worker. It counts for nothing: nothing is written, judged or kept, and the steps,
        the verdict, the end card and the rules stay as they are. False if it can't start."""
        result, adapter = self.result, self.adapter
        if self.watch_missing() or result is None or adapter is None:
            return False
        run, start = result.run, result.start
        if run is None or start is None:
            return False
        frames = len(run.inputs)
        at = self._shown_at
        at[0] = 0
        job = LabJob()
        job.frame.connect(self._on_shown_frame)
        job.finished.connect(self._on_shown)
        job.stopped.connect(self._on_shown_stopped)
        job.failed.connect(self._on_shown_failed)

        def work(watch: Watch, _say: Say) -> Shown:
            return show_run(adapter, run, start, watch, at)

        self.watching = True
        self.running = job
        self.status_label.setText(SHOWING_TEXT.format(0, f"{frames:,}"))
        if not self.worker.start(job, adapter, work, fast=False):
            self.watching = False
            self.running = None
            self._update_start()
            return False
        self.stop_button.setEnabled(True)
        self._update_start()
        return True

    def _shown_frames(self) -> int:
        result = self.result
        return len(result.run.inputs) if result is not None and result.run is not None else 0

    @Slot(int, int, object)
    def _on_shown_frame(self, watched: int, _frame: int, image: object) -> None:
        if not self.watching:
            return
        self.status_label.setText(SHOWING_TEXT.format(f"{watched:,}", f"{self._shown_frames():,}"))
        show_vision(self.screen_label, image, None)

    @Slot(object)
    def _on_shown(self, shown: object) -> None:
        if isinstance(shown, Shown) and shown.refused:
            self._shown_done(WATCH_CHEAT_ON)
            return
        frames = shown.frames if isinstance(shown, Shown) else self._shown_frames()
        minutes, seconds = play_time(frames)
        self._shown_done(SHOWN_TEXT.format(f"{frames:,}", minutes, seconds))

    @Slot()
    def _on_shown_stopped(self) -> None:
        shown = f"{self._shown_at[0]:,}"
        self._shown_done(SHOWN_STOPPED_TEXT.format(shown, f"{self._shown_frames():,}"))

    @Slot(str)
    def _on_shown_failed(self, error: str) -> None:
        self._shown_done(WATCH_FAILED.format(error))

    def _shown_done(self, status: str) -> None:
        self.watching = False
        self.running = None
        self.status_label.setText(status)
        self.stop_button.setEnabled(False)
        self._update_start()

    def step_texts(self) -> tuple[str, ...]:
        return tuple(item.text() for i in range(self.steps.count()) if (item := self.steps.item(i)))
