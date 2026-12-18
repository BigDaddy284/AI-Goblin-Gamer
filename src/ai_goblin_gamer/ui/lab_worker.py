"""The one worker thread the window's lab jobs run on: attempts and replays (A-019).

A job is a function ``work(watch, say)`` that plays on the emulator and returns its result; a
job that takes a third argument is also given ``now``, to say in one line what it is doing right
now inside a long step (T-702).
While it runs, the window leaves the emulator alone. The worker tells the window what the job
sees through a ``LabJob``'s signals, queued to the window's thread: frames (at most every
``update_ms`` milliseconds, with the screen when the emulator can capture it, and what the lab
sees: the values it has named, its speed and the page of memory they are on), lines, then the
result, "stopped" or the error. Stop is honoured at the job's next real frame.

The log has a line for each minute a job goes on (T-633): the first line of what the lab last
said it was doing, the frames played so far and the pace over that minute, so that a long step
and a stuck one don't look the same. It is written as the lab plays and as it says what it is
doing, so a long calculation that tells its stages is seen too (T-712).

The findings the lab records are handed to the window in batches (T-712), never one signal
each: a batch when ``BATCH_S`` seconds have gone by since the last, when ``BATCH`` wait, and
always before the job's end is told, so nothing recorded is lost and the window's thread is
never flooded. At most one batch is in flight: the next is handed over once the window has
taken the last (the lab view acknowledges it), after ``ACK_WAIT`` seconds without, or at once
when the job is stopped, so a window that is closed or busy never holds the lab for ever. The
log and the console get a batch's lines (``batch_lines``), each cut short.
"""

from __future__ import annotations

import inspect
import logging
import threading
import time
from collections.abc import Callable
from typing import cast

from PySide6.QtCore import QObject, Signal, Slot

from ai_goblin_gamer.adapters import MAX_SPEED_PERCENT, EmulatorAdapter
from ai_goblin_gamer.challenges import RunMoment
from ai_goblin_gamer.core import Capability, Frame, GoblinError, InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord
from ai_goblin_gamer.player import Plan, imagining
from ai_goblin_gamer.ui.cards import CardMaker
from ai_goblin_gamer.ui.console import batch_lines
from ai_goblin_gamer.ui.memory_grid import MemoryWatch
from ai_goblin_gamer.ui.run_strip import Strip, StripTracker
from ai_goblin_gamer.ui.thinking_tree import Thought
from ai_goblin_gamer.ui.vision import Readout, SpeedGauge, Vision, read_values, readouts
from ai_goblin_gamer.understanding import Finding, Notebook

UPDATE_MS = 50
# How long a job goes on waiting for an emulator that has gone quiet (a menu left open in
# EmuHawk holds the game up) before the link is given up.
PATIENCE_S = 300.0
NORMAL_SPEED_PERCENT = 100  # real time: what the emulator is put back to when a job ends
PROGRESS_S = 60.0  # the log says where a job is each time this much of it has gone by
BATCH = 200  # findings handed to the window at most at once
BATCH_S = 0.25  # seconds after the last hand-over that findings waiting are handed over
ACK_WAIT = 2.0  # seconds the next batch waits for the window to take the last, at most
ACK_POLL_S = 0.005  # how often that wait looks at the clock and at Stop (real seconds)

Say = Callable[[str], None]
Clock = Callable[[], float]


LOG = logging.getLogger(__name__)


class LabStoppedError(Exception):
    """Stop was pressed: the lab stops here; the unfinished run isn't judged or kept.

    Not a ``GoblinError``: the lab's own error handling must not take a stop for a failed
    experiment and carry on.
    """


class Watch:
    """Told what the lab plays: a run's frame records (call it), or the emulator's frames
    (``watch.frames``, an adapter frame watcher). Raises ``LabStoppedError`` once Stop was
    pressed; sends what it sees to the window at most every ``update_ms``."""

    def __init__(
        self,
        job: LabJob,
        adapter: EmulatorAdapter,
        stop: threading.Event,
        update_ms: int,
        clock: Clock = time.monotonic,
    ) -> None:
        self._job, self._adapter, self._stop, self._clock = job, adapter, stop, clock
        self._every = update_ms / 1000
        self._screen = adapter.capabilities.supports(Capability.SCREEN)
        self.watched = 0
        self.imagined = 0  # of those, the frames of futures the lab was imagining
        self._last = float("-inf")
        self._began = self._told = clock()  # when the job began; when the log last said where
        self._told_at = 0  # the frames watched then
        self._said = ""  # the last line the lab said
        self._readouts: tuple[Readout, ...] = ()
        self._gauge = SpeedGauge()
        self._now = self._began  # the clock's time at the newest frame watched
        # T-718: the memory panel's surveys go by the lab's clock, as read for each frame (the
        # clock is not asked once more for them)
        self._memory = MemoryWatch(adapter, lambda: self._now)
        self._notebook: Notebook | None = None  # the lab's notebook, watched for the console
        self._waiting: list[Finding] = []  # recorded in it and not yet handed to the window
        self._handed = self._began  # when findings were last handed over
        self._batches = 0  # batches handed over in this job
        self._cards = CardMaker()  # this job's discovery and decision cards
        self.thoughts = 0  # plans the lab has made in this job
        self._thought: Thought | None = None  # the newest, until it is sent
        self._strips = StripTracker()  # the counted run being played, as a run strip
        self._strip: Strip | None = None  # the newest, until it is sent

    @property
    def readouts(self) -> tuple[Readout, ...]:
        return self._readouts

    def look(self, notebook: Notebook) -> None:
        """Read out the values ``notebook`` names from now on (AI vision), and log each finding
        recorded in it from now on to the console (until the job ends)."""
        self._readouts = readouts(notebook)
        self.release()  # one notebook at a time: the newest the lab has
        notebook.watch(self._recorded)
        self._notebook = notebook

    def release(self) -> None:
        """Hand over every finding still waiting and stop watching the lab's notebook (the
        worker does this when the job ends, before its end is told)."""
        self.hand_over()
        if self._notebook is not None and self._notebook.watcher == self._recorded:
            self._notebook.watch(None)
        self._notebook = None

    def _recorded(self, finding: Finding) -> None:
        if self._notebook is None:
            return
        self._waiting.append(finding)
        card = self._cards.discovery(finding, self._notebook)
        if card is not None:
            self._job.card.emit(card)
        if len(self._waiting) >= BATCH:
            self.hand_over()
        else:
            self._due()

    def _due(self) -> None:
        """Hand the findings waiting over once ``BATCH_S`` seconds have gone by since the last
        hand-over (each time the worker tells the watch something)."""
        if self._waiting and self._clock() - self._handed >= BATCH_S:
            self.hand_over()

    def hand_over(self) -> None:
        """Hand the findings waiting to the window as one batch, in the order recorded (never
        more than ``BATCH``: they are handed over as soon as that many wait): in the log and on
        the console as the batch's lines, then the findings themselves with their game."""
        notebook = self._notebook
        if not self._waiting or notebook is None:
            return
        self._taken()
        self._handed = self._clock()
        batch, self._waiting = tuple(self._waiting), []
        lines = batch_lines(batch)
        for line in lines:
            LOG.info("Recorded: %s", line)
        self._batches += 1
        self._job.consoles.emit(lines)
        self._job.findings.emit(batch, notebook.game)

    def _taken(self) -> None:
        """Wait until the window has taken every batch handed over before (one batch in
        flight at most), ``ACK_WAIT`` seconds of the worker's clock at most, and not at all
        once Stop was pressed."""
        began = self._clock()
        while not self._job.taken(self._batches, ACK_POLL_S):
            if self._stop.is_set():
                return
            if self._clock() - began >= ACK_WAIT:
                LOG.warning(
                    "The window hadn't taken the last findings after %.0f s; the next are "
                    "handed over all the same",
                    ACK_WAIT,
                )
                return

    def said(self, text: str) -> None:
        """The lab said what it is doing (the worker passes each text on): the log's line for
        each minute gone by repeats the first line of the last one, so it is one line. It is
        written here too when a minute has gone by, so a calculation that plays no frames but
        says its stages is seen in the log (T-712)."""
        lines = text.splitlines()
        self._said = lines[0] if len(lines) > 1 else text
        now = self._clock()
        if now - self._told >= PROGRESS_S:
            self._tell(now)
        self._due()

    def decide(self, text: str) -> None:
        """The lab says a deliberate choice: a decision card (show mode)."""
        LOG.info("Decided: %s", text)
        self._job.card.emit(self._cards.decision(text))
        self._due()

    def thought(self, plan: Plan) -> None:
        """The lab thought ahead (a listener for ``watching_thoughts``): keep the newest plan,
        to send with the next screen update."""
        if not isinstance(plan, Plan):
            raise InvalidValueError(f"expected a Plan, got {plan!r}")
        self.thoughts += 1
        self._thought = Thought(plan, self.thoughts)
        self._due()

    def run(self, moment: RunMoment) -> None:
        """A real frame of a counted run or its replay (a listener for ``watching_runs``): keep
        the newest run strip, to send with the next screen update. How the run before ended is
        sent first, so that its last strip is never lost."""
        if not isinstance(moment, RunMoment):
            raise InvalidValueError(f"expected a RunMoment, got {moment!r}")
        if moment.number == 0:
            self.send_last()
        self._strip = self._strips.see(moment, self._notebook)
        self._due()

    def send_last(self) -> None:
        """Send the run strip not yet sent, if any (the worker does this when the job ends)."""
        if self._strip is not None:
            self._job.strip.emit(self._strip)
            self._strip = None

    def __call__(self, record: FrameRecord) -> None:
        self._seen(record.frame.number, 1)

    def frames(self, frame: Frame, count: int) -> None:
        self._seen(frame.number, count)

    def _seen(self, number: int, count: int) -> None:
        if self._stop.is_set():
            raise LabStoppedError("stopped")
        self.watched += count  # every frame the lab plays, imagined ones too
        thinking = imagining()
        if thinking:
            self.imagined += count
        now = self._now = self._clock()
        if now - self._told >= PROGRESS_S:
            self._tell(now)
        self._due()
        if thinking:
            return  # the screen shows the real game, never a future the lab is imagining
        if now - self._last >= self._every:
            self._last = now
            image = self._adapter.screen() if self._screen else None
            values = read_values(self._adapter, self._readouts) if self._readouts else ()
            speed = self._gauge.note(self.watched, now)
            self._job.vision.emit(Vision(values, speed, self._memory.look(self._readouts)))
            if self._thought is not None:
                self._job.thinking.emit(self._thought)
                self._thought = None
            self.send_last()
            self._job.frame.emit(self.watched, number, image)

    def _tell(self, now: float) -> None:
        """One line in the log: where the job is, a minute (or more) after the last."""
        frames, seconds = self.watched - self._told_at, now - self._told
        thinking = f" ({self.imagined} of them thinking ahead)" if self.imagined else ""
        LOG.info(
            "Still at work after %d min%s %d frames played so far%s, %d in the last %s (%.0f "
            "a second)",
            (now - self._began) // 60,
            f": {self._said}." if self._said else ".",
            self.watched,
            thinking,
            frames,
            "minute" if seconds < 2 * PROGRESS_S else f"{seconds / 60:.0f} minutes",
            frames / seconds,
        )
        self._told, self._told_at = now, self.watched


Work = Callable[[Watch, Say], object] | Callable[[Watch, Say, Say], object]


def _takes_now(work: Work) -> bool:
    """Whether ``work`` takes a third argument, ``now`` (T-702). A job that doesn't is called
    as before, with ``watch`` and ``say`` only."""
    try:
        parameters = inspect.signature(work).parameters.values()
    except (TypeError, ValueError):  # no signature to read: called as before
        return False
    kinds = [p.kind for p in parameters]
    positional = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    return inspect.Parameter.VAR_POSITIONAL in kinds or sum(k in positional for k in kinds) >= 3


def _fast(adapter: EmulatorAdapter, percent: int = MAX_SPEED_PERCENT) -> bool:
    """Ask the emulator for ``percent`` speed (its top speed unless told otherwise; T-756a's
    job, which shows the proved run, asks for ``NORMAL_SPEED_PERCENT``), where it controls
    speed. True once it is set; a refusal is logged and the job goes on at the emulator's own
    pace."""
    if not adapter.capabilities.supports(Capability.SPEED):
        return False
    try:
        adapter.set_speed(percent)
    except GoblinError as error:
        LOG.warning(
            "The emulator's speed could not be set to %d%%; the lab works at the emulator's "
            "own pace: %s",
            percent,
            error,
        )
        return False
    return True


def _normal(adapter: EmulatorAdapter) -> None:
    """Put the emulator back to normal speed. A failure (the link was lost) is logged: how the
    job ended is not changed by it."""
    try:
        adapter.set_speed(NORMAL_SPEED_PERCENT)
    except GoblinError as error:
        LOG.warning(
            "The emulator's speed could not be put back to %d%%: %s", NORMAL_SPEED_PERCENT, error
        )


def _played(frames: int, seconds: float) -> str:
    """ "120 frames in 2.0 s, 60 a second": what a job played and its pace, for the log."""
    if seconds <= 0:
        return f"{frames} frames"
    return f"{frames} frames in {seconds:.1f} s, {frames / seconds:.0f} a second"


class LabJob(QObject):
    """One job's messages to the window. Connect to them before the job starts."""

    frame = Signal(int, int, object)  # frames watched, the game's frame (-1 at the end), screen
    vision = Signal(object)  # a Vision, sent just before each screen update
    card = Signal(object)  # a discovery or decision Card
    consoles = Signal(object)  # a batch of findings recorded, as its console lines (a tuple)
    findings = Signal(object, object)  # the batch's Findings (a tuple, in order) and its GameId
    rules = Signal(object)  # the challenge's checklist (RuleLines), sent after each lab step
    charts = Signal(object)  # the charts of what the lab has measured, sent after each step
    thinking = Signal(object)  # the newest Thought, sent with a screen update when there is one
    strip = Signal(object)  # the newest run Strip, sent with a screen update and at the end
    line = Signal(str)
    now = Signal(str)  # what the lab is doing right now, in one line (T-702)
    finished = Signal(object)  # what the job returned
    stopped = Signal()
    failed = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self._acknowledged = 0  # batches of findings the window has taken
        self._ack = threading.Condition()

    def acknowledge(self) -> None:
        """The window has taken a batch of findings (the lab view says so after each)."""
        with self._ack:
            self._acknowledged += 1
            self._ack.notify_all()

    def taken(self, batches: int, timeout: float) -> bool:
        """Whether the window has taken ``batches`` batches, waiting ``timeout`` seconds at
        most (the worker's thread)."""
        with self._ack:
            return self._ack.wait_for(lambda: self._acknowledged >= batches, timeout)


class LabWorker(QObject):
    """Runs one lab job at a time off the window's thread."""

    busy_changed = Signal(bool)
    # From the worker thread to this object, on the window's thread: how the job ended.
    _ended = Signal(object, str, object)  # the job, "finished" / "stopped" / "failed", what

    def __init__(self, update_ms: int = UPDATE_MS, clock: Clock = time.monotonic) -> None:
        super().__init__()
        if not callable(clock):
            raise InvalidValueError("clock must be a function that gives seconds")
        self.update_ms = update_ms
        self.clock = clock  # seconds, for the update throttle and the speed
        self.job: LabJob | None = None  # the job running now
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._ended.connect(self._end)

    @property
    def update_ms(self) -> int:
        return self._update_ms

    @update_ms.setter
    def update_ms(self, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise InvalidValueError(f"update_ms must be a whole number >= 0, got {value!r}")
        self._update_ms = value

    @property
    def busy(self) -> bool:
        return self.job is not None

    def start(
        self, job: LabJob, adapter: EmulatorAdapter, work: Work, *, fast: bool = True
    ) -> bool:
        """Run ``work`` on the worker thread, telling ``job``. False if a job is running.

        ``fast``: the emulator is asked for its top speed while the job runs (the lab's work);
        False asks for ``NORMAL_SPEED_PERCENT`` there instead (T-756a: the proved run shown as
        it would be played). Either way it is put back to normal speed at the end."""
        if not isinstance(job, LabJob):
            raise InvalidValueError(f"expected a LabJob, got {job!r}")
        if not isinstance(adapter, EmulatorAdapter):
            raise InvalidValueError(f"expected an EmulatorAdapter, got {adapter!r}")
        if not callable(work):
            raise InvalidValueError("work must be a function that takes watch and say")
        if not isinstance(fast, bool):
            raise InvalidValueError(f"fast must be True or False, got {fast!r}")
        if self.busy:
            return False
        self.job = job
        self._stop.clear()
        self.busy_changed.emit(True)
        self._thread = threading.Thread(
            target=self._work, args=(job, adapter, work, fast), name="goblin-lab", daemon=True
        )
        self._thread.start()
        return True

    def stop(self) -> None:
        """Stop the running job at its next real frame (nothing if none is running)."""
        if self.busy:
            self._stop.set()

    def wait(self, timeout: float) -> bool:
        """Wait up to ``timeout`` seconds for the job's thread to end. True once it has."""
        thread = self._thread
        if thread is None:
            return True
        thread.join(timeout)
        return not thread.is_alive()

    # --- the worker thread --------------------------------------------------------------------

    def _work(self, job: LabJob, adapter: EmulatorAdapter, work: Work, quick: bool) -> None:
        watch = Watch(job, adapter, self._stop, self.update_ms, self.clock)

        def say(text: str) -> None:
            LOG.info("Lab: %s", text)
            watch.said(text)
            job.line.emit(text)

        def now(text: str) -> None:  # not logged: the minute line carries it
            watch.said(text)
            job.now.emit(text)

        LOG.info("The lab starts")
        began = self.clock()

        def played() -> str:
            return _played(watch.watched, self.clock() - began)

        usual = adapter.patience
        try:
            adapter.patience = PATIENCE_S  # an emulator held up for a while is waited for
            # not held to the game's real-time pace while it works; or held to it (T-756a)
            fast = _fast(adapter, MAX_SPEED_PERCENT if quick else NORMAL_SPEED_PERCENT)
            try:
                if _takes_now(work):
                    result = cast(Callable[[Watch, Say, Say], object], work)(watch, say, now)
                else:
                    result = cast(Callable[[Watch, Say], object], work)(watch, say)
            finally:
                if fast:
                    _normal(adapter)
                adapter.patience = usual  # the window's own reads never wait that long
                watch.release()  # however it ends, before anyone hears that it has
                watch.send_last()
        except LabStoppedError:
            LOG.info("The lab was stopped after %s", played())
            self._ended.emit(job, "stopped", None)
        except Exception as error:  # shown in the window, never hidden
            LOG.exception("The lab failed after %s", played())
            self._ended.emit(job, "failed", f"{type(error).__name__}: {error}")
        else:
            LOG.info("The lab finished after %s", played())
            job.frame.emit(watch.watched, -1, None)
            self._ended.emit(job, "finished", result)

    # --- on the window's thread ---------------------------------------------------------------

    @Slot(object, str, object)
    def _end(self, job: LabJob, how: str, what: object) -> None:
        """The worker is free again before anyone hears how the job ended."""
        if self._thread is not None:
            self._thread.join()  # it has sent its last word; this returns at once
            self._thread = None
        self.job = None
        self.busy_changed.emit(False)
        if how == "finished":
            job.finished.emit(what)
        elif how == "stopped":
            job.stopped.emit()
        else:
            job.failed.emit(str(what))
