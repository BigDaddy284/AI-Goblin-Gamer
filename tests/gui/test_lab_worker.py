"""The window's lab worker (T-606): one job at a time, off the window's thread."""

from __future__ import annotations

import contextlib
import functools
import itertools
import logging
import re
import threading
from collections.abc import Callable, Sequence

import pytest
from fake_bridge import FakeBridge
from PySide6.QtCore import QObject, Qt, Slot
from PySide6.QtWidgets import QApplication
from qt_wait import WAIT_S, wait_until
from scroller_game import (
    GAME,
    HEALTH,
    LEVEL,
    LIVES,
    NO_DAMAGE,
    POS_LO,
    RIGHT,
    Scroller,
    connected,
    finding,
    gated,
    lab_notebook,
    place,
)

from ai_goblin_gamer.adapters import MAX_SPEED_PERCENT
from ai_goblin_gamer.adapters.bizhawk import BizHawkAdapter
from ai_goblin_gamer.challenges import (
    CountedRun,
    Outcome,
    RunMoment,
    play_counted_run,
    prove_counted_run,
    watching_runs,
)
from ai_goblin_gamer.cheats import CheatEngine
from ai_goblin_gamer.core import (
    AdapterError,
    Capabilities,
    Capability,
    GameId,
    GoblinError,
    InvalidValueError,
)
from ai_goblin_gamer.observation.recording import FrameRecord
from ai_goblin_gamer.player import Future, Option, Plan, PlayerAI, think_ahead
from ai_goblin_gamer.ui.cards import Card, CardKind
from ai_goblin_gamer.ui.console import LINE_MOST, console_line
from ai_goblin_gamer.ui.lab_worker import (
    ACK_WAIT,
    BATCH,
    BATCH_S,
    PATIENCE_S,
    LabJob,
    LabWorker,
    Say,
    Watch,
    Work,
)
from ai_goblin_gamer.ui.run_strip import Strip
from ai_goblin_gamer.ui.thinking_tree import Thought
from ai_goblin_gamer.ui.vision import NOMINAL_FPS, Vision
from ai_goblin_gamer.understanding import Confidence, Finding, Notebook

pytestmark = pytest.mark.gui


class Heard(QObject):
    """Everything a job told the window, and on which thread (it lives on the window's)."""

    def __init__(
        self, job: LabJob, worker: LabWorker | None = None, *, acknowledging: bool = True
    ) -> None:
        super().__init__()
        self.worker = worker
        self.job = job
        self.acknowledging = acknowledging  # T-712: takes each batch as the lab view does
        self.busy_at_end: list[bool] = []  # was the worker still busy when the end was heard
        self.frames: list[tuple[int, int, bool]] = []
        self.visions: list[Vision] = []
        self.told: list[str] = []  # "vision" and "frame", in the order they were heard
        self.console: list[str] = []
        self.findings: list[tuple[object, object]] = []  # each with the game it is about
        self.batches: list[tuple[tuple[object, ...], object]] = []  # T-712: as handed over
        self.cards: list[Card] = []
        self.thoughts: list[Thought] = []
        self.strips: list[Strip] = []
        self.lines: list[str] = []
        self.nows: list[str] = []  # what the lab said it is doing right now (T-702)
        self.ends: list[str] = []
        self.results: list[object] = []
        self.threads: set[threading.Thread] = set()
        job.frame.connect(self.frame)
        job.vision.connect(self.vision)
        job.consoles.connect(self.consoles)
        job.findings.connect(self.batch)
        job.card.connect(self.card)
        job.thinking.connect(self.thinking)
        job.strip.connect(self.strip)
        job.line.connect(self.line)
        job.now.connect(self.nows.append)
        job.finished.connect(self.finished)
        job.stopped.connect(self.stopped)
        job.failed.connect(self.failed)

    @Slot(object)
    def consoles(self, lines: object) -> None:
        assert isinstance(lines, tuple)
        self.console.extend(lines)

    @Slot(object, object)
    def batch(self, found: object, game: object) -> None:
        """T-712: a batch of findings, each heard as before, in order, with its game."""
        self.threads.add(threading.current_thread())
        assert isinstance(found, tuple)
        self.batches.append((found, game))
        self.findings.extend((f, game) for f in found)
        if self.acknowledging:
            self.job.acknowledge()

    @Slot()
    def stopped(self) -> None:
        self.end("stopped")

    @Slot(str)
    def failed(self, error: str) -> None:
        self.end(f"failed: {error}")

    @Slot(int, int, object)
    def frame(self, watched: int, number: int, image: object) -> None:
        self.threads.add(threading.current_thread())
        self.frames.append((watched, number, image is not None))
        self.told.append("frame")

    @Slot(object)
    def vision(self, vision: object) -> None:
        assert isinstance(vision, Vision)
        self.visions.append(vision)
        self.told.append("vision")

    @Slot(object)
    def thinking(self, thought: object) -> None:
        assert isinstance(thought, Thought)
        self.thoughts.append(thought)
        self.told.append("thinking")

    @Slot(object)
    def strip(self, strip: object) -> None:
        assert isinstance(strip, Strip)
        self.strips.append(strip)
        self.told.append("strip")

    @Slot(object)
    def card(self, card: object) -> None:
        assert isinstance(card, Card)
        self.cards.append(card)

    @Slot(str)
    def line(self, text: str) -> None:
        self.lines.append(text)

    @Slot(object)
    def finished(self, result: object) -> None:
        self.results.append(result)
        self.end("finished")

    def end(self, how: str) -> None:
        self.threads.add(threading.current_thread())
        if self.worker is not None:
            self.busy_at_end.append(self.worker.busy)
        self.ends.append(how)


def play_work(game: Scroller) -> Work:
    """A job: one counted run of "no damage", watched, with a line when it is done."""

    def work(watch: Watch, say: Say) -> CountedRun:
        notebook = lab_notebook(game)
        player = PlayerAI(game, notebook, NO_DAMAGE)
        run = play_counted_run(game, CheatEngine(game), notebook, NO_DAMAGE, player, watch=watch)
        say(f"played {len(run.inputs)} frames")
        return run

    return work


def test_a_job_runs_off_the_window_thread_and_tells_it_everything(qapp: QApplication) -> None:
    worker = LabWorker(update_ms=0)
    busy: list[bool] = []
    worker.busy_changed.connect(busy.append)
    game = connected()
    job = LabJob()
    heard = Heard(job, worker)  # connected before the job starts, as the views do
    assert worker.start(job, game, play_work(game))
    assert worker.busy
    assert worker.job is job
    wait_until(qapp, lambda: bool(heard.ends))
    assert heard.ends == ["finished"]
    assert heard.busy_at_end == [False]  # free before the end was heard: a new job can start
    (run,) = heard.results
    assert isinstance(run, CountedRun)
    assert run.passed
    assert heard.lines == [f"played {len(run.inputs)} frames"]
    # Every real frame, in order, each with the screen; then the last word.
    count = len(run.inputs)
    assert [w for w, _, _ in heard.frames] == [*range(1, count + 1), count]
    assert all(shown for _, n, shown in heard.frames if n >= 0)
    assert heard.frames[-1] == (count, -1, False)
    assert heard.threads == {threading.main_thread()}  # heard on the window's thread
    assert not worker.busy
    assert busy == [True, False]
    assert worker.wait(0)


@pytest.mark.parametrize(("update_ms", "updates"), [(0, "every frame"), (60_000, "first and last")])
def test_frame_updates_are_sent_at_most_every_update_ms(
    qapp: QApplication, update_ms: int, updates: str
) -> None:
    worker = LabWorker(update_ms=update_ms)
    game = connected()
    job = LabJob()
    heard = Heard(job)
    worker.start(job, game, play_work(game))
    wait_until(qapp, lambda: bool(heard.ends))
    watched = [w for w, _, _ in heard.frames]
    last = watched[-1]
    assert last > 2
    if updates == "every frame":
        assert watched == [*range(1, last + 1), last]
    else:
        assert watched == [1, last]


def test_one_job_at_a_time_and_stop(qapp: QApplication) -> None:
    worker = LabWorker(update_ms=0)
    game = gated(at_step=500)
    game.arm()
    job = LabJob()
    heard = Heard(job)
    worker.start(job, game, play_work(game))
    assert game.held_up.wait(WAIT_S)
    other = LabJob()
    assert not worker.start(other, connected(), lambda _w, _s: None)  # one at a time
    worker.stop()
    game.go.set()
    wait_until(qapp, lambda: bool(heard.ends))
    assert heard.ends == ["stopped"]
    assert heard.results == []
    assert heard.lines == []
    assert game.held == frozenset()
    assert not worker.busy
    worker.stop()  # nothing running: nothing happens


def test_a_job_can_watch_the_emulators_frames_and_be_stopped_through_them(
    qapp: QApplication,
) -> None:
    worker = LabWorker(update_ms=0)
    game = gated(at_step=40)
    game.arm()

    def work(watch: Watch, _say: Say) -> None:
        game.watch_frames(watch.frames)
        try:
            for _ in range(100):
                game.advance_frames(3)  # any part of the lab, playing frames
        finally:
            game.watch_frames(None)

    job = LabJob()
    heard = Heard(job)
    worker.start(job, game, work)
    assert game.held_up.wait(WAIT_S)
    wait_until(qapp, lambda: len(heard.frames) == 39)
    assert heard.frames[:2] == [(3, 3, True), (6, 6, True)]  # counted in frames played
    worker.stop()
    game.go.set()
    wait_until(qapp, lambda: bool(heard.ends))
    assert heard.ends == ["stopped"]
    assert game.frame_watcher is None
    assert game.current_frame().number == 40 * 3  # it stopped right after the next advance


def test_a_stop_is_not_taken_for_a_failed_experiment(qapp: QApplication) -> None:
    """Lab code carries on past its own errors; a stop must still stop it (T-607a)."""
    worker = LabWorker(update_ms=0)
    game = gated(at_step=5)
    game.arm()

    def work(watch: Watch, _say: Say) -> str:
        game.watch_frames(watch.frames)
        for _ in range(50):
            with contextlib.suppress(GoblinError):  # a failed try, as the lab treats one
                game.advance_frames(1)
        return "carried on"

    job = LabJob()
    heard = Heard(job)
    worker.start(job, game, work)
    assert game.held_up.wait(WAIT_S)
    worker.stop()
    game.go.set()
    wait_until(qapp, lambda: bool(heard.ends))
    assert heard.ends == ["stopped"]
    assert game.current_frame().number == 5


def test_an_error_is_told_and_the_worker_is_free_again(qapp: QApplication) -> None:
    worker = LabWorker()
    game = connected()

    def broken(_watch: Watch, _say: Say) -> None:
        raise ValueError("something went wrong")

    job = LabJob()
    heard = Heard(job, worker)
    worker.start(job, game, broken)
    wait_until(qapp, lambda: bool(heard.ends))
    assert heard.ends == ["failed: ValueError: something went wrong"]
    assert heard.busy_at_end == [False]
    assert not worker.busy
    again = LabJob()
    heard = Heard(again)
    assert worker.start(again, game, lambda _w, _s: "done")
    wait_until(qapp, lambda: bool(heard.ends))
    assert heard.results == ["done"]


def test_invalid_input_refused(qapp: QApplication) -> None:
    worker = LabWorker()
    game = connected()
    for bad in (-1, 1.5, True):
        with pytest.raises(InvalidValueError):
            LabWorker(update_ms=bad)  # type: ignore[arg-type]
        with pytest.raises(InvalidValueError):
            worker.update_ms = bad  # type: ignore[assignment]
    with pytest.raises(InvalidValueError):
        LabWorker(clock=12.0)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        worker.start("job", game, lambda _w, _s: None)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        worker.start(LabJob(), "game", lambda _w, _s: None)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        worker.start(LabJob(), game, "work")  # type: ignore[arg-type]
    assert not worker.busy
    assert worker.wait(0)


def test_what_the_lab_sees_is_sent_before_each_screen(qapp: QApplication) -> None:
    """AI vision (T-610): the named values, read as each update is made, and the speed."""
    ticks = itertools.count()
    worker = LabWorker(update_ms=0, clock=lambda: next(ticks) / 1000)  # a millisecond a frame
    game = connected()
    notebook = lab_notebook(game)  # names health, lives and the level counter
    held: list[tuple[int, ...]] = []  # those in memory after each frame

    def work(watch: Watch, _say: Say) -> None:
        game.watch_frames(watch.frames)
        try:
            for n in range(6):
                if n == 3:
                    watch.look(notebook)  # from here on, they are read out
                game.write_memory("RAM", HEALTH, bytes([10 + n]), source="test")
                game.advance_frames(1)
                held.append(tuple(game.read_memory("RAM", a, 1)[0] for a in (HEALTH, LIVES, LEVEL)))
        finally:
            game.watch_frames(None)

    job = LabJob()
    heard = Heard(job)
    worker.start(job, game, work)
    wait_until(qapp, lambda: bool(heard.ends))
    assert heard.ends == ["finished"]
    assert heard.told == ["vision", "frame"] * 6 + ["frame"]  # the last word has no screen
    assert [v.values for v in heard.visions[:3]] == [(), (), ()]
    names = [[r.name for r, _ in v.values] for v in heard.visions[3:]]
    assert names == [["health", "lives", "level counter"]] * 3
    values = [tuple(value for _, value in v.values) for v in heard.visions[3:]]
    assert values == held[3:]
    assert heard.visions[0].speed is None  # nothing to measure against yet
    grids = [v.memory for v in heard.visions]  # the page of memory with each update (T-611)
    assert all(g is not None and g.data is not None for g in grids)
    assert [g.named for g in grids[:3] if g is not None] == [(), (), ()]
    assert all(g is not None and [n.name for n in g.named] == names[0] for g in grids[3:])
    seen = [tuple(g.data[a] for a in (HEALTH, LIVES, LEVEL)) for g in grids if g and g.data]
    assert seen == held
    speeds = [v.speed for v in heard.visions[1:]]
    assert speeds == pytest.approx([1000 / NOMINAL_FPS] * 5)  # a frame a millisecond
    assert heard.visions[-1].badge == f"{round(1000 / NOMINAL_FPS)}x speed"


@pytest.mark.parametrize("ending", ["finishes", "is stopped", "fails"])
def test_the_console_logs_what_the_lab_records_until_the_job_ends(
    qapp: QApplication, ending: str
) -> None:
    """T-613a: each finding recorded once the lab looks at its notebook, then nobody."""
    worker = LabWorker(update_ms=0)
    game = gated(at_step=2)
    book = Notebook(GAME)
    before = finding("a", "found before the job looked", Confidence.MEDIUM, {})
    during = finding("b", "found while it works", Confidence.HIGH, {})

    def work(watch: Watch, _say: Say) -> None:
        book.record(before)  # not yet looked at: not logged
        watch.look(book)
        watch.look(book)  # looking again doesn't log twice
        book.record(during)
        game.watch_frames(watch.frames)
        try:
            game.arm()
            for _ in range(5):
                game.advance_frames(1)
        finally:
            game.watch_frames(None)
        if ending == "fails":
            raise GoblinError("broke")

    job = LabJob()
    heard = Heard(job)
    worker.start(job, game, work)
    assert game.held_up.wait(WAIT_S)
    if ending == "is stopped":
        worker.stop()
    game.go.set()
    wait_until(qapp, lambda: bool(heard.ends))
    assert heard.ends[0].split(":")[0] == {"finishes": "finished", "is stopped": "stopped"}.get(
        ending, "failed"
    )
    assert heard.console == [console_line(during)]
    assert book.watcher is None  # the job has ended: it watches no more
    book.record(finding("c", "found after", Confidence.MEDIUM, {}))
    qapp.processEvents()
    assert heard.console == [console_line(during)]


def test_a_new_notebook_is_watched_instead(qapp: QApplication) -> None:
    worker = LabWorker(update_ms=0)
    game = connected()
    first, second = Notebook(GAME), Notebook(GAME)

    def work(watch: Watch, _say: Say) -> None:
        watch.look(first)
        watch.look(second)
        first.record(finding("a", "old book", Confidence.MEDIUM, {}))
        second.record(finding("b", "new book", Confidence.MEDIUM, {}))
        assert first.watcher is None

    job = LabJob()
    heard = Heard(job)
    worker.start(job, game, work)
    wait_until(qapp, lambda: bool(heard.ends))
    assert heard.ends == ["finished"]
    assert [line.split(" (")[0] for line in heard.console] == ["[b] new book"]


def test_ending_leaves_someone_elses_watcher_alone(qapp: QApplication) -> None:
    worker = LabWorker(update_ms=0)
    game = connected()
    book = Notebook(GAME)
    theirs: list[object] = []

    def work(watch: Watch, _say: Say) -> None:
        watch.look(book)
        book.watch(theirs.append)  # someone else watches it now

    job = LabJob()
    heard = Heard(job)
    worker.start(job, game, work)
    wait_until(qapp, lambda: bool(heard.ends))
    assert book.watcher is not None  # still theirs
    book.record(finding("a", "after", Confidence.MEDIUM, {}))
    assert len(theirs) == 1
    assert heard.console == []


def test_cards_for_what_the_lab_discovers_and_decides(qapp: QApplication) -> None:
    """T-613b: a discovery card for each named thing found at high, a decision card for each
    choice said; each kind numbered from 1 in each job."""
    worker = LabWorker(update_ms=0)
    game = connected()
    named = place(0x11, named="RAM 0x0011", role="lives")

    def work(watch: Watch, _say: Say) -> None:
        book = Notebook(GAME)
        watch.look(book)
        watch.decide("learn the game with cheats on")
        book.record(finding("role: lives", "RAM 0x0011 is lives", Confidence.MEDIUM, named))
        book.record(finding("RAM 0x0070", "a plain value", Confidence.CONFIRMED, place(0x70)))
        book.record(finding("role: lives", "RAM 0x0011 is lives", Confidence.CONFIRMED, named))
        book.record(finding("role: lives", "RAM 0x0011 is lives", Confidence.CONFIRMED, named))
        watch.decide("turn every cheat off")

    for _ in range(2):  # the second job counts from 1 again
        job = LabJob()
        heard = Heard(job)
        worker.start(job, game, work)
        wait_until(qapp, functools.partial(lambda h: bool(h.ends), heard))
        assert heard.ends == ["finished"]
        assert [(c.kind, c.number) for c in heard.cards] == [
            (CardKind.DECISION, 1),
            (CardKind.DISCOVERY, 1),
            (CardKind.DECISION, 2),
        ]
        assert heard.cards[0].text == "learn the game with cheats on"
        assert heard.cards[1].text.startswith("Lives")
        assert len(heard.console) == 4  # every finding still goes to the console


def test_no_discovery_cards_without_a_notebook_looked_at(qapp: QApplication) -> None:
    worker = LabWorker(update_ms=0)
    game = connected()
    book = Notebook(GAME)
    named = place(0x11, named="RAM 0x0011", role="lives")

    def work(watch: Watch, _say: Say) -> None:
        book.record(finding("role: lives", "RAM 0x0011 is lives", Confidence.CONFIRMED, named))
        watch.decide("play clean")

    job = LabJob()
    heard = Heard(job)
    worker.start(job, game, work)
    wait_until(qapp, lambda: bool(heard.ends))
    assert [(c.kind, c.text) for c in heard.cards] == [(CardKind.DECISION, "play clean")]


def thought(name: str) -> Plan:
    return Plan(None, None, (), 1, name, (Future((name,), None, False),))


def test_only_the_newest_thought_is_sent_with_a_screen_update(qapp: QApplication) -> None:
    """T-615b: thoughts go with the screen updates, never more often; only the newest."""
    now = [0.0]
    worker = LabWorker(update_ms=100, clock=lambda: now[0])
    game = connected()

    def work(watch: Watch, _say: Say) -> None:
        game.watch_frames(watch.frames)
        try:
            game.advance_frames(1)  # an update, but nothing thought yet
            watch.thought(thought("first"))
            watch.thought(thought("second"))
            now[0] = 0.05
            game.advance_frames(1)  # too soon for an update
            now[0] = 0.2
            game.advance_frames(1)  # an update: the newest thought goes with it
            now[0] = 0.4
            game.advance_frames(1)  # an update, nothing new thought
            watch.thought(thought("third"))
            now[0] = 0.6
            game.advance_frames(1)
        finally:
            game.watch_frames(None)

    for _ in range(2):  # a new job counts its thoughts from 1 again
        now[0] = 0.0
        job = LabJob()
        heard = Heard(job)
        worker.start(job, game, work)
        wait_until(qapp, functools.partial(lambda h: bool(h.ends), heard))
        assert heard.ends == ["finished"]
        updates = ["vision", "frame"]
        assert heard.told == [
            *updates,
            "vision",
            "thinking",
            "frame",
            *updates,
            "vision",
            "thinking",
            "frame",
            "frame",  # the last word
        ]
        assert [(t.number, t.plan.reason) for t in heard.thoughts] == [(2, "second"), (3, "third")]


def test_a_thought_must_be_a_plan(qapp: QApplication) -> None:
    worker = LabWorker(update_ms=0)
    game = connected()
    errors: list[str] = []

    def work(watch: Watch, _say: Say) -> None:
        try:
            watch.thought("a plan")  # type: ignore[arg-type]
        except InvalidValueError as exc:
            errors.append(str(exc))

    job = LabJob()
    heard = Heard(job)
    worker.start(job, game, work)
    wait_until(qapp, lambda: bool(heard.ends))
    assert len(errors) == 1
    assert heard.thoughts == []


def test_the_screen_shows_only_real_frames_while_the_lab_imagines(qapp: QApplication) -> None:
    """T-616a: imagined futures are counted, but never sent to the window as the screen."""
    worker = LabWorker(update_ms=0)
    game = connected()
    run, wait = Option.hold("run", [RIGHT], 4), Option.hold("wait", [], 4)

    def unhurt(records: Sequence[FrameRecord]) -> float | None:
        ram = [r.memory["RAM"] for r in records]
        return None if ram[-1][HEALTH] < ram[0][HEALTH] else float(ram[-1][POS_LO])

    plans: list[Plan] = []

    def work(watch: Watch, _say: Say) -> None:
        game.watch_frames(watch.frames)
        try:
            game.advance_frames(1)  # real
            plans.append(think_ahead(game, [run, wait], unhurt))  # imagined
            game.advance_frames(2)  # real
        finally:
            game.watch_frames(None)

    job = LabJob()
    heard = Heard(job, worker)
    worker.start(job, game, work)
    wait_until(qapp, lambda: bool(heard.ends))
    assert heard.ends == ["finished"]
    imagined = 4 * plans[0].futures
    sent = [w for w, n, _ in heard.frames if n >= 0]  # the screen updates (not the last word)
    assert sent == [1, 1 + imagined + 2]  # the real frames only, the imagined ones counted
    assert heard.frames[-1][0] == 3 + imagined


def test_a_stop_reaches_the_lab_while_it_imagines(qapp: QApplication) -> None:
    worker = LabWorker(update_ms=0)
    game = connected()
    before: list[bytes] = []

    def stopping(records: Sequence[FrameRecord]) -> float | None:
        worker.stop()  # asked for while the lab is imagining
        return 1.0

    def work(watch: Watch, _say: Say) -> None:
        game.watch_frames(watch.frames)
        try:
            before.append(bytes(game.ram))
            think_ahead(game, [Option.hold("run", [RIGHT], 4)], stopping)
        finally:
            game.watch_frames(None)

    job = LabJob()
    heard = Heard(job)
    worker.start(job, game, work)
    wait_until(qapp, lambda: bool(heard.ends))
    assert heard.ends == ["stopped"]
    assert bytes(game.ram) == before[0]  # the game was put back as the stop came through


def moment(game: Scroller, number: int) -> RunMoment:
    record = FrameRecord(game.current_frame(), frozenset(), {"RAM": bytes(game.ram)})
    return RunMoment(NO_DAMAGE, record, number)


def test_only_the_newest_strip_is_sent_with_a_screen_update_and_the_last_at_the_end(
    qapp: QApplication,
) -> None:
    """T-616b: run strips go with the screen updates, never more often; only the newest; the
    one not yet sent goes when the job ends, however it ends."""
    now = [0.0]
    worker = LabWorker(update_ms=100, clock=lambda: now[0])
    game = connected()

    def work(watch: Watch, _say: Say) -> None:
        watch.look(lab_notebook(game))
        game.watch_frames(watch.frames)
        try:
            game.advance_frames(1)  # an update, but no run yet
            watch.run(moment(game, 0))
            watch.run(moment(game, 1))
            now[0] = 0.05
            game.advance_frames(1)  # too soon for an update
            now[0] = 0.2
            game.advance_frames(1)  # an update: the newest strip goes with it
            now[0] = 0.4
            game.advance_frames(1)  # an update, nothing new played
            watch.run(moment(game, 2))  # and no update after it
        finally:
            game.watch_frames(None)

    job = LabJob()
    heard = Heard(job)
    worker.start(job, game, work)
    wait_until(qapp, lambda: bool(heard.ends))
    assert heard.ends == ["finished"]
    updates = ["vision", "frame"]
    assert heard.told == [*updates, "vision", "strip", "frame", *updates, "strip", "frame"]
    assert [s.frames for s in heard.strips] == [1, 2]
    assert heard.strips[-1].progress is not None  # from the notebook the lab is looking at

    def failing(watch: Watch, _say: Say) -> None:
        watch.run(moment(game, 0))
        raise GoblinError("the emulator went away")

    job = LabJob()
    heard = Heard(job)
    worker.start(job, game, failing)
    wait_until(qapp, lambda: bool(heard.ends))
    assert heard.ends == ["failed: GoblinError: the emulator went away"]
    assert [s.frames for s in heard.strips] == [0]  # where it had got to
    assert heard.strips[0].progress is None  # nothing looked at in this job


def test_a_counted_run_and_its_replay_reach_the_strip(qapp: QApplication) -> None:
    worker = LabWorker(update_ms=0)
    game = connected()
    runs: list[CountedRun] = []

    def work(watch: Watch, _say: Say) -> None:
        notebook = lab_notebook(game)
        watch.look(notebook)
        game.watch_frames(watch.frames)
        try:
            with watching_runs(watch.run):
                player = PlayerAI(game, notebook, NO_DAMAGE)
                start = game.save_state()
                run = play_counted_run(
                    game, CheatEngine(game), notebook, NO_DAMAGE, player, start=start
                )
                runs.append(prove_counted_run(game, CheatEngine(game), notebook, run))
        finally:
            game.watch_frames(None)

    job = LabJob()
    heard = Heard(job)
    worker.start(job, game, work)
    wait_until(qapp, lambda: bool(heard.ends))
    assert heard.ends == ["finished"]
    played = [s for s in heard.strips if not s.replay]
    replayed = [s for s in heard.strips if s.replay]
    assert played
    assert replayed
    assert heard.strips == [*played, *replayed]  # the run, then its replay
    frames = len(runs[0].inputs)
    assert played[-1].frames == replayed[-1].frames == frames  # each run's end is sent
    assert played[-1].stages == replayed[-1].stages
    assert played[-1].current is not None
    assert played[-1].current.value > 1  # it reached the next level
    assert [s.frames for s in played] == sorted({s.frames for s in played})  # in order
    assert played[-1].health_lost == 0  # no damage, and the run passed
    assert runs[0].verdict.outcome is Outcome.PASSED


def test_a_run_moment_must_be_one(qapp: QApplication) -> None:
    worker = LabWorker(update_ms=0)
    game = connected()
    errors: list[str] = []

    def work(watch: Watch, _say: Say) -> None:
        try:
            watch.run("frame 3")  # type: ignore[arg-type]
        except InvalidValueError as exc:
            errors.append(str(exc))

    job = LabJob()
    heard = Heard(job)
    worker.start(job, game, work)
    wait_until(qapp, lambda: bool(heard.ends))
    assert len(errors) == 1
    assert heard.strips == []


# --- the app's log (T-623a) -----------------------------------------------------------------


# How long the job took and its pace, which a real clock decides (none when no time passed).
PACE = r"( in \d+\.\d s, \d+ a second)?"


def lab_log(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == "ai_goblin_gamer.ui.lab_worker"]


@pytest.mark.parametrize("ending", ["finishes", "is stopped", "fails"])
def test_the_log_records_the_job_in_order(
    qapp: QApplication, caplog: pytest.LogCaptureFixture, ending: str
) -> None:
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer")
    # T-712: a clock that stands still, so the finding is handed over (and logged) at the end.
    worker = LabWorker(update_ms=0, clock=lambda: 0.0)
    game = gated(at_step=2)
    book = Notebook(GAME)
    found = finding("b", "found while it works", Confidence.HIGH, {})

    def work(watch: Watch, say: Say) -> None:
        say("step 1 of 2: looking")
        watch.look(book)
        book.record(found)
        watch.decide("try the left door")
        game.watch_frames(watch.frames)
        try:
            game.arm()
            for _ in range(5):
                game.advance_frames(1)
        finally:
            game.watch_frames(None)
        say("step 2 of 2: done")
        if ending == "fails":
            raise GoblinError("broke on purpose")

    job = LabJob()
    heard = Heard(job)
    worker.start(job, game, work)
    assert game.held_up.wait(WAIT_S)
    if ending == "is stopped":
        worker.stop()
    game.go.set()
    wait_until(qapp, lambda: bool(heard.ends))
    logged = lab_log(caplog)
    begun = [
        "The lab starts",
        "Lab: step 1 of 2: looking",
        "Decided: try the left door",
    ]
    assert logged[:3] == begun
    recorded = f"Recorded: {console_line(found)}"  # handed over before the end is told (T-712)
    if ending == "finishes":
        assert logged[3:5] == ["Lab: step 2 of 2: done", recorded]
        assert re.fullmatch(rf"The lab finished after 5 frames{PACE}", logged[5])
        assert len(logged) == 6
    elif ending == "is stopped":
        assert len(logged) == 5
        assert logged[3] == recorded
        assert re.fullmatch(rf"The lab was stopped after \d+ frames{PACE}", logged[4])
    else:
        assert logged[3:5] == ["Lab: step 2 of 2: done", recorded]
        assert re.fullmatch(rf"The lab failed after 5 frames{PACE}", logged[5])
        assert len(logged) == 6
        failure = next(r for r in caplog.records if r.getMessage().startswith("The lab failed"))
        assert failure.levelno == logging.ERROR
        assert failure.exc_info is not None
        assert "broke on purpose" in caplog.text  # the traceback, in full
        assert "Traceback" in caplog.text


# --- T-628b: a job is patient with an emulator that has gone quiet ----------------------------


@pytest.mark.parametrize("ending", ["finished", "stopped", "failed"])
def test_a_job_runs_with_patience_and_leaves_the_adapters_own(
    qapp: QApplication, ending: str
) -> None:
    assert PATIENCE_S == 300
    worker = LabWorker()
    game = connected()
    game.patience = 2  # its own, for the window's reads
    during: list[float] = []

    def work(watch: Watch, _say: Say) -> str:
        during.append(game.patience)
        if ending == "failed":
            raise ValueError("it broke")
        if ending == "stopped":
            game.watch_frames(watch.frames)
            worker.stop()
            game.advance_frames(1)  # the stop is noticed at the next frame
        return "done"

    job = LabJob()
    heard = Heard(job, worker)
    assert worker.start(job, game, work)
    wait_until(qapp, lambda: bool(heard.ends))
    assert heard.ends[0].startswith(ending)
    assert during == [PATIENCE_S]
    assert game.patience == 2


# --- T-628c: the emulator runs at its top speed while a job works ----------------------------


class Paced(Scroller):
    """Notes every speed asked of it. It can be made without speed control, or to refuse some."""

    def __init__(self, *, can: bool = True, refuses: Sequence[int] = ()) -> None:
        super().__init__()
        self.can, self.refuses = can, tuple(refuses)
        self.asked: list[int] = []
        self.waits: list[float] = []  # the patience it had each time it was asked

    def _do_connect(self) -> Capabilities:
        caps = super()._do_connect()
        if self.can:
            return caps
        return Capabilities(caps.supported - {Capability.SPEED}, caps.regions, caps.buttons)

    def _do_set_speed(self, percent: int) -> None:
        self.asked.append(percent)
        self.waits.append(self.patience)
        if percent in self.refuses:
            raise AdapterError("the link to the emulator was lost: it was closed")


def paced(**how: object) -> Paced:
    game = Paced(**how)  # type: ignore[arg-type]
    game.connect()
    return game


def ended(qapp: QApplication, worker: LabWorker, game: Scroller, work: Work) -> Heard:
    job = LabJob()
    heard = Heard(job, worker)
    assert worker.start(job, game, work)
    wait_until(qapp, lambda: bool(heard.ends))
    return heard


@pytest.mark.parametrize("ending", ["finished", "stopped", "failed"])
def test_a_job_runs_at_the_emulators_top_speed_and_leaves_it_at_normal(
    qapp: QApplication, ending: str
) -> None:
    assert MAX_SPEED_PERCENT == 6400
    worker = LabWorker()
    game = paced()
    during: list[list[int]] = []

    def work(watch: Watch, _say: Say) -> str:
        during.append(list(game.asked))
        if ending == "failed":
            raise ValueError("it broke")
        if ending == "stopped":
            game.watch_frames(watch.frames)
            worker.stop()
            game.advance_frames(1)  # the stop is noticed at the next frame
        return "done"

    heard = ended(qapp, worker, game, work)
    assert heard.ends[0].startswith(ending)
    assert during == [[MAX_SPEED_PERCENT]]  # asked before the work begins, once
    assert game.asked == [MAX_SPEED_PERCENT, 100]
    # Both are asked with the job's patience: an emulator held up just then is waited for.
    assert game.waits == [PATIENCE_S, PATIENCE_S]
    if ending == "finished":
        assert heard.results == ["done"]
    if ending == "failed":
        assert heard.ends == ["failed: ValueError: it broke"]


def test_an_emulator_that_cannot_control_its_speed_is_not_asked(
    qapp: QApplication, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer")
    worker = LabWorker()
    game = paced(can=False)
    heard = ended(qapp, worker, game, lambda _watch, _say: "done")
    assert heard.ends == ["finished"]
    assert heard.results == ["done"]
    assert game.asked == []
    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []  # nothing amiss


def test_a_speed_the_emulator_refuses_does_not_stop_the_job(
    qapp: QApplication, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer")
    worker = LabWorker()
    game = paced(refuses=[MAX_SPEED_PERCENT])
    worked: list[bool] = []

    def work(_watch: Watch, _say: Say) -> str:
        worked.append(True)
        return "done"

    heard = ended(qapp, worker, game, work)
    assert worked == [True]
    assert heard.ends == ["finished"]
    assert heard.results == ["done"]
    assert game.asked == [MAX_SPEED_PERCENT]  # never raised, so nothing to put back
    warned = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert [r.getMessage() for r in warned] == [
        "The emulator's speed could not be set to 6400%; the lab works at the emulator's own "
        "pace: the link to the emulator was lost: it was closed"
    ]


@pytest.mark.parametrize("ending", ["finished", "stopped", "failed"])
def test_a_speed_that_cannot_be_put_back_does_not_change_how_the_job_ended(
    qapp: QApplication, caplog: pytest.LogCaptureFixture, ending: str
) -> None:
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer")
    worker = LabWorker()
    game = paced(refuses=[100])
    game.patience = 2

    def work(watch: Watch, _say: Say) -> str:
        if ending == "failed":
            raise ValueError("it broke")
        if ending == "stopped":
            game.watch_frames(watch.frames)
            worker.stop()
            game.advance_frames(1)
        return "done"

    heard = ended(qapp, worker, game, work)
    expected = {
        "finished": "finished",
        "stopped": "stopped",
        "failed": "failed: ValueError: it broke",
    }
    assert heard.ends == [expected[ending]]
    assert heard.results == (["done"] if ending == "finished" else [])
    assert game.asked == [MAX_SPEED_PERCENT, 100]
    assert game.patience == 2  # still put back
    assert not worker.busy
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warned == [
        "The emulator's speed could not be put back to 100%: the link to the emulator was "
        "lost: it was closed"
    ]


@pytest.mark.parametrize(
    ("took", "line"),
    [
        (2.0, "The lab finished after 120 frames in 2.0 s, 60 a second"),
        (0.5, "The lab finished after 120 frames in 0.5 s, 240 a second"),
        (0.0, "The lab finished after 120 frames"),  # no time passed: no pace to give
    ],
)
def test_the_log_says_how_fast_the_job_played(
    qapp: QApplication, caplog: pytest.LogCaptureFixture, took: float, line: str
) -> None:
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer")
    now = [100.0]
    worker = LabWorker(clock=lambda: now[0])
    game = connected()

    def work(watch: Watch, _say: Say) -> None:
        game.watch_frames(watch.frames)
        try:
            game.advance_frames(120)
        finally:
            game.watch_frames(None)
        now[0] += took

    heard = ended(qapp, worker, game, work)
    assert heard.ends == ["finished"]
    assert lab_log(caplog)[-1] == line


@pytest.mark.parametrize("ending", ["stopped", "failed"])
def test_the_log_says_how_fast_a_job_that_did_not_finish_played(
    qapp: QApplication, caplog: pytest.LogCaptureFixture, ending: str
) -> None:
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer")
    now = [100.0]
    worker = LabWorker(clock=lambda: now[0])
    game = connected()

    def work(watch: Watch, _say: Say) -> None:
        game.watch_frames(watch.frames)
        try:
            game.advance_frames(30)
            now[0] += 0.5
            if ending == "failed":
                raise ValueError("it broke")
            worker.stop()
            game.advance_frames(1)
        finally:
            game.watch_frames(None)

    heard = ended(qapp, worker, game, work)
    assert heard.ends[0].startswith(ending)
    said = {
        "stopped": "The lab was stopped after 30 frames in 0.5 s, 60 a second",
        "failed": "The lab failed after 30 frames in 0.5 s, 60 a second",
    }
    assert lab_log(caplog)[-1] == said[ending]


# --- T-633: the log says each minute where the job is -------------------------------------------


def minute_job(
    qapp: QApplication, caplog: pytest.LogCaptureFixture, steps: Sequence[object]
) -> tuple[list[str], Heard]:
    """Run a job from ``steps``: a number plays that many frames, a float moves the clock on
    that many seconds, a string is something the lab says. The log's lines and what was heard."""
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer")
    now = [100.0]
    worker = LabWorker(clock=lambda: now[0])
    game = connected()

    def work(watch: Watch, say: Say) -> None:
        game.watch_frames(watch.frames)
        try:
            for step in steps:
                if isinstance(step, str):
                    say(step)
                elif isinstance(step, float):
                    now[0] += step
                else:
                    assert isinstance(step, int)
                    game.advance_frames(step)
        finally:
            game.watch_frames(None)

    heard = ended(qapp, worker, game, work)
    assert heard.ends == ["finished"]
    return lab_log(caplog), heard


def test_the_log_says_each_minute_where_the_job_is(
    qapp: QApplication, caplog: pytest.LogCaptureFixture
) -> None:
    looking, playing = "step 1 of 2: looking", "step 2 of 2: playing"
    steps = [looking, 40, 30.0, 40, 30.0, 400, playing, 30.0, 100, 30.0, 500, 30.0]
    logged, heard = minute_job(qapp, caplog, steps)
    assert logged == [
        "The lab starts",
        f"Lab: {looking}",
        f"Still at work after 1 min: {looking}. 480 frames played so far, 480 in the last minute "
        "(8 a second)",
        f"Lab: {playing}",
        f"Still at work after 2 min: {playing}. 1080 frames played so far, 600 in the last "
        "minute (10 a second)",
        "The lab finished after 1080 frames in 150.0 s, 7 a second",
    ]
    assert heard.lines == [looking, playing]  # the window is told nothing more than before


def test_a_job_that_has_said_nothing_still_gets_its_line(
    qapp: QApplication, caplog: pytest.LogCaptureFixture
) -> None:
    logged, heard = minute_job(qapp, caplog, [60, 61.5, 60])
    assert logged[1:-1] == [
        "Still at work after 1 min. 120 frames played so far, 120 in the last minute (2 a second)"
    ]
    assert heard.lines == []


@pytest.mark.parametrize(("took", "lines"), [(59.9, 0), (60.0, 1), (119.9, 1)])
def test_a_line_only_once_a_whole_minute_has_gone_by(
    qapp: QApplication, caplog: pytest.LogCaptureFixture, took: float, lines: int
) -> None:
    logged, _ = minute_job(qapp, caplog, [10, took, 10, 10])
    assert sum(line.startswith("Still at work") for line in logged) == lines
    assert logged[0] == "The lab starts"
    assert logged[-1].startswith("The lab finished after 30 frames in ")


def test_after_a_long_gap_the_line_says_how_long_and_the_next_counts_from_it(
    qapp: QApplication, caplog: pytest.LogCaptureFixture
) -> None:
    """One request can run many frames and take minutes: the line says the time it covers."""
    logged, _ = minute_job(qapp, caplog, [10, 185.0, 1850, 60.0, 600, 30.0, 5, 30.0, 55])
    assert logged[1:-1] == [
        "Still at work after 3 min. 1860 frames played so far, 1860 in the last 3 minutes (10 a "
        "second)",
        "Still at work after 4 min. 2460 frames played so far, 600 in the last minute (10 a "
        "second)",
        "Still at work after 5 min. 2520 frames played so far, 60 in the last minute (1 a second)",
    ]


@pytest.mark.parametrize(
    ("gap", "said"),
    [(119.5, "the last minute"), (120.0, "the last 2 minutes"), (270.0, "the last 4 minutes")],
)
def test_the_line_says_the_time_it_covers(
    qapp: QApplication, caplog: pytest.LogCaptureFixture, gap: float, said: str
) -> None:
    logged, _ = minute_job(qapp, caplog, [10, gap, 110])
    assert logged[1].startswith(f"Still at work after {int(gap // 60)} min. 120 frames played")
    assert f", 120 in {said} (" in logged[1]


def test_frames_played_thinking_ahead_are_counted_and_named(
    qapp: QApplication, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer")
    now = [100.0]
    worker = LabWorker(clock=lambda: now[0])
    game = connected()
    run, wait = Option.hold("run", [RIGHT], 4), Option.hold("wait", [], 4)
    seen: list[Watch] = []
    plans: list[Plan] = []

    extra = [3]

    def unhurt(records: Sequence[FrameRecord]) -> float | None:
        now[0] += 31  # two futures weighed: a minute gone, while the lab is still imagining
        ram = [r.memory["RAM"] for r in records]
        if extra:  # three more frames of this future in one go: three imagined frames
            game.advance_frames(extra.pop())
        return None if ram[-1][HEALTH] < ram[0][HEALTH] else float(ram[-1][POS_LO])

    def work(watch: Watch, say: Say) -> None:
        seen.append(watch)
        game.watch_frames(watch.frames)
        try:
            say("thinking")
            game.advance_frames(3)  # real
            plans.append(think_ahead(game, [run, wait], unhurt))  # imagined
            game.advance_frames(2)  # real
        finally:
            game.watch_frames(None)

    heard = ended(qapp, worker, game, work)
    assert heard.ends == ["finished"]
    imagined = 4 * plans[0].futures + 3
    assert (seen[0].watched, seen[0].imagined) == (5 + imagined, imagined)
    told = [line for line in lab_log(caplog) if line.startswith("Still at work")]
    assert told
    first = re.fullmatch(
        r"Still at work after 1 min: thinking\. (\d+) frames played so far \((\d+) of them "
        r"thinking ahead\), (\d+) in the last minute \(\d+ a second\)",
        told[0],
    )
    assert first is not None, told[0]
    total, thinking, lately = (int(group) for group in first.groups())
    assert total == lately == 3 + thinking  # the three real frames, and the imagined so far
    assert 8 < thinking <= imagined  # said while it was imagining, after two futures


def test_a_stop_after_a_minutes_line_still_stops_the_job(
    qapp: QApplication, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer")
    now = [100.0]
    worker = LabWorker(clock=lambda: now[0])
    game = connected()

    def work(watch: Watch, _say: Say) -> None:
        game.watch_frames(watch.frames)
        try:
            game.advance_frames(10)
            now[0] += 60
            worker.stop()
            game.advance_frames(10)  # stopped here, before another line is written
        finally:
            game.watch_frames(None)

    heard = ended(qapp, worker, game, work)
    assert heard.ends == ["stopped"]
    assert lab_log(caplog) == [
        "The lab starts",
        "The lab was stopped after 10 frames in 60.0 s, 0 a second",
    ]


def test_emuhawk_runs_at_its_top_speed_during_a_job_and_at_normal_after(
    qapp: QApplication, make_pair: Callable[..., tuple[BizHawkAdapter, FakeBridge]]
) -> None:
    adapter, bridge = make_pair()
    assert bridge.speed == 100
    worker = LabWorker()
    during: list[int] = []

    def work(_watch: Watch, _say: Say) -> str:
        adapter.advance_frames(3)
        during.append(bridge.speed)
        return "done"

    job = LabJob()
    heard = Heard(job, worker)
    assert worker.start(job, adapter, work)
    wait_until(qapp, lambda: bool(heard.ends))
    assert heard.ends == ["finished"]
    assert during == [MAX_SPEED_PERCENT]
    assert bridge.speed == 100
    speeds = [m.split(" ")[2] for m in bridge.received if m.split(" ")[1] == "SPEED"]
    assert speeds == ["6400", "100"]


# --- T-628f: each finding the lab records is sent, to be kept as it comes ---------------------


@pytest.mark.parametrize("ending", ["finished", "stopped", "failed"])
def test_each_finding_is_sent_with_its_game_as_it_is_recorded(
    qapp: QApplication, ending: str
) -> None:
    worker = LabWorker()
    game = connected()
    book = Notebook(GAME)
    early = finding("early", "recorded before the lab looked", Confidence.HIGH, {})
    first = finding("a", "a goes down", Confidence.MEDIUM, {})
    surer = finding("a", "a goes down", Confidence.HIGH, {})
    second = finding("b", "b goes up", Confidence.HIGH, {})
    book.record(early)

    def work(watch: Watch, _say: Say) -> str:
        watch.look(book)
        for found in (first, second, surer):
            book.record(found)
        if ending == "failed":
            raise ValueError("it broke")
        if ending == "stopped":
            game.watch_frames(watch.frames)
            worker.stop()
            game.advance_frames(1)
        return "done"

    heard = ended(qapp, worker, game, work)
    assert heard.ends[0].startswith(ending)
    # In order, each as it was recorded, every one of them: the later about "a" too.
    assert heard.findings == [(first, GAME), (second, GAME), (surer, GAME)]
    assert heard.threads == {threading.current_thread()}  # heard on the window's thread
    book.record(finding("c", "after the job", Confidence.HIGH, {}))  # nobody is told now
    qapp.processEvents()
    assert len(heard.findings) == 3


def test_a_finding_merged_with_an_imported_one_is_sent_merged(qapp: QApplication) -> None:
    worker = LabWorker()
    game = connected()
    own = finding("a", "a goes down", Confidence.HIGH, {})
    theirs = Finding("a", own.claim, Confidence.MEDIUM, own.evidence[:1], imported=True)
    book = Notebook(GAME)
    book.record(theirs)

    def work(watch: Watch, _say: Say) -> None:
        watch.look(book)
        book.record(own)

    heard = ended(qapp, worker, game, work)
    merged = Finding("a", own.claim, own.confidence, theirs.evidence + own.evidence)
    assert heard.findings == [(merged, GAME)]


def test_findings_come_with_the_game_of_the_notebook_looked_at_last(qapp: QApplication) -> None:
    worker = LabWorker()
    game = connected()
    other = GameId("TEST", "crc32", "00000512")
    ours, theirs = Notebook(GAME), Notebook(other)
    a = finding("a", "a goes down", Confidence.HIGH, {})
    b = finding("b", "b goes up", Confidence.HIGH, {})

    def work(watch: Watch, _say: Say) -> None:
        watch.look(ours)
        ours.record(a)
        watch.look(theirs)
        theirs.record(b)
        ours.record(b)  # no longer looked at: nobody is told

    heard = ended(qapp, worker, game, work)
    assert heard.findings == [(a, GAME), (b, other)]


# --- T-702: what the lab is doing right now, inside a long step --------------------------------


def test_now_texts_reach_the_signal_in_order_and_the_minute_line(
    qapp: QApplication, caplog: pytest.LogCaptureFixture
) -> None:
    """T7 (AC 6): each ``now`` text reaches ``LabJob.now`` in order, is not logged by itself,
    and the minute line after it carries it, in one line."""
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer")
    clock = [100.0]
    worker = LabWorker(clock=lambda: clock[0])
    game = connected()
    first = "step 2 of 7: learning what each button does"
    second = "step 2 of 7: playing to explore, play 1 of 2, frame 30 of 900"

    def work(watch: Watch, say: Say, now: Say) -> None:
        game.watch_frames(watch.frames)
        try:
            say("1. Connect to the emulator: done\n   connected")
            now(first)
            game.advance_frames(40)
            now(second)
            clock[0] += 60.0
            game.advance_frames(20)
        finally:
            game.watch_frames(None)

    heard = ended(qapp, worker, game, work)
    assert heard.ends == ["finished"]
    assert heard.nows == [first, second]
    assert heard.lines == ["1. Connect to the emulator: done\n   connected"]  # says unchanged
    assert lab_log(caplog) == [
        "The lab starts",
        "Lab: 1. Connect to the emulator: done\n   connected",
        f"Still at work after 1 min: {second}. 60 frames played so far, 60 in the last minute "
        "(1 a second)",
        "The lab finished after 60 frames in 60.0 s, 1 a second",
    ]


def test_after_a_multi_line_say_the_minute_line_holds_only_its_first_line(
    qapp: QApplication, caplog: pytest.LogCaptureFixture
) -> None:
    """T8 (AC 6): a step's text said whole is shown whole, but the minute line is one line."""
    step = "1. Connect to the emulator: done\n   connected: TEST game\n   buttons: A, B"
    logged, heard = minute_job(qapp, caplog, [step, 30, 60.0, 30])
    assert heard.lines == [step]
    minute = [line for line in logged if line.startswith("Still at work")]
    assert minute == [
        "Still at work after 1 min: 1. Connect to the emulator: done. 60 frames played so far, "
        "60 in the last minute (1 a second)"
    ]
    assert "\n" not in minute[0]
    assert heard.nows == []  # a say is not a now


def test_a_job_that_takes_no_now_is_run_as_before(qapp: QApplication) -> None:
    """AC 6: a job with only ``watch`` and ``say`` keeps working unchanged."""
    worker = LabWorker()
    game = connected()
    got: list[tuple[object, ...]] = []

    def work(*given: object) -> str:  # takes whatever it is given: three, now
        got.append(given)
        return "done"

    def two(watch: Watch, say: Say) -> str:
        return work(watch, say)

    heard = ended(qapp, worker, game, two)
    assert heard.results == ["done"]
    assert [len(g) for g in got] == [2]
    heard = ended(qapp, worker, game, work)
    assert heard.results == ["done"]
    assert [len(g) for g in got] == [2, 3]
    assert callable(got[1][2])


# --- T-712: findings are handed to the window in batches --------------------------------------


def numbered(count: int, kind: str = "") -> list[Finding]:
    return [
        finding(f"{kind}RAM 0x{n:04X}", f"value {n}", Confidence.MEDIUM, {}) for n in range(count)
    ]


class Hand:
    """A clock the test moves, and each batch handed over as the worker hands it (on the
    worker's thread, at the clock's time then)."""

    def __init__(self, job: LabJob) -> None:
        self.now = 0.0
        self.handed: list[tuple[float, int]] = []  # (the clock then, findings in the batch)
        job.findings.connect(self.batch, Qt.ConnectionType.DirectConnection)

    def __call__(self) -> float:
        return self.now

    def batch(self, found: object, _game: object) -> None:
        assert isinstance(found, tuple)
        self.handed.append((self.now, len(found)))


def test_t2_450_findings_recorded_at_once_arrive_as_200_200_and_50_in_order(
    qapp: QApplication,
) -> None:
    """T2 (AC 2): ``BATCH`` at most in a batch, in the order recorded, with their game; the
    rest at the job's end. The clock stands still, so no time-based hand-over happens."""
    assert (BATCH, BATCH_S) == (200, 0.25)
    job = LabJob()
    hand = Hand(job)  # its clock stands still at 0
    worker = LabWorker(update_ms=0, clock=hand)
    game = connected()
    book = Notebook(GAME)
    recorded = numbered(450)
    handed_by: list[int] = []  # batches handed over after each finding recorded

    def work(watch: Watch, _say: Say) -> None:
        watch.look(book)
        for found in recorded:
            book.record(found)
            handed_by.append(len(hand.handed))

    heard = Heard(job, worker)
    assert worker.start(job, game, work)
    wait_until(qapp, lambda: bool(heard.ends))
    assert heard.ends == ["finished"]
    # Handed over as soon as 200 wait, while the job goes on: the 200th, then the 400th.
    assert handed_by == [0] * 199 + [1] * 200 + [2] * 51
    assert [(len(found), game_id) for found, game_id in heard.batches] == [
        (200, GAME),
        (200, GAME),
        (50, GAME),
    ]
    assert [f for found, _ in heard.batches for f in found] == recorded
    assert heard.findings == [(f, GAME) for f in recorded]  # each once, in order


@pytest.mark.parametrize("then", ["a frame", "a line said", "a now text", "a decision"])
def test_t2_one_finding_is_handed_over_alone_once_a_quarter_second_has_gone_by(
    qapp: QApplication, then: str
) -> None:
    """T2 (AC 2): a finding waits until 0.25 s of the worker's clock have gone by since the
    last hand-over, and goes at the next thing the worker does; not before."""
    job = LabJob()
    hand = Hand(job)
    worker = LabWorker(update_ms=0, clock=hand)
    game = connected()
    book = Notebook(GAME)
    a, b, c = numbered(3)
    seen: list[list[tuple[float, int]]] = []

    def work(watch: Watch, say: Say, now: Say) -> None:
        game.watch_frames(watch.frames)

        def next_thing() -> None:
            if then == "a frame":
                game.advance_frames(1)
            elif then == "a line said":
                say("step 2 of 7: mapping")
            elif then == "a now text":
                now("step 2 of 7: looking for events")
            else:
                watch.decide("look further")

        try:
            watch.look(book)
            book.record(a)
            seen.append(list(hand.handed))  # recorded: waiting
            hand.now = 0.24
            next_thing()
            seen.append(list(hand.handed))  # not yet a quarter second
            hand.now = 0.25
            seen.append(list(hand.handed))  # the time has come, but nothing done yet
            next_thing()
            seen.append(list(hand.handed))  # handed over at the next thing done, alone
            book.record(b)
            book.record(c)
        finally:
            game.watch_frames(None)

    heard = Heard(job, worker)
    assert worker.start(job, game, work)
    wait_until(qapp, lambda: bool(heard.ends))
    assert heard.ends == ["finished"]
    assert seen == [[], [], [], [(0.25, 1)]]
    assert hand.handed == [(0.25, 1), (0.25, 2)]  # b and c at the job's end
    assert [found for found, _ in heard.batches] == [(a,), (b, c)]


def test_t2_a_finding_is_handed_over_at_the_latest_at_the_jobs_end_before_it_is_told(
    qapp: QApplication,
) -> None:
    worker = LabWorker(update_ms=0, clock=lambda: 0.0)  # never a quarter second
    game = connected()
    book = Notebook(GAME)
    (only,) = numbered(1)
    order: list[str] = []

    def work(watch: Watch, _say: Say) -> str:
        watch.look(book)
        book.record(only)
        return "done"

    job = LabJob()
    job.findings.connect(lambda *_: order.append("findings"))
    job.finished.connect(lambda _result: order.append("finished"))
    heard = Heard(job, worker)
    assert worker.start(job, game, work)
    wait_until(qapp, lambda: bool(heard.ends))
    assert heard.batches == [((only,), GAME)]
    assert order == ["findings", "finished"]
    assert book.watcher is None


@pytest.mark.parametrize("ending", ["stopped", "failed"])
def test_t2_a_job_stopped_or_failed_still_hands_over_everything_recorded_before(
    qapp: QApplication, ending: str
) -> None:
    worker = LabWorker(update_ms=0, clock=lambda: 0.0)
    game = connected()
    book = Notebook(GAME)
    recorded = numbered(250)

    def work(watch: Watch, _say: Say) -> None:
        watch.look(book)
        for found in recorded:
            book.record(found)
        if ending == "failed":
            raise GoblinError("broke on purpose")
        game.watch_frames(watch.frames)
        worker.stop()
        game.advance_frames(1)  # the stop is noticed at the next frame

    heard = ended(qapp, worker, game, work)
    assert heard.ends[0].startswith(ending)
    assert [len(found) for found, _ in heard.batches] == [200, 50]
    assert [f for found, _ in heard.batches for f in found] == recorded


# --- T-712: at most one batch is in flight (fourth plan change) -------------------------------


class Asked(LabJob):
    """A job that notes each time the worker asks whether the window has taken the batches
    handed over, and how many it asks about (so a test knows the worker is waiting)."""

    def __init__(self) -> None:
        super().__init__()
        self.asked: list[int] = []

    def taken(self, batches: int, timeout: float) -> bool:
        self.asked.append(batches)
        return super().taken(batches, timeout)


def asked_again(qapp: QApplication, job: Asked, times: int = 3) -> None:
    """Wait until the worker has asked ``times`` more times (it is still waiting)."""
    before = len(job.asked)
    wait_until(qapp, lambda: len(job.asked) >= before + times)


def unacknowledged(
    qapp: QApplication, recorded: Sequence[Finding]
) -> tuple[Asked, Hand, LabWorker, Heard]:
    """A job, on a clock the test moves (standing at 0), whose window never takes a batch,
    recording ``recorded`` at once; returned once the worker waits to hand over the second."""
    job = Asked()
    hand = Hand(job)
    worker = LabWorker(update_ms=0, clock=hand)
    game = connected()
    book = Notebook(GAME)

    def work(watch: Watch, _say: Say) -> None:
        watch.look(book)
        for found in recorded:
            book.record(found)

    heard = Heard(job, worker, acknowledging=False)
    assert worker.start(job, game, work)
    wait_until(qapp, lambda: 1 in job.asked)  # the second batch waits for the first
    asked_again(qapp, job)
    return job, hand, worker, heard


def test_t712_the_second_batch_is_not_handed_over_before_the_first_is_acknowledged(
    qapp: QApplication, caplog: pytest.LogCaptureFixture
) -> None:
    """Fourth plan change: one batch in flight. The window has the first batch but hasn't
    said it took it; the worker waits (its clock stands still, so it can't time out)."""
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer")
    recorded = numbered(400)
    job, hand, worker, heard = unacknowledged(qapp, recorded)
    assert hand.handed == [(0.0, 200)]
    assert [len(found) for found, _ in heard.batches] == [200]
    assert worker.busy
    job.acknowledge()  # the window has taken it, as the lab view says after on_findings
    wait_until(qapp, lambda: bool(heard.ends))
    assert heard.ends == ["finished"]
    assert hand.handed == [(0.0, 200), (0.0, 200)]
    assert [f for found, _ in heard.batches for f in found] == recorded
    assert not [line for line in lab_log(caplog) if "hadn't taken" in line]


def test_t712_without_an_acknowledgement_the_next_batch_goes_after_2_seconds_with_a_line(
    qapp: QApplication, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer")
    assert ACK_WAIT == 2.0
    recorded = numbered(400)
    job, hand, _, heard = unacknowledged(qapp, recorded)
    hand.now = 1.99  # the test's clock, not real time: not yet
    asked_again(qapp, job)
    assert hand.handed == [(0.0, 200)]
    hand.now = 2.0
    wait_until(qapp, lambda: bool(heard.ends))
    assert heard.ends == ["finished"]
    assert hand.handed == [(0.0, 200), (2.0, 200)]
    assert [f for found, _ in heard.batches for f in found] == recorded
    waited = [line for line in lab_log(caplog) if "hadn't taken" in line]
    assert waited == [
        "The window hadn't taken the last findings after 2 s; the next are handed over all the same"
    ]


def test_t712_a_stop_ends_the_wait_at_once_and_everything_recorded_is_still_handed_over(
    qapp: QApplication, caplog: pytest.LogCaptureFixture
) -> None:
    """The clock stands still, so only the stop can end the wait; the batch waiting goes,
    and the findings recorded after it go at the job's end without waiting again."""
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer")
    recorded = numbered(450)
    _, hand, worker, heard = unacknowledged(qapp, recorded)
    assert hand.handed == [(0.0, 200)]
    worker.stop()
    wait_until(qapp, lambda: bool(heard.ends))
    assert [n for _, n in hand.handed] == [200, 200, 50]
    assert [f for found, _ in heard.batches for f in found] == recorded
    assert heard.findings == [(f, GAME) for f in recorded]
    assert not [line for line in lab_log(caplog) if "hadn't taken" in line]


# --- T-712: the log and the console get a batch's lines ---------------------------------------


def batch_logged(
    qapp: QApplication, caplog: pytest.LogCaptureFixture, recorded: Sequence[Finding]
) -> tuple[list[str], Heard]:
    """Record ``recorded`` at once in a job whose clock stands still: one batch at its end.
    Returns the "Recorded: " lines of the log, and what the job told."""
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer")
    worker = LabWorker(update_ms=0, clock=lambda: 0.0)
    game = connected()
    book = Notebook(GAME)

    def work(watch: Watch, _say: Say) -> None:
        watch.look(book)
        for found in recorded:
            book.record(found)

    heard = ended(qapp, worker, game, work)
    assert len(heard.batches) == 1
    logged = [line for line in lab_log(caplog) if line.startswith("Recorded: ")]
    assert heard.console == [line.removeprefix("Recorded: ") for line in logged]  # the same
    return logged, heard


def test_t5_a_batch_of_20_is_logged_a_line_each(
    qapp: QApplication, caplog: pytest.LogCaptureFixture
) -> None:
    recorded = numbered(20)
    logged, _ = batch_logged(qapp, caplog, recorded)
    assert logged == [
        f"Recorded: [RAM 0x{n:04X}] value {n} (medium, 2 pieces of evidence)" for n in range(20)
    ]


def test_t5_a_batch_of_21_logs_20_and_counts_the_last(
    qapp: QApplication, caplog: pytest.LogCaptureFixture
) -> None:
    recorded = [*numbered(20), *numbered(1, "event: ")]
    logged, heard = batch_logged(qapp, caplog, recorded)
    assert logged[:20] == [f"Recorded: {console_line(f)}" for f in recorded[:20]]
    assert logged[20:] == ["Recorded: 1 more finding (1 kind: event 1)"]
    assert len(heard.findings) == 21  # every one is still handed to the window


def test_t5_a_batch_of_many_kinds_names_10_most_first(
    qapp: QApplication, caplog: pytest.LogCaptureFixture
) -> None:
    recorded = numbered(20)
    counts = {
        "event": 9,
        "relationship": 7,
        "input copy": 7,
        "role": 6,
        "values": 5,
        "progress": 5,
        "limits": 4,
        "end of level": 3,
        "measure": 2,
        "rule": 2,
        "controls": 1,
        "setting": 1,
    }
    for kind, count in counts.items():
        prefix = "" if kind == "values" else f"{kind}: "
        recorded += [
            finding(f"{prefix}Work 0x{n:04X}", "x", Confidence.MEDIUM, {}) for n in range(count)
        ]
    logged, _ = batch_logged(qapp, caplog, recorded)
    assert len(logged) == 21
    assert logged[20] == (
        "Recorded: 52 more findings (12 kinds: event 9, input copy 7, relationship 7, role 6, "
        "progress 5, values 5, limits 4, end of level 3, measure 2, rule 2)"
    )


def test_t4_a_long_findings_log_line_is_cut(
    qapp: QApplication, caplog: pytest.LogCaptureFixture
) -> None:
    """T4 (AC 4): the log line of a finding with a claim 194,691 characters long (the user's
    longest) is "Recorded: " and the console line, cut at ``LINE_MOST``."""
    claim = ("RAM 0x0001 goes up, " * 9_735)[:194_691]
    (logged,), _ = batch_logged(
        qapp, caplog, [finding("event: many", claim, Confidence.MEDIUM, {})]
    )
    note = "... (194336 more characters)"  # 14 + 194,691 + 31 characters, less the 400 kept
    assert logged.endswith(note)
    assert len(logged) == len("Recorded: ") + LINE_MOST + len(note)


# --- T-712: the minute line while the lab calculates ------------------------------------------


def test_t8_the_minute_line_is_written_while_the_lab_calculates_and_says_its_stages(
    qapp: QApplication, caplog: pytest.LogCaptureFixture
) -> None:
    """T8 (AC 8): no frame is played; each stage said (a ``now`` text) is a chance to write
    the minute line, once a minute of the worker's clock has gone by."""
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer")
    clock = [100.0]
    worker = LabWorker(clock=lambda: clock[0])
    game = connected()
    stages = ["looking for events", "looking for relationships", "looking for progress"]

    def work(_watch: Watch, _say: Say, now: Say) -> None:
        now(f"step 2 of 7: naming: {stages[0]}")
        clock[0] += 59.0
        now(f"step 2 of 7: naming: {stages[1]}")  # not yet a minute: no line
        clock[0] += 1.0
        now(f"step 2 of 7: naming: {stages[2]}")  # a minute: the line, with this stage
        clock[0] += 125.0
        now("step 2 of 7: naming: writing 3 findings")  # more than two minutes later

    heard = ended(qapp, worker, game, work)
    assert heard.ends == ["finished"]
    assert lab_log(caplog) == [
        "The lab starts",
        "Still at work after 1 min: step 2 of 7: naming: looking for progress. 0 frames played "
        "so far, 0 in the last minute (0 a second)",
        "Still at work after 3 min: step 2 of 7: naming: writing 3 findings. 0 frames played so "
        "far, 0 in the last 2 minutes (0 a second)",
        "The lab finished after 0 frames in 185.0 s, 0 a second",
    ]


# --- T-712: a discovery card still comes once, as the finding is recorded ---------------------


def test_t9_a_discovery_card_comes_once_as_the_finding_is_recorded_whatever_the_batches(
    qapp: QApplication,
) -> None:
    job = LabJob()
    hand = Hand(job)
    worker = LabWorker(update_ms=0, clock=hand)
    game = connected()
    named = place(0x11, named="RAM 0x0011", role="lives")
    cards_then: list[int] = []
    cards: list[Card] = []
    job.card.connect(cards.append, Qt.ConnectionType.DirectConnection)

    def work(watch: Watch, _say: Say) -> None:
        book = Notebook(GAME)
        watch.look(book)
        book.record(finding("role: lives", "RAM 0x0011 is lives", Confidence.CONFIRMED, named))
        cards_then.append(len(cards))  # the card, at once; the finding still waits
        cards_then.append(len(hand.handed))
        hand.now = 1.0
        book.record(finding("role: lives", "RAM 0x0011 is lives", Confidence.CONFIRMED, named))
        cards_then.append(len(hand.handed))  # handed over now: a batch of two
        book.record(finding("role: lives", "RAM 0x0011 is lives", Confidence.CONFIRMED, named))

    heard = Heard(job, worker)
    assert worker.start(job, game, work)
    wait_until(qapp, lambda: bool(heard.ends))
    assert heard.ends == ["finished"]
    assert cards_then == [1, 0, 1]
    assert [len(found) for found, _ in heard.batches] == [2, 1]  # in two batches
    assert [(c.kind, c.number) for c in heard.cards] == [(CardKind.DISCOVERY, 1)]  # one card
    assert heard.cards[0].text.startswith("Lives")
