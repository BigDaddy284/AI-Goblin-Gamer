"""T-756a: "Watch the run" shows the proved run in the emulator at normal speed, from the
starting point. It shows; it counts for nothing.

On the practice game through its adapter, as the Lab tab's tests do: the seven steps are run
once (short budgets) to give a proved run and a starting point; the test stands in for the
user who hands the game over (``bring_to_play``). The adapter keeps its own record of what was
asked of it: loads, buttons held, frames advanced, speeds and writes.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from dataclasses import replace

import pytest
from hand_over import bring_to_play
from PySide6.QtWidgets import QApplication, QWidget
from qt_wait import WAIT_S, wait_until

import ai_goblin_gamer.ui.lab_view as lab_view_module
from ai_goblin_gamer.adapters import MAX_SPEED_PERCENT, StateHandle
from ai_goblin_gamer.core import Button, InvalidValueError
from ai_goblin_gamer.player.demonstration import Demonstration, DemoSettings, demonstrate
from ai_goblin_gamer.ui.lab_view import (
    NEED_CONNECTED,
    NEED_IDLE,
    NEED_PROVED_RUN,
    NEED_STARTING_POINT,
    SHOWING_TEXT,
    SHOWN_STOPPED_TEXT,
    SHOWN_TEXT,
    WATCH_CHEAT_ON,
    WATCH_OFF,
    WATCH_READY,
    WATCH_RUN,
    LabView,
)
from ai_goblin_gamer.ui.lab_worker import NORMAL_SPEED_PERCENT, LabJob, LabWorker
from ai_goblin_gamer.ui.main_window import MainWindow
from ai_goblin_gamer.understanding import Finding, Notebook
from practice_adapter import PracticeAdapter

pytestmark = pytest.mark.usefixtures("qapp")

# The seven steps with short budgets: on the practice game (seed 13) they prove a run of a few
# hundred frames in some seconds.
SETTINGS = DemoSettings(
    far=True,
    far_frames=3000,
    explore_frames=60,
    limit_frames=20,
    reach_frames=60,
    attempt_frames=60,
    tries=1,
    practise_frames=200,
    reach_most=60,
)
LONG = 120.0

Asked = tuple[str, object]


class Recorded(PracticeAdapter):
    """The practice game's adapter, keeping its own record of what is asked of it; it can be
    held at its ``gate``-th frame advance (counted from ``count_from``) until ``go`` is set."""

    def __init__(self, seed: int = 13) -> None:
        super().__init__(seed)
        self.asked: list[Asked] = []
        self.advances = 0
        self.gate: int | None = None
        self.reached = threading.Event()
        self.go = threading.Event()

    def forget(self) -> None:
        """Start a new record (and a new count of advances, with no gate)."""
        self.asked = []
        self.advances = 0
        self.gate = None
        self.reached.clear()
        self.go.clear()

    def _do_load_state(self, handle: StateHandle) -> None:
        self.asked.append(("load", handle.id))
        super()._do_load_state(handle)

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.asked.append(("buttons", tuple(sorted(b.name for b in pressed))))
        super()._do_set_buttons(pressed)

    def _do_advance_frames(self, count: int) -> None:
        self.advances += 1
        if self.gate is not None and self.advances == self.gate:
            self.reached.set()
            assert self.go.wait(WAIT_S), "the test never let the frame go"
        self.asked.append(("frames", count))
        super()._do_advance_frames(count)

    def _do_set_speed(self, percent: int) -> None:
        self.asked.append(("speed", percent))
        super()._do_set_speed(percent)

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.asked.append(("write", (region, address, data)))
        super()._do_write_memory(region, address, data)

    def _do_power_on(self) -> None:
        self.asked.append(("power_on", None))
        super()._do_power_on()


Kept = tuple[tuple[Finding, ...], int, bool]


def kept(notebook: Notebook) -> Kept:
    """What a notebook holds: its findings, how many, and whether it started empty."""
    return tuple(notebook), len(notebook), notebook.started_empty


@pytest.fixture(scope="module")
def played() -> tuple[Recorded, Demonstration, Kept]:
    """The practice game after the seven steps, their result (a proved run), and what its
    notebook held then (every test checks it still holds that)."""
    game = Recorded()
    bring_to_play(game)  # the user, playing to the moment and handing it over
    result = demonstrate(game, settings=SETTINGS)
    assert result.complete
    assert result.run is not None
    assert result.run.proven
    assert result.start is not None
    assert result.run.start == result.start.id  # the run began at the user's starting point
    assert result.run.record is not None
    assert not game.frame_hooks
    assert result.notebook is not None
    return game, result, kept(result.notebook)


@pytest.fixture
def game(played: tuple[Recorded, Demonstration, Kept]) -> Iterator[Recorded]:
    game = played[0]
    game.forget()
    yield game
    game.go.set()  # nothing left held at a gate
    game.gate = None


@pytest.fixture
def result(played: tuple[Recorded, Demonstration, Kept]) -> Iterator[Demonstration]:
    """The seven steps' result; after each test its notebook still holds what it held when
    they ended (showing the run changes no notebook)."""
    made = played[1]
    yield made
    assert made.notebook is not None
    assert kept(made.notebook) == played[2]


@pytest.fixture
def view(game: Recorded) -> Iterator[LabView]:
    made = LabView(LabWorker(update_ms=0))
    made.set_ready(game)
    yield made
    game.go.set()
    made.worker.stop()
    assert made.worker.wait(WAIT_S)
    made.close()


def finished_with(view: LabView, result: Demonstration) -> None:
    """The view hears the seven steps' result, as it does at their end."""
    view._on_finished(result)


def done(qapp: QApplication, view: LabView) -> None:
    wait_until(qapp, lambda: not view.watching and not view.worker.busy, LONG)


def watched(qapp: QApplication, view: LabView) -> None:
    assert view.watch_button.isEnabled()
    view.watch_button.click()
    done(qapp, view)


def off_because(*missing: str) -> str:
    return WATCH_OFF.format("; ".join(missing))


def expected_play(game: Recorded, result: Demonstration) -> list[Asked]:
    """What showing the run asks of the game: normal speed, the starting point, then each
    input held for one frame, in order, then no button, then normal speed again."""
    assert result.run is not None
    assert result.start is not None
    asked: list[Asked] = [("speed", NORMAL_SPEED_PERCENT), ("load", result.start.id)]
    for step in result.run.inputs:
        asked += [("buttons", step), ("frames", 1)]
    return [*asked, ("buttons", ()), ("speed", NORMAL_SPEED_PERCENT)]


# --- AC 1: when the button is on ----------------------------------------------------------------


def test_ac1_the_button_and_its_words() -> None:
    assert WATCH_RUN == "Watch the run"


def test_ac1_off_before_any_result_and_when_not_connected() -> None:
    view = LabView(LabWorker())
    try:
        assert view.watch_button.text() == WATCH_RUN
        assert not view.watch_button.isEnabled()  # nothing connected, no result
        assert view.watch_button.toolTip() == off_because(
            NEED_PROVED_RUN, NEED_STARTING_POINT, NEED_CONNECTED
        )
        view.set_ready(PracticeAdapter(13))  # an emulator that isn't connected
        assert not view.watch_button.isEnabled()
        assert NEED_CONNECTED in view.watch_button.toolTip()
    finally:
        view.close()


def rows(view: LabView) -> list[list[QWidget]]:
    """The widgets of the view's first two rows (layouts), in order."""
    whole = view.layout()
    assert whole is not None
    found = []
    for index in (0, 1):
        item = whole.itemAt(index)
        assert item is not None
        row = item.layout()
        assert row is not None
        found.append(
            [w for i in range(row.count()) if (it := row.itemAt(i)) and (w := it.widget())]
        )
    return found


def test_ac1_the_button_sits_under_take_over_and_stop(view: LabView) -> None:
    """Plan change 2: on a short row of its own, right under the buttons' row, which is as on
    main (Take over, Stop, the record switch, the ready line)."""
    buttons, watch = rows(view)
    assert buttons == [view.start_button, view.stop_button, view.record_box, view.ready_label]
    assert watch == [view.watch_button]


def test_ac1_the_button_makes_the_window_no_wider(qapp: QApplication) -> None:
    """Plan change 2: the window's least width with the button shown is no more than without
    it (on 8a1127f the button in the buttons' row made it wider: 756 px on Windows, not 725)."""
    window = MainWindow()
    try:
        window.show()
        qapp.processEvents()
        button = window.lab_view.watch_button
        assert button.isVisible()
        shown = window.minimumSizeHint().width()
        lab_shown = window.lab_view.minimumSizeHint().width()
        button.hide()
        qapp.processEvents()
        assert shown <= window.minimumSizeHint().width()
        assert lab_shown <= window.lab_view.minimumSizeHint().width()
    finally:
        window.close()


def test_ac1_off_with_no_result_connected(view: LabView) -> None:
    assert not view.watch_button.isEnabled()
    assert view.watch_button.toolTip() == off_because(NEED_PROVED_RUN, NEED_STARTING_POINT)


def test_ac1_off_for_a_result_with_no_proved_run(view: LabView, result: Demonstration) -> None:
    assert result.run is not None
    proof = result.run.proof
    assert proof is not None
    for run in (
        None,
        replace(result.run, proof=None),  # passed, not proved
        replace(result.run, proof=replace(proof, holds=False)),  # the replay differed
    ):
        finished_with(view, replace(result, run=run))
        assert not view.watch_button.isEnabled()
        assert view.watch_button.toolTip() == off_because(NEED_PROVED_RUN)
        assert not view.watch_run()


def test_ac1_off_for_a_result_with_no_starting_point(view: LabView, result: Demonstration) -> None:
    finished_with(view, replace(result, start=None))
    assert not view.watch_button.isEnabled()
    assert view.watch_button.toolTip() == off_because(NEED_STARTING_POINT)


def test_ac1_on_after_a_result_with_a_proved_run(view: LabView, result: Demonstration) -> None:
    finished_with(view, result)
    assert view.watch_button.isEnabled()
    assert view.watch_button.toolTip() == WATCH_READY
    view.set_ready(None, "connect to the emulator first")  # the link went
    assert not view.watch_button.isEnabled()
    assert view.watch_button.toolTip() == off_because(NEED_CONNECTED)


def test_ac1_off_while_a_job_runs(
    qapp: QApplication, view: LabView, game: Recorded, result: Demonstration
) -> None:
    finished_with(view, result)
    game.gate = 10
    view.watch_button.click()
    assert game.reached.wait(WAIT_S)
    qapp.processEvents()
    assert not view.watch_button.isEnabled()
    assert view.watch_button.toolTip() == off_because(NEED_IDLE)
    assert not view.start_button.isEnabled()  # Take over waits too
    game.go.set()
    done(qapp, view)
    assert view.watch_button.isEnabled()
    # Another job (the seven steps) running holds it off too.
    job = LabJob()
    stop = threading.Event()
    assert view.worker.start(job, game, lambda _w, _s: stop.wait(WAIT_S))
    assert not view.watch_button.isEnabled()
    assert view.watch_button.toolTip() == off_because(NEED_IDLE)
    stop.set()
    wait_until(qapp, lambda: not view.worker.busy)
    assert view.watch_button.isEnabled()


# --- AC 2: exactly the run's inputs, from the starting point; nothing written or changed ----------


def test_ac2_plays_exactly_the_runs_inputs_from_the_starting_point(
    qapp: QApplication, view: LabView, game: Recorded, result: Demonstration
) -> None:
    run = result.run
    assert run is not None
    assert run.record is not None
    assert result.notebook is not None
    finished_with(view, result)
    findings = kept(result.notebook)
    writes = len(game.write_log)
    steps, label = view.step_texts(), view.step_label.text()
    rules = [view.rules.item(i).text() for i in range(view.rules.count())]
    card = view.end_card.card
    assert card is not None
    watched(qapp, view)
    assert game.asked == expected_play(game, result)
    # The game is where the proved run ended: its memory is the run's last record.
    last = run.record.recording.records[-1]
    assert game.current_frame() == last.frame
    for region, data in last.memory.items():
        assert game.read_memory(region, 0, len(data)) == data
    # Nothing written, nothing judged or kept; the window's steps, verdict, card and rules stay.
    assert len(game.write_log) == writes
    assert view.result is result
    assert kept(result.notebook) == findings
    assert view.step_texts() == steps
    assert view.step_label.text() == label
    assert [view.rules.item(i).text() for i in range(view.rules.count())] == rules
    assert view.end_card.card == card
    assert game._held == ()  # no button held at the end
    assert not game.frame_hooks


# --- AC 3: normal speed for the show; the top speed for the seven steps ---------------------------


def test_ac3_the_show_asks_for_normal_speed(
    qapp: QApplication, view: LabView, game: Recorded, result: Demonstration
) -> None:
    finished_with(view, result)
    watched(qapp, view)
    speeds = [what for ask, what in game.asked if ask == "speed"]
    assert speeds == [NORMAL_SPEED_PERCENT, NORMAL_SPEED_PERCENT]
    assert MAX_SPEED_PERCENT not in speeds


def test_ac3_the_seven_steps_still_ask_for_the_top_speed(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    game = Recorded()
    bring_to_play(game)
    game.forget()

    def steps(adapter: Recorded, **_: object) -> Demonstration:
        adapter.advance_frames(1)
        return Demonstration(())

    monkeypatch.setattr(lab_view_module, "demonstrate", steps)
    view = LabView(LabWorker(update_ms=0))
    try:
        view.set_ready(game)
        assert view.start()
        wait_until(qapp, lambda: not view.busy, LONG)
        speeds = [what for ask, what in game.asked if ask == "speed"]
        assert speeds == [MAX_SPEED_PERCENT, NORMAL_SPEED_PERCENT]
    finally:
        view.close()


def test_ac3_the_worker_asks_for_the_speed_it_is_told(qapp: QApplication) -> None:
    game = Recorded()
    game.connect()
    for fast, first in ((True, MAX_SPEED_PERCENT), (False, NORMAL_SPEED_PERCENT)):
        game.forget()
        worker = LabWorker()
        assert worker.start(LabJob(), game, lambda _w, _s: None, fast=fast)
        wait_until(qapp, lambda w=worker: not w.busy)  # type: ignore[misc]
        assert game.asked == [("speed", first), ("speed", NORMAL_SPEED_PERCENT)]
    with pytest.raises(InvalidValueError, match="fast must be True or False"):
        LabWorker().start(LabJob(), game, lambda _w, _s: None, fast=1)  # type: ignore[arg-type]


# --- AC 4: Stop part way ----------------------------------------------------------------------


def test_ac4_stop_part_way_then_watch_again_from_the_starting_point(
    qapp: QApplication, view: LabView, game: Recorded, result: Demonstration
) -> None:
    run = result.run
    assert run is not None
    assert result.start is not None
    total = len(run.inputs)
    finished_with(view, result)
    game.gate = 100  # the 100th frame of the run is held until Stop is pressed
    view.watch_button.click()
    assert game.reached.wait(WAIT_S)
    assert view.stop_button.isEnabled()
    view.stop_button.click()
    game.go.set()
    done(qapp, view)
    assert view.status_label.text() == SHOWN_STOPPED_TEXT.format(100, f"{total:,}")
    assert view.status_label.text() == f"Stopped showing the run at frame 100 of {total}."
    # Ended at that frame: 100 inputs, then no button held, then normal speed.
    assert game.asked == [
        *expected_play(game, result)[: 2 + 2 * 100],
        ("buttons", ()),
        ("speed", NORMAL_SPEED_PERCENT),
    ]
    assert game._held == ()
    assert not view.stop_button.isEnabled()
    assert view.start_button.isEnabled()  # Take over from here works as always
    # Watch again: from the starting point, the whole run.
    game.forget()
    watched(qapp, view)
    assert game.asked == expected_play(game, result)
    assert game.asked[1] == ("load", result.start.id)


# --- AC 5: a frame hook in place --------------------------------------------------------------


def test_ac5_refused_with_a_hook_in_place_and_nothing_played(
    qapp: QApplication, view: LabView, game: Recorded, result: Demonstration
) -> None:
    assert WATCH_CHEAT_ON == "a cheat is on: the run is shown with none"
    finished_with(view, result)
    frame = game.current_frame()

    def hook() -> None:
        return None

    game.add_frame_hook(hook)
    try:
        watched(qapp, view)
    finally:
        game.remove_frame_hook(hook)
    assert view.status_label.text() == WATCH_CHEAT_ON
    played = [ask for ask, _ in game.asked if ask in ("load", "buttons", "frames", "write")]
    assert played == []
    assert game.current_frame() == frame
    assert view.watch_button.isEnabled()  # it can be pressed again once the hook is gone


# --- AC 6: the status words -------------------------------------------------------------------


def test_ac6_the_words() -> None:
    assert SHOWING_TEXT.format("1,099", "1,152") == (
        "Showing the proved run at normal speed: frame 1,099 of 1,152"
    )
    assert SHOWN_TEXT.format("1,152", 0, 19) == (
        "The run ended here, at frame 1,152 (0 min 19 s of play). Press Watch the run to see "
        "it again."
    )
    assert SHOWN_STOPPED_TEXT.format("1,050", "1,152") == (
        "Stopped showing the run at frame 1,050 of 1,152."
    )


def test_ac6_the_status_line_while_it_shows_and_at_its_end(
    qapp: QApplication, view: LabView, game: Recorded, result: Demonstration
) -> None:
    run = result.run
    assert run is not None
    longer = replace(result, run=replace(run, inputs=run.inputs * 4))  # past a thousand frames
    total = len(run.inputs) * 4
    assert total > 1_000
    finished_with(view, longer)
    steps = view.step_texts()
    game.gate = 1_100
    view.watch_button.click()
    assert game.reached.wait(WAIT_S)
    showing = f"Showing the proved run at normal speed: frame 1,099 of {total:,}"
    wait_until(qapp, lambda: view.status_label.text() == showing)
    game.go.set()
    done(qapp, view)
    minutes, seconds = divmod(total // 60, 60)
    assert view.status_label.text() == (
        f"The run ended here, at frame {total:,} ({minutes} min {seconds} s of play). Press "
        "Watch the run to see it again."
    )
    assert view.step_texts() == steps
    # Stopped past a thousand.
    game.forget()
    game.gate = 1_050
    view.watch_button.click()
    assert game.reached.wait(WAIT_S)
    view.stop_button.click()
    game.go.set()
    done(qapp, view)
    assert view.status_label.text() == f"Stopped showing the run at frame 1,050 of {total:,}."


# --- an error ends it as any job's error does --------------------------------------------------


def test_the_link_lost_ends_it_with_the_error_and_nothing_held(
    qapp: QApplication, view: LabView, game: Recorded, result: Demonstration
) -> None:
    finished_with(view, result)
    steps = view.step_texts()
    game.inject("advance_frames", times=1)
    watched(qapp, view)
    assert view.status_label.text().startswith("The lab couldn't go on: ")
    assert "injected fault in advance_frames" in view.status_label.text()
    assert game._held == ()
    assert view.step_texts() == steps
    assert view.watch_button.isEnabled()
