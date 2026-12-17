"""The lab at work in the window (T-607b), on the practice game."""

from __future__ import annotations

import re
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pytest
from by_hand import ByHand, Clock
from hand_over import bring_to_play
from PySide6.QtCore import QObject, QPoint, Slot
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication, QLabel, QListWidget
from qt_wait import WAIT_S, wait_until
from scroller_game import gated

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.challenges import load_counted_runs
from ai_goblin_gamer.cheats import load_cheats
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
)
from ai_goblin_gamer.player.demonstration import (
    CHALLENGE,
    CHEATS_OFF,
    LEARN_WITH_CHEATS,
    NOW_CONNECTING,
    PLAY_CLEAN,
    SCOUT_WITH_CHEATS,
    SHOW_REFUSAL,
    TITLES,
    Demonstration,
    DemoSettings,
    DemoStep,
    StepOutcome,
)
from ai_goblin_gamer.player.network import Network
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.ui.attempt_view import NOT_YET, PROVEN
from ai_goblin_gamer.ui.avi import read_avi
from ai_goblin_gamer.ui.charts import ESCAPE_TITLE, Chart, charts
from ai_goblin_gamer.ui.console import console_line
from ai_goblin_gamer.ui.end_card import EndCard, end_card
from ai_goblin_gamer.ui.end_card_view import END_CARD_STYLE
from ai_goblin_gamer.ui.lab_view import (
    BEING_PLAYED,
    END_HOLD_S,
    MET_COLOUR,
    NO_VIDEOS_FOLDER,
    NOT_PLAYED,
    NOT_PLAYED_YET,
    NOT_YET_TICKED,
    PLAYED,
    RECORDING,
    RULES_KEY,
    STEP_COLOURS,
    STOPPED_TEXT,
    STOPPED_WHILE_PLAYED,
    STOPPING_TEXT,
    TICKED,
    VIDEO_SAVED,
    WORKING_TEXT,
    LabView,
    rules_phase,
)
from ai_goblin_gamer.ui.lab_worker import LabJob, LabWorker
from ai_goblin_gamer.ui.main_window import NEED_CONNECTION, VIDEOS, MainWindow
from ai_goblin_gamer.ui.run_strip import StageState, Strip
from ai_goblin_gamer.ui.run_strip_view import NO_RUN
from ai_goblin_gamer.ui.session_view import (
    RuleLine,
    rule_lines,
    step_label,
    stopped_label,
    summary,
)
from ai_goblin_gamer.ui.show_recorder import ShowRecorder, video_name
from ai_goblin_gamer.ui.vision import Vision, readouts
from ai_goblin_gamer.understanding import ESCAPES, Finding, Notebook
from practice_adapter import PracticeAdapter

STARTED = datetime(2026, 12, 2, 13, 5, 9)  # when the recorded run began, as the view is told
pytestmark = pytest.mark.gui

LONG = 240.0  # a whole demonstration on the practice game takes some seconds
SHORT = DemoSettings(
    far=False,  # T-755b: today's steps, as this test pins them
    explore_frames=60,
    limit_frames=20,
    reach_frames=60,
    attempt_frames=60,
    tries=1,
    practise_frames=200,  # T-734: the network's practice, kept short here
    reach_most=60,  # T-734 (T-733): one stretch with infinite lives, as before
)


class Lab:
    """A window on the practice game, keeping what it learns in ``folder``."""

    def __init__(self, folder: Path | None, seed: int = 13) -> None:
        self.game = PracticeAdapter(seed)
        self.window = MainWindow(adapter_factory=lambda: self.game, store_folder=folder)
        self.window.show()  # frames reach the window at most every 50 ms, as in the app

    def run(self, qapp: QApplication) -> None:
        lab = self.window.lab_view
        bring_to_play(lab.adapter)  # T-751b: the test stands in for the user
        assert lab.start()
        wait_until(qapp, lambda: not lab.busy, LONG)

    def close(self) -> None:
        self.window.close()


class Seen(QObject):
    """What the lab saw (AI vision), with how many steps the view showed when it was heard.

    Connected once the job has started, so it may miss the first few; the view's own slots,
    connected before, heard every step in order.
    """

    def __init__(self, view: LabView) -> None:
        super().__init__()
        assert view.running is not None
        self.view = view
        self.visions: list[tuple[int, Vision]] = []
        self.rules: list[tuple[RuleLine, ...]] = []
        self.console: list[tuple[int, str]] = []  # T-613a: with the steps shown when heard
        self.charts: list[tuple[int, tuple[Chart, ...]]] = []  # T-614b: likewise
        self.strips: list[Strip] = []  # T-616b
        view.running.vision.connect(self.vision)
        view.running.consoles.connect(self.logged)
        view.running.rules.connect(self.checklist)
        view.running.charts.connect(self.charted)
        view.running.strip.connect(self.stripped)

    @Slot(object)
    def stripped(self, strip: object) -> None:
        assert isinstance(strip, Strip)
        self.strips.append(strip)

    @Slot(object)
    def charted(self, made: object) -> None:
        assert isinstance(made, tuple)
        self.charts.append((len(self.view.step_texts()), made))

    @Slot(object)
    def logged(self, lines: object) -> None:  # T-712: a batch's lines at once
        assert isinstance(lines, tuple)
        self.console.extend((len(self.view.step_texts()), line) for line in lines)

    @Slot(object)
    def checklist(self, lines: object) -> None:
        assert isinstance(lines, tuple)
        self.rules.append(lines)

    @Slot(object)
    def vision(self, vision: object) -> None:
        assert isinstance(vision, Vision)
        self.visions.append((len(self.view.step_texts()), vision))

    def check(self, result: Demonstration) -> None:
        assert result.notebook is not None
        named = [(steps, v) for steps, v in self.visions if v.values]
        assert named  # the values it named were read out while it played
        assert min(steps for steps, _ in named) >= 2  # once step 2 had named them
        assert all(not v.values for steps, v in self.visions if steps < 2)
        last = named[-1][1]
        assert [r.name for r, _ in last.values] == [r.name for r in readouts(result.notebook)]
        assert {"health", "lives"} <= {r.name for r, _ in last.values}
        assert all(value is not None for _, value in last.values)
        assert any(v.badge for _, v in self.visions)  # far faster than real time
        grids = [(steps, v.memory) for steps, v in self.visions if v.memory is not None]
        assert len(grids) == len(self.visions)  # the page of memory with every update (T-611)
        assert all(not g.named for steps, g in grids if steps < 2)
        assert any(g.named for steps, g in grids if steps >= 2)
        shown = self.view.memory
        assert shown.showing_grid
        assert shown.grid is not None
        assert shown.legend_texts() == tuple(f"{n.name}: {n.place}" for n in shown.grid.named)
        assert {n.name for n in shown.grid.named} <= {r.name for r, _ in last.values}


@pytest.fixture
def labs() -> Iterator[list[Lab]]:
    made: list[Lab] = []
    yield made
    for lab in made:
        lab.close()


def test_the_lab_works_in_the_window_and_hands_over_what_it_learned(
    qapp: QApplication, labs: list[Lab], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = Lab(tmp_path)
    labs.append(first)
    window, game, view = first.window, first.game, first.window.lab_view
    view.settings = DemoSettings(far=False)  # T-755b: today's steps, as this test pins them
    pictured = watch_pictures(monkeypatch, window)
    assert view.ready_label.text() == NOT_YET + NEED_CONNECTION
    window.game_view.connect_emulator()
    assert window.notebook is None  # nothing kept yet for this game
    assert view.start_button.isEnabled()
    record_on(view)
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    assert view.video_label.text().startswith(RECORDING)
    seen = Seen(view)
    at_start = [view.rules.item(i) for i in range(view.rules.count())]
    assert all(t and t.text().startswith(NOT_YET_TICKED) for t in at_start)  # none ticked yet
    assert view.status_label.text() == WORKING_TEXT
    wait_until(qapp, lambda: view.frames > 0, LONG)
    left_to_the_lab(window)
    wait_until(qapp, lambda: not view.busy, LONG)
    through_the_end_card(qapp, view)

    result = view.result
    assert result is not None
    assert result.complete, result.report()
    assert view.step_texts() == tuple(step.text() for step in result.steps)  # all said
    assert view.status_label.text() == summary(result) == f"Finished: all {len(TITLES)} steps done."
    assert view.frames > 1000
    assert view.frames_label.text().startswith(f"Frames the lab has played: {view.frames}")
    green = QColor(STEP_COLOURS[StepOutcome.DONE])
    for i in range(view.steps.count()):
        item = view.steps.item(i)
        assert item is not None
        assert item.foreground().color() == green
    seen.check(result)
    session_and_console(view, seen, result)
    cards_shown(view)
    charted(view, seen, result)
    thought_shown(window)
    strip_shown(view, seen, result)
    card_shown(view, result)
    video_kept(window, game, tmp_path, pictured)
    later(qapp)  # T-626: whatever the window does afterwards, the video's end is what it was
    video_kept(window, game, tmp_path, pictured)
    handed_over(window, result)
    kept(window, result)
    left_clean(window, game)

    assert result.notebook is not None
    before = {f.subject: f for f in result.notebook}
    window.game_view.disconnect_emulator()
    nothing_held(window)

    reconnected(qapp, labs, tmp_path, result, before)


def left_to_the_lab(window: MainWindow) -> None:
    """While the lab plays, the window leaves the emulator to it."""
    assert window.game_view.paused
    assert not window.game_view.disconnect_button.isEnabled()
    assert not window.attempt_view.start_button.isEnabled()
    assert not window.runs_view.replay_button.isEnabled()


def nothing_held(window: MainWindow) -> None:
    """Once disconnected the window holds nothing of the game's."""
    assert window.notebook is None
    assert window.store is None
    assert window.cheats == ()
    assert window.engine is None


def later(qapp: QApplication, seconds: float = 0.5) -> None:
    """Let the window handle whatever is waiting (at its smallest it grows for the end card)."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        qapp.processEvents()
        time.sleep(0.005)


def session_and_console(view: LabView, seen: Seen, result: Demonstration) -> None:
    """The step label, clock and rules (T-612) and the console (T-613a) at the end of a run."""
    assert any(steps == 1 for steps, _ in seen.console)  # logged during step 2, as it happened
    shown = view.console.lines()
    assert shown == tuple(line for _, line in seen.console)[-len(shown) :]
    assert result.notebook is not None
    assert {console_line(f) for f in result.notebook} & set(shown)  # what it kept was logged
    assert view.step_label.text() == summary(result)  # T-612: the step label and the clock
    assert re.fullmatch(r"\d\d:\d\d", view.clock_label.text())
    ticks = [view.rules.item(i) for i in range(view.rules.count())]
    assert [t.text() for t in ticks if t] == [
        f"{TICKED} {line.text}: the lab can judge this" for line in seen.rules[-1]
    ]
    assert all(line.met for line in seen.rules[-1])  # the lab can judge every rule by the end
    assert view.rules_phase.text() == PLAYED  # T-703: the run was played; the verdict is in


def cards_shown(view: LabView) -> None:
    """T-613b: the discoveries and the decisions it made, scouting with cheats among them."""
    titles = [item.text() for i in range(view.cards.count()) if (item := view.cards.item(i))]
    decisions = [t for t in titles if t.startswith("AI decision #")]
    discoveries = [t for t in titles if t.startswith("AI discovery #")]
    assert decisions == [
        f"AI decision #{n}: {text}"
        for n, text in enumerate(
            (LEARN_WITH_CHEATS, SCOUT_WITH_CHEATS, CHEATS_OFF, PLAY_CLEAN, SHOW_REFUSAL), 1
        )
    ]
    assert [t.split(":")[0] for t in discoveries] == [
        f"AI discovery #{n}" for n in range(1, len(discoveries) + 1)
    ]
    found = {t.split(": ")[1] for t in discoveries}
    assert {"Health", "Lives"} <= found
    assert len(found) == len(discoveries)  # nothing discovered twice
    assert len(titles) == len(decisions) + len(discoveries)
    assert view.card_banner.text() == titles[-1]


def charted(view: LabView, seen: Seen, result: Demonstration) -> None:
    """T-614b: the escape and damage charts, a bar per action, from step 2 on."""
    assert result.notebook is not None
    assert view.charts.charts == charts(result.notebook)
    titles = [c.title for c in view.charts.charts]
    assert titles[0] == ESCAPE_TITLE
    assert titles[1].endswith("each move loses on average")
    escaping = {
        f.subject.removeprefix(ESCAPES) for f in result.notebook if f.subject.startswith(ESCAPES)
    }
    assert {b.label for b in view.charts.charts[0].bars} == escaping
    assert {b.label for b in view.charts.charts[1].bars} == escaping
    # nothing to chart until step 2 has measured; charts from then on (the listener may have
    # missed the first few looks on a fast machine, so only what it heard is checked)
    assert all(not made for steps, made in seen.charts if steps < 2)
    assert all(made for steps, made in seen.charts if steps >= 2)
    assert any(made for _, made in seen.charts)


def thought_shown(window: MainWindow) -> None:
    """T-615b: the newest thought's tree beside the Game tab's screen."""
    view = window.lab_view
    thought = view.thinking.thought
    assert thought is not None
    assert thought.number > 10  # it thought ahead many times while it played
    assert len(view.thinking.items()) == thought.plan.futures
    assert view.thinking.title.text() == thought.text
    if thought.plan.choice is not None:
        assert len(view.thinking.chosen_items()) == len(thought.plan.line)
    panel = view.thinking.parentWidget()  # a panel of the Game tab, beside the screen (T-629b)
    assert panel is window.sections.panels["thinking"]
    assert panel.isVisible()
    assert window.game_view.parentWidget() is window.sections.centralWidget()


def strip_shown(view: LabView, seen: Seen, result: Demonstration) -> None:
    """T-616b: the run strip under the step label, for each counted run and its replay."""
    assert result.run is not None
    assert result.cheated is not None
    frames = len(result.run.inputs)
    ends = [s for s in seen.strips if s.frames == frames]
    assert [s.replay for s in ends] == [False, True, False]  # the run, its replay, with a cheat
    run, replay, _cheated = ends
    assert run.challenge == replay.challenge == result.run.challenge.name
    assert run.stages == replay.stages
    current = run.current
    assert current is not None
    below = [s for s in run.stages if s.value < current.value]
    assert below  # it finished a level: the stage it started in is done
    assert all(s.state is StageState.DONE for s in below)
    assert all(s.state is StageState.TO_COME for s in run.stages if s.value > current.value)
    # T-755c: no health counter for a challenge with no no-damage rule.
    # Before: assert run.health_lost == 0  # no damage taken, as the referee found
    assert run.health_lost is None
    assert run.shows_health is False
    assert run.lives_lost == 0
    assert run.progress is not None
    shown = view.run_strip
    assert shown.strip == seen.strips[-1] == ends[-1]  # the last counted run, at its end
    assert [state for _, state in shown.chip_texts()] == [s.state for s in run.stages]
    assert shown.route.text() == f"{run.progress}:"
    # T-755c: no health counter shown. Before: ....startswith("Health lost 0")
    assert shown.counters.text().startswith("lives lost 0")
    column = view.layout()
    assert column is not None
    under = column.indexOf(view.run_strip)
    above = column.itemAt(under - 1)
    session = above.layout() if above is not None else None
    assert session is not None
    assert session.indexOf(view.step_label) == 0  # just under the step label


def card_shown(view: LabView, result: Demonstration) -> None:
    """T-616c: the end card for the proven counted run, under the run strip."""
    run = result.run
    assert run is not None
    assert run.proven
    assert result.notebook is not None
    card = view.end_card.card
    assert card is not None
    assert card == end_card(run, result.notebook)
    assert card.title == f"You have mastered {run.challenge.name}"
    assert card.frames == len(run.inputs)  # the counted run's own time, not the cheated one's
    assert card.hits == 0  # it passed without a hit
    assert view.end_card.isVisible()
    column = view.layout()
    assert column is not None
    assert column.indexOf(view.end_card) == column.indexOf(view.run_strip) + 1


def record_on(view: LabView) -> None:
    """T-620b: there is a folder to keep videos in, so the switch can be turned on."""
    assert view.record_box.isEnabled()
    view.record_box.setChecked(True)
    view.now = lambda: STARTED


def rgb(image: QImage, x: int, y: int) -> tuple[int, int, int]:
    colour = image.pixelColor(x, y)
    return colour.red(), colour.green(), colour.blue()


@dataclass
class Pictured:
    """The recorder's latest picture, and the window as it was at that same moment (T-626)."""

    frame: bytes = field(default=b"", repr=False)  # the picture the recorder took
    # The window taken again there and then, made into a frame the same way.
    again: bytes = field(default=b"", repr=False)
    busy: bool = True
    status: str = ""
    card: EndCard | None = None  # the end card showing
    card_at: tuple[int, int, int, int] = (0, 0, 0, 0)  # where in the window: x, y, width, height
    window: tuple[int, int] = (0, 0)
    taken: int = 0
    # T-627: the video's frames when the first picture after the lab finished was taken: those
    # from before the finish. Counted here, not when the test notices the finish, which is later
    # by however long the hand-over took.
    at_finish: int | None = None


def through_the_end_card(qapp: QApplication, view: LabView) -> None:
    """T-627: the lab has finished and the video goes on, through the end card, then ends by
    itself."""
    recorder = view.recorder
    assert recorder is not None
    assert recorder.recording
    assert view.ending.isActive()
    assert view.end_hold_s == END_HOLD_S
    assert view.video_label.text().startswith(RECORDING)
    wait_until(qapp, lambda: view.recorder is None, LONG)
    assert not recorder.recording


def card_place(window: MainWindow) -> tuple[int, int, int, int]:
    card = window.lab_view.end_card
    corner = card.mapTo(window, QPoint(0, 0))
    return corner.x(), corner.y(), card.width(), card.height()


def watch_pictures(monkeypatch: pytest.MonkeyPatch, window: MainWindow) -> Pictured:
    """Note the lab's state each time a recorder takes a picture of the window.

    The window goes on changing after the lab finishes (at its smallest size it grows for the end
    card), so a picture of it taken later is not what the video's last frame has to match.
    """
    seen = Pictured()
    take = ShowRecorder._grab

    def grab(recorder: ShowRecorder) -> bytes:
        view = window.lab_view
        if not view.busy and seen.at_finish is None:
            seen.at_finish = recorder.frames
        seen.frame = take(recorder)
        seen.again = take(recorder)
        seen.busy, seen.status = view.busy, view.status_label.text()
        seen.card = view.end_card.card if view.end_card.isVisible() else None
        seen.card_at = card_place(window)
        seen.window = (window.width(), window.height())
        seen.taken += 1
        return seen.frame

    monkeypatch.setattr(ShowRecorder, "_grab", grab)
    return seen


def video_kept(window: MainWindow, game: PracticeAdapter, folder: Path, seen: Pictured) -> None:
    """T-620b: the whole run as a video in the videos folder, going on through the end card."""
    view = window.lab_view
    videos = sorted((folder / VIDEOS).iterdir())
    assert [v.name for v in videos] == [video_name(game.game_id(), STARTED)]
    assert view.video_label.text() == f"{VIDEO_SAVED}{videos[0]}"
    assert view.recorder is None
    video = read_avi(videos[0])
    assert len(video.frames) > 2 * 10  # many frames, at 10 a second, while the lab played
    # T-627: pictures of the end hold's time were taken after the lab finished, not one repeated.
    assert seen.at_finish is not None
    assert len(video.frames) - seen.at_finish >= int(END_HOLD_S * video.fps) - 1
    assert len(set(video.frames[: seen.at_finish])) > 2  # and the window changing before it
    # The end is the window exactly as it was at the video's last picture (T-626), which the
    # window taken again at that moment matched byte for byte: the lab finished, the end card up.
    assert seen.taken > 2
    assert video.frames[-1] == seen.frame
    assert seen.again == seen.frame
    assert not seen.busy
    assert seen.status == f"Finished: all {len(TITLES)} steps done."
    assert seen.card is not None
    assert seen.card == view.end_card.card
    # T-627: by then the window had made room for the card: it is that size, the card there, now.
    assert seen.window == (window.width(), window.height())
    assert seen.card_at == card_place(window)
    last = QImage.fromData(video.frames[-1])  # Qt's own decoder
    assert (last.width(), last.height()) == (video.width, video.height)
    # The end card is in that frame, where it was in the window (fitted inside the video).
    wide, high = seen.window
    scale = min(video.width / wide, video.height / high)
    left, top = (video.width - wide * scale) / 2, (video.height - high * scale) / 2
    x, y, width, height = seen.card_at
    assert width > wide // 2
    assert height > 30
    found = re.search(r"background: (#[0-9a-f]{6})", END_CARD_STYLE)
    assert found is not None
    card_colour = QColor(found.group(1))
    wanted = (card_colour.red(), card_colour.green(), card_colour.blue())
    for across in (x + 12, x + width - 12):  # inside its border, clear of its centred words
        point = (round(left + across * scale), round(top + (y + height / 2) * scale))
        got = rgb(last, *point)
        assert max(abs(a - b) for a, b in zip(got, wanted, strict=True)) <= 30, (point, got)


def reconnected(
    qapp: QApplication,
    labs: list[Lab],
    folder: Path,
    result: Demonstration,
    before: dict[str, Finding],
) -> None:
    """The next connection to the same game shows what was kept, and the lab updates it."""
    assert result.notebook is not None
    second = Lab(folder)
    labs.append(second)
    second.window.game_view.connect_emulator()
    known = second.window.notebook
    assert known is not None
    assert len(known) == len(result.notebook)
    assert second.window.cheats == (result.cheat,)
    assert len(second.window.runs_view.rows()) == 2
    view = second.window.lab_view
    view.settings = SHORT
    view.run_strip.show_strip(Strip("an old run", None, (), 0, 0, 5))
    view.end_card.show_card(EndCard("an old run", 5, 0))
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    assert view.run_strip.strip is None  # a new start clears the strip
    assert view.run_strip.head.text() == NO_RUN
    assert view.end_card.card is None  # and hides the end card
    assert not view.end_card.isVisible()
    wait_until(qapp, lambda: not view.busy, LONG)
    assert len(list((folder / VIDEOS).iterdir())) == 1  # the switch was off: no new video
    assert view.video_label.text() == ""
    assert second.window.notebook is known  # the same notebook, brought up to date
    newer = second.window.lab_view.result
    assert newer is not None
    assert newer.notebook is not None
    assert all(known.get(f.subject) == f for f in newer.notebook)  # the newer finding stands
    untouched = set(before) - {f.subject for f in newer.notebook}
    assert untouched  # the short run didn't look at everything
    assert all(known.get(subject) == before[subject] for subject in untouched)  # still known


def handed_over(window: MainWindow, result: Demonstration) -> None:
    """What the lab learned is on every tab."""
    # The window's own notebook, kept up as the lab went (T-628f): the same findings.
    assert result.notebook is not None
    assert window.notebook is not None
    assert list(window.notebook) == list(result.notebook)
    assert window.notebook_view.rows()
    assert window.map_view.groups()
    assert window.challenge_builder.options is not None
    assert result.cheat is not None
    assert window.cheats == (result.cheat,)
    assert list(window.cheats_view.switches) == [result.cheat.id]
    assert [row[2] for row in window.runs_view.rows()] == [PROVEN, "Failed"]


def kept(window: MainWindow, result: Demonstration) -> None:
    """With a store, the notebook, the cheat and both counted runs are kept for the game."""
    assert result.notebook is not None
    store = window.store
    assert store is not None
    assert len(Notebook.load(store)) == len(result.notebook)
    assert load_cheats(store) == (result.cheat,)
    assert [r.inputs for r in load_counted_runs(store).values()] == [
        result.run.inputs if result.run else None,
        result.cheated.inputs if result.cheated else None,
    ]


def left_clean(window: MainWindow, game: PracticeAdapter) -> None:
    """Nothing left on, held or watching; the window is back."""
    engine = window.engine
    assert engine is not None
    assert not engine.any_on
    assert game.frame_hooks == ()
    assert game.frame_watcher is None
    assert game._held == ()
    assert not window.cheats_banner.isVisible()
    assert not window.game_view.paused
    assert window.attempt_view.ready_label.text() == NOT_YET + "set a challenge first"


def test_stop_part_way_leaves_nothing_on_and_keeps_only_what_was_learned(
    qapp: QApplication, labs: list[Lab], tmp_path: Path
) -> None:
    lab = Lab(tmp_path)
    labs.append(lab)
    window, game, view = lab.window, lab.game, lab.window.lab_view
    window.game_view.connect_emulator()
    view.record_box.setChecked(True)
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    view.start()
    wait_until(qapp, lambda: view.frames > 200, LONG)
    view.stop()
    assert view.status_label.text() == "Stopping at the next frame."
    wait_until(qapp, lambda: not view.busy, LONG)
    assert view.status_label.text() == STOPPED_TEXT
    assert view.result is None
    assert game.frame_hooks == ()  # no cheat on
    assert game._held == ()  # no button held
    assert game.frame_watcher is None
    # T-628f: what the lab had recorded by then is kept and shown (tests/gui/test_keeping.py
    # checks it finding by finding); no cheat and no run, which come with a result.
    store = window.store
    assert store is not None
    assert list(Notebook.load(store)) == list(window.notebook or ())
    assert load_cheats(store) == ()
    assert load_counted_runs(store) == {}
    assert view.start_button.isEnabled()  # and it can start again
    (video,) = (tmp_path / VIDEOS).iterdir()  # T-620b: stopping the lab stopped the video
    assert view.video_label.text() == f"{VIDEO_SAVED}{video}"
    frames = read_avi(video).frames
    assert len(frames) >= 1
    assert len(set(frames[-3:])) > 1 or len(frames) < 3  # nothing held after a stop


def test_closing_the_window_while_the_lab_plays_finishes_the_video(
    qapp: QApplication, labs: list[Lab], tmp_path: Path
) -> None:
    """T-627: a video is only readable once finished; closing the window finishes it."""
    lab = Lab(tmp_path)
    labs.append(lab)
    window, view = lab.window, lab.window.lab_view
    window.game_view.connect_emulator()
    view.record_box.setChecked(True)
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    recorder = view.recorder
    assert recorder is not None
    wait_until(qapp, lambda: view.frames > 200 and recorder.frames >= 2, LONG)
    window.close()
    assert view.recorder is None
    assert not recorder.recording
    (video,) = (tmp_path / VIDEOS).iterdir()
    assert len(read_avi(video).frames) >= 2
    assert view.video_label.text() == f"{VIDEO_SAVED}{video}"


def test_without_a_folder_nothing_is_kept(qapp: QApplication, labs: list[Lab]) -> None:
    lab = Lab(None)
    labs.append(lab)
    lab.window.game_view.connect_emulator()
    assert lab.window.store is None
    record = lab.window.lab_view.record_box
    assert not record.isEnabled()  # T-620b: nowhere to keep a video
    assert record.toolTip() == NO_VIDEOS_FOLDER
    lab.window.lab_view.settings = SHORT
    lab.run(qapp)
    result = lab.window.lab_view.result
    assert result is not None
    assert result.notebook is not None
    assert lab.window.notebook is not None
    assert list(lab.window.notebook) == list(result.notebook)
    assert lab.window.runs_view.message.text().startswith("Runs are kept once")
    assert lab.window.lab_view.recorder is None
    assert lab.window.lab_view.video_label.text() == ""
    # However far it got, the summary names the first step that wasn't done, in its colour.
    assert lab.window.lab_view.status_label.text() == summary(result)
    for step in result.steps:
        item = lab.window.lab_view.steps.item(step.number - 1)
        assert item is not None
        assert item.foreground().color() == QColor(STEP_COLOURS[step.outcome])


def test_one_lab_job_at_a_time(qapp: QApplication) -> None:
    worker = LabWorker()
    view = LabView(worker)
    assert view.ready_label.text() == NOT_YET + "connect to the emulator first"
    game = PracticeAdapter(13)
    game.connect()
    view.set_ready(game)
    assert view.start_button.isEnabled()
    held = gated(at_step=1)
    held.arm()
    other = LabJob()  # an attempt or a replay, holding the emulator
    worker.start(other, held, lambda _watch, _say: held.advance_frames(1))
    assert held.held_up.wait(WAIT_S)
    assert not view.start_button.isEnabled()
    assert not view.start()
    held.go.set()
    wait_until(qapp, lambda: not worker.busy)
    assert view.start_button.isEnabled()
    view.set_ready(None, NEED_CONNECTION)
    assert not view.start_button.isEnabled()
    assert view.ready_label.text() == NOT_YET + NEED_CONNECTION


def test_a_store_that_cant_be_read_is_said_and_the_window_carries_on(
    qapp: QApplication, labs: list[Lab], tmp_path: Path
) -> None:
    game = PracticeAdapter(13)
    game.connect()
    with GameStore(tmp_path, game.game_id()) as store:
        store.put("finding", "broken", {"subject": "broken"})
    game.disconnect()
    lab = Lab(tmp_path)
    labs.append(lab)
    lab.window.game_view.connect_emulator()
    assert (
        lab.window.statusBar()
        .currentMessage()
        .startswith("What was kept for this game can't be read: ")
    )
    assert lab.window.notebook is None
    assert lab.window.lab_view.start_button.isEnabled()


def test_the_summary_names_the_first_step_not_done() -> None:

    done = DemoStep(1, TITLES[0], StepOutcome.DONE, ())
    stuck = DemoStep(2, TITLES[1], StepOutcome.NOT_DONE, ("lives: not found",))
    skipped = DemoStep(3, TITLES[2], StepOutcome.SKIPPED, ())
    assert summary(Demonstration((done, stuck, skipped))) == (
        f"Finished: step 2 ({TITLES[1]}) wasn't done."
    )
    assert summary(Demonstration((done,))) == "Finished."


def test_invalid_input_refused(qapp: QApplication) -> None:
    for kwargs in (
        {"screen": "label"},
        {"on_result": "call me"},
        {"on_findings": "call me"},
        {"kept": "the notebook"},
        {"settings": "short"},
    ):
        with pytest.raises(InvalidValueError):
            LabView(**kwargs)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        LabView("worker")  # type: ignore[arg-type]
    view = LabView()
    with pytest.raises(InvalidValueError):
        view.set_ready("game")  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        view.set_ready(None, "")
    assert not view.start()
    view.stop()  # nothing running: nothing happens
    assert view.status_label.text() == ""
    with pytest.raises(InvalidValueError):
        MainWindow(store_folder="notebooks")  # type: ignore[arg-type]


# --- T-702: the status label says what the lab is doing right now -----------------------------

DOING = ("step 2 of 7: learning what each button does", "step 2 of 7: testing limits with cheats")


@pytest.mark.parametrize("ending", ["finished", "stopped", "failed"])
def test_the_status_label_shows_what_the_lab_is_doing_until_the_job_ends(
    qapp: QApplication, ending: str
) -> None:
    """T9 (AC 7): the newest ``now`` text while the job runs; its usual text once it ended."""
    worker = ByHand()
    view = LabView(worker, clock=Clock())
    game = PracticeAdapter(3)
    game.connect()
    view.set_ready(game)
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    job = view.running
    assert job is not None
    assert view.status_label.text() == WORKING_TEXT
    job.line.emit(f"1. {TITLES[0]}: done")
    for text in DOING:
        job.now.emit(text)
        assert view.status_label.text() == text  # the newest
    assert view.step_label.text() == step_label(1)  # the step label is unchanged by it
    done = DemoStep(1, TITLES[0], StepOutcome.DONE, ())
    stuck = DemoStep(2, TITLES[1], StepOutcome.NOT_DONE, ("lives: not found",))
    result = Demonstration((done, stuck))
    if ending == "finished":
        worker.end()
        job.finished.emit(result)
        assert view.status_label.text() == summary(result)
    elif ending == "stopped":
        view.stop()  # Stop pressed while the job runs: it says it is stopping, as before
        assert view.status_label.text() == STOPPING_TEXT
        job.now.emit(DOING[0])  # what was under way as it stopped changes nothing
        assert view.status_label.text() == STOPPING_TEXT
        worker.end()
        job.stopped.emit()
        assert view.status_label.text() == STOPPED_TEXT
        assert view.step_label.text() == stopped_label(1)
    else:
        worker.end()
        job.failed.emit("GoblinError: the link was lost")
        assert view.status_label.text() == "The lab couldn't go on: GoblinError: the link was lost"
    job.now.emit(DOING[1])  # one that comes after the end is not shown
    assert view.status_label.text() != DOING[1]


def test_the_demonstration_tells_the_status_label_what_it_is_doing(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T9 (AC 7), on the real worker: the demonstration's own texts reach the status label."""
    view = LabView(LabWorker(), settings=SHORT)
    game = PracticeAdapter(13)
    game.connect()
    view.set_ready(game)
    shown: list[tuple[str, str]] = []  # each text heard, and the status label just after
    heard = view._on_now

    def on_now(text: str) -> None:
        heard(text)
        shown.append((text, view.status_label.text()))

    monkeypatch.setattr(view, "_on_now", on_now)  # connected to the job when it starts
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    wait_until(qapp, lambda: not view.busy, LONG)
    assert view.result is not None
    assert shown[0][0] == NOW_CONNECTING
    assert len(shown) > len(TITLES)
    assert all(text == status for text, status in shown)
    assert view.status_label.text() == summary(view.result)


def test_f1_t734_the_status_label_shows_the_practice_as_it_goes(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T-734 F1: step 3's practice tells the status label each attempt, then scouting goes on."""
    view = LabView(LabWorker(), settings=SHORT)
    game = PracticeAdapter(13)
    game.connect()
    view.set_ready(game)
    shown: list[tuple[str, str]] = []
    heard = view._on_now

    def on_now(text: str) -> None:
        heard(text)
        shown.append((text, view.status_label.text()))

    monkeypatch.setattr(view, "_on_now", on_now)
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    wait_until(qapp, lambda: not view.busy, LONG)
    assert all(text == status for text, status in shown)  # each one shown as it was said
    said = [text for text, _ in shown]
    first = said.index("step 3 of 7: practising with the network")
    assert said[first + 1] == (
        "step 3 of 7: practising with the network: practice: starting a new network (no network "
        "is kept for this game yet)"
    )
    # Updated on purpose by T-743 (the progress line says the game part too; old: "attempt
    # score S (best S, last 10 average S)").
    attempts = re.compile(
        r"^step 3 of 7: practising with the network: practice attempt (\d+): attempt score "
        r"-?\d+\.\d\d, game part -?\d+\.\d\d \(best game part -?\d+\.\d\d, last 10 average "
        r"-?\d+\.\d\d\)$"
    )
    told = [attempts.match(text) for text in said[first + 2 :]]
    count = next(k for k, m in enumerate(told) if m is None)
    assert count >= 1
    assert [int(m[1]) for m in told[:count] if m] == list(range(1, count + 1))
    assert said[first + 2 + count] == "step 3 of 7: scouting further with a cheat"


def test_f2_t734_the_window_keeps_the_network_and_the_next_run_carries_on(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T-734 F2 (plan change of 6 December): the window hands the lab the game's store, so a
    second run loads the network the first one kept and its training carries on."""
    game = PracticeAdapter(13)
    window = MainWindow(adapter_factory=lambda: game, store_folder=tmp_path, demo_settings=SHORT)
    try:
        window.game_view.connect_emulator()
        store = window.store
        assert store is not None
        view = window.lab_view
        said: list[str] = []
        heard = view._on_now

        def on_now(text: str) -> None:
            heard(text)
            said.append(text)

        monkeypatch.setattr(view, "_on_now", on_now)
        assert not store.network_path.exists()
        new = (
            "step 3 of 7: practising with the network: practice: starting a new network (no "
            "network is kept for this game yet)"
        )
        steps = []
        for run in (1, 2):
            said.clear()
            bring_to_play(view.adapter)  # T-751b: the test stands in for the user
            assert view.start()
            wait_until(qapp, lambda: not view.busy, LONG)
            assert view.result is not None
            assert "step 3 of 7: practising with the network" in said
            assert (new in said) is (run == 1)  # the second run starts from the kept one
            kept = store.load_network()
            assert kept is not None
            steps.append(Network.from_bytes(kept).adam.t)
        assert steps[0] > 0
        assert steps[1] > steps[0]  # Adam's steps went on counting from the kept network
        assert sorted(p.name for p in tmp_path.iterdir() if p.suffix == ".npz") == [
            store.network_path.name
        ]
    finally:
        window.close()


# --- T-703: the rules panel says whether the challenge is being played, and what its marks mean -

# Written out here, not taken from the view: a swapped or reworded text is caught.
NOT_PLAYED_YET_TEXT = (
    "Not being played yet: the lab is still learning the game. This is the challenge it will try."
)
BEING_PLAYED_TEXT = "Being played now, with no cheats."
PLAYED_TEXT = "Played. The verdict is in the steps."
STOPPED_WHILE_PLAYED_TEXT = "Stopped while it was being played: there is no verdict."
NOT_PLAYED_TEXT = "Not played: the lab stopped before the challenge. The steps say why."


def by_hand(qapp: QApplication) -> tuple[LabView, ByHand]:
    """A lab view whose job is played by hand, on the practice game, not started yet."""
    worker = ByHand()
    view = LabView(worker, clock=Clock())
    game = PracticeAdapter(3)
    game.connect()
    view.set_ready(game)
    return view, worker


def finish_steps(view: LabView, count: int) -> None:
    """The job says ``count`` more steps are done, as the demonstration does after each."""
    job = view.running
    assert job is not None
    for n in range(view.steps.count() + 1, view.steps.count() + count + 1):
        job.line.emit(f"{n}. {TITLES[n - 1]}: done")


def phase(view: LabView) -> str:
    shown = view.findChild(QLabel, "labRulesPhase")
    assert shown is view.rules_phase
    return shown.text()


def test_the_phase_texts_are_the_planned_ones() -> None:
    assert NOT_PLAYED_YET == NOT_PLAYED_YET_TEXT
    assert BEING_PLAYED == BEING_PLAYED_TEXT
    assert PLAYED == PLAYED_TEXT
    assert STOPPED_WHILE_PLAYED == STOPPED_WHILE_PLAYED_TEXT
    assert len({NOT_PLAYED_YET, BEING_PLAYED, PLAYED, STOPPED_WHILE_PLAYED}) == 4


def test_the_rules_panel_says_whether_the_challenge_is_being_played(qapp: QApplication) -> None:
    """T1 (AC 1): before a start, and with 0, 1, 3, 4, 5 and 7 steps finished."""
    view, worker = by_hand(qapp)
    assert phase(view) == NOT_PLAYED_YET_TEXT  # before the lab starts
    assert view.rules_phase.parent() is view.rules_panel  # under the title, in the panel
    assert view.rules_phase.wordWrap()
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    assert phase(view) == NOT_PLAYED_YET_TEXT  # 0 finished: step 1 under way
    expected = {
        1: NOT_PLAYED_YET_TEXT,
        3: NOT_PLAYED_YET_TEXT,  # step 4, cheats off, under way: still not played
        4: BEING_PLAYED_TEXT,  # step 5, the counted run, under way
        5: PLAYED_TEXT,
        7: PLAYED_TEXT,
    }
    for finished, text in expected.items():
        finish_steps(view, finished - view.steps.count())
        assert view.steps.count() == finished
        assert phase(view) == text, finished
    for finished in range(len(TITLES) + 1):  # every count, the pure function too
        want = (
            NOT_PLAYED_YET_TEXT
            if finished < 4
            else BEING_PLAYED_TEXT
            if finished == 4
            else PLAYED_TEXT
        )
        assert rules_phase(finished) == want
    worker.end()
    view.running.finished.emit(Demonstration(()))  # type: ignore[union-attr]
    assert phase(view) == NOT_PLAYED_TEXT  # T-703b: a result with no step 5 was not played
    assert view.start()  # a new start says it again from the beginning
    assert phase(view) == NOT_PLAYED_YET_TEXT


@pytest.mark.parametrize("finished", [0, 2, 4])
def test_after_a_finish_the_challenge_has_been_played(qapp: QApplication, finished: int) -> None:
    """T1 (AC 1): a job that finished goes by its result, however many steps it said. T-703b:
    a result with fewer than five steps never played the challenge."""
    view, worker = by_hand(qapp)
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    finish_steps(view, finished)
    done = DemoStep(1, TITLES[0], StepOutcome.DONE, ())
    worker.end()
    view.running.finished.emit(Demonstration((done,)))  # type: ignore[union-attr]
    assert phase(view) == NOT_PLAYED_TEXT


@pytest.mark.parametrize(
    ("ending", "finished", "text"),
    [
        ("stopped", 2, NOT_PLAYED_YET_TEXT),
        ("failed", 2, NOT_PLAYED_YET_TEXT),
        ("stopped", 4, STOPPED_WHILE_PLAYED_TEXT),
        ("failed", 4, STOPPED_WHILE_PLAYED_TEXT),
        ("stopped", 5, PLAYED_TEXT),
        ("failed", 5, PLAYED_TEXT),
    ],
)
def test_after_a_stop_or_a_failure_the_phase_says_how_far_it_got(
    qapp: QApplication, ending: str, finished: int, text: str
) -> None:
    """T1 (AC 1): stopped or failed at 2 steps finished, at 4 (step 5 under way), and at 5."""
    view, worker = by_hand(qapp)
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    finish_steps(view, finished)
    job = view.running
    assert job is not None
    if ending == "stopped":
        view.stop()
        worker.end()
        job.stopped.emit()
    else:
        worker.end()
        job.failed.emit("GoblinError: the link was lost")
    assert phase(view) == text
    assert rules_phase(finished, ended=True) == text


def test_rules_phase_refuses_a_count_that_isnt_one() -> None:
    for wrong in (-1, 1.5, "4", True, None):
        with pytest.raises(InvalidValueError):
            rules_phase(wrong)  # type: ignore[arg-type]


def lines_shown(view: LabView) -> list[tuple[str, str, QColor]]:
    shown = []
    for i in range(view.rules.count()):
        item = view.rules.item(i)
        assert item is not None
        shown.append((item.text(), item.toolTip(), item.foreground().color()))
    return shown


def test_each_rule_line_says_whether_the_lab_can_judge_it(qapp: QApplication) -> None:
    """T2 (AC 2): a notebook that lets the lab judge some parts and not others."""
    view, _ = by_hand(qapp)
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    job = view.running
    assert job is not None
    lines = rule_lines(CHALLENGE, Notebook(GameId("TEST", "crc32", "07030001")))
    assert [line.met for line in lines] == [False, False, True]  # some yes, some not yet
    job.rules.emit(lines)
    green = QColor(MET_COLOUR)
    shown = lines_shown(view)
    assert [text for text, _, _ in shown] == [
        "\u25cb Finish a level: the lab can't judge this yet",
        "\u25cb No lives lost: the lab can't judge this yet",
        "\u2713 No cheats: the lab can judge this",
    ]
    assert [tip for _, tip, _ in shown] == [line.reason for line in lines]  # the reason, as before
    assert all(tip for _, tip, _ in shown)
    assert [colour == green for _, _, colour in shown] == [False, False, True]
    for (text, _, _), line in zip(shown, lines, strict=True):
        assert text.startswith(f"{TICKED} " if line.met else f"{NOT_YET_TICKED} ")  # its mark


def test_the_key_says_what_the_marks_mean(qapp: QApplication) -> None:
    """T3 (AC 3): the key under the list, with the same marks as the lines."""
    view, _ = by_hand(qapp)
    key = view.findChild(QLabel, "labRulesKey")
    assert key is view.rules_key
    assert key.text() == RULES_KEY
    assert key.text() == "\u2713 the lab can judge this   \u25cb it can't yet (hover for why)"
    assert TICKED in key.text()
    assert NOT_YET_TICKED in key.text()
    panel = view.rules_panel.layout()
    assert panel is not None
    order = [panel.itemAt(i).widget() for i in range(panel.count())]  # type: ignore[union-attr]
    assert order == [view.rules_title, view.rules_phase, view.rules, view.rules_key]
    assert isinstance(order[2], QListWidget)  # the key is under the list


# --- T-703b: "played" only when the challenge was played -------------------------------------


def outcomes_said(view: LabView, outcomes: list[StepOutcome]) -> list[str]:
    """The job says one step per outcome, as the demonstration does, and gives the phase
    label after each. Steps after a step that wasn't done are skipped with a reason line."""
    job = view.running
    assert job is not None
    shown = []
    for outcome in outcomes:
        n = view.steps.count() + 1
        why = ("step 2 wasn't done",) if outcome is StepOutcome.SKIPPED else ()
        job.line.emit(DemoStep(n, TITLES[n - 1], outcome, why).text())
        shown.append(phase(view))
    return shown


# What the still game of the demonstration tests says: step 2 not done, the rest skipped.
STUCK_AT_2 = [StepOutcome.DONE, StepOutcome.NOT_DONE] + [StepOutcome.SKIPPED] * 5


def stuck_result() -> Demonstration:
    return Demonstration(
        tuple(DemoStep(n, TITLES[n - 1], outcome, ()) for n, outcome in enumerate(STUCK_AT_2, 1))
    )


def test_the_not_played_text_is_the_planned_one() -> None:
    assert NOT_PLAYED == NOT_PLAYED_TEXT
    assert NOT_PLAYED not in {NOT_PLAYED_YET, BEING_PLAYED, PLAYED, STOPPED_WHILE_PLAYED}


@pytest.mark.parametrize("ended", [False, True])
@pytest.mark.parametrize("finished", [0, 3, 4, 5, 7])
def test_rules_phase_says_not_played_when_step_5_was_skipped(finished: int, ended: bool) -> None:
    """T1 (AC 1): with ``skipped`` NOT_PLAYED from 4 steps finished, ended or not; T-703's
    texts below 4 and whenever ``skipped`` is False."""
    if finished < 4:
        before = NOT_PLAYED_YET_TEXT
    elif finished == 4:
        before = STOPPED_WHILE_PLAYED_TEXT if ended else BEING_PLAYED_TEXT
    else:
        before = PLAYED_TEXT
    assert rules_phase(finished, ended=ended) == before  # T-703, unchanged
    assert rules_phase(finished, ended=ended, skipped=False) == before
    want = NOT_PLAYED_TEXT if finished >= 4 else NOT_PLAYED_YET_TEXT
    assert rules_phase(finished, ended=ended, skipped=True) == want


def test_rules_phase_refuses_a_count_that_isnt_one_when_skipped() -> None:
    for wrong in (-1, 1.5, "4", True, None):
        with pytest.raises(InvalidValueError):
            rules_phase(wrong, skipped=True)  # type: ignore[arg-type]


@pytest.mark.parametrize("ending", ["finished", "finished without a result", "stopped", "failed"])
@pytest.mark.parametrize("said", [5, 6, 7])
def test_a_skipped_step_5_says_not_played_from_that_text_on(
    qapp: QApplication, ending: str, said: int
) -> None:
    """T2 (AC 2): the texts one by one with step 5 skipped: the label after each, then after
    a finish, a stop or a failure with 5, 6 or 7 said."""
    view, worker = by_hand(qapp)
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    shown = outcomes_said(view, STUCK_AT_2[:said])
    assert (
        shown
        == [
            NOT_PLAYED_YET_TEXT,
            NOT_PLAYED_YET_TEXT,
            NOT_PLAYED_YET_TEXT,
            BEING_PLAYED_TEXT,  # 4 said: step 5 may still be played; it hasn't been said yet
            NOT_PLAYED_TEXT,  # step 5 said as skipped
            NOT_PLAYED_TEXT,
            NOT_PLAYED_TEXT,
        ][:said]
    )
    job = view.running
    assert job is not None
    if ending == "finished":
        worker.end()
        job.finished.emit(stuck_result())
    elif ending == "finished without a result":
        worker.end()
        job.finished.emit(None)
    elif ending == "stopped":
        view.stop()
        assert phase(view) == NOT_PLAYED_TEXT  # stopping changes nothing yet
        worker.end()
        job.stopped.emit()
    else:
        worker.end()
        job.failed.emit("GoblinError: the link was lost")
    assert phase(view) == NOT_PLAYED_TEXT


@pytest.mark.parametrize("fifth", [StepOutcome.DONE, StepOutcome.NOT_DONE])
def test_a_step_5_that_was_played_still_says_played(qapp: QApplication, fifth: StepOutcome) -> None:
    """T2 (AC 1, 2): step 4 skipped but step 5 played, done or not, is played; only step 5's
    own first line counts, not the word "skipped" in a line under it."""
    view, worker = by_hand(qapp)
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    job = view.running
    assert job is not None
    outcomes = [StepOutcome.DONE] * 3 + [StepOutcome.SKIPPED]
    assert outcomes_said(view, outcomes) == [NOT_PLAYED_YET_TEXT] * 3 + [BEING_PLAYED_TEXT]
    job.line.emit(DemoStep(5, TITLES[4], fifth, ("a try was skipped",)).text())
    assert phase(view) == PLAYED_TEXT
    assert outcomes_said(view, [StepOutcome.DONE] * 2) == [PLAYED_TEXT] * 2
    worker.end()
    job.stopped.emit()
    assert phase(view) == PLAYED_TEXT


@pytest.mark.parametrize("fifth", list(StepOutcome))
def test_a_finish_goes_by_the_results_own_fifth_step(
    qapp: QApplication, fifth: StepOutcome
) -> None:
    """T3 (AC 3), by hand: the result's own step 5 decides at the finish, whatever was said."""
    for said_fifth in (StepOutcome.DONE, StepOutcome.SKIPPED):
        view, worker = by_hand(qapp)
        bring_to_play(view.adapter)  # T-751b: the test stands in for the user
        assert view.start()
        outcomes_said(view, [StepOutcome.DONE] * 4 + [said_fifth])
        result = Demonstration(
            tuple(
                DemoStep(n, TITLES[n - 1], fifth if n == 5 else StepOutcome.DONE, ())
                for n in range(1, len(TITLES) + 1)
            )
        )
        worker.end()
        view.running.finished.emit(result)  # type: ignore[union-attr]
        want = NOT_PLAYED_TEXT if fifth is StepOutcome.SKIPPED else PLAYED_TEXT
        assert phase(view) == want, (fifth, said_fifth)


class Still(EmulatorAdapter):
    """The still game of the demonstration tests: nothing ever happens, there is nothing to
    name, so step 2 is not done and step 5 is skipped."""

    def __init__(self) -> None:
        super().__init__()
        self.frame = 0
        self.states: dict[str, int] = {}
        self.made = 0

    def _do_connect(self) -> Capabilities:
        return Capabilities(frozenset(Capability), (MemoryRegion("RAM", 16, True),), (Button("A"),))

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GameId("TEST", "crc32", "703b0000")

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        self.frame += count

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return bytes(length)

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        pass

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes(3))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        pass

    def _do_save_state(self) -> StateHandle:
        self.made += 1
        handle = StateHandle(f"s{self.made}")
        self.states[handle.id] = self.frame
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        self.frame = self.states[handle.id]

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]

    def _do_power_on(self) -> None:
        self.frame = 0


def run_on(
    qapp: QApplication, game: EmulatorAdapter, settings: DemoSettings | None = SHORT
) -> LabView:
    """The demonstration on ``game``, through the real worker, to its end."""
    view = LabView(LabWorker(), settings=settings, clock=Clock())
    game.connect()
    view.set_ready(game)
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    wait_until(qapp, lambda: not view.busy, LONG)
    return view


def test_the_still_game_through_the_worker_ends_not_played(qapp: QApplication) -> None:
    """T3 (AC 3): step 2 not done, step 5 skipped: the label at the end says not played."""
    view = run_on(qapp, Still())
    result = view.result
    assert result is not None
    assert [s.outcome for s in result.steps] == STUCK_AT_2
    assert view.step_texts() == tuple(s.text() for s in result.steps)  # all seven said
    assert phase(view) == NOT_PLAYED_TEXT


def test_the_practice_game_through_the_worker_ends_played(qapp: QApplication) -> None:
    """T3 (AC 3): step 5 played, done or not: the label at the end says played."""
    view = run_on(qapp, PracticeAdapter(13), settings=None)  # its own settings: it gets there
    result = view.result
    assert result is not None
    assert len(result.steps) == len(TITLES)
    assert result.steps[4].outcome is not StepOutcome.SKIPPED
    assert phase(view) == PLAYED_TEXT


@pytest.mark.parametrize("ending", ["finished", "stopped", "failed"])
def test_the_next_job_starts_again_after_a_skipped_one(qapp: QApplication, ending: str) -> None:
    """T4 (AC 4): after a job that skipped step 5, the next starts with the first text and
    goes by its own steps."""
    view, worker = by_hand(qapp)
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    outcomes_said(view, STUCK_AT_2)
    job = view.running
    assert job is not None
    worker.end()
    if ending == "finished":
        job.finished.emit(stuck_result())
    elif ending == "stopped":
        job.stopped.emit()
    else:
        job.failed.emit("GoblinError: the link was lost")
    assert phase(view) == NOT_PLAYED_TEXT
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    assert phase(view) == NOT_PLAYED_YET_TEXT  # the first text again
    assert (
        outcomes_said(view, [StepOutcome.DONE] * 7)
        == [NOT_PLAYED_YET_TEXT] * 3 + [BEING_PLAYED_TEXT] + [PLAYED_TEXT] * 3
    )
    worker.end()
    view.running.stopped.emit()  # type: ignore[union-attr]
    assert phase(view) == PLAYED_TEXT
