"""T-767: the learn-then-play window: the approved mock-up's words, and every button wired
to the session behind it (a stand-in here)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QFrame,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QWidget,
)

from ai_goblin_gamer.adapters import ScreenImage
from ai_goblin_gamer.adapters.card_meter import CardLoad
from ai_goblin_gamer.storage.learning import CurvePoint
from ai_goblin_gamer.ui.learn_session import Fact, RunRow, SessionView
from ai_goblin_gamer.ui.learn_window import CurveView, LearnWindow, frames_text, time_text

EMPTY = SessionView(
    game="",
    status="Choose a game to begin.",
    busy=False,
    can_take_over=False,
    has_start=False,
    can_learn=False,
    learning=False,
    paused=False,
    can_play=False,
    playing=False,
    mode="pc",
    copies=0,
    seconds=0.0,
    frames=0,
    headline=("", "Nothing yet"),
    curve=(),
    facts=(),
    runs=(),
    disk="Disk used: 0 MB of 5 GB · old runs are deleted automatically",
    picture=None,
)
OPEN = replace(EMPTY, game="TEST game 763a0001", can_take_over=True, status="Take over.")
READY = replace(OPEN, has_start=True, can_learn=True, can_play=True)
LEARNING = replace(
    READY,
    learning=True,
    copies=2,
    seconds=51600.0,
    frames=31_000_000,
    headline=("Clears level one in", "7 of 10 tries"),
    curve=(CurvePoint(1000, 60.0, 5.0, 0.0), CurvePoint(2000, 120.0, 9.0, 0.7)),
    facts=(Fact("Lives", "lives, at 0x0020 in the game's memory", "From a value map"),),
    runs=(RunRow("000007", "Run 7: got 120, lost a life"), RunRow("000006", "Run 6: got 80")),
    picture=ScreenImage(2, 1, bytes([255, 0, 0, 0, 255, 0])),
    status="2 hidden copies of the game are practising.",
)


class Session:
    def __init__(self) -> None:
        self.now = EMPTY
        self.calls: list[tuple[object, ...]] = []
        self.card_shares = {"pc": 50, "away": 100}

    def view(self) -> SessionView:
        return self.now

    def __getattr__(self, name: str) -> object:
        def call(*args: object) -> None:
            self.calls.append((name, *args))

        return call


@pytest.fixture
def session() -> Session:
    return Session()


@pytest.fixture
def window(qapp: QApplication, session: Session, tmp_path: Path) -> Iterator[LearnWindow]:
    made = LearnWindow(
        session,  # type: ignore[arg-type]
        choose_file=lambda: tmp_path / "game.nes",
        choose_folder=lambda: tmp_path / "mine",
    )
    made.show()
    yield made
    # was: the window was left open. Its timer went on ticking through every later test, and
    # on a busy Windows runner a later timing test (the old window's) then ran late.
    made.close()
    made.deleteLater()
    qapp.processEvents()


def show(window: LearnWindow, session: Session, view: SessionView) -> None:
    session.now = view
    window.refresh()


def button(window: LearnWindow, name: str) -> QAbstractButton:
    found = window.findChild(QAbstractButton, name)
    assert found is not None, name
    return found


def label(window: LearnWindow, name: str) -> QLabel:
    found = window.findChild(QLabel, name)
    assert found is not None, name
    return found


def words_on(page: QWidget) -> set[str]:
    labels = {label.text() for label in page.findChildren(QLabel)}
    return labels | {b.text() for b in page.findChildren(QAbstractButton)}


def words(window: LearnWindow) -> set[str]:
    return words_on(window)


def test_the_window_carries_the_mock_ups_words(window: LearnWindow, session: Session) -> None:
    show(window, session, LEARNING)
    shown = words(window)
    for text in (
        "AI Goblin Gamer",
        "Choose game",
        "1 · START POINT",
        "Take over from here",
        # was: "Saved. The lab starts every try from this moment." (untrue since T-775; the
        # user, 20 December 2026); a longer note wrapped and made the controls scroll on Windows
        "Saved. Play and counted tries start here.",
        "2 · LEARN",
        "Learning…",
        "Pause",
        "I'm at the PC",
        "I'm away",
        "3 · PLAY",
        "Play its best run",  # was: "Play what it has learnt" (the user, T-796)
        # was: "Plays live in EmuHawk at normal speed. Works any time, even mid-learning." as
        # a line of its own; from T-772 it is the Play button's tooltip (see below).
        "SO FAR",
        "How far it gets",
        "What it knows",
        "Last 100 runs",  # was: "Last 5 runs" (the user asked for 100, 20 December 2026)
        "Showing the practice copy that is furthest along",
    ):
        assert text in shown, text
    assert window.windowTitle() == "AI Goblin Gamer"


def test_with_no_game_only_choose_game_can_be_pressed(
    window: LearnWindow, session: Session
) -> None:
    show(window, session, EMPTY)
    assert button(window, "choose").isEnabled()
    for name in ("take_over", "learn", "pause", "play"):
        assert not button(window, name).isEnabled(), name
    assert label(window, "status").text() == "Choose a game to begin."
    assert label(window, "game").text() == "No game chosen"


def test_choose_game_asks_for_a_file_and_opens_it(
    window: LearnWindow, session: Session, tmp_path: Path
) -> None:
    button(window, "choose").click()
    assert session.calls == [("choose_game", tmp_path / "game.nes")]


def test_a_cancelled_file_dialog_opens_nothing(qapp: QApplication, session: Session) -> None:
    window = LearnWindow(session, choose_file=lambda: None, choose_folder=lambda: None)  # type: ignore[arg-type]
    button(window, "choose").click()
    assert session.calls == []


def test_the_game_is_not_opened_if_emuhawk_is_not_found(
    qapp: QApplication, session: Session, tmp_path: Path
) -> None:
    window = LearnWindow(
        session,  # type: ignore[arg-type]
        choose_file=lambda: tmp_path / "game.nes",
        choose_folder=lambda: None,
        before_open=lambda: False,
    )
    button(window, "choose").click()
    assert session.calls == []


def test_while_emuhawk_is_starting_choose_game_waits(window: LearnWindow, session: Session) -> None:
    show(window, session, replace(EMPTY, busy=True, status="Starting EmuHawk with the game…"))
    assert not button(window, "choose").isEnabled()


def test_take_over_is_pressed_once_the_game_is_open(window: LearnWindow, session: Session) -> None:
    show(window, session, OPEN)
    assert label(window, "game").text() == "TEST game 763a0001"
    assert not label(window, "start_saved").isVisible()
    button(window, "take_over").click()
    assert session.calls == [("take_over",)]
    show(window, session, READY)
    assert label(window, "start_saved").isVisible()


def test_learn_then_pause_then_learn_again(window: LearnWindow, session: Session) -> None:
    show(window, session, READY)
    learn, pause = button(window, "learn"), button(window, "pause")
    assert (learn.text(), learn.isEnabled(), pause.isEnabled()) == ("Learn", True, False)
    learn.click()
    assert session.calls == [("learn",)]
    show(window, session, LEARNING)
    assert (learn.text(), learn.isEnabled(), pause.isEnabled()) == ("Learning…", False, True)
    pause.click()
    assert session.calls[-1] == ("pause",)
    show(window, session, replace(LEARNING, paused=True))
    assert (learn.text(), learn.isEnabled(), pause.isEnabled()) == ("Learn", True, False)
    learn.click()
    assert session.calls[-1] == ("resume",)


def test_the_two_ways_of_working(window: LearnWindow, session: Session) -> None:
    show(window, session, READY)
    at_pc, away = button(window, "mode_pc"), button(window, "mode_away")
    assert (at_pc.isChecked(), away.isChecked()) == (True, False)
    away.click()
    assert session.calls == [("set_mode", "away")]
    show(window, session, replace(READY, mode="away"))
    assert (at_pc.isChecked(), away.isChecked()) == (False, True)
    assert "Full speed" in label(window, "mode_note").text()
    at_pc.click()
    assert session.calls[-1] == ("set_mode", "pc")
    show(window, session, READY)
    assert "Gentle mode" in label(window, "mode_note").text()


def test_play_becomes_stop_while_it_plays(window: LearnWindow, session: Session) -> None:
    show(window, session, replace(OPEN, has_start=True, can_learn=True))
    play = button(window, "play")
    assert not play.isEnabled()  # nothing learnt yet
    show(window, session, READY)
    assert (play.text(), play.isEnabled()) == ("Play its best run", True)
    play.click()
    assert session.calls == [("play",)]
    show(window, session, replace(READY, playing=True, can_play=False))
    assert (play.text(), play.isEnabled()) == ("Stop", True)
    play.click()
    assert session.calls[-1] == ("stop_play",)


def test_so_far_shows_the_time_the_frames_and_how_well_it_does(
    window: LearnWindow, session: Session
) -> None:
    show(window, session, LEARNING)
    # was: "14 h 20 min" and "31 million frames practised". T-787: the time it has played
    # comes first, then how long the learning took.
    assert label(window, "time").text() == "5 days 23 h"
    assert label(window, "frames").text() == "of play, practised in 14 h 20 min"
    assert label(window, "headline_lead").text() == "Clears level one in"
    assert label(window, "headline").text() == "7 of 10 tries"
    assert label(window, "status").text() == LEARNING.status
    assert label(window, "disk").text() == LEARNING.disk


def test_the_curve_draws_the_points_it_is_given(window: LearnWindow, session: Session) -> None:
    show(window, session, LEARNING)
    assert window.curve.points == LEARNING.curve
    assert not window.curve.grab().isNull()
    show(window, session, EMPTY)
    assert window.curve.points == ()
    assert not window.curve.grab().isNull()


def test_the_picture_shows_the_copy_at_work(window: LearnWindow, session: Session) -> None:
    show(window, session, EMPTY)
    assert window.picture.pixmap().isNull()
    show(window, session, LEARNING)
    assert not window.picture.pixmap().isNull()


def test_what_it_knows_lists_each_fact_with_where_it_came_from(
    window: LearnWindow, session: Session
) -> None:
    show(window, session, LEARNING)
    assert window.pages.currentIndex() == 0
    button(window, "knows").click()
    assert window.pages.currentIndex() == 1
    shown = words(window)
    assert {"Lives", "lives, at 0x0020 in the game's memory", "From a value map"} <= shown
    # was: the runs were on this page too. The user, 22 December 2026: "i click What i know and
    # Last 100 runs and it takes me to the same page, please split" (T-795)
    page = window.pages.currentWidget()
    assert page is not None
    assert "What it knows about this game" in words_on(page)
    assert not [text for text in words_on(page) if "run" in text.lower()]
    button(window, "back").click()
    assert window.pages.currentIndex() == 0


def test_the_last_runs_have_a_page_of_their_own(window: LearnWindow, session: Session) -> None:
    show(window, session, replace(LEARNING, best="Its best run got 240, cleared 2 levels."))
    button(window, "runs").click()
    page = window.pages.currentWidget()
    assert page is not None
    assert page is not window.pages.widget(1)
    shown = words_on(page)
    assert {
        "Its last 100 runs",
        "Its best run got 240, cleared 2 levels.",
        "Watch it play live",  # was: "Try a new run"
        "Live, it makes its moves up as it goes, and mostly gets less far.",
        "Run 7: got 120, lost a life",
        # was: "Only the newest 5 are kept. ..."
        "Only the newest 100 are kept. Keep copies one to a folder that is never cleaned.",
    } <= shown
    assert "Lives" not in shown
    back = page.findChild(QAbstractButton, "runs_back")
    assert back is not None
    back.click()
    assert window.pages.currentIndex() == 0


def test_with_no_runs_the_page_names_the_button_that_makes_them(
    window: LearnWindow, session: Session
) -> None:
    show(window, session, replace(LEARNING, runs=()))
    button(window, "runs").click()
    page = window.pages.currentWidget()
    assert page is not None
    # was: "No runs yet. Press Play to make some.", though Play shows the best run and makes none
    assert "No runs yet. Watch it play live to make some." in words_on(page)


def test_the_best_and_the_cleanest_run_can_be_saved_as_movies(
    qapp: QApplication, session: Session, tmp_path: Path
) -> None:
    """T-858: the user, 2 January 2027: "Is there a way i can get/export the best run to rename
    and playback in emuhawk at a later date?\""""
    asked: list[str] = []
    answers = [None, tmp_path / "mine.bk2", tmp_path / "clean.bk2"]

    def choose(name: str) -> Path | None:
        asked.append(name)
        return answers.pop(0)

    window = LearnWindow(
        session,  # type: ignore[arg-type]
        choose_file=lambda: None,
        choose_folder=lambda: None,
        choose_movie=choose,
    )
    session.movie_name = lambda which: f"a game - {which} run.bk2"  # type: ignore[attr-defined]
    window.show()
    show(window, session, READY)
    button(window, "runs").click()
    assert not button(window, "best_movie").isEnabled()  # there is none yet
    assert not button(window, "cleanest_movie").isVisible()
    now = replace(READY, best="Its best run got 240.", clean="Cleanest run: first floor")
    show(window, session, now)
    assert button(window, "cleanest_movie").isVisible()
    assert label(window, "cleanest").text() == "Cleanest run: first floor"
    for name in ("best_movie", "best_movie", "cleanest_movie"):
        button(window, name).click()
    assert asked == [f"a game - {which} run.bk2" for which in ("best", "best", "cleanest")]
    assert session.calls == [  # nothing where the user cancelled
        ("save_movie", "best", tmp_path / "mine.bk2"),
        ("save_movie", "cleanest", tmp_path / "clean.bk2"),
    ]
    show(window, session, replace(now, status="Saved as mine.bk2."))
    assert label(window, "runs_status").text() == "Saved as mine.bk2."
    assert label(window, "runs_status").isVisible()
    window.close()
    window.deleteLater()
    qapp.processEvents()


def test_try_a_new_run_becomes_stop_while_it_plays(window: LearnWindow, session: Session) -> None:
    show(window, session, OPEN)
    fresh = button(window, "try_new")
    assert not fresh.isEnabled()  # nothing learnt yet
    show(window, session, READY)
    assert (fresh.text(), fresh.isEnabled()) == ("Watch it play live", True)  # was: "Try a new run"
    fresh.click()
    assert session.calls == [("try_new",)]
    show(window, session, replace(READY, playing=True, can_play=False))
    assert (fresh.text(), fresh.isEnabled()) == ("Stop", True)
    fresh.click()
    assert session.calls[-1] == ("stop_play",)


def test_the_last_runs_can_be_watched_and_kept(
    window: LearnWindow, session: Session, tmp_path: Path
) -> None:
    show(window, session, LEARNING)
    button(window, "runs").click()
    assert window.pages.currentIndex() == 2  # was: 1, the page of what it knows (T-795)
    assert {"Run 7: got 120, lost a life", "Run 6: got 80"} <= words(window)
    button(window, "watch_000007").click()
    assert session.calls == [("watch", "000007")]
    button(window, "keep_000006").click()
    assert session.calls[-1] == ("keep", "000006", tmp_path / "mine")
    show(window, session, replace(LEARNING, runs=LEARNING.runs[:1]))
    assert window.findChild(QPushButton, "watch_000006") is None


def test_a_run_cannot_be_watched_while_it_plays(window: LearnWindow, session: Session) -> None:
    show(window, session, replace(LEARNING, playing=True))
    assert not button(window, "watch_000007").isEnabled()
    assert button(window, "keep_000007").isEnabled()


def test_closing_the_window_closes_the_session(window: LearnWindow, session: Session) -> None:
    window.close()
    assert ("close",) in session.calls


def test_the_window_refreshes_by_itself(
    qapp: QApplication, session: Session, tmp_path: Path
) -> None:
    from qt_wait import wait_until  # noqa: PLC0415

    window = LearnWindow(session, choose_file=lambda: None, choose_folder=lambda: None, poll_ms=10)  # type: ignore[arg-type]
    window.show()
    session.now = OPEN
    wait_until(qapp, lambda: label(window, "game").text() == OPEN.game)
    window.close()


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (0, "0 min"),
        (59, "0 min"),
        (60, "1 min"),
        (3599, "59 min"),
        (3600, "1 h 0 min"),
        (51600, "14 h 20 min"),
        (86399, "23 h 59 min"),
        (86400, "1 day 0 h"),  # T-787: a day or more in days and hours
        (59782, "16 h 36 min"),
        (2 * 86400 + 5 * 3600 + 59 * 60, "2 days 5 h"),
    ],
)
def test_time_in_words(seconds: float, text: str) -> None:
    assert time_text(seconds) == text


@pytest.mark.parametrize(
    ("frames", "text"),
    [
        # was: "N frames", "N thousand frames", "N million frames practised". T-787, the user
        # (21 December 2026): "rather then showing the Frames it has practiced could it show
        # how much time/days it's practiced for in total?" Play time at 60 frames a second.
        (0, "0 min"),
        (3599, "0 min"),
        (3600, "1 min"),
        (216_000, "1 h 0 min"),
        (5_184_000, "1 day 0 h"),
        (31_040_000, "5 days 23 h"),
        (54_234_112, "10 days 11 h"),
    ],
)
def test_frames_in_words(frames: int, text: str) -> None:
    assert frames_text(frames) == text


# --- a window that fits where the user wants it (T-771, user request) -----------------------


def test_the_window_can_be_made_small(window: LearnWindow, qapp: QApplication) -> None:
    window.resize(420, 300)
    qapp.processEvents()
    assert (window.width(), window.height()) == (420, 300)


def test_a_big_picture_does_not_stop_the_window_shrinking(
    window: LearnWindow, session: Session, qapp: QApplication
) -> None:
    window.resize(1400, 900)
    qapp.processEvents()
    show(window, session, replace(LEARNING, picture=ScreenImage(4, 2, bytes(24))))
    qapp.processEvents()
    window.resize(420, 300)
    qapp.processEvents()
    assert (window.width(), window.height()) == (420, 300)


def test_the_picture_and_the_controls_share_a_divider_that_can_be_dragged(
    window: LearnWindow, qapp: QApplication
) -> None:
    divider = window.findChild(QSplitter, "divider")
    assert divider is not None
    assert divider.count() == 2
    assert not divider.childrenCollapsible()
    window.resize(1000, 600)
    qapp.processEvents()
    divider.setSizes([300, 700])
    qapp.processEvents()
    left, right = divider.sizes()
    assert right > left
    side = window.findChild(QScrollArea, "side")
    assert side is not None  # the controls scroll when the window is short
    assert side.widgetResizable()


def test_the_window_remembers_its_size_and_divider(
    qapp: QApplication, session: Session, tmp_path: Path
) -> None:
    file = tmp_path / "learn_window.json"

    def make() -> LearnWindow:
        made = LearnWindow(
            session,  # type: ignore[arg-type]
            choose_file=lambda: None,
            choose_folder=lambda: None,
            layout_file=file,
        )
        made.show()
        qapp.processEvents()
        return made

    first = make()
    first.resize(900, 520)
    qapp.processEvents()
    divider = first.findChild(QSplitter, "divider")
    assert divider is not None
    divider.setSizes([500, 400])
    qapp.processEvents()
    kept = divider.sizes()
    first.close()
    second = make()
    assert (second.width(), second.height()) == (900, 520)
    again = second.findChild(QSplitter, "divider")
    assert again is not None
    assert again.sizes() == kept
    second.close()


def test_a_layout_file_that_cannot_be_read_is_ignored(
    qapp: QApplication, session: Session, tmp_path: Path
) -> None:
    file = tmp_path / "learn_window.json"
    file.write_text("{not json", encoding="utf-8")
    made = LearnWindow(
        session,  # type: ignore[arg-type]
        choose_file=lambda: None,
        choose_folder=lambda: None,
        layout_file=file,
    )
    made.show()
    made.close()
    assert json.loads(file.read_text(encoding="utf-8"))["size"] == [made.width(), made.height()]


# --- sections that pack down (T-772, user request) ------------------------------------------


def test_the_controls_fit_a_modest_window_without_scrolling(
    window: LearnWindow, session: Session, qapp: QApplication
) -> None:
    """The user: "currently the sections are huge with loads of space"."""
    show(window, session, LEARNING)
    window.resize(900, 560)
    qapp.processEvents()
    side = window.findChild(QScrollArea, "side")
    assert side is not None
    assert not side.verticalScrollBar().isVisible()
    play = window.findChild(QPushButton, "play")
    assert play is not None
    assert play.toolTip() == (
        # was: "Plays live in EmuHawk at normal speed. Works any time, even mid-learning."
        "Shows the furthest run it has made from your starting point, in EmuHawk at normal "
        "speed. Works any time, even mid-learning."
    )


def test_in_a_tall_window_only_the_chart_takes_the_spare_room(
    window: LearnWindow, session: Session, qapp: QApplication
) -> None:
    show(window, session, LEARNING)
    window.resize(1000, 1000)
    qapp.processEvents()
    panels = [p for p in window.findChildren(QFrame, "panel") if p.isVisibleTo(window)]
    chart = next(p for p in panels if p.findChild(CurveView) is not None)
    for panel in panels:
        if panel is not chart:
            assert panel.height() <= panel.sizeHint().height() + 2, panel.height()
    assert chart.height() > 300


def _middle_colour(widget: QAbstractButton) -> tuple[int, int, int]:
    """The colour of a button's background, just inside its top left corner."""
    picture = widget.grab().toImage()
    colour = picture.pixelColor(4, picture.height() // 2)
    return colour.red(), colour.green(), colour.blue()


def _colours(widget: QAbstractButton) -> tuple[str, str]:
    """A button's edge colour and its background colour, as drawn."""
    picture = widget.grab().toImage()
    middle = picture.height() // 2
    return picture.pixelColor(0, middle).name(), picture.pixelColor(4, middle).name()


def test_learn_goes_green_once_pressed_like_the_way_of_working_buttons(
    window: LearnWindow, session: Session
) -> None:
    """The user (19 December 2026): "the learn button is almost impossible to see" and "make
    the learn button the same as the I'm at my PC button so once i click it it goes green"."""
    window.resize(900, 560)
    ready = READY
    show(window, session, ready)
    learn = button(window, "learn")
    chosen = next(
        b for b in (button(window, "mode_pc"), button(window, "mode_away")) if b.isChecked()
    )
    other = next(
        b for b in (button(window, "mode_pc"), button(window, "mode_away")) if not b.isChecked()
    )
    assert learn.isEnabled()
    assert not learn.isChecked()
    assert _colours(learn) == _colours(other)  # an ordinary button, filled in, not blank
    assert _colours(learn)[1] != "#1b2027"  # was: the panel's colour showed through every button

    show(window, session, LEARNING)
    assert learn.isChecked()
    assert _colours(learn) == _colours(chosen)  # green edge, like the chosen way of working
    assert _colours(learn)[0] == "#8fe3a2"

    show(window, session, ready)
    assert not learn.isChecked()


# --- T-853: the graphics card, and T-852: the cleanest run ----------------------------------------

CARD = replace(LEARNING, card=CardLoad(63, 71), card_share=80, card_used=True)


def part(window: LearnWindow, kind: type[QWidget], name: str) -> QWidget:
    found = window.findChild(kind, name)
    assert found is not None, name
    return found


def test_the_window_shows_how_busy_the_card_is(window: LearnWindow, session: Session) -> None:
    show(window, session, CARD)
    assert part(window, QWidget, "card_part").isVisible()
    assert label(window, "card_busy_text").text() == "GPU now: 63% busy, 71 °C"
    bar = part(window, QProgressBar, "card_busy")
    assert isinstance(bar, QProgressBar)
    assert bar.value() == 63
    show(window, session, replace(CARD, card=CardLoad(5, None)))
    assert label(window, "card_busy_text").text() == "GPU now: 5% busy"
    show(window, session, replace(CARD, card=None))  # it helps, but does not say how busy it is
    assert not bar.isVisible()
    assert part(window, QWidget, "card_part").isVisible()


def test_without_a_card_there_is_no_slider(window: LearnWindow, session: Session) -> None:
    show(window, session, LEARNING)
    assert not part(window, QWidget, "card_part").isVisible()


def test_the_slider_sets_how_much_of_the_card_is_used(
    window: LearnWindow, session: Session
) -> None:
    show(window, session, CARD)
    slider = part(window, QSlider, "card_share")
    assert isinstance(slider, QSlider)
    assert (slider.value(), slider.minimum(), slider.maximum()) == (80, 10, 100)
    assert session.calls == []  # to show it is not to set it
    slider.setValue(43)
    assert session.calls == [("set_card_share", 45)]
    assert label(window, "card_share_text").text() == "GPU the search may use: 45%"
    slider.setSliderDown(True)  # the user is at it: what the session says meanwhile waits
    window.refresh()
    assert slider.value() == 43
    slider.setSliderDown(False)
    window.refresh()
    assert slider.value() == 80


def test_the_share_of_the_card_is_kept_for_the_next_time(
    qapp: QApplication, session: Session, tmp_path: Path
) -> None:
    file = tmp_path / "learn_window.json"

    def opened_and_closed() -> None:
        made = LearnWindow(
            session,  # type: ignore[arg-type]
            choose_file=lambda: None,
            choose_folder=lambda: None,
            layout_file=file,
        )
        made.show()
        made.close()

    opened_and_closed()  # a file from before there was a slider says nothing of it
    session.card_shares = {"pc": 30, "away": 90}
    opened_and_closed()
    session.calls.clear()
    opened_and_closed()
    asked = [call for call in session.calls if call[0] == "set_card_share"]
    assert asked == [("set_card_share", 30, "pc"), ("set_card_share", 90, "away")]


def test_the_cleanest_run_has_a_button_once_there_is_one(
    window: LearnWindow, session: Session
) -> None:
    show(window, session, LEARNING)
    made = button(window, "play_clean")
    assert not made.isVisible()
    assert not label(window, "clean").isVisible()
    text = "Cleanest run: first 3 floors with no hits"
    show(window, session, replace(LEARNING, clean=text))
    assert made.isVisible()
    assert label(window, "clean").text() == text
    made.click()
    assert session.calls == [("play_clean",)]
    show(window, session, replace(LEARNING, clean=text, playing=True))
    assert not made.isEnabled()


def test_the_mouse_wheel_scrolls_past_the_slider(
    window: LearnWindow, session: Session, qapp: QApplication
) -> None:
    show(window, session, CARD)
    slider = part(window, QSlider, "card_share")
    assert isinstance(slider, QSlider)
    at = QPointF(slider.rect().center())
    wheel = QWheelEvent(
        at, slider.mapToGlobal(at), QPoint(), QPoint(0, -120), Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False,
    )  # fmt: skip
    qapp.sendEvent(slider, wheel)
    assert slider.value() == 80
    assert session.calls == []
