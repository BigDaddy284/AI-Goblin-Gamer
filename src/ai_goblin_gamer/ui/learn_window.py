"""The learn-then-play window (T-767), as in the mock-up the user approved on 19 December 2026:
one screen with the three steps (start point, learn, play), the picture, how far the lab has
got, and a second page with what it knows and the last runs.

The window holds no state of its own: a few times a second it asks the session for its view
and shows it, and each button calls one method of the session.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QCloseEvent,
    QColor,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
    QPolygonF,
    QShowEvent,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ai_goblin_gamer.core import GoblinError
from ai_goblin_gamer.storage.learning import RUNS_KEPT, CurvePoint
from ai_goblin_gamer.ui.game_view import to_qimage
from ai_goblin_gamer.ui.learn_session import CARD_LEAST, LearnSession, SessionView

__all__ = ["CurveView", "LearnWindow", "frames_text", "time_text"]

TITLE = "AI Goblin Gamer"
PLAY = "Play its best run"  # was "Play what it has learnt": a fresh try, often worse (T-796)
PLAY_CLEAN = "Play its cleanest run"
TRY_NEW = "Watch it play live"
MOVIE = "Save as movie"
CARD_STEP = 5  # percent, from one place of the slider to the next
SMALLEST = (400, 280)  # the window can be made this small; the controls then scroll
SIDE_WIDTH, SIDE_NARROWEST = 360, 220
LAYOUT_FILE = "learn_window.json"
BACK, PANEL, EDGE, LINE = "#12151A", "#1B2027", "#262B33", "#3A414C"
TEXT, MUTED, GREEN, AMBER = "#E8ECF1", "#AEB6C2", "#8FE3A2", "#F2B45A"
GREEN_DIM = "#1F4A2C"  # the main button while it cannot be pressed: still green
MODE_NOTES = {
    "pc": "Gentle mode: video stays smooth, learning is slower.",
    "away": "Full speed: uses most of the PC, learning is fastest.",
}
STYLE = f"""
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 0; }}
QScrollBar::handle:vertical {{ background: #3a4150; border-radius: 4px; min-height: 24px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QSplitter::handle {{ background: transparent; width: 8px; }}
QWidget {{ background: {BACK}; color: {TEXT}; font-size: 12px; }}
QFrame#panel {{ background: {PANEL}; border: 1px solid {EDGE}; border-radius: 8px; }}
QFrame#panel QLabel, QFrame#panel QWidget {{ background: {PANEL}; }}
/* each button rule below is repeated for inside a panel, or the line above blanks the button */
QLabel#title {{ font-size: 15px; font-weight: 600; }}
QLabel[role="heading"] {{ color: {MUTED}; font-size: 10px; font-weight: 600; }}
QLabel[role="note"], QLabel#game, QLabel#disk, QLabel#caption {{ color: {MUTED}; }}
QLabel[role="source"] {{ color: {GREEN}; font-size: 11px; }}
QLabel#time, QLabel#headline {{ font-size: 16px; font-weight: 600; }}
QLabel#status {{ color: {TEXT}; }}
QLabel#picture {{ background: #000000; border: 1px solid {EDGE}; border-radius: 10px; }}
QProgressBar {{ background: {EDGE}; border: none; border-radius: 3px; }}
QProgressBar::chunk {{ background: {GREEN}; border-radius: 3px; }}
QSlider::groove:horizontal {{ background: {LINE}; height: 4px; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {GREEN}; height: 4px; border-radius: 2px; }}
QSlider::handle:horizontal {{
  background: {TEXT}; width: 12px; height: 12px; margin: -4px 0; border-radius: 6px;
}}
QPushButton, QFrame#panel QPushButton {{
  background: {EDGE}; border: 1px solid {LINE}; border-radius: 6px; padding: 4px 10px;
  min-height: 16px;
}}
QPushButton:hover, QFrame#panel QPushButton:hover {{ border-color: {MUTED}; }}
QPushButton:disabled, QFrame#panel QPushButton:disabled {{ color: #6B7380; border-color: {EDGE}; }}
QPushButton[role="main"], QFrame#panel QPushButton[role="main"] {{
  background: {GREEN}; color: {BACK}; font-weight: 700; font-size: 14px;
  border: 1px solid {GREEN}; min-height: 24px;
}}
QPushButton[role="main"]:hover,
QFrame#panel QPushButton[role="main"]:hover {{
  background: #A6EDB6; border-color: #A6EDB6;
}}
QPushButton[role="main"]:disabled,
QFrame#panel QPushButton[role="main"]:disabled {{
  background: {GREEN_DIM}; color: {GREEN}; border-color: {GREEN};
}}
QPushButton:checked,
QFrame#panel QPushButton:checked,
QPushButton:checked:disabled,
QFrame#panel QPushButton:checked:disabled {{
  background: {LINE}; border-color: {GREEN}; color: {GREEN};
}}
"""


FRAMES_A_SECOND = 60  # how frames practised are told as time played


def time_text(seconds: float) -> str:
    """Minutes; hours and minutes; or, from a day, days and hours (T-787)."""
    minutes = int(seconds // 60)
    if minutes < 60:
        return f"{minutes} min"
    if minutes < 24 * 60:
        return f"{minutes // 60} h {minutes % 60} min"
    days = minutes // (24 * 60)
    return f"{days} day{'' if days == 1 else 's'} {minutes % (24 * 60) // 60} h"


def frames_text(frames: int) -> str:
    """The frames practised, as the time they would take to play (T-787, the user's ask:
    frames meant little to them)."""
    return time_text(frames / FRAMES_A_SECOND)


def _label(text: str, name: str = "", role: str = "") -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    if name:
        label.setObjectName(name)
    if role:
        label.setProperty("role", role)
    return label


def _button(text: str, name: str, role: str = "") -> QPushButton:
    made = QPushButton(text)
    made.setObjectName(name)
    if role:
        made.setProperty("role", role)
    return made


def _panel(*parts: QWidget | QLayout) -> QFrame:
    frame = QFrame()
    frame.setObjectName("panel")
    box = QVBoxLayout(frame)
    box.setContentsMargins(10, 5, 10, 5)
    box.setSpacing(3)
    for part in parts:
        if isinstance(part, QLayout):
            box.addLayout(part)
        else:
            box.addWidget(part)
    return frame


class _Share(QSlider):
    """A slider that the mouse wheel passes over: who scrolls the controls sets nothing."""

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802 - Qt's name
        event.ignore()


class CurveView(QWidget):
    """How far the lab gets, over the frames it has practised."""

    def __init__(self) -> None:
        super().__init__()
        self.points: tuple[CurvePoint, ...] = ()
        self.setMinimumHeight(40)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def show_points(self, points: tuple[CurvePoint, ...]) -> None:
        if points != self.points:
            self.points = points
            self.update()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 - Qt's name
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        area = QRectF(self.rect()).adjusted(6, 6, -6, -6)
        painter.setPen(QPen(QColor(LINE), 1))
        painter.drawLine(area.bottomLeft(), area.bottomRight())
        points = self.points
        if len(points) < 2:
            painter.setPen(QColor(MUTED))
            painter.drawText(area, Qt.AlignmentFlag.AlignCenter, "The line appears as it learns")
            return
        last = max(points[-1].frames, 1)
        low = min(p.progress for p in points)
        span = max(max(p.progress for p in points) - low, 1e-9)
        line = QPolygonF(
            [
                QPointF(
                    area.left() + area.width() * p.frames / last,
                    area.bottom() - area.height() * (p.progress - low) / span,
                )
                for p in points
            ]
        )
        painter.setPen(QPen(QColor(GREEN), 2))
        painter.drawPolyline(line)


class LearnWindow(QMainWindow):
    def __init__(
        self,
        session: LearnSession,
        *,
        choose_file: Callable[[], Path | None],
        choose_folder: Callable[[], Path | None],
        choose_movie: Callable[[str], Path | None] = lambda name: None,
        before_open: Callable[[], bool] = lambda: True,
        poll_ms: int = 500,
        layout_file: Path | None = None,
    ) -> None:
        super().__init__()
        self._layout_file = layout_file
        self._kept_sizes: list[int] | None = None
        self._session = session
        self._choose_file, self._choose_folder, self._before_open = (
            choose_file,
            choose_folder,
            before_open,
        )
        self._choose_movie = choose_movie
        self._view: SessionView | None = None
        self._listed: tuple[object, ...] = ()
        self.setWindowTitle(TITLE)
        self.setStyleSheet(STYLE)
        self.resize(1040, 680)

        self.pages = QStackedWidget()
        self.pages.addWidget(self._main_page())
        self.pages.addWidget(self._knows_page())
        self.pages.addWidget(self._runs_page())
        self.setCentralWidget(self.pages)
        self.setMinimumSize(*SMALLEST)
        self._restore_layout()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self.refresh)
        self._timer.start(poll_ms)
        self.refresh()

    # --- building -----------------------------------------------------------------------------

    def _main_page(self) -> QWidget:
        self._game = _label("No game chosen", "game")
        self._choose = _button("Choose game", "choose")
        self._choose.clicked.connect(self._on_choose)
        top = QHBoxLayout()
        top.addWidget(_label(TITLE, "title"))
        top.addWidget(self._game, 1)
        top.addWidget(self._choose)

        self.picture = QLabel()
        self.picture.setObjectName("picture")
        self.picture.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # The picture takes what room there is and never asks for any: the picture drawn in
        # it must not stop the window being made smaller.
        self.picture.setMinimumSize(64, 48)
        self.picture.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.picture.setPixmap(QPixmap())
        self._status = _label("", "status")
        left = QVBoxLayout()
        left.addWidget(self.picture, 1)
        left.addWidget(_label("Showing the practice copy that is furthest along", "caption"))
        left.addWidget(self._status)

        steps = self._steps()
        so_far, curve, more = self._so_far()
        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(4)
        for part in (*steps, so_far):
            part.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
            right.addWidget(part)
        right.addWidget(curve, 1)
        right.addLayout(more)
        right.addWidget(self._disk)
        self.divider = self._divided(left, right)
        page = QWidget()
        whole = QVBoxLayout(page)
        whole.setContentsMargins(10, 8, 10, 8)
        whole.setSpacing(6)
        whole.addLayout(top)
        whole.addWidget(self.divider, 1)
        return page

    def _divided(self, left: QLayout, right: QLayout) -> QSplitter:
        """The picture's side and the controls' side, with a divider to drag between them."""
        controls = QWidget()
        controls.setLayout(right)
        side = QScrollArea()  # the controls scroll when the window is too short for them
        side.setObjectName("side")
        side.setWidgetResizable(True)
        side.setFrameShape(QFrame.Shape.NoFrame)
        side.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        side.setWidget(controls)
        side.setMinimumWidth(SIDE_NARROWEST)
        shown = QWidget()
        shown.setLayout(left)

        divider = QSplitter(Qt.Orientation.Horizontal)
        divider.setObjectName("divider")
        divider.addWidget(shown)
        divider.addWidget(side)
        divider.setChildrenCollapsible(False)
        divider.setStretchFactor(0, 1)
        divider.setStretchFactor(1, 0)
        divider.setSizes([1040 - SIDE_WIDTH, SIDE_WIDTH])
        return divider

    # --- the window's size and divider, kept between runs -------------------------------------

    def _restore_layout(self) -> None:
        file = self._layout_file
        if file is None or not file.is_file():
            return
        try:
            kept = json.loads(file.read_text(encoding="utf-8"))
            width, height = (int(n) for n in kept["size"])
            sizes = [int(n) for n in kept["divider"]]
        except (OSError, ValueError, TypeError, KeyError):
            return  # a file that can't be read is written afresh at the close
        self.resize(max(width, SMALLEST[0]), max(height, SMALLEST[1]))
        self._restore_shares(kept.get("gpu"))
        if len(sizes) == self.divider.count() and all(n > 0 for n in sizes):
            self._kept_sizes = sizes

    def _restore_shares(self, kept: object) -> None:
        for mode, percent in kept.items() if isinstance(kept, dict) else ():
            with contextlib.suppress(GoblinError):  # one that can't be is as if not set
                self._session.set_card_share(percent, mode)

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 - Qt's name
        super().showEvent(event)
        if self._kept_sizes is not None:  # a divider takes its sizes once it is laid out
            self.divider.setSizes(self._kept_sizes)
            self._kept_sizes = None

    def _save_layout(self) -> None:
        if self._layout_file is None:
            return
        kept = {
            "size": [self.width(), self.height()],
            "divider": self.divider.sizes(),
            "gpu": self._session.card_shares,
        }
        with contextlib.suppress(OSError):
            self._layout_file.parent.mkdir(parents=True, exist_ok=True)
            self._layout_file.write_text(json.dumps(kept), encoding="utf-8")

    def _steps(self) -> tuple[QFrame, QFrame, QFrame]:
        self._take_over = _button("Take over from here", "take_over")
        self._take_over.clicked.connect(self._session.take_over)
        self._saved = _label("Saved. Play and counted tries start here.", "start_saved", "note")
        step1 = _panel(_label("1 · START POINT", role="heading"), self._take_over, self._saved)

        self._learn = _button("Learn", "learn")
        self._learn.setCheckable(True)  # green while it learns, like the way of working
        self._learn.clicked.connect(self._on_learn)
        self._pause = _button("Pause", "pause")
        self._pause.clicked.connect(self._session.pause)
        learn_row = QHBoxLayout()
        learn_row.addWidget(self._learn, 1)
        learn_row.addWidget(self._pause)
        self._modes = {
            "pc": _button("I'm at the PC", "mode_pc"),
            "away": _button("I'm away", "mode_away"),
        }
        mode_row = QHBoxLayout()
        for mode, made in self._modes.items():
            made.setCheckable(True)
            made.clicked.connect(lambda _checked=False, m=mode: self._session.set_mode(m))
            mode_row.addWidget(made)
        self._mode_note = _label("", "mode_note", "note")
        step2 = _panel(
            _label("2 · LEARN", role="heading"), learn_row, mode_row, self._mode_note, self._card()
        )

        self._play = _button(PLAY, "play")
        self._play.clicked.connect(self._on_play)
        play_note = (
            "Shows the furthest run it has made from your starting point, in EmuHawk at normal "
            "speed. Works any time, even mid-learning."
        )
        self._play.setToolTip(play_note)
        self._play_clean = _button(PLAY_CLEAN, "play_clean")
        self._play_clean.setToolTip("Shows the run that got through the most floors with no hits.")
        self._play_clean.clicked.connect(self._on_play_clean)
        step3 = _panel(_label("3 · PLAY", role="heading"), self._play, self._play_clean)
        return step1, step2, step3

    def _card(self) -> QWidget:
        """How much of the graphics card the app may use, and how busy it is now (T-853)."""
        self._share = _Share(Qt.Orientation.Horizontal)
        self._share.setObjectName("card_share")
        self._share.setRange(CARD_LEAST, 100)
        self._share.setSingleStep(CARD_STEP)
        self._share.setPageStep(CARD_STEP)
        self._share.setToolTip(
            "How much of the graphics card's time the search may take. Each of the two ways of "
            "working has its own. Lower it if videos or games stutter."
        )
        self._share.valueChanged.connect(self._on_share)
        self._share_text = _label("", "card_share_text", "note")
        self._busy_bar = QProgressBar()
        self._busy_bar.setObjectName("card_busy")
        self._busy_bar.setRange(0, 100)
        self._busy_bar.setTextVisible(False)
        self._busy_bar.setFixedHeight(6)
        self._busy_text = _label("", "card_busy_text", "note")
        self._card_part = QWidget()
        self._card_part.setObjectName("card_part")
        box = QVBoxLayout(self._card_part)
        box.setContentsMargins(0, 2, 0, 0)
        box.setSpacing(3)
        for part in (self._share_text, self._share, self._busy_text, self._busy_bar):
            box.addWidget(part)
        return self._card_part

    def _so_far(self) -> tuple[QFrame, QFrame, QHBoxLayout]:
        self._time = _label("0 min", "time")
        self._frames = _label("", "frames", "note")
        self._lead = _label("", "headline_lead", "note")
        self._headline = _label("", "headline")
        practised = QHBoxLayout()  # "10 days 11 h" of play, and the learning time, on one line
        practised.addWidget(self._time)
        practised.addWidget(self._frames, 1)
        got = QHBoxLayout()
        got.addWidget(self._lead)
        got.addWidget(self._headline, 1)
        for label in (self._time, self._lead):
            label.setWordWrap(False)
        self._clean = _label("", "clean", "note")
        so_far = _panel(_label("SO FAR", role="heading"), practised, got, self._clean)

        self.curve = CurveView()
        curve = _panel(_label("How far it gets", role="heading"), self.curve)

        knows = _button("What it knows", "knows")
        runs = _button(f"Last {RUNS_KEPT} runs", "runs")
        for page, made in ((1, knows), (2, runs)):  # was: both to page 1 (T-795)
            made.clicked.connect(lambda _checked=False, p=page: self.pages.setCurrentIndex(p))
        more = QHBoxLayout()
        more.addWidget(knows)
        more.addWidget(runs)
        self._disk = _label("", "disk")
        return so_far, curve, more

    def _knows_page(self) -> QWidget:
        self._facts = QVBoxLayout()
        page, self._knows_game = self._page("What it knows about this game", "back", self._facts)
        return page

    def _runs_page(self) -> QWidget:
        self._best = _label("", "best")
        self._try_new = _button(TRY_NEW, "try_new")
        self._try_new.setToolTip(
            "Plays live in EmuHawk from what it has learnt so far. Each try is a fresh one: it "
            "may get further than its best run, or not so far."
        )
        self._try_new.clicked.connect(self._on_try_new)
        self._best_movie = self._movie_button("best")
        first = QHBoxLayout()
        first.addWidget(self._best, 1)
        first.addWidget(self._best_movie)
        self._cleanest = _label("", "cleanest")
        self._clean_movie = self._movie_button("cleanest")
        second = QHBoxLayout()
        second.addWidget(self._cleanest, 1)
        second.addWidget(self._clean_movie)
        self._clean_row = _panel(second)
        live = QHBoxLayout()
        live.addWidget(
            _label("Live, it makes its moves up as it goes, and mostly gets less far."), 1
        )
        live.addWidget(self._try_new)
        self._said = _label("", "runs_status", role="note")
        self._runs = QVBoxLayout()
        kept = (
            f"Only the newest {RUNS_KEPT} are kept. "
            "Keep copies one to a folder that is never cleaned."
        )
        page, self._runs_game = self._page(
            f"Its last {RUNS_KEPT} runs",
            "runs_back",
            _panel(first),
            self._clean_row,
            _panel(live),
            self._said,
            self._runs,
            kept,
        )
        return page

    def _movie_button(self, which: str) -> QPushButton:
        made = _button(MOVIE, f"{which}_movie")
        made.setToolTip(
            "Saves this run as a movie file (.bk2) that EmuHawk plays by itself, without this "
            "app. It needs the same game file."
        )
        made.clicked.connect(lambda: self._on_movie(which))
        return made

    def _page(
        self, title: str, back_name: str, *parts: QVBoxLayout | QWidget | str
    ) -> tuple[QWidget, QLabel]:
        """A page behind the main one: Back, its title, the game (the label given back too),
        and ``parts`` in a column that scrolls."""
        back = _button("Back", back_name)
        back.clicked.connect(lambda: self.pages.setCurrentIndex(0))
        game = _label("", role="note")
        top = QHBoxLayout()
        top.addWidget(back)
        top.addWidget(_label(title, "title"), 1)
        top.addWidget(game)

        lists = QWidget()
        column = QVBoxLayout(lists)
        for part in parts:
            if isinstance(part, QVBoxLayout):
                column.addLayout(part)
            else:
                column.addWidget(_label(part, role="note") if isinstance(part, str) else part)
        column.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(lists)

        page = QWidget()
        whole = QVBoxLayout(page)
        whole.setContentsMargins(16, 14, 16, 14)
        whole.addLayout(top)
        whole.addWidget(scroll, 1)
        return page, game

    # --- the buttons --------------------------------------------------------------------------

    def _on_choose(self) -> None:
        if not self._before_open():
            return
        path = self._choose_file()
        if path is not None:
            self._session.choose_game(path)
            self.refresh()

    def _on_learn(self) -> None:
        if self._view is not None and self._view.paused:
            self._session.resume()
        else:
            self._session.learn()
        self.refresh()

    def _on_play(self) -> None:
        self._play_or_stop(self._session.play)

    def _on_play_clean(self) -> None:
        self._play_or_stop(self._session.play_clean)

    def _on_share(self, percent: int) -> None:
        whole = round(percent / CARD_STEP) * CARD_STEP  # a drag stops at any place
        self._session.set_card_share(whole)
        self._share_text.setText(f"GPU the search may use: {whole}%")

    def _on_try_new(self) -> None:
        self._play_or_stop(self._session.try_new)

    def _play_or_stop(self, play: Callable[[], None]) -> None:
        if self._view is not None and self._view.playing:
            self._session.stop_play()
        else:
            play()
        self.refresh()

    def _on_keep(self, run_id: str) -> None:
        folder = self._choose_folder()
        if folder is not None:
            self._session.keep(run_id, folder)
            self.refresh()

    def _on_movie(self, which: str) -> None:
        to = self._choose_movie(self._session.movie_name(which))
        if to is not None:
            self._session.save_movie(which, to)
            self.refresh()

    # --- showing ------------------------------------------------------------------------------

    def refresh(self) -> None:
        """Show the session as it is now."""
        view = self._view = self._session.view()
        self._game.setText(view.game or "No game chosen")
        self._knows_game.setText(view.game)
        self._runs_game.setText(view.game)
        self._best.setText(view.best or "No best run yet.")
        self._status.setText(view.status)
        self._said.setText(view.status)  # what came of a button on that page
        self._choose.setEnabled(not view.busy)
        self._take_over.setEnabled(view.can_take_over)
        self._saved.setVisible(view.has_start)
        active = view.learning and not view.paused
        self._learn.setText("Learning…" if active else "Learn")
        self._learn.setEnabled(view.can_learn and not active)
        self._learn.setChecked(active)
        self._pause.setEnabled(active)
        for mode, made in self._modes.items():
            made.setChecked(mode == view.mode)
        self._mode_note.setText(MODE_NOTES[view.mode])
        for made, text in ((self._play, PLAY), (self._try_new, TRY_NEW)):
            made.setText("Stop" if view.playing else text)
            made.setEnabled(view.playing or view.can_play)
        self._play_clean.setVisible(bool(view.clean))
        self._play_clean.setEnabled(view.can_play and not view.playing)
        self._clean.setVisible(bool(view.clean))
        self._clean.setText(view.clean)
        self._best_movie.setEnabled(bool(view.best))
        self._clean_row.setVisible(bool(view.clean))
        self._cleanest.setText(view.clean)
        self._show_card(view)
        self._time.setText(frames_text(view.frames))
        self._frames.setText(f"of play, practised in {time_text(view.seconds)}")
        self._lead.setText(view.headline[0])
        self._headline.setText(view.headline[1])
        self._disk.setText(view.disk)
        self.curve.show_points(view.curve)
        self._show_picture(view)
        self._show_lists(view)

    def _show_card(self, view: SessionView) -> None:
        self._card_part.setVisible(view.card_used)
        if not self._share.isSliderDown():  # it is the user's while they drag it
            self._share.blockSignals(True)
            self._share.setValue(view.card_share)
            self._share.blockSignals(False)
            self._share_text.setText(f"GPU the search may use: {view.card_share}%")
        load = view.card
        self._busy_text.setVisible(load is not None)
        self._busy_bar.setVisible(load is not None)
        if load is not None:
            hot = "" if load.degrees is None else f", {load.degrees} °C"
            self._busy_text.setText(f"GPU now: {load.busy}% busy{hot}")
            self._busy_bar.setValue(load.busy)

    def _show_picture(self, view: SessionView) -> None:
        if view.picture is None:
            if not view.learning and not view.playing:
                self.picture.setPixmap(QPixmap())
            return
        pixmap = QPixmap.fromImage(to_qimage(view.picture))
        size = self.picture.size()
        self.picture.setPixmap(
            pixmap.scaled(
                size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.FastTransformation
            )
        )

    def _show_lists(self, view: SessionView) -> None:
        listed = (view.facts, view.runs, view.playing)
        if listed == self._listed:
            return
        self._listed = listed
        for layout in (self._facts, self._runs):
            while layout.count():
                item = layout.takeAt(0)
                widget = item.widget() if item is not None else None
                if widget is not None:
                    widget.setParent(None)
                    widget.deleteLater()
        for fact in view.facts:
            self._facts.addWidget(
                _panel(
                    _label(fact.title, "fact_title"),
                    _label(fact.detail, role="note"),
                    _label(fact.source, role="source"),
                )
            )
        if not view.facts:
            self._facts.addWidget(
                _label("Nothing yet. Choose a game that has a value map.", role="note")
            )
        for row in view.runs:
            watch = _button("Watch", f"watch_{row.run_id}")
            watch.setEnabled(not view.playing)
            watch.clicked.connect(lambda _checked=False, r=row.run_id: self._session.watch(r))
            keep = _button("Keep", f"keep_{row.run_id}")
            keep.clicked.connect(lambda _checked=False, r=row.run_id: self._on_keep(r))
            line = QHBoxLayout()
            line.addWidget(_label(row.text), 1)
            line.addWidget(watch)
            line.addWidget(keep)
            self._runs.addWidget(_panel(line))
        if not view.runs:
            self._runs.addWidget(_label(f"No runs yet. {TRY_NEW} to make some.", role="note"))

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt's name
        self._timer.stop()
        self._save_layout()
        self._session.close()
        super().closeEvent(event)
