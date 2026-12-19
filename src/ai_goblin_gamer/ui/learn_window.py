"""The learn-then-play window (T-767), as in the mock-up the user approved on 19 December 2026:
one screen with the three steps (start point, learn, play), the picture, how far the lab has
got, and a second page with what it knows and the last five runs.

The window holds no state of its own: a few times a second it asks the session for its view
and shows it, and each button calls one method of the session.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QCloseEvent, QColor, QPainter, QPaintEvent, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ai_goblin_gamer.storage.learning import CurvePoint
from ai_goblin_gamer.ui.game_view import to_qimage
from ai_goblin_gamer.ui.learn_session import LearnSession, SessionView

__all__ = ["CurveView", "LearnWindow", "frames_text", "time_text"]

TITLE = "AI Goblin Gamer"
BACK, PANEL, EDGE, LINE = "#12151A", "#1B2027", "#262B33", "#3A414C"
TEXT, MUTED, GREEN, AMBER = "#E8ECF1", "#AEB6C2", "#8FE3A2", "#F2B45A"
MODE_NOTES = {
    "pc": "Gentle mode: video stays smooth, learning is slower.",
    "away": "Full speed: uses most of the PC, learning is fastest.",
}
STYLE = f"""
QWidget {{ background: {BACK}; color: {TEXT}; font-size: 13px; }}
QFrame#panel {{ background: {PANEL}; border: 1px solid {EDGE}; border-radius: 10px; }}
QFrame#panel QLabel, QFrame#panel QWidget {{ background: {PANEL}; }}
QLabel#title {{ font-size: 18px; font-weight: 600; }}
QLabel[role="heading"] {{ color: {MUTED}; font-size: 11px; font-weight: 600; }}
QLabel[role="note"], QLabel#game, QLabel#disk, QLabel#caption {{ color: {MUTED}; }}
QLabel[role="source"] {{ color: {GREEN}; font-size: 11px; }}
QLabel#time, QLabel#headline {{ font-size: 22px; font-weight: 600; }}
QLabel#status {{ color: {TEXT}; }}
QLabel#picture {{ background: #000000; border: 1px solid {EDGE}; border-radius: 10px; }}
QPushButton {{
  background: {EDGE}; border: 1px solid {LINE}; border-radius: 8px; padding: 8px 14px;
  min-height: 18px;
}}
QPushButton:hover {{ border-color: {MUTED}; }}
QPushButton:disabled {{ color: #6B7380; border-color: {EDGE}; }}
QPushButton[role="main"] {{ background: {GREEN}; color: {BACK}; font-weight: 600; border: none; }}
QPushButton[role="main"]:disabled {{ background: {LINE}; color: {MUTED}; }}
QPushButton:checked {{ background: {LINE}; border-color: {GREEN}; color: {GREEN}; }}
"""


def time_text(seconds: float) -> str:
    minutes = int(seconds // 60)
    return f"{minutes} min" if minutes < 60 else f"{minutes // 60} h {minutes % 60} min"


def frames_text(frames: int) -> str:
    if frames < 1000:
        return f"{frames} frames practised"
    if frames < 1_000_000:
        return f"{round(frames / 1000)} thousand frames practised"
    millions = f"{frames / 1_000_000:.1f}".removesuffix(".0")
    return f"{millions} million frames practised"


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
    box.setContentsMargins(14, 12, 14, 12)
    box.setSpacing(8)
    for part in parts:
        if isinstance(part, QLayout):
            box.addLayout(part)
        else:
            box.addWidget(part)
    return frame


class CurveView(QWidget):
    """How far the lab gets, over the frames it has practised."""

    def __init__(self) -> None:
        super().__init__()
        self.points: tuple[CurvePoint, ...] = ()
        self.setMinimumHeight(110)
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
        before_open: Callable[[], bool] = lambda: True,
        poll_ms: int = 500,
    ) -> None:
        super().__init__()
        self._session = session
        self._choose_file, self._choose_folder, self._before_open = (
            choose_file,
            choose_folder,
            before_open,
        )
        self._view: SessionView | None = None
        self._listed: tuple[object, ...] = ()
        self.setWindowTitle(TITLE)
        self.setStyleSheet(STYLE)
        self.resize(1040, 680)

        self.pages = QStackedWidget()
        self.pages.addWidget(self._main_page())
        self.pages.addWidget(self._knows_page())
        self.setCentralWidget(self.pages)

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
        self.picture.setMinimumSize(512, 384)
        self.picture.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.picture.setPixmap(QPixmap())
        self._status = _label("", "status")
        left = QVBoxLayout()
        left.addWidget(self.picture, 1)
        left.addWidget(_label("Showing the practice copy that is furthest along", "caption"))
        left.addWidget(self._status)

        steps = self._steps()
        so_far, curve, more = self._so_far()
        right = QVBoxLayout()
        for part in (*steps, so_far):
            right.addWidget(part)
        right.addWidget(curve, 1)
        right.addLayout(more)
        right.addWidget(self._disk)
        side = QWidget()
        side.setLayout(right)
        side.setFixedWidth(360)

        body = QHBoxLayout()
        body.addLayout(left, 1)
        body.addWidget(side)
        page = QWidget()
        whole = QVBoxLayout(page)
        whole.setContentsMargins(16, 14, 16, 14)
        whole.addLayout(top)
        whole.addLayout(body, 1)
        return page

    def _steps(self) -> tuple[QFrame, QFrame, QFrame]:
        self._take_over = _button("Take over from here", "take_over")
        self._take_over.clicked.connect(self._session.take_over)
        self._saved = _label(
            "Saved. The lab starts every try from this moment.", "start_saved", "note"
        )
        step1 = _panel(_label("1 · START POINT", role="heading"), self._take_over, self._saved)

        self._learn = _button("Learn", "learn", "main")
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
        step2 = _panel(_label("2 · LEARN", role="heading"), learn_row, mode_row, self._mode_note)

        self._play = _button("Play what it has learnt", "play")
        self._play.clicked.connect(self._on_play)
        play_note = "Plays live in EmuHawk at normal speed. Works any time, even mid-learning."
        step3 = _panel(
            _label("3 · PLAY", role="heading"), self._play, _label(play_note, role="note")
        )
        return step1, step2, step3

    def _so_far(self) -> tuple[QFrame, QFrame, QHBoxLayout]:
        self._time = _label("0 min", "time")
        self._frames = _label("", "frames", "note")
        self._lead = _label("", "headline_lead", "note")
        self._headline = _label("", "headline")
        so_far = _panel(
            _label("SO FAR", role="heading"), self._time, self._frames, self._lead, self._headline
        )

        self.curve = CurveView()
        curve = _panel(_label("How far it gets", role="heading"), self.curve)

        knows = _button("What it knows", "knows")
        runs = _button("Last 5 runs", "runs")
        for made in (knows, runs):
            made.clicked.connect(lambda: self.pages.setCurrentIndex(1))
        more = QHBoxLayout()
        more.addWidget(knows)
        more.addWidget(runs)
        self._disk = _label("", "disk")
        return so_far, curve, more

    def _knows_page(self) -> QWidget:
        back = _button("Back", "back")
        back.clicked.connect(lambda: self.pages.setCurrentIndex(0))
        self._knows_game = _label("", role="note")
        top = QHBoxLayout()
        top.addWidget(back)
        top.addWidget(_label("What it knows about this game", "title"), 1)
        top.addWidget(self._knows_game)

        self._facts = QVBoxLayout()
        self._runs = QVBoxLayout()
        lists = QWidget()
        column = QVBoxLayout(lists)
        column.addLayout(self._facts)
        column.addWidget(_label("LAST 5 RUNS", role="heading"))
        column.addLayout(self._runs)
        kept = "Only the newest 5 are kept. Keep copies one to a folder that is never cleaned."
        column.addWidget(_label(kept, role="note"))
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
        return page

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
        if self._view is not None and self._view.playing:
            self._session.stop_play()
        else:
            self._session.play()
        self.refresh()

    def _on_keep(self, run_id: str) -> None:
        folder = self._choose_folder()
        if folder is not None:
            self._session.keep(run_id, folder)
            self.refresh()

    # --- showing ------------------------------------------------------------------------------

    def refresh(self) -> None:
        """Show the session as it is now."""
        view = self._view = self._session.view()
        self._game.setText(view.game or "No game chosen")
        self._knows_game.setText(view.game)
        self._status.setText(view.status)
        self._choose.setEnabled(not view.busy)
        self._take_over.setEnabled(view.can_take_over)
        self._saved.setVisible(view.has_start)
        active = view.learning and not view.paused
        self._learn.setText("Learning…" if active else "Learn")
        self._learn.setEnabled(view.can_learn and not active)
        self._pause.setEnabled(active)
        for mode, made in self._modes.items():
            made.setChecked(mode == view.mode)
        self._mode_note.setText(MODE_NOTES[view.mode])
        self._play.setText("Stop" if view.playing else "Play what it has learnt")
        self._play.setEnabled(view.playing or view.can_play)
        self._time.setText(time_text(view.seconds))
        self._frames.setText(frames_text(view.frames))
        self._lead.setText(view.headline[0])
        self._headline.setText(view.headline[1])
        self._disk.setText(view.disk)
        self.curve.show_points(view.curve)
        self._show_picture(view)
        self._show_lists(view)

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
            self._runs.addWidget(_label("No runs yet. Press Play to make some.", role="note"))

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt's name
        self._timer.stop()
        self._session.close()
        super().closeEvent(event)
