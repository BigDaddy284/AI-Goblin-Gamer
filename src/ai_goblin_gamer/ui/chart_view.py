"""Show mode's charts on the Game tab (T-614b): each chart's bars, drawn to its top."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import QColor, QFontMetrics, QPainter, QPaintEvent
from PySide6.QtWidgets import QSizePolicy, QWidget

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.ui.charts import NOTHING_MEASURED, Chart

BAR_COLOUR = QColor("#1e88e5")
TRACK_COLOUR = QColor("#e3e8ee")
TEXT_COLOUR = QColor("#202020")
LABEL_SHARE = 0.3  # of the width, for the labels on the left
WORDS_SHARE = 0.3  # of the width, for the words on the right
PAD = 4


@dataclass(frozen=True, slots=True)
class Drawn:
    """Where one bar goes: its label's place, its track (full length) and the bar itself."""

    chart: int
    label: str
    text: str
    label_at: QRect
    track: QRect
    bar: QRect
    text_at: QRect


class ChartView(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("labCharts")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._charts: tuple[Chart, ...] = ()

    @property
    def charts(self) -> tuple[Chart, ...]:
        return self._charts

    def show_charts(self, charts: object) -> None:
        """Show these charts instead of the ones shown before."""
        if not isinstance(charts, tuple) or not all(isinstance(c, Chart) for c in charts):
            raise InvalidValueError("show a tuple of Charts")
        self._charts = charts
        self.updateGeometry()
        self.update()

    def clear(self) -> None:
        self.show_charts(())

    def _line(self) -> int:
        return QFontMetrics(self.font()).height() + PAD

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt's name
        rows = 1 + max((len(c.bars) for c in self._charts), default=0)
        return QSize(320 * max(len(self._charts), 1), rows * self._line() + 2 * PAD)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt's name
        """Tall enough for every bar: the charts sit side by side, a column each."""
        return QSize(160, self.sizeHint().height())

    def _columns(self) -> list[QRect]:
        count = max(len(self._charts), 1)
        width = max(self.width() // count, 1)
        return [QRect(n * width, 0, width, self.height()) for n in range(len(self._charts))]

    def titles(self) -> tuple[tuple[str, QRect], ...]:
        """Each chart's title and where it goes: the top of its own column."""
        line = self._line()
        return tuple(
            (chart.title, QRect(col.x() + PAD, PAD, col.width() - 2 * PAD, line))
            for chart, col in zip(self._charts, self._columns(), strict=True)
        )

    def layout_bars(self) -> tuple[Drawn, ...]:
        """Where every bar goes at the widget's present size."""
        line = self._line()
        out = []
        for number, (chart, col) in enumerate(zip(self._charts, self._columns(), strict=True)):
            label_w = int(col.width() * LABEL_SHARE)
            words_w = int(col.width() * WORDS_SHARE)
            track_w = max(col.width() - label_w - words_w - 4 * PAD, 1)
            y = PAD + line  # under the title
            for bar in chart.bars:
                x = col.x() + PAD
                track = QRect(x + label_w + PAD, y + PAD // 2, track_w, line - PAD)
                filled = round(track_w * chart.share(bar))
                out.append(
                    Drawn(
                        number,
                        bar.label,
                        bar.text,
                        QRect(x, y, label_w, line),
                        track,
                        QRect(track.x(), track.y(), filled, track.height()),
                        QRect(track.right() + 1 + PAD, y, words_w, line),
                    )
                )
                y += line
        return tuple(out)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 - Qt's name
        painter = QPainter(self)
        try:
            painter.setPen(TEXT_COLOUR)
            if not self._charts:
                painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, NOTHING_MEASURED)
                return
            bold = self.font()
            bold.setBold(True)
            painter.setFont(bold)
            left = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
            for title, at in self.titles():
                painter.drawText(at, left, title)
            painter.setFont(self.font())
            for drawn in self.layout_bars():
                painter.setPen(TEXT_COLOUR)
                painter.drawText(drawn.label_at, left, drawn.label)
                painter.fillRect(drawn.track, TRACK_COLOUR)
                if drawn.bar.width() > 0:
                    painter.fillRect(drawn.bar, BAR_COLOUR)
                painter.drawText(drawn.text_at, left, drawn.text)
        finally:
            painter.end()
