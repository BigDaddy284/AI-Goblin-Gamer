"""The charts widget on the Game tab (T-614b): bars drawn in proportion to each chart's top."""

from __future__ import annotations

import sys
from typing import Any

import pytest
from by_hand import ByHand, Clock
from hand_over import bring_to_play
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.ui.chart_view import BAR_COLOUR, TRACK_COLOUR, ChartView
from ai_goblin_gamer.ui.charts import Bar, Chart
from ai_goblin_gamer.ui.lab_view import LabView
from practice_adapter import PracticeAdapter

pytestmark = pytest.mark.gui

OUT = Chart(
    "How often each move gets out of a hit",
    (
        Bar("hold Jump", 75, "3 of 4 (75%)"),
        Bar("hold Left", 100, "4 of 4 (100%)"),
        Bar("nothing", 0, "0 of 4 (0%)"),
    ),
    100,
)
LOST = Chart(
    "Health each move loses on average",
    (Bar("hold Right", 1.5, "1.5 lost"), Bar("nothing", 0, "0 lost")),
    1.5,
)


def shown(view: ChartView, width: int = 800) -> QImage:
    view.resize(width, view.sizeHint().height())
    return view.grab().toImage()


def colour_run(image: QImage, y: int, x0: int, x1: int, colour: object) -> int:
    return sum(image.pixelColor(x, y) == colour for x in range(x0, x1))


def test_bars_in_proportion_with_their_words(qapp: QApplication) -> None:
    view = ChartView()
    view.show_charts((OUT, LOST))
    image = shown(view)
    drawn = view.layout_bars()
    assert [(d.chart, d.label, d.text) for d in drawn] == [
        (0, "hold Jump", "3 of 4 (75%)"),
        (0, "hold Left", "4 of 4 (100%)"),
        (0, "nothing", "0 of 4 (0%)"),
        (1, "hold Right", "1.5 lost"),
        (1, "nothing", "0 lost"),
    ]
    jump, left, nothing, right, still = drawn
    assert left.bar.width() == left.track.width()  # the top fills the track
    assert jump.bar.width() == round(left.track.width() * 0.75)
    assert nothing.bar.width() == still.bar.width() == 0
    assert right.bar.width() == right.track.width()
    assert right.track.x() > left.track.right()  # the second chart in its own column
    for d in drawn:  # drawn as laid out: the bar coloured, the rest of the track not
        y = d.track.center().y()
        assert colour_run(image, y, d.bar.x(), d.bar.right() + 1, BAR_COLOUR) == d.bar.width()
        rest = colour_run(image, y, d.bar.right() + 1, d.track.right() + 1, TRACK_COLOUR)
        assert rest == d.track.width() - d.bar.width()
        assert d.label_at.right() < d.track.x() < d.track.right() < d.text_at.x()
    assert [t for t, _ in view.titles()] == [OUT.title, LOST.title]
    tall = view.sizeHint().height()
    assert view.minimumSizeHint().height() == tall  # never squashed below its bars
    view.show_charts((LOST,))
    assert view.sizeHint().height() < tall  # fewer bars, less height


def test_nothing_measured_yet_and_a_new_chart_replaces_the_old(qapp: QApplication) -> None:
    view = ChartView()
    empty = shown(view)
    assert view.layout_bars() == ()
    assert view.titles() == ()
    assert any(  # "Nothing measured yet" written in the middle
        empty.pixelColor(x, y) != empty.pixelColor(0, 0)
        for x in range(empty.width())
        for y in range(empty.height())
    )
    view.show_charts((OUT,))
    assert view.charts == (OUT,)
    view.show_charts((LOST,))
    assert view.charts == (LOST,)
    assert {d.chart for d in view.layout_bars()} == {0}
    view.clear()
    assert len(view.charts) == 0


ANY: Any = "not charts"


def test_invalid_input_is_refused(qapp: QApplication) -> None:
    view = ChartView()
    for bad in (ANY, [OUT], (OUT, ANY)):
        with pytest.raises(InvalidValueError):
            view.show_charts(bad)
    assert view.charts == ()


def test_the_lab_view_shows_the_charts_it_is_sent(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    raised: list[object] = []
    monkeypatch.setattr(sys, "excepthook", lambda *error: raised.append(error))
    worker = ByHand()
    view = LabView(worker, clock=Clock())
    game = PracticeAdapter(3)
    game.connect()
    view.set_ready(game)
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    job = worker.job
    assert job is not None
    job.charts.emit((OUT, LOST))
    assert view.charts.charts == (OUT, LOST)
    job.charts.emit("not charts")  # ignored
    job.charts.emit((OUT, "x"))
    assert view.charts.charts == (OUT, LOST)
    assert raised == []  # ignored quietly, not an error in the window
    job.finished.emit(None)
    worker.end()
    assert view.charts.charts == (OUT, LOST)  # kept to read once the run is over
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    assert len(view.charts.charts) == 0  # a new start clears them
