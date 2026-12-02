"""The run strip under the step label (T-616b): stage chips and counters."""

from __future__ import annotations

from typing import Any

import pytest
from PySide6.QtWidgets import QApplication

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.ui.run_strip import CANT_COUNT, NO_ROUTE, Stage, StageState, Strip, strip_text
from ai_goblin_gamer.ui.run_strip_view import CHIP_STYLE, NO_RUN, RunStripView

pytestmark = pytest.mark.gui

DONE, CURRENT, TO_COME = StageState.DONE, StageState.CURRENT, StageState.TO_COME
STRIP = Strip(
    "first level, no damage",
    "level counter",
    (Stage(1, DONE), Stage(2, CURRENT), Stage(3, TO_COME)),
    2,
    0,
    150,
)


def test_stages_and_counters(qapp: QApplication) -> None:
    view = RunStripView()
    view.show_strip(STRIP)
    assert view.head.text() == "first level, no damage"
    assert view.route.text() == "level counter:"
    assert view.chip_texts() == [("✓ 1", DONE), ("▶ 2", CURRENT), ("· 3", TO_COME)]
    assert [
        c.styleSheet().startswith(CHIP_STYLE[s])
        for c, s in zip(view.chips, (DONE, CURRENT, TO_COME), strict=True)
    ] == [True] * 3
    assert view.counters.text() == "Health lost 2   lives lost 0   time 2.5 s"
    assert view.toolTip() == strip_text(STRIP)
    moved = Strip(
        STRIP.challenge,
        "level counter",
        (Stage(1, DONE), Stage(2, DONE), Stage(3, CURRENT)),
        None,
        None,
        300,
        replay=True,
    )
    view.show_strip(moved)  # the same chips, brought up to date
    assert view.chip_texts() == [("✓ 1", DONE), ("✓ 2", DONE), ("▶ 3", CURRENT)]
    assert view.head.text() == "Replay of first level, no damage"
    assert (
        view.counters.text() == f"Health lost {CANT_COUNT}   lives lost {CANT_COUNT}   time 5.0 s"
    )


def test_fewer_stages_and_no_route(qapp: QApplication) -> None:
    view = RunStripView()
    view.show_strip(STRIP)
    view.show_strip(Strip("c", "level counter", (Stage(4, CURRENT),), 0, 0, 0))
    assert view.chip_texts() == [("▶ 4", CURRENT)]
    assert len(view.chips) == 1
    view.show_strip(Strip("c", None, (), 0, 0, 0))
    assert view.route.text() == NO_ROUTE
    assert (view.chips, view.chip_texts()) == ([], [])
    view.show_strip(Strip("c", "level counter", (), 0, 0, 0))  # nothing read yet
    assert view.route.text() == NO_ROUTE


def test_empty_until_a_run_and_cleared(qapp: QApplication) -> None:
    view = RunStripView()
    assert (view.strip, view.head.text(), view.route.text(), view.counters.text()) == (
        None,
        NO_RUN,
        "",
        "",
    )
    assert view.chip_texts() == []
    view.show_strip(STRIP)
    view.clear()
    assert (view.strip, view.head.text(), view.route.text(), view.counters.text()) == (
        None,
        NO_RUN,
        "",
        "",
    )
    assert (view.chips, view.toolTip()) == ([], "")


BAD: Any = "a strip"


def test_invalid_input_is_refused(qapp: QApplication) -> None:
    view = RunStripView()
    view.show_strip(STRIP)
    with pytest.raises(InvalidValueError):
        view.show_strip(BAD)
    assert view.strip == STRIP  # unchanged
