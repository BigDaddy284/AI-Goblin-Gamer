"""The end card in the window (T-616c)."""

from __future__ import annotations

from typing import Any

import pytest
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.ui.end_card import EndCard, end_card_text
from ai_goblin_gamer.ui.end_card_view import EndCardView

pytestmark = pytest.mark.gui

CARD = EndCard("first level, no damage", 65 * 60, 0, "health")


def test_hidden_until_a_card_is_shown_then_cleared(qapp: QApplication) -> None:
    window = QWidget()
    view = EndCardView()
    QVBoxLayout(window).addWidget(view)
    window.show()  # the window is shown, the card stays hidden until there is one
    assert window.isVisible()
    assert not view.isVisible()
    assert view.card is None
    view.show_card(CARD)
    assert view.isVisible()
    assert view.card == CARD
    assert view.title.text() == "You have mastered first level, no damage"
    assert view.details.text() == "Time 01:05      Hits taken 0"
    assert view.toolTip() == end_card_text(CARD)
    view.clear()
    assert window.isVisible()
    assert not view.isVisible()
    assert (view.card, view.title.text(), view.details.text(), view.toolTip()) == (None, "", "", "")


def test_hits_that_cant_be_counted_say_why(qapp: QApplication) -> None:
    view = EndCardView()
    view.show_card(EndCard("c", 60, None, why="the run's frames are no longer in memory"))
    assert view.details.text() == (
        "Time 00:01      Hits can't be counted (the run's frames are no longer in memory)"
    )


BAD: Any = "a card"


def test_invalid_input_is_refused(qapp: QApplication) -> None:
    view = EndCardView()
    view.show_card(CARD)
    with pytest.raises(InvalidValueError):
        view.show_card(BAD)
    assert view.card == CARD
