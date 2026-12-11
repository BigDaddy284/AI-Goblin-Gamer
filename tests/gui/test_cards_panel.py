"""Show mode's cards on the Game tab (T-613b): the banner, the list, and the newest card drawn
on the screen for a few seconds.

The lab's job is played by hand, as in the session panel's tests.
"""

from __future__ import annotations

import pytest
from by_hand import ByHand, Clock
from hand_over import bring_to_play
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from ai_goblin_gamer.adapters import ScreenImage
from ai_goblin_gamer.ui.cards import Card, CardKind
from ai_goblin_gamer.ui.lab_view import CARD_SECONDS, LabView
from practice_adapter import PracticeAdapter

pytestmark = pytest.mark.gui

W, H = 256, 240
SCREEN = ScreenImage(W, H, bytes([30, 160, 60]) * (W * H))
FOUND = Card(CardKind.DISCOVERY, 1, "Health: it goes down when hit")
CHOSEN = Card(CardKind.DECISION, 1, "turn every cheat off")


@pytest.fixture
def lab(qapp: QApplication) -> tuple[LabView, ByHand, Clock]:
    clock, worker = Clock(), ByHand()
    view = LabView(worker, clock=clock)
    view.screen_label.resize(W, H)
    game = PracticeAdapter(3)
    game.connect()
    view.set_ready(game)
    return view, worker, clock


def listed(view: LabView) -> list[str]:
    return [item.text() for i in range(view.cards.count()) if (item := view.cards.item(i))]


def bottom_drawn(view: LabView) -> bool:
    """Whether anything is drawn over the bottom quarter of the screen shown."""
    shown: QImage = view.screen_label.pixmap().toImage()
    green = shown.pixel(1, 1)
    return any(
        shown.pixel(x, y) != green
        for x in range(0, shown.width(), 2)
        for y in range(shown.height() * 3 // 4, shown.height(), 2)
    )


def test_cards_go_in_the_banner_and_the_list(lab: tuple[LabView, ByHand, Clock]) -> None:
    view, worker, _clock = lab
    assert view.card_banner.isHidden()
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    job = worker.job
    assert job is not None
    job.card.emit(FOUND)
    assert not view.card_banner.isHidden()
    assert view.card_banner.text() == "AI discovery #1: Health: it goes down when hit"
    job.card.emit(CHOSEN)
    assert view.card_banner.text() == "AI decision #1: turn every cheat off"  # the newest
    assert listed(view) == [FOUND.title, CHOSEN.title]  # all of them, in order
    job.card.emit("not a card")  # ignored
    job.card.emit(None)
    assert listed(view) == [FOUND.title, CHOSEN.title]
    assert view.card == CHOSEN


def test_the_newest_card_is_drawn_on_the_screen_for_a_few_seconds(
    lab: tuple[LabView, ByHand, Clock],
) -> None:
    view, worker, clock = lab
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    job = worker.job
    assert job is not None
    job.frame.emit(1, 1, SCREEN)
    assert view.card_on_screen() is None
    assert not bottom_drawn(view)
    job.card.emit(FOUND)
    job.frame.emit(2, 2, SCREEN)
    assert view.card_on_screen() == FOUND.title
    assert bottom_drawn(view)
    clock.now += CARD_SECONDS - 0.01
    job.frame.emit(3, 3, SCREEN)
    assert bottom_drawn(view)  # still there just before its time is up
    clock.now += 0.01
    job.frame.emit(4, 4, SCREEN)
    assert view.card_on_screen() is None
    assert not bottom_drawn(view)  # gone from the screen
    assert view.card_banner.text() == FOUND.title  # but still in the banner and the list
    assert listed(view) == [FOUND.title]
    job.card.emit(CHOSEN)  # a new card comes back for its own few seconds
    job.frame.emit(5, 5, SCREEN)
    assert view.card_on_screen() == CHOSEN.title


def test_a_new_start_clears_the_cards(lab: tuple[LabView, ByHand, Clock]) -> None:
    view, worker, _clock = lab
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    job = worker.job
    assert job is not None
    job.card.emit(FOUND)
    job.finished.emit(None)
    worker.end()
    assert listed(view) == [FOUND.title]  # kept to read once the run is over
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    assert listed(view) == []
    assert view.card is None
    assert view.card_on_screen() is None
    assert view.card_banner.isHidden()
