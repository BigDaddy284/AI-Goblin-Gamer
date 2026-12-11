"""The thinking-ahead tree on the Game tab (T-615b)."""

from __future__ import annotations

import sys
from typing import Any

import pytest
from by_hand import ByHand, Clock
from hand_over import bring_to_play
from PySide6.QtWidgets import QApplication
from qt_wait import wait_until
from scroller_game import RIGHT

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.player import Future, Option, Plan
from ai_goblin_gamer.ui.lab_view import LabView
from ai_goblin_gamer.ui.thinking_tree import BROKE, Thought
from ai_goblin_gamer.ui.thinking_view import (
    BROKE_COLOUR,
    CHOSEN_COLOUR,
    CHOSEN_MARK,
    CUT_COLOUR,
    NOT_THINKING,
    ThinkingView,
)
from practice_adapter import PracticeAdapter

pytestmark = pytest.mark.gui

RUN = Option.hold("run", [RIGHT], 4)
PLAN = Plan(
    RUN,
    7.5,
    ("run", "jump"),
    6,
    "thought",
    (
        Future(("run",), 5.0, True),
        Future(("wait",), None, False),
        Future(("jump",), 2.0, True),
        Future(("run", "run"), None, False),
        Future(("run", "jump"), 7.5, True),
        Future(("run", "wait"), 1.0, False),
        Future(("jump", "run"), 3.0, False),
    ),
)


def rows(view: ThinkingView) -> list[tuple[str, str, str, str]]:
    def depth(item: Any) -> int:
        return 0 if item.parent() is None else 1 + depth(item.parent())

    return [
        (
            "  " * depth(i) + i.text(0),
            i.text(1),
            i.foreground(0).color().name(),
            i.foreground(1).color().name(),
        )
        for i in view.items()
    ]


def test_the_newest_thought_as_a_tree(qapp: QApplication) -> None:
    view = ThinkingView()
    assert view.title.text() == NOT_THINKING
    assert view.items() == []
    view.show_thought(Thought(PLAN, 4))
    assert view.title.text() == "Thought #4: imagined 6 futures, kept 3; chose run (then jump)"
    chosen, cut, broke = CHOSEN_COLOUR.name(), CUT_COLOUR.name(), BROKE_COLOUR.name()
    shown = rows(view)
    assert [(text, score) for text, score, _, _ in shown] == [
        (CHOSEN_MARK + "run", "5"),
        ("  run", BROKE),
        ("  " + CHOSEN_MARK + "jump", "7.5"),
        ("  wait", "1"),
        ("wait", BROKE),
        ("jump", "2"),
        ("  run", "3"),
    ]
    colours = [(a, b) for _, _, a, b in shown]
    plain = view.palette().text().color().name()
    assert colours[0] == colours[2] == (chosen, chosen)  # the chosen line
    assert colours[1] == colours[4] == (cut, broke)  # broke a rule
    assert colours[3] == colours[6] == (cut, cut)  # imagined, not kept
    assert colours[5] != (cut, cut)  # kept, though not chosen: plain
    assert plain not in (chosen, cut)
    assert all(view.items()[n].font(0).bold() for n in (0, 2))
    assert [i.text(0) for i in view.chosen_items()] == [CHOSEN_MARK + "run", CHOSEN_MARK + "jump"]
    assert all(i.isExpanded() for i in view.items() if i.childCount())


def test_the_chosen_line_is_scrolled_into_view(qapp: QApplication) -> None:
    many = tuple(Future((f"move {n}",), float(n), n >= 38) for n in range(40))
    late = Plan(RUN, 39.0, ("move 39",), 40, "x", many)
    view = ThinkingView()
    view.resize(300, 160)
    view.show()
    qapp.processEvents()
    view.show_thought(Thought(late, 1))
    (chosen,) = view.chosen_items()
    # the tree lays itself out when the event loop gets to it, sooner on some systems than others
    wait_until(
        qapp, lambda: view.tree.visualItemRect(chosen).intersects(view.tree.viewport().rect())
    )
    view.close()


def test_a_new_thought_replaces_the_old_and_clear_empties_it(qapp: QApplication) -> None:
    view = ThinkingView()
    view.show_thought(Thought(PLAN, 1))
    stuck = Plan(None, None, (), 1, "x", (Future(("run",), None, False),))
    view.show_thought(Thought(stuck, 2))
    assert view.title.text() == "Thought #2: imagined 1 futures, kept 0; no move was safe"
    assert [i.text(0) for i in view.items()] == ["run"]
    assert view.chosen_items() == []
    view.clear()
    assert (view.title.text(), view.items(), view.thought) == (NOT_THINKING, [], None)


ANY: Any = "a thought"


def test_invalid_input_is_refused(qapp: QApplication) -> None:
    view = ThinkingView()
    with pytest.raises(InvalidValueError):
        view.show_thought(ANY)
    with pytest.raises(InvalidValueError):
        view.show_thought(PLAN)


def test_the_lab_view_shows_the_thoughts_it_is_sent(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    raised: list[object] = []
    monkeypatch.setattr(sys, "excepthook", lambda *error: raised.append(error))
    worker = ByHand()
    view = LabView(worker, clock=Clock())
    game = PracticeAdapter(3)
    game.connect()
    view.set_ready(game)
    assert view.thinking.parentWidget() is view.screen_label.parentWidget()  # side by side
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    job = worker.job
    assert job is not None
    job.thinking.emit(Thought(PLAN, 1))
    assert view.thinking.thought == Thought(PLAN, 1)
    job.thinking.emit("not a thought")  # ignored, quietly
    assert view.thinking.thought == Thought(PLAN, 1)
    assert raised == []
    job.finished.emit(None)
    worker.end()
    assert view.thinking.thought is not None  # kept to look at once the run is over
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    assert view.thinking.thought is None  # a new start clears it
