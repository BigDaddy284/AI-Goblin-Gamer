"""The Map tab (T-602): groups, coloured confidence badges, where in memory on request."""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QAbstractButton, QApplication

from ai_goblin_gamer.core import Frame, GameId, InvalidValueError
from ai_goblin_gamer.ui.main_window import MainWindow
from ai_goblin_gamer.ui.map_model import GROUPS, NOTHING_YET
from ai_goblin_gamer.ui.map_view import EMPTY, NO_NOTEBOOK, WHERE, MapView
from ai_goblin_gamer.ui.wording import BADGE_COLOURS
from ai_goblin_gamer.understanding import (
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
)

pytestmark = pytest.mark.gui

GAME = GameId("TEST", "crc32", "06020001")


def notebook() -> Notebook:
    book = Notebook(GAME)
    details = {"region": "RAM", "address": 0x30, "size": 1, "named": "RAM 0x0030"}
    tried = tuple(
        Evidence(EvidenceKind.EXPERIMENT, "held it", trials=2, details=details) for _ in range(2)
    )
    book.record(Finding("role: health", "RAM 0x0030 is health", Confidence.CONFIRMED, tried))
    looked = Evidence(EvidenceKind.RECORDING, "looked", supports=False)
    book.record(Finding("role: lives", "not found", Confidence.UNKNOWN, (looked,)))
    watched = Evidence(EvidenceKind.RECORDING, "watched", frames=(Frame(1),))
    book.record(Finding("RAM 0x0040", "it counts up", Confidence.MEDIUM, (watched,)))
    cheats = Evidence(EvidenceKind.RECORDING, "with cheats", with_cheats=True)
    book.record(Finding("RAM 0x0041", "it reached 3", Confidence.MEDIUM, (cheats,)))
    return book


@pytest.fixture
def view(qapp: QApplication) -> MapView:
    shown = MapView()
    shown.show()
    return shown


def test_no_notebook_and_an_empty_one_say_so(view: MapView) -> None:
    assert view.message.isVisible()
    assert view.message.text() == NO_NOTEBOOK
    assert not view.tree.isVisible()
    view.show_notebook(Notebook(GAME))
    assert view.message.text() == EMPTY
    assert not view.tree.isVisible()
    view.show_notebook(notebook())
    assert not view.message.isVisible()
    assert view.tree.isVisible()


def test_groups_in_order_with_counts_and_nothing_found_yet(view: MapView) -> None:
    view.show_notebook(notebook())
    groups = view.groups()
    assert [title for title, _ in groups] == [
        "Player (2)",
        "Enemies (0)",
        "Items (0)",
        "Progress (0)",
        "Controls (0)",
        "Game setup (0)",
        "Other values (2)",
    ]
    assert len(groups) == len(GROUPS)
    rows = dict(groups)
    assert rows["Player (2)"] == (
        ("Health", "this value is health", "Confirmed", "RAM 0x0030"),
        ("Lives", "not found", "Not found", ""),
    )
    assert rows["Items (0)"] == ((NOTHING_YET, "", "", ""),)
    assert rows["Other values (2)"] == (
        ("Value 1", "it counts up", "Medium", "RAM 0x0040"),
        ("Value 2", "it reached 3", "Medium, found with cheats", "RAM 0x0041"),
    )


def test_badges_are_coloured_by_confidence(view: MapView) -> None:
    view.show_notebook(notebook())
    for subject, level in (
        ("role: health", Confidence.CONFIRMED),
        ("role: lives", Confidence.UNKNOWN),
        ("RAM 0x0040", Confidence.MEDIUM),
    ):
        item = view.entry_item(subject)
        assert item is not None
        back, text = BADGE_COLOURS[level]
        assert item.background(2).color().name() == back
        assert item.foreground(2).color().name() == text
    assert view.entry_item("not there") is None
    assert len({colours for colours in BADGE_COLOURS.values()}) == len(Confidence)


def test_where_in_memory_only_with_details(view: MapView) -> None:
    view.show_notebook(notebook())
    assert view.tree.isColumnHidden(WHERE)
    view.show_details.setChecked(True)
    assert not view.tree.isColumnHidden(WHERE)
    view.show_details.setChecked(False)
    assert view.tree.isColumnHidden(WHERE)
    surface = [row[:WHERE] for _, rows in view.groups() for row in rows]
    assert all("0x" not in text for row in surface for text in row)


def test_another_notebook_replaces_the_map(view: MapView) -> None:
    view.show_notebook(notebook())
    other = Notebook(GAME)
    watched = Evidence(EvidenceKind.RECORDING, "watched", frames=(Frame(1),))
    other.record(Finding("RAM 0x0070", "it switches", Confidence.MEDIUM, (watched,)))
    view.show_notebook(other)
    rows = dict(view.groups())
    assert rows["Player (0)"] == ((NOTHING_YET, "", "", ""),)
    assert rows["Other values (1)"] == (("Value 1", "it switches", "Medium", "RAM 0x0070"),)
    view.show_notebook(None)
    assert view.message.text() == NO_NOTEBOOK
    assert view.groups() == ()


def test_the_view_only_reads_the_notebook(view: MapView) -> None:
    book = notebook()
    before = [(f.subject, f.claim, f.confidence, f.evidence) for f in book]
    view.show_notebook(book)
    view.show_details.setChecked(True)
    assert [(f.subject, f.claim, f.confidence, f.evidence) for f in book] == before


def test_invalid_notebook_refused(view: MapView) -> None:
    with pytest.raises(InvalidValueError):
        view.show_notebook(["finding"])  # type: ignore[arg-type]


def test_no_game_controls(view: MapView) -> None:
    assert [b.text() for b in view.findChildren(QAbstractButton)] == ["Show details"]


def test_the_window_shows_the_map_in_its_tab(window: MainWindow) -> None:
    assert window.tabs.widget(window.tab_names().index("Map")) is window.map_view
    window.show_notebook(notebook())
    assert dict(window.map_view.groups())["Player (2)"][0][0] == "Health"
    assert len(window.notebook_view.rows()) == 4  # the same notebook in both tabs
    window.show_notebook(None)
    assert window.map_view.message.text() == NO_NOTEBOOK
