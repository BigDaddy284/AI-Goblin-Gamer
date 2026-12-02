"""The Notebook tab (T-601): every finding in plain words, its evidence, details on request."""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QAbstractButton, QApplication

from ai_goblin_gamer.core import Frame, GameId, InvalidValueError
from ai_goblin_gamer.ui.main_window import MainWindow
from ai_goblin_gamer.ui.notebook_view import EMPTY, NO_NOTEBOOK, NotebookView
from ai_goblin_gamer.understanding import (
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
)

pytestmark = pytest.mark.gui

GAME = GameId("TEST", "crc32", "06010001")


def experiment(summary: str, *, supports: bool = True, cheats: bool = False) -> Evidence:
    return Evidence(
        EvidenceKind.EXPERIMENT,
        summary,
        frames=(Frame(40),),
        trials=2,
        supports=supports,
        with_cheats=cheats,
        details={"region": "RAM", "address": 0x1D7, "size": 1},
    )


def notebook() -> Notebook:
    book = Notebook(GAME)
    book.record(
        Finding(
            "role: health",
            "RAM 0x01D7 is health: when it runs out, RAM 0x01C1 goes down",
            Confidence.CONFIRMED,
            (
                Evidence(
                    EvidenceKind.EXPERIMENT,
                    "held RAM 0x01D7 at 0: RAM 0x01C1 went down every time",
                    trials=2,
                    with_cheats=True,
                    state="state-3",
                    details={"named": "RAM 0x01D7", "role": "health", "region": "RAM"},
                ),
                experiment("the same play without the cheat: RAM 0x01C1 never went down"),
            ),
        )
    )
    book.record(
        Finding(
            "RAM 0x0050",
            "it switches between 0 and 1",
            Confidence.MEDIUM,
            (Evidence(EvidenceKind.RECORDING, "watched 900 frames", frames=(Frame(5),)),),
        )
    )
    book.record(
        Finding(
            "reached with cheats: RAM 0x0050",
            "with infinite lives the lab reached RAM 0x0050 = 2",
            Confidence.MEDIUM,
            (Evidence(EvidenceKind.RECORDING, "played with cheats on", with_cheats=True),),
        )
    )
    book.record(
        Finding(
            "relationship: RAM 0x0050 goes up when RAM 0x0060 is at 2",
            "RAM 0x0050 goes up only when RAM 0x0060 is at 2",
            Confidence.MEDIUM,
            (
                experiment("seen 3 times"),
                experiment("later it went up with RAM 0x0060 at 1", supports=False),
            ),
            imported=True,
        )
    )
    return book


@pytest.fixture
def view(qapp: QApplication) -> NotebookView:
    shown = NotebookView()
    shown.show()
    return shown


def test_no_notebook_and_an_empty_one_say_so(view: NotebookView) -> None:
    assert view.message.isVisible()
    assert view.message.text() == NO_NOTEBOOK
    assert not view.body.isVisible()
    view.show_notebook(Notebook(GAME))
    assert view.message.text() == EMPTY
    assert view.rows() == ()
    view.show_notebook(notebook())
    assert not view.message.isVisible()
    assert view.body.isVisible()
    view.show_notebook(None)
    assert view.message.text() == NO_NOTEBOOK


def test_every_finding_listed_once_in_plain_words(view: NotebookView) -> None:
    """Unnamed places are numbered in address order: 0x0050, 0x0060, then 0x01C1."""
    book = notebook()
    view.show_notebook(book)
    rows = view.rows()
    assert len(rows) == len(book) == 4
    assert view.count.text() == "4 findings"
    assert set(rows) == {
        ("Values", "value 1: it switches between 0 and 1", "Medium", ""),
        ("What a value is", "this value is health: when it runs out, value 3 goes down",
         "Confirmed", ""),
        ("Scouting", "with infinite lives the lab reached this value = 2", "Medium",
         "found with cheats"),
        ("Links", "value 1 goes up only when value 2 is at 2", "Medium",
         "imported, contradicted"),
    }  # fmt: skip
    assert all("0x" not in text for row in rows for text in row)


def test_selecting_a_finding_shows_its_evidence_in_plain_words(view: NotebookView) -> None:
    view.show_notebook(notebook())
    assert view.selected() is None
    assert view.select("role: health")
    selected = view.selected()
    assert selected is not None
    assert selected.subject == "role: health"
    assert view.title.text() == (
        "What a value is: this value is health: when it runs out, value 3 goes down"
    )
    assert view.evidence_lines() == (
        "Experiment (2 tries, with cheats on): held this value at 0: value 3 went down every time",
        "Experiment (2 tries, 1 frame): the same play without the cheat: value 3 never went down",
    )
    assert view.select("relationship: RAM 0x0050 goes up when RAM 0x0060 is at 2")
    assert view.evidence_lines()[1].startswith("Against it. Experiment")
    assert not view.select("not there")


def test_show_details_one_click_deeper(view: NotebookView) -> None:
    view.show_notebook(notebook())
    view.select("role: health")
    assert not view.details.isVisible()
    view.show_details.setChecked(True)
    assert view.details.isVisible()
    text = view.details.toPlainText()
    assert "subject: role: health" in text
    assert "claim: RAM 0x01D7 is health: when it runs out, RAM 0x01C1 goes down" in text
    assert "  save state: state-3" in text
    assert "  named: RAM 0x01D7" in text
    assert "  frames: 40" in text
    view.select("RAM 0x0050")  # stays open for the next finding
    assert view.details.isVisible()
    assert "subject: RAM 0x0050" in view.details.toPlainText()
    view.show_details.setChecked(False)
    assert not view.details.isVisible()


def test_the_filter_narrows_by_the_plain_words(view: NotebookView) -> None:
    view.show_notebook(notebook())
    view.filter.setText("health")
    assert [row[0] for row in view.rows()] == ["What a value is"]
    assert view.count.text() == "1 of 4 findings shown"
    view.filter.setText("CHEATS")
    assert [row[0] for row in view.rows()] == ["Scouting"]
    view.filter.setText("0x0050")  # addresses aren't on the surface, so they don't match
    assert view.rows() == ()
    view.filter.setText("")
    assert len(view.rows()) == 4


def test_a_filtered_out_finding_is_not_selected(view: NotebookView) -> None:
    view.show_notebook(notebook())
    view.select("RAM 0x0050")
    view.filter.setText("health")
    assert view.selected() is None


def test_showing_another_notebook_replaces_the_list(view: NotebookView) -> None:
    view.show_notebook(notebook())
    view.select("role: health")
    other = Notebook(GAME)
    other.record(
        Finding(
            "RAM 0x0070",
            "it counts up by 1 every frame",
            Confidence.MEDIUM,
            (Evidence(EvidenceKind.RECORDING, "watched", frames=(Frame(1),)),),
        )
    )
    view.show_notebook(other)
    assert view.rows() == (("Values", "value 1: it counts up by 1 every frame", "Medium", ""),)
    assert view.count.text() == "1 finding"
    assert view.evidence_lines() == ()
    assert view.title.text() == ""


def test_the_view_only_reads_the_notebook(view: NotebookView) -> None:
    book = notebook()
    before = [(f.subject, f.claim, f.confidence, f.evidence, f.imported) for f in book]
    view.show_notebook(book)
    for subject in [f.subject for f in book]:
        view.select(subject)
    view.show_details.setChecked(True)
    assert [(f.subject, f.claim, f.confidence, f.evidence, f.imported) for f in book] == before


def test_invalid_notebook_refused(view: NotebookView) -> None:
    with pytest.raises(InvalidValueError):
        view.show_notebook("notebook")  # type: ignore[arg-type]


def test_no_game_controls(view: NotebookView) -> None:
    assert [b.text() for b in view.findChildren(QAbstractButton)] == ["Show details"]


def test_the_window_shows_the_notebook_in_its_tab(window: MainWindow) -> None:
    assert window.tabs.widget(window.tab_names().index("Notebook")) is window.notebook_view
    window.show_notebook(notebook())
    assert len(window.notebook_view.rows()) == 4
    window.show_notebook(None)
    assert window.notebook_view.message.text() == NO_NOTEBOOK
