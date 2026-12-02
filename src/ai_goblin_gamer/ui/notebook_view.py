"""The Notebook tab: every finding and the evidence behind it (DESIGN.md §6).

Plain words on the surface; the raw subject, claim, places, frames and details one click
deeper ("Show details"). The view only reads the notebook.
"""

from __future__ import annotations

import re

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QLabel,
    QLineEdit,
    QListWidget,
    QPlainTextEdit,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.ui.wording import Wording, badge, details_lines, kind_of, marks
from ai_goblin_gamer.understanding import Finding, Notebook

NO_NOTEBOOK = (
    "No notebook yet. Connect a game and let the lab look at it; its findings appear here."
)
EMPTY = "The lab hasn't found anything in this game yet."
COLUMNS = ("Kind", "Finding", "How sure", "Marks")
ROLE = Qt.ItemDataRole.UserRole  # where each row keeps its finding's subject


def _natural(text: str) -> tuple[tuple[int, int | str], ...]:
    """Sort key that puts "value 2" before "value 10"."""
    return tuple((1, int(p)) if p.isdigit() else (0, p) for p in re.split(r"(\d+)", text))


class NotebookView(QWidget):
    """Every finding in plain words, its evidence trail, and the raw record on request."""

    def __init__(self) -> None:
        super().__init__()
        self.notebook: Notebook | None = None
        self.wording: Wording | None = None

        self.message = QLabel(NO_NOTEBOOK)
        self.message.setObjectName("placeholder")
        self.message.setWordWrap(True)
        self.message.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.count = QLabel("")
        self.count.setObjectName("findingCount")
        self.filter = QLineEdit()
        self.filter.setObjectName("findingFilter")
        self.filter.setPlaceholderText("Filter findings")
        self.filter.textChanged.connect(self._apply_filter)

        self.findings = QTreeWidget()
        self.findings.setObjectName("findings")
        self.findings.setColumnCount(len(COLUMNS))
        self.findings.setHeaderLabels(list(COLUMNS))
        self.findings.setRootIsDecorated(False)
        self.findings.setWordWrap(True)
        self.findings.setColumnWidth(0, 130)
        self.findings.setColumnWidth(1, 520)
        self.findings.currentItemChanged.connect(lambda *_: self._show_selected())

        layout = QVBoxLayout(self)
        layout.addWidget(self.message)
        layout.addWidget(self._build_body())
        self._refresh()

    def _build_body(self) -> QSplitter:
        self.title = QLabel("")
        self.title.setObjectName("findingTitle")
        self.title.setWordWrap(True)
        self.evidence = QListWidget()
        self.evidence.setObjectName("evidence")
        self.evidence.setWordWrap(True)
        self.show_details = QCheckBox("Show details")
        self.show_details.setObjectName("showDetails")
        self.show_details.toggled.connect(lambda *_: self._show_selected())
        self.details = QPlainTextEdit()
        self.details.setObjectName("details")
        self.details.setReadOnly(True)
        self.details.hide()

        trail = QWidget()
        trail_layout = QVBoxLayout(trail)
        trail_layout.setContentsMargins(0, 0, 0, 0)
        trail_layout.addWidget(self.title)
        trail_layout.addWidget(QLabel("Evidence"))
        trail_layout.addWidget(self.evidence)
        trail_layout.addWidget(self.show_details)
        trail_layout.addWidget(self.details)

        self.body = QSplitter(Qt.Orientation.Vertical)
        list_part = QWidget()
        list_layout = QVBoxLayout(list_part)
        list_layout.setContentsMargins(0, 0, 0, 0)
        list_layout.addWidget(self.count)
        list_layout.addWidget(self.filter)
        list_layout.addWidget(self.findings)
        self.body.addWidget(list_part)
        self.body.addWidget(trail)
        return self.body

    # --- what is shown ----------------------------------------------------------------------

    def show_notebook(self, notebook: Notebook | None) -> None:
        """Show this notebook's findings (None: no notebook yet). Replaces what was shown."""
        if notebook is not None and not isinstance(notebook, Notebook):
            raise InvalidValueError(f"expected a Notebook or None, got {notebook!r}")
        self.notebook = notebook
        self.wording = Wording(notebook) if notebook is not None else None
        self._refresh()

    def _refresh(self) -> None:
        self.findings.clear()
        self.evidence.clear()
        self.details.clear()
        self.title.setText("")
        notebook, wording = self.notebook, self.wording
        if notebook is None or wording is None or len(notebook) == 0:
            self.message.setText(NO_NOTEBOOK if notebook is None else EMPTY)
            self.message.show()
            self.body.hide()
            self.count.setText("")
            return
        self.message.hide()
        self.body.show()
        rows = sorted(notebook, key=lambda f: (kind_of(f), _natural(wording.claim(f)), f.subject))
        for finding in rows:
            item = QTreeWidgetItem(
                [
                    kind_of(finding),
                    wording.claim(finding),
                    badge(finding.confidence),
                    ", ".join(marks(finding)),
                ]
            )
            item.setData(0, ROLE, finding.subject)
            item.setToolTip(1, wording.claim(finding))
            self.findings.addTopLevelItem(item)
        self._apply_filter()

    def _apply_filter(self) -> None:
        words = self.filter.text().strip().lower()
        shown = 0
        for index in range(self.findings.topLevelItemCount()):
            item = self.findings.topLevelItem(index)
            assert item is not None
            text = " ".join(item.text(c) for c in range(len(COLUMNS))).lower()
            hidden = bool(words) and words not in text
            item.setHidden(hidden)
            shown += not hidden
        total = self.findings.topLevelItemCount()
        noun = "finding" if total == 1 else "findings"
        self.count.setText(
            f"{total} {noun}" if shown == total else f"{shown} of {total} {noun} shown"
        )

    def selected(self) -> Finding | None:
        item = self.findings.currentItem()
        if item is None or item.isHidden() or self.notebook is None:
            return None
        return self.notebook.get(str(item.data(0, ROLE)))

    def select(self, subject: str) -> bool:
        """Select the finding with this subject; False if it isn't listed."""
        for index in range(self.findings.topLevelItemCount()):
            item = self.findings.topLevelItem(index)
            if item is not None and item.data(0, ROLE) == subject:
                self.findings.setCurrentItem(item)
                return True
        return False

    def _show_selected(self) -> None:
        self.evidence.clear()
        self.details.clear()
        finding = self.selected()
        wording = self.wording
        if finding is None or wording is None:
            self.title.setText("")
            self.details.hide()
            return
        self.title.setText(f"{kind_of(finding)}: {wording.claim(finding)}")
        own = wording.own_place(finding)
        for evidence in finding.evidence:
            self.evidence.addItem(wording.evidence_line(evidence, own=own))
        self.details.setPlainText("\n".join(details_lines(finding)))
        self.details.setVisible(self.show_details.isChecked())

    # --- for tests and the window -------------------------------------------------------------

    def rows(self) -> tuple[tuple[str, ...], ...]:
        """The rows shown (not filtered out), each as its column texts."""
        shown = []
        for index in range(self.findings.topLevelItemCount()):
            item = self.findings.topLevelItem(index)
            if item is not None and not item.isHidden():
                shown.append(tuple(item.text(c) for c in range(len(COLUMNS))))
        return tuple(shown)

    def evidence_lines(self) -> tuple[str, ...]:
        return tuple(
            item.text()
            for index in range(self.evidence.count())
            if (item := self.evidence.item(index)) is not None
        )
