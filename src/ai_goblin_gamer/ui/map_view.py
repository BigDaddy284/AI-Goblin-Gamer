"""The Map tab: what the lab knows about the game, grouped, with confidence badges (DESIGN.md §6).

Plain words on the surface; "Show details" adds where each value is in memory. The view only
reads the notebook.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QLabel,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.ui.map_model import NOTHING_YET, MapEntry, game_map
from ai_goblin_gamer.ui.wording import BADGE_COLOURS, badge
from ai_goblin_gamer.understanding import Notebook

NO_NOTEBOOK = "No map yet. Connect a game and let the lab look at it: what it learns goes here."
EMPTY = "The lab hasn't learned anything about this game yet."
COLUMNS = ("What", "What the lab knows", "How sure", "Where in memory")
WHERE = 3  # the column shown with "Show details"
ROLE = Qt.ItemDataRole.UserRole  # where each entry keeps its finding's subject


class MapView(QWidget):
    """The game map: groups of what the lab knows, each entry with a coloured badge."""

    def __init__(self) -> None:
        super().__init__()
        self.notebook: Notebook | None = None

        self.message = QLabel(NO_NOTEBOOK)
        self.message.setObjectName("placeholder")
        self.message.setWordWrap(True)
        self.message.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.tree = QTreeWidget()
        self.tree.setObjectName("map")
        self.tree.setColumnCount(len(COLUMNS))
        self.tree.setHeaderLabels(list(COLUMNS))
        self.tree.setWordWrap(True)
        self.tree.setColumnWidth(0, 220)
        self.tree.setColumnWidth(1, 520)
        self.tree.setColumnWidth(2, 210)
        self.tree.setColumnHidden(WHERE, True)

        self.show_details = QCheckBox("Show details")
        self.show_details.setObjectName("showMapDetails")
        self.show_details.toggled.connect(lambda on: self.tree.setColumnHidden(WHERE, not on))

        layout = QVBoxLayout(self)
        layout.addWidget(self.message)
        layout.addWidget(self.tree)
        layout.addWidget(self.show_details)
        self._refresh()

    def show_notebook(self, notebook: Notebook | None) -> None:
        """Show the map of this notebook (None: no notebook yet). Replaces what was shown."""
        if notebook is not None and not isinstance(notebook, Notebook):
            raise InvalidValueError(f"expected a Notebook or None, got {notebook!r}")
        self.notebook = notebook
        self._refresh()

    def _refresh(self) -> None:
        self.tree.clear()
        notebook = self.notebook
        empty = notebook is None or len(notebook) == 0
        self.message.setText(NO_NOTEBOOK if notebook is None else EMPTY)
        self.message.setVisible(empty)
        self.tree.setVisible(not empty)
        self.show_details.setVisible(not empty)
        if notebook is None or empty:
            return
        bold = QFont()
        bold.setBold(True)
        for group in game_map(notebook):
            top = QTreeWidgetItem([f"{group.name} ({len(group.entries)})"])
            top.setFont(0, bold)
            self.tree.addTopLevelItem(top)
            if not group.entries:
                top.addChild(QTreeWidgetItem([NOTHING_YET]))
            for entry in group.entries:
                top.addChild(_item(entry))
            top.setExpanded(True)

    # --- for tests and the window -------------------------------------------------------------

    def groups(self) -> tuple[tuple[str, tuple[tuple[str, ...], ...]], ...]:
        """Each group's title and its rows, each row as its column texts."""
        shown = []
        for index in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(index)
            assert top is not None
            rows = tuple(
                tuple(child.text(c) for c in range(len(COLUMNS)))
                for k in range(top.childCount())
                if (child := top.child(k)) is not None
            )
            shown.append((top.text(0), rows))
        return tuple(shown)

    def entry_item(self, subject: str) -> QTreeWidgetItem | None:
        for index in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(index)
            assert top is not None
            for k in range(top.childCount()):
                child = top.child(k)
                if child is not None and child.data(0, ROLE) == subject:
                    return child
        return None


def _item(entry: MapEntry) -> QTreeWidgetItem:
    sure = badge(entry.confidence)
    if entry.marks:
        sure += f", {', '.join(entry.marks)}"
    item = QTreeWidgetItem([entry.name, entry.says, sure, entry.place or ""])
    item.setData(0, ROLE, entry.subject)
    item.setToolTip(1, entry.says)
    back, text = BADGE_COLOURS[entry.confidence]
    item.setBackground(2, QBrush(QColor(back)))
    item.setForeground(2, QBrush(QColor(text)))
    return item
