"""Show mode's thinking-ahead tree on the Game tab (T-615b): the newest thought's futures."""

from __future__ import annotations

from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QLabel,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.ui.thinking_tree import Thought, TreeNode

NOT_THINKING = "Thinking ahead: nothing yet"
CHOSEN_COLOUR = QColor("#2e7d32")
CUT_COLOUR = QColor("#9e9e9e")  # imagined, but not among the best few
BROKE_COLOUR = QColor("#c62828")
CHOSEN_MARK = "▶ "


class ThinkingView(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("labThinking")
        self.title = QLabel(NOT_THINKING)
        self.title.setObjectName("labThinkingTitle")
        self.title.setWordWrap(True)
        self.tree = QTreeWidget()
        self.tree.setObjectName("labThinkingTree")
        self.tree.setHeaderLabels(["Imagined future", "Score"])
        self.tree.setUniformRowHeights(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.title)
        layout.addWidget(self.tree, stretch=1)
        self.thought: Thought | None = None

    def show_thought(self, thought: object) -> None:
        """Show this thought's futures instead of the last one's."""
        if not isinstance(thought, Thought):
            raise InvalidValueError(f"expected a Thought, got {thought!r}")
        self.thought = thought
        self.title.setText(thought.text)
        self.tree.setUpdatesEnabled(False)
        try:
            self.tree.clear()
            for node in thought.tree():
                self.tree.addTopLevelItem(self._item(node))
            self.tree.expandAll()
        finally:
            self.tree.setUpdatesEnabled(True)
        self.tree.resizeColumnToContents(0)
        chosen = self.chosen_items()
        if chosen:
            centre = QAbstractItemView.ScrollHint.PositionAtCenter
            self.tree.scrollToItem(chosen[-1], centre)  # the chosen line in view

    def clear(self) -> None:
        self.thought = None
        self.title.setText(NOT_THINKING)
        self.tree.clear()

    def _item(self, node: TreeNode) -> QTreeWidgetItem:
        item = QTreeWidgetItem([(CHOSEN_MARK if node.chosen else "") + node.name, node.score_text])
        if node.chosen:
            bold = QFont(item.font(0))
            bold.setBold(True)
            for column in (0, 1):
                item.setFont(column, bold)
                item.setForeground(column, QBrush(CHOSEN_COLOUR))
        elif node.score is None:
            item.setForeground(0, QBrush(CUT_COLOUR))
            item.setForeground(1, QBrush(BROKE_COLOUR))
        elif not node.kept:
            for column in (0, 1):
                item.setForeground(column, QBrush(CUT_COLOUR))
        for child in node.children:
            item.addChild(self._item(child))
        return item

    def chosen_items(self) -> list[QTreeWidgetItem]:
        """The chosen line's items, from the first option down."""
        return [i for i in self.items() if i.text(0).startswith(CHOSEN_MARK)]

    def items(self) -> list[QTreeWidgetItem]:
        """Every item, depth first: for tests and the eye."""
        out: list[QTreeWidgetItem] = []

        def walk(item: QTreeWidgetItem) -> None:
            out.append(item)
            for i in range(item.childCount()):
                child = item.child(i)
                if child is not None:
                    walk(child)

        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            if top is not None:
                walk(top)
        return out
