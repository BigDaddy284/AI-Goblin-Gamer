"""The lab console on screen (DESIGN.md §6.1): newest lines at the bottom, a few hundred kept."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import QLabel, QPlainTextEdit, QVBoxLayout, QWidget

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.ui.console import CONSOLE_LINES

TITLE = "Lab console: what the lab records, as it records it"


class LabConsole(QWidget):
    """A short live log. ``add`` a line; ``clear`` on a new start."""

    def __init__(self, most: int = CONSOLE_LINES) -> None:
        super().__init__()
        if isinstance(most, bool) or not isinstance(most, int) or most < 1:
            raise InvalidValueError(f"most must be a whole number of at least 1, got {most!r}")
        self.title = QLabel(TITLE)
        self.title.setObjectName("consoleTitle")
        self.log = QPlainTextEdit()
        self.log.setObjectName("labConsole")
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(most)
        self.log.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.log.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.title)
        layout.addWidget(self.log, stretch=1)

    def add(self, line: str) -> None:
        if not isinstance(line, str):
            raise InvalidValueError(f"a console line is text, got {line!r}")
        self.log.appendPlainText(line)  # keeps the view at the bottom while it is there

    def add_many(self, lines: Sequence[str]) -> None:
        """A batch's lines in one call (T-712): the view is laid out once, not once a line."""
        if isinstance(lines, str) or not isinstance(lines, Sequence):
            raise InvalidValueError(f"expected console lines, got {lines!r}")
        for line in lines:
            if not isinstance(line, str):
                raise InvalidValueError(f"a console line is text, got {line!r}")
        if lines:
            self.log.appendPlainText("\n".join(lines))

    def clear(self) -> None:
        self.log.clear()

    def lines(self) -> tuple[str, ...]:
        text = self.log.toPlainText()
        return tuple(text.split("\n")) if text else ()
