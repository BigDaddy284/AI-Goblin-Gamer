"""Show mode's end card in the window (T-616c): shown once a challenge is beaten and proven."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.ui.end_card import EndCard, end_card_text

END_CARD_STYLE = (
    "QFrame#endCard { background: #1a1a2e; border: 2px solid #f9a825; border-radius: 6px; }"
    " QLabel { color: white; }"
)


class EndCardView(QFrame):
    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("endCard")
        self.setStyleSheet(END_CARD_STYLE)
        self.title = QLabel()
        self.title.setObjectName("endCardTitle")
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title.setWordWrap(True)
        bigger = QFont(self.title.font())
        bigger.setBold(True)
        bigger.setPointSizeF(bigger.pointSizeF() * 1.6)
        self.title.setFont(bigger)
        self.details = QLabel()
        self.details.setObjectName("endCardDetails")
        self.details.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout = QVBoxLayout(self)
        layout.addWidget(self.title)
        layout.addWidget(self.details)
        self.card: EndCard | None = None
        self.hide()

    def show_card(self, card: object) -> None:
        if not isinstance(card, EndCard):
            raise InvalidValueError(f"expected an EndCard, got {card!r}")
        self.card = card
        self.title.setText(card.title)
        hits = card.hits_text
        self.details.setText(f"Time {card.time}      {hits[:1].upper()}{hits[1:]}")
        self.setToolTip(end_card_text(card))
        self.show()

    def clear(self) -> None:
        self.card = None
        self.title.setText("")
        self.details.setText("")
        self.setToolTip("")
        self.hide()
