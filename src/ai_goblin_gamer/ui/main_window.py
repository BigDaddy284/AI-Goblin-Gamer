"""The main window: Game, Map, Cheats, Challenges and Notebook (DESIGN.md §6)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QMainWindow, QTabWidget, QVBoxLayout, QWidget

from ai_goblin_gamer.core import InvalidValueError

WINDOW_TITLE = "AI Goblin Gamer"
CHEATS_BANNER_TEXT = "CHEATS ARE ON"

# (tab name, what will appear there), in DESIGN.md §6 order.
TABS: tuple[tuple[str, str], ...] = (
    ("Game", "The live game screen and what the lab is doing right now will appear here."),
    ("Map", "What the lab has learned about the game, grouped, with how sure it is of each."),
    ("Cheats", "The cheats the lab has made for itself, each with an on/off switch."),
    (
        "Challenges",
        "Set a challenge, watch the lab attempt it, and see the verdict it can prove.",
    ),
    ("Notebook", "Every finding the lab has made, with the evidence behind it."),
)


def _placeholder(text: str) -> QWidget:
    page = QWidget()
    layout = QVBoxLayout(page)
    label = QLabel(text)
    label.setObjectName("placeholder")
    label.setWordWrap(True)
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    layout.addWidget(label)
    return page


class MainWindow(QMainWindow):
    """The app's main window. Shows what the lab does; never offers game controls."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(WINDOW_TITLE)
        self.resize(1100, 720)

        self.cheats_banner = QLabel(CHEATS_BANNER_TEXT)
        self.cheats_banner.setObjectName("cheatsBanner")
        self.cheats_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cheats_banner.setStyleSheet(
            "background: #c62828; color: white; font-weight: bold; font-size: 16pt; padding: 6px;"
        )
        self.cheats_banner.hide()

        self.tabs = QTabWidget()
        self.tabs.setObjectName("mainTabs")
        for name, text in TABS:
            self.tabs.addTab(_placeholder(text), name)

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.cheats_banner)
        layout.addWidget(self.tabs)
        self.setCentralWidget(central)

        self.statusBar().showMessage("Not connected")

    def set_cheats_active(self, active: bool) -> None:
        """Show or hide the unmissable cheats banner."""
        if not isinstance(active, bool):
            raise InvalidValueError(f"active must be True or False, got {active!r}")
        self.cheats_banner.setVisible(active)

    def tab_names(self) -> tuple[str, ...]:
        return tuple(self.tabs.tabText(i) for i in range(self.tabs.count()))
