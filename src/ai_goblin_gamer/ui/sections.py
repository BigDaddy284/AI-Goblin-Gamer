"""The Game tab's sections as panels the user can resize, move, pull out and hide (T-629b).

Each section sits in a panel of its own around a middle that never goes away (the game's
screen and the lab's own lines). A panel can be dragged to another side, put above, below or
beside another, tabbed with one, pulled out into a window of its own, or hidden; the Sections
menu brings a hidden one back and puts everything back where it was made. The arrangement is
remembered in one small file. Nothing here touches the game.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QByteArray, QSize, Qt, QTimer
from PySide6.QtGui import QAction, QShowEvent
from PySide6.QtWidgets import QDockWidget, QMainWindow, QMenu, QWidget

from ai_goblin_gamer.core import InvalidValueError

LOG = logging.getLogger(__name__)

MENU = "Sections"
RESET = "Reset the layout"
LAYOUT_FILE = "layout.json"
VERSION = 1  # of the arrangement kept in the file; another version's is not read
RIGHT = Qt.DockWidgetArea.RightDockWidgetArea
BELOW = Qt.DockWidgetArea.BottomDockWidgetArea
SMALLEST = QSize(48, 32)  # a section can be squeezed to this, whatever is in it
PARTS, RIGHT_PART, BELOW_PART = 20, 8, 5  # of the room: the right side's, the bottom's
PANEL = (
    QDockWidget.DockWidgetFeature.DockWidgetMovable
    | QDockWidget.DockWidgetFeature.DockWidgetFloatable
    | QDockWidget.DockWidgetFeature.DockWidgetClosable
)
NOT_READ = "The window's layout kept in %s couldn't be used (%s); the layout is as it was made"
NOT_KEPT = "The window's layout couldn't be kept in %s: %s"


@dataclass(frozen=True)
class Section:
    """One section of the Game tab: its name in the layout file, its title, and where it is
    made (to the right of the middle, top to bottom; or below it, left to right) with its
    share of that side."""

    name: str
    title: str
    widget: QWidget
    area: Qt.DockWidgetArea = RIGHT
    share: int = 1

    def __post_init__(self) -> None:
        for text, what in ((self.name, "name"), (self.title, "title")):
            if not isinstance(text, str) or not text.strip():
                raise InvalidValueError(f"a section's {what} must be non-empty text")
        if not isinstance(self.widget, QWidget):
            raise InvalidValueError(f"a section's widget must be a QWidget, got {self.widget!r}")
        if self.area not in (RIGHT, BELOW):
            raise InvalidValueError("a section is made to the right of the middle or below it")
        if not isinstance(self.share, int) or isinstance(self.share, bool) or self.share < 1:
            raise InvalidValueError("a section's share must be a whole number, 1 or more")


class Sections(QMainWindow):
    """A middle that is always shown, with sections around it that can be moved and hidden."""

    def __init__(self, middle: QWidget, sections: Sequence[Section]) -> None:
        super().__init__()
        if not isinstance(middle, QWidget):
            raise InvalidValueError(f"the middle must be a QWidget, got {middle!r}")
        made = tuple(sections)
        if any(not isinstance(section, Section) for section in made):
            raise InvalidValueError("sections must be Section objects")
        if len({section.name for section in made}) != len(made):
            raise InvalidValueError("each section needs a name of its own")
        self.setWindowFlags(Qt.WindowType.Widget)  # a part of the window it is put in
        self.setDockNestingEnabled(True)  # panels beside and above one another, on any side
        self.setCorner(Qt.Corner.BottomRightCorner, RIGHT)  # the right side runs to the bottom
        self.setCentralWidget(middle)
        self.made = made
        self.panels: dict[str, QDockWidget] = {}
        self.as_made = True  # nothing kept before has been used
        self._sized = False  # the sides have their room, given when first shown
        self.ticks: dict[str, QAction] = {}
        for section in made:
            panel = QDockWidget(section.title, self)
            panel.setObjectName(f"section.{section.name}")
            panel.setFeatures(PANEL)
            section.widget.setMinimumSize(SMALLEST)  # as small as the user likes
            panel.setWidget(section.widget)
            self.panels[section.name] = panel
        self.reset()

    def reset(self) -> None:
        """Every section shown, in the place and at the share it was made with."""
        for section in self.made:
            panel = self.panels[section.name]
            panel.setFloating(False)  # back into the window before it is put in its place
            self.addDockWidget(section.area, panel)
            panel.show()
        self.as_made = True
        self._share()

    def _share(self) -> None:
        """Give each side its part of the room, and each section its share of its side."""
        sides = (
            (RIGHT, Qt.Orientation.Vertical, self.width() * RIGHT_PART // PARTS),
            (BELOW, Qt.Orientation.Horizontal, self.height() * BELOW_PART // PARTS),
        )
        for area, along, room in sides:
            beside = [self.panels[section.name] for section in self.made if section.area == area]
            if beside:
                shares = [section.share * 100 for section in self.made if section.area == area]
                self.resizeDocks(beside, shares, along)
                across = Qt.Orientation.Horizontal if area == RIGHT else Qt.Orientation.Vertical
                self.resizeDocks(beside[:1], [room], across)

    def use(self, arrangement: QByteArray) -> bool:
        """Arrange the sections as kept before; False (and as made) if that can't be read."""
        if self.restoreState(arrangement, VERSION):
            self.as_made = False
            return True
        self.reset()
        return False

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 - Qt override
        super().showEvent(event)
        if not self._sized:  # the room is only known once the window has laid itself out
            QTimer.singleShot(0, self, self._first_shown)
        self._sized = True

    def _first_shown(self) -> None:
        if self.as_made:  # a layout kept from before has its own sizes
            self._share()

    def shown(self, name: str) -> bool:
        """Is the section shown (wherever it is), rather than hidden by the user?"""
        return not self.panels[name].isHidden()

    def show_section(self, name: str, shown: bool) -> None:
        self.panels[name].setVisible(shown)

    def fill(self, menu: QMenu) -> None:
        """One tick for each section (shown or hidden) and the reset; nothing else."""
        if not isinstance(menu, QMenu):
            raise InvalidValueError(f"expected a QMenu, got {menu!r}")
        for section in self.made:
            tick = QAction(section.title, menu)
            tick.setCheckable(True)
            tick.triggered.connect(lambda on, name=section.name: self.show_section(name, on))
            menu.addAction(tick)
            self.ticks[section.name] = tick
        menu.addSeparator()
        again = QAction(RESET, menu)
        again.triggered.connect(self.reset)
        menu.addAction(again)
        menu.aboutToShow.connect(self.tick)
        self.tick()

    def tick(self) -> None:
        """The ticks say what is shown now (a panel can be closed by its own button)."""
        for name, tick in self.ticks.items():
            tick.setChecked(self.shown(name))


def _text(data: QByteArray) -> str:
    return base64.b64encode(data.data()).decode("ascii")


def _bytes(kept: object) -> QByteArray:
    if not isinstance(kept, str):
        raise ValueError("not text")
    return QByteArray(base64.b64decode(kept, validate=True))


def remember(file: Path, window: QWidget, sections: Sections) -> bool:
    """Write the window's size and place and the sections' arrangement; False if it can't be."""
    kept = {
        "version": VERSION,
        "window": _text(window.saveGeometry()),
        "sections": _text(sections.saveState(VERSION)),
    }
    try:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(kept, sort_keys=True) + "\n", encoding="utf-8")
    except OSError as error:
        LOG.warning(NOT_KEPT, file, error)
        return False
    return True


def recall(file: Path, window: QWidget, sections: Sections) -> bool:
    """Arrange the window as the file says. A file that isn't there changes nothing; one that
    can't be used leaves the layout as it was made, with a line in the log. True if used."""
    try:
        text = file.read_text(encoding="utf-8")
    except FileNotFoundError:
        return False
    except (OSError, UnicodeDecodeError) as error:
        LOG.warning(NOT_READ, file, error)
        return False
    try:
        kept = json.loads(text)
        if not isinstance(kept, dict):
            raise ValueError("not a layout")
        if kept.get("version") != VERSION:
            raise ValueError(f"version {kept.get('version')!r}, not {VERSION}")
        place, arrangement = _bytes(kept.get("window")), _bytes(kept.get("sections"))
    except (ValueError, binascii.Error) as error:
        LOG.warning(NOT_READ, file, error)
        return False
    # The arrangement first: one that can't be read leaves everything as made, and a place
    # that can't be read changes nothing itself.
    if not sections.use(arrangement) or not window.restoreGeometry(place):
        sections.reset()
        LOG.warning(NOT_READ, file, "not a layout")
        return False
    return True
