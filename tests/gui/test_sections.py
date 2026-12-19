"""T-629b: the Game tab's sections can be resized, moved, pulled out, hidden and brought back."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtWidgets import (
    QApplication,
    QDockWidget,
    QLabel,
    QListWidget,
    QMainWindow,
    QMenu,
    QWidget,
)

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.ui import main_window as main_window_module
from ai_goblin_gamer.ui.lab_view import LabView
from ai_goblin_gamer.ui.main_window import MainWindow
from ai_goblin_gamer.ui.sections import (
    BELOW,
    LAYOUT_FILE,
    MENU,
    PANEL,
    RESET,
    RIGHT,
    SMALLEST,
    VERSION,
    Section,
    Sections,
    recall,
    remember,
)

LEFT = Qt.DockWidgetArea.LeftDockWidgetArea
TITLES = {
    "thinking": "Thinking ahead",
    "rules": "The rules",
    "cards": "Discoveries and decisions",
    "memory": "The game's memory",
    "steps": "Steps",
    "console": "Console",
    "charts": "Charts",
}
MADE_IN = {
    "thinking": RIGHT,
    "rules": RIGHT,
    "cards": RIGHT,
    "memory": RIGHT,
    "steps": BELOW,
    "console": BELOW,
    "charts": BELOW,
}
LOGGER = "ai_goblin_gamer.ui.sections"


def settle(qapp: QApplication) -> None:
    for _ in range(3):
        qapp.processEvents()


def ticks(window: MainWindow) -> dict[str, bool]:
    """What the Sections menu shows when it is opened."""
    window.sections_menu.aboutToShow.emit()
    return {
        action.text(): action.isChecked()
        for action in window.sections_menu.actions()
        if action.isCheckable()
    }


def choose(window: MainWindow, text: str) -> None:
    """Pick one line of the Sections menu, as a click on it does."""
    window.sections_menu.aboutToShow.emit()
    (action,) = [a for a in window.sections_menu.actions() if a.text() == text]
    action.trigger()


def arrangement(window: MainWindow) -> dict[str, tuple[bool, bool, Qt.DockWidgetArea]]:
    """For each section: is it shown, is it out in a window of its own, which side is it on."""
    sections = window.sections
    return {
        name: (sections.shown(name), panel.isFloating(), sections.dockWidgetArea(panel))
        for name, panel in sections.panels.items()
    }


def as_made() -> dict[str, tuple[bool, bool, Qt.DockWidgetArea]]:
    return {name: (True, False, area) for name, area in MADE_IN.items()}


def parent_of(widget: QWidget) -> QWidget:
    parent = widget.parentWidget()
    assert parent is not None
    return parent


def in_a_panel(widget: QWidget) -> bool:
    parent = widget.parentWidget()
    while parent is not None:
        if isinstance(parent, QDockWidget):
            return True
        parent = parent.parentWidget()
    return False


@pytest.fixture
def opened(qapp: QApplication) -> Iterator[Callable[[Path | None], MainWindow]]:
    """Open a window on a layout file; every window is closed afterwards."""
    made: list[MainWindow] = []

    def make(file: Path | None) -> MainWindow:
        window = MainWindow(layout_file=file)
        made.append(window)
        window.show()
        settle(qapp)
        return window

    yield make
    for window in made:
        window.layout_file = None  # closing here keeps nothing
        window.close()


def warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


# --- the panels -------------------------------------------------------------------------------


def test_each_section_is_a_panel_of_its_own(window: MainWindow) -> None:
    sections = window.sections
    assert window.tabs.widget(0) is sections
    assert {name: panel.windowTitle() for name, panel in sections.panels.items()} == TITLES
    view = window.lab_view
    inside = {
        "thinking": view.thinking,
        "rules": view.rules_panel,
        "cards": view.cards,
        "memory": view.memory,
        "steps": view.steps,
        "console": view.console,
        "charts": view.charts,
    }
    for name, panel in sections.panels.items():
        assert panel.widget() is inside[name]
        assert panel.features() == PANEL
        features = QDockWidget.DockWidgetFeature
        for can in (
            features.DockWidgetMovable,
            features.DockWidgetFloatable,
            features.DockWidgetClosable,
        ):
            assert panel.features() & can
        assert panel.objectName() == f"section.{name}"  # how the kept layout names it
        assert panel.isVisible()
    assert view.rules.parentWidget() is view.rules_panel  # the rules under their title
    assert view.rules_title.parentWidget() is view.rules_panel
    assert arrangement(window) == as_made()
    assert sections.isDockNestingEnabled()  # beside and above one another, on any side
    assert not sections.isWindow()  # a part of the window, not one of its own


def test_the_screen_and_the_labs_own_lines_are_never_in_a_panel(
    window: MainWindow, qapp: QApplication
) -> None:
    view = window.lab_view
    always = [
        window.game_view,
        window.game_view.screen_label,
        view,
        view.start_button,
        view.stop_button,
        view.record_box,
        view.ready_label,
        view.status_label,
        view.step_label,
        view.clock_label,
        view.run_strip,
    ]
    for title in TITLES.values():
        choose(window, title)  # hide every section
    settle(qapp)
    assert not any(window.sections.shown(name) for name in TITLES)
    assert not any(panel.isVisible() for panel in window.sections.panels.values())
    for widget in always:
        assert not in_a_panel(widget)
        assert not widget.isHidden()
    assert view.start_button.isVisible()
    assert view.stop_button.isVisible()
    assert window.game_view.screen_label.isVisible()
    middle = window.sections.centralWidget()
    assert isinstance(middle, QWidget)
    assert middle.objectName() == "gameSeen"
    assert window.game_view.parentWidget() is middle
    assert view.parentWidget() is middle
    # The lab's lines take the height they need and the screen has the rest of the middle.
    assert view.findChild(QWidget, "labSide") is None  # nothing of the old layout left in it
    assert view.height() <= view.sizeHint().height() + 2
    assert window.game_view.height() >= middle.height() - view.height() - 12
    assert window.game_view.height() > view.height()


def test_the_menu_ticks_what_is_shown_and_hides_and_brings_back(
    window: MainWindow, qapp: QApplication
) -> None:
    assert window.sections_menu.title() == MENU
    assert window.menuBar().actions() == [window.sections_menu.menuAction()]
    assert ticks(window) == dict.fromkeys(TITLES.values(), True)

    choose(window, "Console")
    settle(qapp)
    assert not window.sections.shown("console")
    assert not window.lab_view.console.isVisible()
    assert ticks(window) == {**dict.fromkeys(TITLES.values(), True), "Console": False}

    choose(window, "Console")
    settle(qapp)
    assert window.sections.shown("console")
    assert window.lab_view.console.isVisible()
    assert ticks(window) == dict.fromkeys(TITLES.values(), True)

    window.sections.panels["memory"].close()  # by the panel's own close button
    settle(qapp)
    assert not window.lab_view.memory.isVisible()
    assert ticks(window) == {**dict.fromkeys(TITLES.values(), True), "The game's memory": False}
    choose(window, "The game's memory")
    settle(qapp)
    assert window.lab_view.memory.isVisible()


def test_the_ticks_are_right_on_another_tab(window: MainWindow, qapp: QApplication) -> None:
    """On another tab no section is on the screen, but none has been hidden by the user."""
    choose(window, "Charts")
    window.tabs.setCurrentIndex(1)
    settle(qapp)
    assert not window.lab_view.steps.isVisible()
    assert ticks(window) == {**dict.fromkeys(TITLES.values(), True), "Charts": False}
    choose(window, "Steps")  # hidden from another tab
    window.tabs.setCurrentIndex(0)
    settle(qapp)
    assert not window.lab_view.steps.isVisible()
    assert window.lab_view.console.isVisible()


def test_the_menu_offers_the_sections_and_the_reset_and_nothing_else(window: MainWindow) -> None:
    """No new way to play (CLAUDE.md §6): seven ticks and the reset."""
    actions = window.sections_menu.actions()
    assert [a.text() for a in actions if not a.isSeparator()] == [*TITLES.values(), RESET]
    assert [a.isSeparator() for a in actions] == [False] * 7 + [True, False]
    assert [a.isCheckable() for a in actions if not a.isSeparator()] == [True] * 7 + [False]
    # The only menu in the menu bar. (On Windows Qt keeps a menu of its own inside the window
    # as well, so the menus aren't counted: what the user can open is what is checked.)
    assert window.menuBar().actions() == [window.sections_menu.menuAction()]
    assert window.sections_menu in window.findChildren(QMenu)


def test_reset_puts_every_section_back_where_it_was_made(
    window: MainWindow, qapp: QApplication
) -> None:
    sections = window.sections
    sections.panels["memory"].setFloating(True)
    choose(window, "Steps")
    choose(window, "The rules")
    sections.addDockWidget(LEFT, sections.panels["console"])
    sections.tabifyDockWidget(sections.panels["thinking"], sections.panels["cards"])
    settle(qapp)
    changed = arrangement(window)
    assert changed["memory"] == (True, True, RIGHT)
    assert changed["steps"][0] is False
    assert changed["rules"][0] is False
    assert changed["console"] == (True, False, LEFT)
    assert sections.tabifiedDockWidgets(sections.panels["thinking"]) == [sections.panels["cards"]]

    # Moved about within a side too: one beside another, and the order turned round.
    sections.splitDockWidget(
        sections.panels["rules"], sections.panels["charts"], Qt.Orientation.Horizontal
    )
    sections.addDockWidget(RIGHT, sections.panels["thinking"])  # now the last on its side
    settle(qapp)

    choose(window, RESET)
    settle(qapp)
    assert arrangement(window) == as_made()
    assert all(panel.isVisible() for panel in sections.panels.values())
    place = {name: panel.geometry() for name, panel in sections.panels.items()}
    down = [place[name] for name in ("thinking", "rules", "cards", "memory")]
    assert [g.top() for g in down] == sorted(g.top() for g in down)  # top to bottom, as made
    assert len({g.top() for g in down}) == 4
    assert len({(g.left(), g.width()) for g in down}) == 1  # one column
    along = [place[name] for name in ("steps", "console", "charts")]
    assert [g.left() for g in along] == sorted(g.left() for g in along)  # left to right
    assert len({g.left() for g in along}) == 3
    assert len({(g.top(), g.height()) for g in along}) == 1  # one row
    assert sections.tabifiedDockWidgets(sections.panels["thinking"]) == []
    assert ticks(window) == dict.fromkeys(TITLES.values(), True)
    assert window.lab_view.memory.window() is window  # back inside the window


def test_as_made_each_side_has_its_room_and_each_section_its_share(
    window: MainWindow, qapp: QApplication
) -> None:
    settle(qapp)
    sections = window.sections
    size = {name: panel.size() for name, panel in sections.panels.items()}
    assert abs(size["memory"].width() - sections.width() * 8 // 20) <= 12  # the right side
    assert abs(size["steps"].height() - sections.height() * 5 // 20) <= 12  # the bottom
    assert size["memory"].height() > size["thinking"].height() > size["rules"].height()
    assert abs(size["rules"].height() - size["cards"].height()) <= 4
    assert abs(size["steps"].width() - size["console"].width()) <= 4
    assert abs(size["console"].width() - size["charts"].width()) <= 4
    # The right side runs to the bottom of the window; the bottom ends where it begins.
    right = sections.panels["memory"].geometry()
    assert right.bottom() >= sections.panels["charts"].geometry().bottom() - 2
    assert sections.panels["charts"].geometry().right() < right.left()


def test_a_section_can_be_squeezed_small(window: MainWindow) -> None:
    for panel in window.sections.panels.values():
        assert panel.widget().minimumSize() == SMALLEST
    assert SMALLEST.width() <= 48
    assert SMALLEST.height() <= 32
    least = window.sections.minimumSizeHint()
    assert least.height() < 560  # four sections down the side and the middle's own lines


# --- remembered ---------------------------------------------------------------------------------


def rearrange(window: MainWindow, qapp: QApplication) -> None:
    sections = window.sections
    choose(window, "Charts")
    choose(window, "The rules")
    sections.addDockWidget(LEFT, sections.panels["steps"])
    memory = sections.panels["memory"]
    memory.setFloating(True)
    memory.resize(520, 430)
    window.resize(725, 755)
    settle(qapp)


def test_the_layout_is_remembered_from_one_window_to_the_next(
    tmp_path: Path,
    opened: Callable[[Path | None], MainWindow],
    qapp: QApplication,
    caplog: pytest.LogCaptureFixture,
) -> None:
    file = tmp_path / "app" / LAYOUT_FILE  # the folder isn't there yet
    first = opened(file)
    assert arrangement(first) == as_made()  # no file yet: as made
    assert not file.exists()
    rearrange(first, qapp)
    kept = arrangement(first)
    assert kept["charts"][0] is False
    assert kept["rules"][0] is False
    assert kept["steps"] == (True, False, LEFT)
    assert kept["memory"] == (True, True, RIGHT)
    first.close()
    assert not first.isVisible()
    written = json.loads(file.read_text(encoding="utf-8"))
    assert sorted(written) == ["sections", "version", "window"]
    assert written["version"] == VERSION

    second = opened(file)
    assert arrangement(second) == kept
    assert second.size() == QSize(725, 755)
    assert second.sections.panels["memory"].size() == QSize(520, 430)
    assert second.sections.as_made is False
    assert ticks(second) == {
        **dict.fromkeys(TITLES.values(), True),
        "Charts": False,
        "The rules": False,
    }
    assert warnings(caplog) == []

    choose(second, RESET)  # and the reset is remembered too
    settle(qapp)
    second.close()
    third = opened(file)
    assert arrangement(third) == as_made()
    assert third.size() == QSize(725, 755)


BAD_FILES = {
    "empty": b"",
    "not JSON": b"{nearly",
    "a list": b"[1, 2]",
    "no version": json.dumps({"window": "", "sections": ""}).encode(),
    "another version": json.dumps({"version": VERSION + 1, "window": "", "sections": ""}).encode(),
    "nothing kept": json.dumps({"version": VERSION}).encode(),
    "numbers": json.dumps({"version": VERSION, "window": 3, "sections": 4}).encode(),
    "not base64": json.dumps({"version": VERSION, "window": "?!", "sections": "?!"}).encode(),
    "not a layout": json.dumps({"version": VERSION, "window": "AAAA", "sections": "AAAA"}).encode(),
    "not text": b"\xff\xfe\x00\x81",
}


@pytest.mark.parametrize("what", sorted(BAD_FILES))
def test_a_layout_file_that_cant_be_used_gives_the_layout_as_made(
    what: str,
    tmp_path: Path,
    opened: Callable[[Path | None], MainWindow],
    caplog: pytest.LogCaptureFixture,
) -> None:
    file = tmp_path / LAYOUT_FILE
    file.write_bytes(BAD_FILES[what])
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        window = opened(file)
    assert arrangement(window) == as_made()
    assert window.size() == opened(None).size()
    assert window.sections.as_made is True
    (said,) = warnings(caplog)
    assert said.startswith(f"The window's layout kept in {file} couldn't be used (")
    assert said.endswith("); the layout is as it was made")


@pytest.mark.parametrize("half", ["sections", "window"])
def test_half_a_layout_is_not_used(
    half: str,
    tmp_path: Path,
    opened: Callable[[Path | None], MainWindow],
    qapp: QApplication,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The window's place or the sections' arrangement can't be read: neither is used."""
    file = tmp_path / LAYOUT_FILE
    first = opened(file)
    rearrange(first, qapp)
    first.close()
    kept = json.loads(file.read_text(encoding="utf-8"))
    kept[half] = "AAAA"
    file.write_text(json.dumps(kept), encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        second = opened(file)
    assert arrangement(second) == as_made()
    assert second.size() == opened(None).size()
    assert len(warnings(caplog)) == 1
    assert "not a layout" in warnings(caplog)[0]


@pytest.mark.parametrize("damage", ["another version", "stray letters"])
def test_a_good_layout_spoiled_in_one_way_is_not_used(
    damage: str,
    tmp_path: Path,
    opened: Callable[[Path | None], MainWindow],
    qapp: QApplication,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Everything else about the file is right, so only the one fault can refuse it."""
    file = tmp_path / LAYOUT_FILE
    first = opened(file)
    rearrange(first, qapp)
    first.close()
    kept = json.loads(file.read_text(encoding="utf-8"))
    if damage == "another version":
        kept["version"] = VERSION + 1
    else:
        kept["sections"] = "!" + kept["sections"][:40] + "?" + kept["sections"][40:]
    file.write_text(json.dumps(kept), encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        second = opened(file)
    assert arrangement(second) == as_made()
    assert second.size() == opened(None).size()
    assert len(warnings(caplog)) == 1


def test_a_folder_where_the_file_should_be(
    tmp_path: Path, opened: Callable[[Path | None], MainWindow], caplog: pytest.LogCaptureFixture
) -> None:
    file = tmp_path / LAYOUT_FILE
    file.mkdir()
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        window = opened(file)
        assert arrangement(window) == as_made()
        assert len(warnings(caplog)) == 1
        window.close()  # and it can't be written either
    assert not window.isVisible()
    assert len(warnings(caplog)) == 2
    assert warnings(caplog)[1].startswith(f"The window's layout couldn't be kept in {file}: ")
    assert file.is_dir()


def test_a_layout_that_cant_be_written_doesnt_stop_the_window_closing(
    tmp_path: Path, opened: Callable[[Path | None], MainWindow], caplog: pytest.LogCaptureFixture
) -> None:
    blocker = tmp_path / "not a folder"
    blocker.write_text("in the way", encoding="utf-8")
    file = blocker / LAYOUT_FILE
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        window = opened(file)
        assert warnings(caplog) == [] or len(warnings(caplog)) == 1  # read: not there, or refused
        before = len(warnings(caplog))
        window.close()
    assert not window.isVisible()
    assert len(warnings(caplog)) == before + 1
    assert warnings(caplog)[-1].startswith(f"The window's layout couldn't be kept in {file}: ")
    assert blocker.read_text(encoding="utf-8") == "in the way"


def test_no_layout_file_nothing_read_or_written(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(main_window_module, "recall", lambda *a: calls.append("recall"))
    monkeypatch.setattr(main_window_module, "remember", lambda *a: calls.append("remember"))
    window = MainWindow()
    window.show()
    settle(qapp)
    window.close()
    assert window.layout_file is None
    assert calls == []


def test_with_a_layout_file_it_is_read_once_and_written_at_each_close(
    tmp_path: Path, qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    file = tmp_path / LAYOUT_FILE
    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(main_window_module, "recall", lambda *a: calls.append(("recall", *a)))
    monkeypatch.setattr(main_window_module, "remember", lambda *a: calls.append(("remember", *a)))
    window = MainWindow(layout_file=file)
    assert calls == [("recall", file, window, window.sections)]
    window.show()
    settle(qapp)
    window.close()
    assert calls[1:] == [("remember", file, window, window.sections)]


def test_remember_and_recall_say_whether_they_did(tmp_path: Path, qapp: QApplication) -> None:
    window = MainWindow()
    file = tmp_path / "deep" / "er" / LAYOUT_FILE
    assert recall(file, window, window.sections) is False  # nothing there: nothing changed
    assert window.sections.as_made is True
    assert remember(file, window, window.sections) is True
    assert file.read_text(encoding="utf-8").endswith("\n")
    assert recall(file, window, window.sections) is True
    assert window.sections.as_made is False
    assert remember(tmp_path / "deep" / LAYOUT_FILE / "x", window, window.sections) is True
    assert remember(file / "under a file", window, window.sections) is False
    window.close()


OLD_WINDOW = (
    "import sys; from ai_goblin_gamer.ui.app import run_old_window; "
    "sys.exit(run_old_window(None, 300))"
)


def test_the_app_keeps_its_layout_in_its_own_folder(tmp_path: Path) -> None:
    """A new process, twice: the first writes the file, the second reads it and writes again."""
    env = dict(
        os.environ,
        QT_QPA_PLATFORM="offscreen",
        XDG_DATA_HOME=str(tmp_path),
        LOCALAPPDATA=str(tmp_path),
    )
    file = tmp_path / "AIGoblinGamer" / LAYOUT_FILE
    for _ in range(2):
        result = subprocess.run(
            # was: "-m ai_goblin_gamer --window --close-after-ms 300"; from T-767 the app opens
            # the learn-then-play window, so the seven-step lab's window is started by name.
            [sys.executable, "-c", OLD_WINDOW],
            capture_output=True,
            text=True,
            timeout=60,
            env=env,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert "couldn't be" not in result.stderr
        assert json.loads(file.read_text(encoding="utf-8"))["version"] == VERSION


# --- the lab view on its own --------------------------------------------------------------------


def test_the_lab_view_on_its_own_lays_its_sections_out_itself(qapp: QApplication) -> None:
    view = LabView()
    left: list[QWidget] = [view.steps, view.console, view.charts]
    assert [parent_of(part).objectName() for part in left] == ["labLeft"] * 3
    side = view.findChild(QWidget, "labSide")
    assert side is not None
    right: list[QWidget] = [view.rules_panel, view.cards, view.memory]
    assert [parent_of(parent_of(part)) for part in right] == [side] * 3
    inside: list[QWidget] = [view.thinking, view.screen_label, view.rules, view.rules_title]
    assert all(view.isAncestorOf(part) for part in inside)
    assert [s.name for s in view.sections()] == list(TITLES)  # named the same, for an owner


def test_the_lab_view_leaves_its_sections_to_its_owner_when_asked(qapp: QApplication) -> None:
    view = LabView(lay_out_sections=False)
    made = view.sections()
    assert {s.name: s.title for s in made} == TITLES
    assert {s.name: s.area for s in made} == MADE_IN
    assert {s.name: s.share for s in made} == {
        "thinking": 2,
        "rules": 1,
        "cards": 1,
        "memory": 3,
        "steps": 1,
        "console": 1,
        "charts": 1,
    }
    for section in made:
        assert section.widget.parentWidget() is None  # not placed: the owner's to place
        assert not view.isAncestorOf(section.widget)
    assert view.findChild(QWidget, "labSide") is None
    for own in (view.start_button, view.stop_button, view.status_label, view.step_label):
        assert view.isAncestorOf(own)


# --- sections of any widgets --------------------------------------------------------------------


def plain(names: str = "abc") -> list[Section]:
    return [Section(name, name.upper(), QListWidget()) for name in names]


def test_sections_of_any_widgets(qapp: QApplication) -> None:
    middle = QLabel("middle")
    made = [*plain("ab"), Section("c", "Sea", QListWidget(), BELOW, 2)]
    sections = Sections(middle, made)
    assert sections.centralWidget() is middle
    assert list(sections.panels) == ["a", "b", "c"]
    assert sections.panels["c"].windowTitle() == "Sea"
    assert sections.dockWidgetArea(sections.panels["c"]) == BELOW
    assert sections.dockWidgetArea(sections.panels["a"]) == RIGHT
    assert sections.shown("a")
    sections.show_section("a", False)
    assert not sections.shown("a")
    sections.show_section("a", True)
    assert sections.shown("a")
    assert sections.as_made is True
    kept = sections.saveState(VERSION)
    sections.show_section("b", False)
    assert sections.use(kept) is True
    assert sections.shown("b")
    assert sections.as_made is False
    sections.show_section("b", False)
    assert sections.use(QByteArray(b"rubbish")) is False  # and everything is as made again
    assert sections.shown("b")
    assert sections.as_made is True


def test_only_one_side_or_none(qapp: QApplication) -> None:
    below = Sections(QLabel(), [Section("x", "X", QListWidget(), BELOW)])
    assert below.dockWidgetArea(below.panels["x"]) == BELOW
    none = Sections(QLabel(), [])
    assert none.panels == {}
    menu = QMenu()
    none.fill(menu)
    assert [a.text() for a in menu.actions() if not a.isSeparator()] == [RESET]


def test_a_kept_layout_is_not_resized_when_first_shown(qapp: QApplication) -> None:
    """Only a layout as made is given its room when the window is first shown."""
    top = QMainWindow()
    sections = Sections(QLabel("middle"), plain())
    top.setCentralWidget(sections)
    top.resize(1000, 700)
    top.show()
    settle(qapp)
    assert abs(sections.panels["a"].width() - sections.width() * 8 // 20) <= 12
    sections.resizeDocks([sections.panels["a"]], [200], Qt.Orientation.Horizontal)
    settle(qapp)
    assert abs(sections.panels["a"].width() - 200) <= 4
    kept = sections.saveState(VERSION)
    top.close()

    again = QMainWindow()
    kept_sections = Sections(QLabel("middle"), plain())
    again.setCentralWidget(kept_sections)
    again.resize(1000, 700)
    assert kept_sections.use(kept)
    again.show()
    settle(qapp)
    assert abs(kept_sections.panels["a"].width() - 200) <= 4
    again.hide()  # and showing it again later changes nothing either way
    again.show()
    settle(qapp)
    assert abs(kept_sections.panels["a"].width() - 200) <= 4
    again.close()


def test_a_layout_as_made_is_given_its_room_only_when_first_shown(qapp: QApplication) -> None:
    top = QMainWindow()
    sections = Sections(QLabel("middle"), plain())
    top.setCentralWidget(sections)
    top.resize(1000, 700)
    top.show()
    settle(qapp)
    sections.resizeDocks([sections.panels["a"]], [200], Qt.Orientation.Horizontal)
    settle(qapp)
    top.hide()
    top.show()
    settle(qapp)
    assert abs(sections.panels["a"].width() - 200) <= 4  # the user's own size is left alone
    top.close()


# --- invalid input ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": ""},
        {"name": "  "},
        {"name": 3},
        {"title": ""},
        {"title": None},
        {"widget": "a list"},
        {"widget": None},
        {"area": LEFT},
        {"area": "right"},
        {"share": 0},
        {"share": -1},
        {"share": 1.5},
        {"share": True},
    ],
)
def test_section_refuses(kwargs: dict[str, object], qapp: QApplication) -> None:
    good: dict[str, object] = {"name": "a", "title": "A", "widget": QListWidget()}
    with pytest.raises(InvalidValueError):
        Section(**{**good, **kwargs})  # type: ignore[arg-type]


def test_sections_refuses(qapp: QApplication) -> None:
    with pytest.raises(InvalidValueError, match="middle"):
        Sections("middle", plain())  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError, match="Section objects"):
        Sections(QLabel(), [QListWidget()])  # type: ignore[list-item]
    with pytest.raises(InvalidValueError, match="a name of its own"):
        Sections(QLabel(), [*plain("ab"), Section("a", "Again", QListWidget())])
    with pytest.raises(InvalidValueError, match="QMenu"):
        Sections(QLabel(), plain()).fill("menu")  # type: ignore[arg-type]


@pytest.mark.parametrize("file", ["layout.json", 3, b"x"])
def test_window_refuses_a_layout_file_that_isnt_a_path(file: object, qapp: QApplication) -> None:
    with pytest.raises(InvalidValueError, match="file Path"):
        MainWindow(layout_file=file)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [None, 1, "yes"])
def test_lab_view_refuses_a_lay_out_that_isnt_true_or_false(
    value: object, qapp: QApplication
) -> None:
    with pytest.raises(InvalidValueError, match="lay_out_sections"):
        LabView(lay_out_sections=value)  # type: ignore[arg-type]
