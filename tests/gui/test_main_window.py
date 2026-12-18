from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from PySide6.QtWidgets import QAbstractButton, QDockWidget, QLabel

from ai_goblin_gamer.challenges import RuleKind
from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.ui.challenge_options import RULE_TEXT
from ai_goblin_gamer.ui.main_window import CHEATS_BANNER_TEXT, WINDOW_TITLE, MainWindow

pytestmark = pytest.mark.gui


def test_title(window: MainWindow) -> None:
    assert window.windowTitle() == WINDOW_TITLE == "AI Goblin Gamer"


def test_tabs_in_design_order(window: MainWindow) -> None:
    assert window.tab_names() == ("Game", "Map", "Cheats", "Challenges", "Notebook")
    assert window.tabs.currentIndex() == 0


def test_placeholders_are_plain_language(window: MainWindow) -> None:
    for index in range(1, window.tabs.count()):  # Game (0) is the live view, tested separately
        page = window.tabs.widget(index)
        assert page is not None
        label = page.findChild(QLabel, "placeholder")
        assert label is not None
        text = label.text()
        assert len(text) > 20
        assert not re.search(r"0x[0-9a-fA-F]+|\$[0-9A-F]{2,}", text)


def test_status_bar_starts_not_connected(window: MainWindow) -> None:
    assert window.statusBar().currentMessage() == "Not connected"


def test_cheats_banner(window: MainWindow) -> None:
    banner = window.cheats_banner
    assert banner.text() == CHEATS_BANNER_TEXT == "CHEATS ARE ON"
    assert not banner.isVisible()
    window.set_cheats_active(True)
    for index in range(window.tabs.count()):
        window.tabs.setCurrentIndex(index)
        assert banner.isVisible()
    window.set_cheats_active(False)
    assert not banner.isVisible()


@pytest.mark.parametrize("value", [1, "yes", None])
def test_cheats_banner_rejects_non_bool(window: MainWindow, value: object) -> None:
    with pytest.raises(InvalidValueError):
        window.set_cheats_active(value)  # type: ignore[arg-type]


def test_no_game_controls(window: MainWindow) -> None:
    """The window never offers a way to play: only the lab plays (CLAUDE.md §6)."""
    ours = [
        b
        for b in window.findChildren(QAbstractButton)
        if b.parent() is not window.tabs.tabBar()  # the tab bar's scroll arrows are Qt's own
        and b.metaObject().className() != "QTableCornerButton"  # Qt's own, in a table's corner
        # Qt's own too (T-629b): a panel's two title buttons (pull it out, close it) and the
        # menu bar's "more" button. They move the window's parts and send the game nothing.
        and b.metaObject().className() != "QDockWidgetTitleButton"
        and b.parent() is not window.menuBar()
    ]
    furniture = [
        b
        for b in window.findChildren(QAbstractButton)
        if b.metaObject().className() == "QDockWidgetTitleButton"
    ]
    assert len(furniture) == 2 * len(window.sections.panels)  # and no more than those
    assert all(isinstance(b.parent(), QDockWidget) for b in furniture)
    # Connecting, showing more of what the lab found, choosing a challenge's rules (each rule
    # is a switch on the form; no cheats is a fixed rule, shown as a label, not a switch),
    # starting and stopping the lab's own attempt, replaying a kept run and stopping it,
    # starting and stopping the lab's demonstration on the Game tab, and recording it to a
    # video. Starting EmuHawk and saying where it is (T-625b) open the emulator and send the
    # game nothing. Cheat switches appear only with cheats to switch, and are tested with the
    # Cheats view.
    rules = sorted(text for kind, text in RULE_TEXT.items() if kind is not RuleKind.NO_CHEATS)
    assert sorted(b.text() for b in ours) == sorted(
        [
            "Connect",
            "Disconnect",
            "Start EmuHawk",  # starts the emulator; plays nothing
            "Change where EmuHawk is",
            "Set challenge",
            "Start attempt",
            "Stop",
            "Replay",
            "Stop",
            # was: "Start the lab", (T-751c: the button is the hand-over)
            "Take over from here",
            "Stop",
            # T-756a: shows the lab's proved run (the lab's own inputs) again; counts for nothing
            "Watch the run",
            "Record a video",  # records the window; plays nothing
            *["Show details"] * 3,
            *rules,
        ]
    )


def test_cli_opens_window_headless(tmp_path: Path) -> None:
    # The app's own folder is a temporary one: the window keeps its layout there (T-629b).
    env = dict(
        os.environ,
        QT_QPA_PLATFORM="offscreen",
        XDG_DATA_HOME=str(tmp_path),
        LOCALAPPDATA=str(tmp_path),
    )
    result = subprocess.run(
        [sys.executable, "-m", "ai_goblin_gamer", "--window", "--close-after-ms", "200"],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_help_lists_window() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "ai_goblin_gamer", "--help"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert "--window" in result.stdout
    assert "--close-after-ms" not in result.stdout
