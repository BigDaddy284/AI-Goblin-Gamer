"""The lab console on the Game tab (T-613a)."""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QApplication

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.ui.console import CONSOLE_LINES
from ai_goblin_gamer.ui.console_view import LabConsole

pytestmark = pytest.mark.gui


def test_newest_at_the_bottom_and_only_so_many_kept(qapp: QApplication) -> None:
    console = LabConsole(most=3)
    assert console.lines() == ()
    for n in range(5):
        console.add(f"line {n}")
    assert console.lines() == ("line 2", "line 3", "line 4")
    console.clear()
    assert console.lines() == ()
    assert LabConsole().log.maximumBlockCount() == CONSOLE_LINES
    assert console.log.isReadOnly()


def test_invalid_input_is_refused(qapp: QApplication) -> None:
    for most in (0, -1, 1.5, True):
        with pytest.raises(InvalidValueError):
            LabConsole(most=most)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        LabConsole().add(5)  # type: ignore[arg-type]
