"""Starting the desktop app."""

from __future__ import annotations

import sys
from collections.abc import Callable

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.storage import default_folder
from ai_goblin_gamer.ui.main_window import MainWindow


def run_window(
    adapter_factory: Callable[[], EmulatorAdapter] | None = None,
    close_after_ms: int | None = None,
) -> int:
    """Open the main window and run until it closes. ``close_after_ms`` is for tests."""
    app = QApplication.instance() or QApplication(sys.argv[:1])
    window = MainWindow(adapter_factory, store_folder=default_folder())
    window.show()
    if close_after_ms is not None:
        QTimer.singleShot(close_after_ms, window.close)
    return int(app.exec())
