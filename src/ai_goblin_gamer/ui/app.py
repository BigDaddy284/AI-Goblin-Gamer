"""Starting the desktop app."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QFileDialog

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.storage import default_folder
from ai_goblin_gamer.ui.emuhawk import EXE_NAME, Launcher
from ai_goblin_gamer.ui.main_window import MainWindow
from ai_goblin_gamer.ui.sections import LAYOUT_FILE

ASK_TITLE = f"Where is {EXE_NAME}?"


def ask_for_emuhawk() -> Path | None:
    """A file dialog for EmuHawk.exe; None if the user cancels."""
    name, _filter = QFileDialog.getOpenFileName(None, ASK_TITLE, "", f"EmuHawk ({EXE_NAME})")
    return Path(name) if name else None


def run_window(
    adapter_factory: Callable[[], EmulatorAdapter] | None = None,
    close_after_ms: int | None = None,
) -> int:
    """Open the main window and run until it closes. ``close_after_ms`` is for tests."""
    app = QApplication.instance() or QApplication(sys.argv[:1])
    # With an emulator to wait for, the window listens at once and can start EmuHawk itself.
    folder = default_folder()
    launcher = Launcher(folder.parent, ask_for_emuhawk) if adapter_factory is not None else None
    window = MainWindow(
        adapter_factory,
        store_folder=folder,
        launcher=launcher,
        listen_at_once=adapter_factory is not None,
        layout_file=folder.parent / LAYOUT_FILE,
    )
    window.show()
    if close_after_ms is not None:
        QTimer.singleShot(close_after_ms, window.close)
    return int(app.exec())
