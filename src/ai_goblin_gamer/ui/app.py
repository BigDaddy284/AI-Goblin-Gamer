"""Starting the desktop app."""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QFileDialog

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.adapters.card_meter import CardMeter
from ai_goblin_gamer.adapters.emuhawk_movie import preferred_core
from ai_goblin_gamer.adapters.pc_speed import full_speed
from ai_goblin_gamer.storage import default_folder
from ai_goblin_gamer.ui.emuhawk import EXE_NAME, Launcher, remember_game, remembered_game
from ai_goblin_gamer.ui.emuhawk_games import EmuHawkGames
from ai_goblin_gamer.ui.engine_copies import PracticeCopies, card_program
from ai_goblin_gamer.ui.learn_session import LearnSession
from ai_goblin_gamer.ui.learn_window import LAYOUT_FILE as LEARN_LAYOUT_FILE
from ai_goblin_gamer.ui.learn_window import LearnWindow
from ai_goblin_gamer.ui.main_window import MainWindow
from ai_goblin_gamer.ui.sections import LAYOUT_FILE

_LOG = logging.getLogger(__name__)
ASK_TITLE = f"Where is {EXE_NAME}?"


def ask_for_emuhawk() -> Path | None:
    """A file dialog for EmuHawk.exe; None if the user cancels."""
    name, _filter = QFileDialog.getOpenFileName(None, ASK_TITLE, "", f"EmuHawk ({EXE_NAME})")
    return Path(name) if name else None


def ask_for_game(folder: Path) -> Path | None:
    """A file dialog for the game file, opening where the last game was; None if cancelled.
    Only the file's location is handled here."""
    last = remembered_game(folder)
    where = str(last.parent) if last is not None else ""
    name, _filter = QFileDialog.getOpenFileName(None, "Choose a game", where, "Game files (*)")
    if not name:
        return None
    remember_game(folder, Path(name))
    return Path(name)


def ask_for_movie(name: str) -> Path | None:
    """A dialog for where to save a movie, and under what name; None if cancelled."""
    chosen, _ = QFileDialog.getSaveFileName(
        None, "Save the run as a movie", name, "EmuHawk movies (*.bk2)"
    )
    if not chosen:
        return None
    if chosen.lower().endswith(".bk2"):
        return Path(chosen)
    whole = Path(f"{chosen}.bk2")
    return ask_for_movie(str(whole)) if whole.exists() else whole  # it was asked of the other name


def ask_for_folder() -> Path | None:
    """A folder dialog for where to keep a run; None if cancelled."""
    name = QFileDialog.getExistingDirectory(None, "Keep the run in which folder?")
    return Path(name) if name else None


def run_window(
    adapter_factory: Callable[[], EmulatorAdapter] | None = None,
    close_after_ms: int | None = None,
) -> int:
    """Open the learn-then-play window (T-767) and run until it closes. The window starts
    every EmuHawk itself, each on a port of its own, so ``adapter_factory`` is no longer
    used; ``close_after_ms`` is for tests."""
    app = QApplication.instance() or QApplication(sys.argv[:1])
    if full_speed():  # a refusal is in the log too, from there
        _LOG.info("Windows accepted the request not to slow the app down.")
    folder = default_folder().parent
    launcher = Launcher(folder, ask_for_emuhawk)
    games = EmuHawkGames(launcher)
    copies = PracticeCopies(
        launcher.exe,
        games.make_copy,
        games.close_copy,
        games.close_copies,
        lambda: session.start_path,
    )
    session = LearnSession(
        folder,
        games.open_game,
        copies.make_copy,
        close_copies=copies.close_copies,
        close_copy=copies.close_copy,
        card=card_program,
        meter=(meter := CardMeter()),
        core=lambda system: "" if (exe := launcher.exe()) is None else preferred_core(exe, system),
    )
    window = LearnWindow(
        session,
        choose_file=lambda: ask_for_game(folder),
        choose_folder=ask_for_folder,
        choose_movie=ask_for_movie,
        before_open=lambda: launcher.exe() is not None,
        layout_file=folder / LEARN_LAYOUT_FILE,
    )
    window.show()
    if close_after_ms is not None:
        QTimer.singleShot(close_after_ms, window.close)
    code = int(app.exec())
    meter.close()
    copies.close_copies()
    games.close_all()
    return code


def run_old_window(
    adapter_factory: Callable[[], EmulatorAdapter] | None = None,
    close_after_ms: int | None = None,
) -> int:
    """Open the seven-step lab's window (no longer opened by the app; kept for its tests)."""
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
