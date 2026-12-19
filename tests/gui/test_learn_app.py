"""T-767: the app opens the learn-then-play window."""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication, QFileDialog

from ai_goblin_gamer.ui import app
from ai_goblin_gamer.ui.learn_window import LearnWindow


def test_the_app_opens_the_new_window_and_closes_cleanly(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shown: list[object] = []
    monkeypatch.setattr(app, "default_folder", lambda: tmp_path / "notebooks")
    show = LearnWindow.show

    def seen(window: LearnWindow) -> None:
        shown.append(window)
        show(window)

    monkeypatch.setattr(LearnWindow, "show", seen)
    assert app.run_window(close_after_ms=30) == 0
    assert len(shown) == 1
    assert isinstance(shown[0], LearnWindow)
    assert shown[0].windowTitle() == "AI Goblin Gamer"


def test_the_game_dialog_starts_where_the_last_game_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []
    game = tmp_path / "games" / "game.nes"
    game.parent.mkdir()
    game.write_bytes(b"")

    def dialog(_parent: object, _title: str, where: str, _filter: str) -> tuple[str, str]:
        asked.append(where)
        return str(game), ""

    monkeypatch.setattr(QFileDialog, "getOpenFileName", dialog)
    assert app.ask_for_game(tmp_path) == game
    assert app.ask_for_game(tmp_path) == game
    assert asked == ["", str(game.parent)]


def test_a_cancelled_game_dialog_is_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: ("", ""))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a: "")
    assert app.ask_for_game(tmp_path) is None
    assert app.ask_for_folder() is None
