"""T-767: the app opens the learn-then-play window."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from PySide6.QtWidgets import QFileDialog

from ai_goblin_gamer.ui import app

NEW_WINDOW = (
    "import sys\n"
    "from ai_goblin_gamer.ui import app\n"
    "from ai_goblin_gamer.ui.learn_window import LearnWindow\n"
    "show = LearnWindow.show\n"
    "def seen(window):\n"
    "    print('shown', type(window).__name__, window.windowTitle())\n"
    "    show(window)\n"
    "LearnWindow.show = seen\n"
    "app.full_speed = lambda: print('full speed asked')\n"
    "sys.exit(app.run_window(close_after_ms=300))\n"
)


def test_the_app_opens_the_new_window_and_closes_cleanly(tmp_path: Path) -> None:
    """In a process of its own: the app runs until its last window closes, so in this one a
    window another test left open would keep it running for ever (it did, on CI: was an
    in-process call of ``app.run_window(close_after_ms=30)``)."""
    env = dict(
        os.environ,
        QT_QPA_PLATFORM="offscreen",
        XDG_DATA_HOME=str(tmp_path),
        LOCALAPPDATA=str(tmp_path),
    )
    result = subprocess.run(
        [sys.executable, "-c", NEW_WINDOW],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    # was: only the window's line; full speed is asked of Windows as the app starts (T-819)
    assert result.stdout.splitlines() == [
        "full speed asked",
        "shown LearnWindow AI Goblin Gamer",
    ]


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


def test_a_movie_is_saved_where_and_as_the_user_says(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []
    answers = ["/here/a name", "/here/Another.BK2", ""]

    def dialog(_parent: object, _title: str, name: str, _filter: str) -> tuple[str, str]:
        asked.append(name)
        return answers.pop(0), ""

    monkeypatch.setattr(QFileDialog, "getSaveFileName", dialog)
    assert app.ask_for_movie("a game - best run.bk2") == Path("/here/a name.bk2")
    assert app.ask_for_movie("x.bk2") == Path("/here/Another.BK2")
    assert app.ask_for_movie("x.bk2") is None
    assert asked == ["a game - best run.bk2", "x.bk2", "x.bk2"]


def test_a_movie_that_would_take_anothers_place_unasked_is_asked_for_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "mine.bk2").write_bytes(b"an older one")
    asked: list[str] = []
    answers = [str(tmp_path / "mine"), str(tmp_path / "mine.bk2")]

    def dialog(_parent: object, _title: str, name: str, _filter: str) -> tuple[str, str]:
        asked.append(name)
        return answers.pop(0), ""

    monkeypatch.setattr(QFileDialog, "getSaveFileName", dialog)
    assert app.ask_for_movie("x.bk2") == tmp_path / "mine.bk2"
    assert asked == ["x.bk2", str(tmp_path / "mine.bk2")]  # the dialog asks of this one


def test_a_cancelled_game_dialog_is_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: ("", ""))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a: "")
    assert app.ask_for_game(tmp_path) is None
    assert app.ask_for_folder() is None
