"""T-767: starting EmuHawk for the window: one the user watches, and hidden practice copies.
EmuHawk here is the tests' stand-in bridge, "started" by a stand-in for the program starter."""

from __future__ import annotations

import itertools
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fake_bridge import FakeBridge

from ai_goblin_gamer.core import AdapterError
from ai_goblin_gamer.ui.emuhawk import Launcher
from ai_goblin_gamer.ui.emuhawk_games import EmuHawkGames, hidden_window

_PIDS = itertools.count(4000)


class Program:
    """A started EmuHawk: remembers how it was started and whether it was ended."""

    def __init__(self, line: list[str], options: dict[str, Any], *, dial: bool) -> None:
        self.line, self.options = line, options
        self.ended = False
        self.pid = next(_PIDS)
        port = int(next(part for part in line if part.startswith("--socket_port=")).split("=")[1])
        self.bridge = FakeBridge(port).start() if dial else None

    def poll(self) -> int | None:
        return 0 if self.ended else None

    def terminate(self) -> None:
        self.ended = True
        if self.bridge is not None:
            self.bridge.stop()

    def wait(self, timeout: float | None = None) -> int:
        return 0


class Starter:
    def __init__(self) -> None:
        self.started: list[Program] = []
        self.dial = True

    def __call__(self, line: list[str], **options: Any) -> Program:
        program = Program(line, options, dial=self.dial)
        self.started.append(program)
        return program


@pytest.fixture
def exe(tmp_path: Path) -> Path:
    path = tmp_path / "BizHawk" / "EmuHawk.exe"
    path.parent.mkdir()
    path.write_bytes(b"")
    return path


@pytest.fixture
def starter() -> Starter:
    return Starter()


@pytest.fixture
def games(tmp_path: Path, exe: Path, starter: Starter) -> Iterator[EmuHawkGames]:
    launcher = Launcher(tmp_path, lambda: exe, starter)
    made = EmuHawkGames(launcher, starter=starter, accept_timeout=1.0, reply_timeout=2.0)
    yield made
    made.close_all()


def test_the_shown_game_is_started_with_the_game_file_and_connected(
    games: EmuHawkGames, starter: Starter, tmp_path: Path
) -> None:
    game = tmp_path / "game.nes"
    adapter = games.open_game(game)
    assert adapter.is_connected
    program = starter.started[0]
    assert program.line[-1] == str(game)
    assert any(part.startswith("--lua=") for part in program.line)
    assert "startupinfo" not in program.options
    assert "creationflags" not in program.options
    games.close_all()


def test_a_practice_copy_is_started_out_of_sight(
    games: EmuHawkGames, starter: Starter, tmp_path: Path
) -> None:
    adapter = games.make_copy(tmp_path / "game.nes", 0)
    assert adapter.is_connected
    assert (
        starter.started[0].options.get("startupinfo") is hidden_window() or sys.platform != "win32"
    )
    assert starter.started[0].line[-1] == str(tmp_path / "game.nes")
    games.close_all()


def test_full_speed_is_asked_for_the_copies_not_for_the_shown_game(
    tmp_path: Path, exe: Path, starter: Starter
) -> None:
    # T-819: Windows may slow down a program whose window can't be seen.
    asked: list[int] = []

    def refused(pid: int) -> bool:
        asked.append(pid)
        raise OSError("refused")  # never a reason to stop

    launcher = Launcher(tmp_path, lambda: exe, starter)
    games = EmuHawkGames(
        launcher, starter=starter, accept_timeout=1.0, reply_timeout=2.0, quicken=refused
    )
    games.open_game(tmp_path / "game.nes")
    assert asked == []
    assert games.make_copy(tmp_path / "game.nes", 0).is_connected
    assert asked == [starter.started[1].pid]
    games.close_all()


def test_each_copy_has_a_port_of_its_own(
    games: EmuHawkGames, starter: Starter, tmp_path: Path
) -> None:
    for index in range(3):
        games.make_copy(tmp_path / "game.nes", index)
    ports = {
        part for program in starter.started for part in program.line if "--socket_port=" in part
    }
    assert len(ports) == 3
    games.close_all()


def test_making_a_copy_again_ends_its_old_program(
    games: EmuHawkGames, starter: Starter, tmp_path: Path
) -> None:
    games.make_copy(tmp_path / "game.nes", 1)
    games.make_copy(tmp_path / "game.nes", 1)
    assert [program.ended for program in starter.started] == [True, False]
    games.close_all()


def test_closing_the_copies_ends_them_and_leaves_the_shown_game(
    games: EmuHawkGames, starter: Starter, tmp_path: Path
) -> None:
    games.open_game(tmp_path / "game.nes")
    games.make_copy(tmp_path / "game.nes", 0)
    games.make_copy(tmp_path / "game.nes", 1)
    games.close_copies()
    assert [program.ended for program in starter.started] == [False, True, True]
    games.close_all()
    assert all(program.ended for program in starter.started)


def test_opening_another_game_ends_the_one_shown(
    games: EmuHawkGames, starter: Starter, tmp_path: Path
) -> None:
    games.open_game(tmp_path / "one.nes")
    games.open_game(tmp_path / "two.nes")
    assert [program.ended for program in starter.started] == [True, False]
    games.close_all()


def test_an_emuhawk_that_never_dials_is_ended_and_said(
    games: EmuHawkGames, starter: Starter, tmp_path: Path
) -> None:
    starter.dial = False
    with pytest.raises(AdapterError):
        games.make_copy(tmp_path / "game.nes", 0)
    assert starter.started[0].ended is True


def test_with_no_emuhawk_chosen_nothing_is_started(tmp_path: Path, starter: Starter) -> None:
    games = EmuHawkGames(
        Launcher(tmp_path, lambda: None, starter, env={}, home=tmp_path), starter=starter
    )
    with pytest.raises(AdapterError, match="EmuHawk"):
        games.open_game(tmp_path / "game.nes")
    assert starter.started == []


def test_the_hidden_window_setting_is_windows_own_or_nothing() -> None:
    made = hidden_window()
    if sys.platform == "win32":
        assert made is not None
        assert made.wShowWindow == 0
    else:
        assert made is None


# --- found by the review of stage 1 (T-768) -------------------------------------------------


def test_one_copy_can_be_closed_and_its_program_is_ended(
    games: EmuHawkGames, starter: Starter, tmp_path: Path
) -> None:
    for index in range(2):
        games.make_copy(tmp_path / "game.nes", index)
    games.close_copy(1)
    assert [program.ended for program in starter.started] == [False, True]
    games.close_copy(1)  # already gone: nothing to do
    games.close_copy(7)  # never made: nothing to do
    assert [program.ended for program in starter.started] == [False, True]


def test_copies_are_started_below_normal_priority_on_windows(
    games: EmuHawkGames, starter: Starter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The copies must not make the PC sluggish for the person using it."""
    from ai_goblin_gamer.ui import emuhawk_games as module  # noqa: PLC0415

    assert module.BELOW_NORMAL == 0x4000  # Windows' BELOW_NORMAL_PRIORITY_CLASS
    monkeypatch.setattr(module, "ON_WINDOWS", True)
    monkeypatch.setattr(module, "hidden_window", lambda: None)
    games.make_copy(tmp_path / "game.nes", 0)
    games.open_game(tmp_path / "game.nes")
    assert starter.started[0].options["creationflags"] == 0x4000
    assert "creationflags" not in starter.started[1].options  # the watched one runs as usual


def test_elsewhere_no_priority_is_asked_for(
    games: EmuHawkGames, starter: Starter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai_goblin_gamer.ui import emuhawk_games as module  # noqa: PLC0415

    monkeypatch.setattr(module, "ON_WINDOWS", False)
    games.make_copy(tmp_path / "game.nes", 0)
    assert "creationflags" not in starter.started[0].options


# --- copies that stay out of sight and out of reach (T-773, the user's first evening) -------


def test_a_copy_gets_a_config_of_its_own_that_ignores_the_keyboard(
    games: EmuHawkGames, starter: Starter, tmp_path: Path, exe: Path
) -> None:
    """The user's EmuHawk had "Accept background input" on: their typing reached every copy."""
    theirs = {"AcceptBackgroundInput": True, "PreferredCores": {"NES": "quickerNES"}, "X": 1}
    (exe.parent / "config.ini").write_text(json.dumps(theirs), encoding="utf-8")
    game = tmp_path / "game.nes"
    games.make_copy(game, 0)
    games.open_game(game)
    copy, shown = starter.started
    option = next(part for part in copy.line if part.startswith("--config="))
    assert copy.line[-1] == str(game)  # the game stays last
    made = json.loads(Path(option.split("=", 1)[1]).read_text(encoding="utf-8"))
    assert made == {
        "AcceptBackgroundInput": False,
        "AcceptBackgroundInputControllerOnly": False,
        "PreferredCores": {"NES": "quickerNES"},  # everything else is as the user has it
        "X": 1,
    }
    assert Path(option.split("=", 1)[1]).parent == tmp_path  # in the app's folder, not theirs
    assert json.loads((exe.parent / "config.ini").read_text(encoding="utf-8")) == theirs
    assert not any(part.startswith("--config=") for part in shown.line)  # the watched one is theirs


def test_with_no_config_yet_a_copy_still_ignores_the_keyboard(
    games: EmuHawkGames, starter: Starter, tmp_path: Path
) -> None:
    games.make_copy(tmp_path / "game.nes", 0)
    option = next(part for part in starter.started[0].line if part.startswith("--config="))
    made = json.loads(Path(option.split("=", 1)[1]).read_text(encoding="utf-8"))
    assert made == {"AcceptBackgroundInput": False, "AcceptBackgroundInputControllerOnly": False}


@pytest.mark.parametrize("content", ["{not json", "[1, 2]", ""])
def test_a_config_that_cannot_be_read_is_left_alone(
    games: EmuHawkGames, starter: Starter, tmp_path: Path, exe: Path, content: str
) -> None:
    (exe.parent / "config.ini").write_text(content, encoding="utf-8")
    games.make_copy(tmp_path / "game.nes", 0)
    assert not any(part.startswith("--config=") for part in starter.started[0].line)


def test_every_window_of_a_copy_is_hidden_once_it_has_dialled_in(
    tmp_path: Path, exe: Path, starter: Starter
) -> None:
    """A copy's own window starts hidden, but its Lua Console did not: the user saw one for
    every copy."""
    hidden: list[int] = []
    launcher = Launcher(tmp_path, lambda: exe, starter)
    games = EmuHawkGames(
        launcher, starter=starter, accept_timeout=1.0, reply_timeout=2.0, hide=hidden.append
    )
    try:
        games.make_copy(tmp_path / "game.nes", 0)
        games.open_game(tmp_path / "game.nes")
        games.make_copy(tmp_path / "game.nes", 1)
        assert hidden == [starter.started[0].pid, starter.started[2].pid]  # never the watched one
    finally:
        games.close_all()


def test_hiding_windows_does_nothing_off_windows() -> None:
    from ai_goblin_gamer.ui import emuhawk_games as module  # noqa: PLC0415

    if sys.platform != "win32":
        assert module.hide_windows(1) == 0
