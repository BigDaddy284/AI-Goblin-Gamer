"""Starting EmuHawk for the user (T-625b): finding it, remembering it, and the Game tab's
button. Nothing is really started: a stand-in takes the place of the process call."""

from __future__ import annotations

import socket
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from mock_emuhawk import MockEmuHawk
from PySide6.QtWidgets import QApplication, QFileDialog

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.adapters.bizhawk import BizHawkAdapter, bridge_script
from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.ui import app as app_module
from ai_goblin_gamer.ui import emuhawk
from ai_goblin_gamer.ui.emuhawk import Launcher, LaunchError
from ai_goblin_gamer.ui.game_view import (
    ALREADY_CONNECTED_TEXT,
    NOT_CHOSEN_TEXT,
    OPEN_A_GAME_TEXT,
    OPEN_STATUS,
    STARTED_TEXT,
    GameView,
    waiting_text,
)
from ai_goblin_gamer.ui.main_window import MainWindow
from practice_adapter import PracticeAdapter


def program(folder: Path, name: str = "EmuHawk.exe") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(b"MZ")
    return path


class Started:
    """Stands in for the process call: keeps what would have been started."""

    def __init__(self, fail: OSError | None = None) -> None:
        self.calls: list[tuple[list[str], str]] = []
        self.fail = fail

    def __call__(self, line: list[str], *, cwd: str) -> None:
        if self.fail is not None:
            raise self.fail
        self.calls.append((list(line), cwd))


# --- finding and remembering ---------------------------------------------------------------


def test_remembered_and_read_back(tmp_path: Path) -> None:
    data = tmp_path / "data"
    assert emuhawk.remembered(data) is None  # nothing kept yet, and no folder
    exe = program(tmp_path / "Biz Hawk 2.11")
    emuhawk.remember(data, exe)
    assert emuhawk.remembered(data) == exe
    assert (data / "emuhawk_path.txt").read_text(encoding="utf-8") == f"{exe}\n"
    exe.unlink()
    assert emuhawk.remembered(data) is None  # it has gone
    (data / "emuhawk_path.txt").write_bytes(b"\xff\xfe")
    assert emuhawk.remembered(data) is None
    (data / "emuhawk_path.txt").write_text("", encoding="utf-8")
    assert emuhawk.remembered(data) is None


def test_only_a_file_called_emuhawk_is_ever_remembered_or_started(tmp_path: Path) -> None:
    other = program(tmp_path, "Other.exe")
    with pytest.raises(LaunchError, match=r"isn't a file called EmuHawk\.exe"):
        emuhawk.remember(tmp_path, other)
    (tmp_path / "emuhawk_path.txt").write_text(str(other), encoding="utf-8")
    assert emuhawk.remembered(tmp_path) is None
    started = Started()
    with pytest.raises(LaunchError, match=r"isn't a file called EmuHawk\.exe"):
        emuhawk.start(other, 47811, tmp_path, started)
    with pytest.raises(LaunchError):
        emuhawk.start(tmp_path / "EmuHawk.exe", 47811, tmp_path, started)  # not there
    with pytest.raises(LaunchError):
        emuhawk.remember(tmp_path, tmp_path)  # a folder
    assert started.calls == []
    assert emuhawk.is_emuhawk(program(tmp_path / "x", "emuhawk.EXE"))  # any case


def test_the_usual_places(tmp_path: Path) -> None:
    home = tmp_path / "home"
    files = tmp_path / "Program Files"
    env = {"ProgramFiles": str(files), "Other": "x"}
    assert emuhawk.find(tmp_path / "data", env, home) is None
    in_downloads = program(home / "Downloads" / "BizHawk-2.11.1-win-x64")
    assert emuhawk.find(tmp_path / "data", env, home) == in_downloads
    in_files = program(files / "BizHawk")
    assert emuhawk.find(tmp_path / "data", env, home) == in_files  # the most usual first
    places = emuhawk.usual_places(env, home)
    assert places[0] == files / "BizHawk" / "EmuHawk.exe"
    assert in_downloads in places
    assert len(places) == len(set(places))
    remembered = program(tmp_path / "mine")
    emuhawk.remember(tmp_path / "data", remembered)
    assert emuhawk.find(tmp_path / "data", env, home) == remembered  # the remembered one wins


# --- the script and the command line -----------------------------------------------------


def test_the_script_written_is_this_versions_every_time(tmp_path: Path) -> None:
    path = emuhawk.write_script(tmp_path / "data")
    assert path == tmp_path / "data" / "goblin_bridge.lua"
    assert path.read_bytes() == bridge_script().encode("utf-8")
    path.write_text("an older script", encoding="utf-8")
    assert emuhawk.write_script(tmp_path / "data").read_bytes() == bridge_script().encode("utf-8")


def test_the_command_line(tmp_path: Path) -> None:
    exe, script = tmp_path / "EmuHawk.exe", tmp_path / "goblin_bridge.lua"
    assert emuhawk.command(exe, 47811, script) == [
        str(exe),
        "--socket_ip=127.0.0.1",
        "--socket_port=47811",
        f"--lua={script}",
    ]
    for bad in (0, 65536, -1, True, "47811"):
        with pytest.raises(InvalidValueError):
            emuhawk.command(exe, bad, script)  # type: ignore[arg-type]


def test_starting_runs_that_program_from_its_own_folder_and_nothing_else(tmp_path: Path) -> None:
    exe = program(tmp_path / "Biz Hawk")
    started = Started()
    line = emuhawk.start(exe, 50123, tmp_path / "data", started)
    script = tmp_path / "data" / "goblin_bridge.lua"
    assert started.calls == [
        (
            [str(exe), "--socket_ip=127.0.0.1", "--socket_port=50123", f"--lua={script}"],
            str(exe.parent),
        )
    ]
    assert list(line) == started.calls[0][0]
    assert script.read_text(encoding="utf-8") == bridge_script()
    assert len(line) == 4  # no game file, nothing more


def test_a_start_that_fails_is_reported(tmp_path: Path) -> None:
    exe = program(tmp_path)
    with pytest.raises(LaunchError, match=r"couldn't start .*EmuHawk\.exe: not allowed"):
        emuhawk.start(exe, 50123, tmp_path / "data", Started(PermissionError("not allowed")))


# --- the launcher --------------------------------------------------------------------------


def launcher_in(
    tmp_path: Path, answers: list[Path | None], started: Started | None = None
) -> tuple[Launcher, list[int]]:
    asked: list[int] = []

    def choose() -> Path | None:
        asked.append(len(asked))
        return answers.pop(0)

    launcher = Launcher(
        tmp_path / "data", choose, started or Started(), env={}, home=tmp_path / "home"
    )
    return launcher, asked


def test_found_without_asking_asked_once_then_remembered(tmp_path: Path) -> None:
    exe = program(tmp_path / "somewhere")
    started = Started()
    launcher, asked = launcher_in(tmp_path, [exe], started)
    assert launcher.launch(40000) == exe
    assert asked == [0]
    assert launcher.launch(40001) == exe  # remembered: not asked again
    assert asked == [0]
    assert [call[0][2] for call in started.calls] == ["--socket_port=40000", "--socket_port=40001"]
    again, asked_again = launcher_in(tmp_path, [], started)  # the app opened another day
    assert again.launch(40002) == exe
    assert asked_again == []


def test_cancelling_starts_nothing(tmp_path: Path) -> None:
    started = Started()
    launcher, asked = launcher_in(tmp_path, [None], started)
    assert launcher.launch(40000) is None
    assert asked == [0]
    assert started.calls == []
    assert emuhawk.remembered(tmp_path / "data") is None


def test_a_remembered_program_that_has_gone_is_asked_for_again(tmp_path: Path) -> None:
    old = program(tmp_path / "old")
    new = program(tmp_path / "new")
    launcher, asked = launcher_in(tmp_path, [new])
    emuhawk.remember(tmp_path / "data", old)
    old.unlink()
    assert launcher.launch(40000) == new
    assert asked == [0]
    assert emuhawk.remembered(tmp_path / "data") == new


def test_asking_again_replaces_the_remembered_program(tmp_path: Path) -> None:
    first, second = program(tmp_path / "a"), program(tmp_path / "b")
    launcher, asked = launcher_in(tmp_path, [second, None])
    emuhawk.remember(tmp_path / "data", first)
    assert launcher.exe(ask=True) == second
    assert emuhawk.remembered(tmp_path / "data") == second
    assert launcher.exe(ask=True) is None  # cancelled: the remembered one stays
    assert emuhawk.remembered(tmp_path / "data") == second
    assert asked == [0, 1]


def test_choosing_something_else_is_refused(tmp_path: Path) -> None:
    launcher, _asked = launcher_in(tmp_path, [program(tmp_path, "Game.exe")])
    with pytest.raises(LaunchError):
        launcher.launch(40000)
    assert emuhawk.remembered(tmp_path / "data") is None


# --- the Game tab ----------------------------------------------------------------------------


@pytest.fixture
def tab(qapp: QApplication, tmp_path: Path) -> Iterator[Callable[..., tuple[GameView, Started]]]:
    views: list[GameView] = []

    def build(
        answers: list[Path | None],
        *,
        fail: OSError | None = None,
        adapters: list[Any] | None = None,
    ) -> tuple[GameView, Started]:
        started = Started(fail)
        launcher, _asked = launcher_in(tmp_path, answers, started)

        def make() -> EmulatorAdapter:
            adapter = BizHawkAdapter(port=0, accept_timeout=2, reply_timeout=2)
            if adapters is not None:
                adapters.append(adapter)
            return adapter

        view = GameView(make, launcher=launcher)
        view.show()
        views.append(view)
        return view, started

    yield build
    for view in views:
        view.disconnect_emulator()
        view.close()


def test_the_buttons_are_there_only_when_emuhawk_can_be_started(qapp: QApplication) -> None:
    plain = GameView(lambda: PracticeAdapter(1))
    plain.show()
    assert not plain.start_emuhawk_button.isVisible()
    assert not plain.change_emuhawk_button.isVisible()
    plain.start_emuhawk()  # does nothing
    plain.change_emuhawk()
    assert plain.adapter is None
    assert plain.waiting is None
    plain.close()


def test_start_emuhawk_listens_first_then_starts_it_with_the_port(
    tab: Callable[..., tuple[GameView, Started]], tmp_path: Path
) -> None:
    exe = program(tmp_path / "bizhawk")
    adapters: list[BizHawkAdapter] = []
    view, started = tab([exe], adapters=adapters)
    assert view.start_emuhawk_button.isVisible()
    assert view.start_emuhawk_button.text() == "Start EmuHawk"
    assert view.waiting is None
    view.start_emuhawk_button.click()
    assert view.waiting is adapters[0]  # listening, as if Connect had been pressed
    port = adapters[0].port
    assert port > 0
    ((line, folder),) = started.calls
    assert line[0] == str(exe)
    assert line[2] == f"--socket_port={port}"
    assert folder == str(exe.parent)
    assert view.info_label.text() == STARTED_TEXT
    view.start_emuhawk_button.click()  # again while waiting: the same port, no second listener
    assert len(adapters) == 1
    assert started.calls[1][0][2] == f"--socket_port={port}"


def test_waiting_says_to_press_the_button(tab: Callable[..., tuple[GameView, Started]]) -> None:
    view, _started = tab([])
    view.connect_emulator()
    assert view.info_label.text() == waiting_text(view.waiting.port, True)  # type: ignore[union-attr]
    assert "Press Start EmuHawk" in view.info_label.text()
    assert "socket_ip" in waiting_text(1234)  # without a launcher: how to start it by hand


def test_cancelling_the_question_starts_nothing_and_says_so(
    tab: Callable[..., tuple[GameView, Started]],
) -> None:
    view, started = tab([None])
    view.start_emuhawk()
    assert started.calls == []
    assert view.info_label.text() == NOT_CHOSEN_TEXT
    assert view.waiting is not None  # still listening, for a start by hand


def test_a_program_that_cant_be_started_is_said_not_raised(
    tab: Callable[..., tuple[GameView, Started]], tmp_path: Path
) -> None:
    view, started = tab([program(tmp_path / "b")], fail=OSError("blocked"))
    view.start_emuhawk()
    assert started.calls == []
    assert view.info_label.text().startswith("Couldn't start EmuHawk: couldn't start ")
    assert view.info_label.text().endswith("blocked")


def test_choosing_another_program_is_said_not_started(
    tab: Callable[..., tuple[GameView, Started]], tmp_path: Path
) -> None:
    view, started = tab([program(tmp_path, "Notepad.exe")])
    view.start_emuhawk()
    assert started.calls == []
    assert view.info_label.text().startswith("Couldn't start EmuHawk: ")
    assert "isn't a file called EmuHawk.exe" in view.info_label.text()


def test_when_the_port_is_taken_nothing_is_started(qapp: QApplication, tmp_path: Path) -> None:
    started = Started()
    launcher, asked = launcher_in(tmp_path, [program(tmp_path / "b")], started)
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        port = other.getsockname()[1]
        statuses: list[str] = []
        view = GameView(
            lambda: BizHawkAdapter(port=port), on_status=statuses.append, launcher=launcher
        )
        view.start_emuhawk()
        assert statuses[-1].startswith("Couldn't listen for the emulator: ")
        assert view.waiting is None
        assert started.calls == []
        assert asked == []
        view.close()


def test_change_asks_again_and_starts_nothing(
    tab: Callable[..., tuple[GameView, Started]], tmp_path: Path
) -> None:
    first, second = program(tmp_path / "a"), program(tmp_path / "b")
    view, started = tab([second, None, program(tmp_path, "Else.exe")])
    emuhawk.remember(tmp_path / "data", first)
    view.change_emuhawk_button.click()
    assert view.info_label.text() == f"EmuHawk will be started from {second}"
    assert emuhawk.remembered(tmp_path / "data") == second
    assert started.calls == []
    assert view.waiting is None
    view.change_emuhawk()  # cancelled: nothing changes
    assert view.info_label.text() == f"EmuHawk will be started from {second}"
    view.change_emuhawk()  # not EmuHawk
    assert view.info_label.text().startswith("That can't be used: ")
    assert emuhawk.remembered(tmp_path / "data") == second


def pump(qapp: QApplication, view: GameView, condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 5
    while not condition() and time.monotonic() < deadline:
        view.check_waiting()
        qapp.processEvents()
        time.sleep(0.01)


def test_emuhawk_open_without_a_game_says_open_one_then_connects(
    qapp: QApplication, tab: Callable[..., tuple[GameView, Started]], tmp_path: Path
) -> None:
    statuses: list[str] = []
    view, started = tab([program(tmp_path / "b")])
    view._on_status = statuses.append
    view.start_emuhawk()
    waiting = view.waiting
    assert isinstance(waiting, BizHawkAdapter)
    mock = MockEmuHawk(waiting.port)
    mock.system = "NULL"  # EmuHawk is open, no game yet: the script waits to greet
    mock.start()
    try:
        pump(qapp, view, lambda: view.info_label.text() == OPEN_A_GAME_TEXT)
        assert view.info_label.text() == OPEN_A_GAME_TEXT
        assert statuses[-1] == OPEN_STATUS
        assert statuses.count(OPEN_STATUS) == 1
        assert view.adapter is None
        view.info_label.setText("")
        view.start_emuhawk()  # EmuHawk is open already: a second one is not started
        assert len(started.calls) == 1
        assert view.info_label.text() == OPEN_A_GAME_TEXT
        for _ in range(20):  # still nothing: said once, and the window is never held up
            began = time.monotonic()
            view.check_waiting()
            assert time.monotonic() - began < 0.2
        assert statuses.count(OPEN_STATUS) == 1
        mock.system = "PRACTICE"  # the user opened a game
        pump(qapp, view, lambda: view.adapter is not None)
        assert view.adapter is waiting
        assert statuses[-1] == "Connected to PRACTICE game"
        view.start_emuhawk()
        assert view.info_label.text() == ALREADY_CONNECTED_TEXT
    finally:
        view.disconnect_emulator()
        mock.stop()
    assert mock.errors == []


# --- the window ---------------------------------------------------------------------------


def test_the_window_listens_as_it_opens_only_when_asked(qapp: QApplication, tmp_path: Path) -> None:
    made: list[BizHawkAdapter] = []

    def make() -> EmulatorAdapter:
        made.append(BizHawkAdapter(port=0, accept_timeout=2, reply_timeout=2))
        return made[-1]

    quiet = MainWindow(make)
    assert made == []
    assert quiet.game_view.waiting is None
    assert not quiet.game_view.start_emuhawk_button.isVisibleTo(quiet)
    quiet.close()
    launcher, _asked = launcher_in(tmp_path, [])
    window = MainWindow(make, launcher=launcher, listen_at_once=True)
    try:
        assert window.game_view.waiting is made[0]
        assert made[0].poll_bridge() is False  # listening
        assert window.game_view.launcher is launcher
        assert window.game_view.start_emuhawk_button.isVisibleTo(window)
        assert "Press Start EmuHawk" in window.game_view.info_label.text()
    finally:
        window.close()
    assert made[0]._server is None  # closing the window stops listening


def test_the_file_question(monkeypatch: pytest.MonkeyPatch, qapp: QApplication) -> None:
    asked: list[tuple[str, str]] = []

    def dialog(parent: object, title: str, folder: str, kinds: str) -> tuple[str, str]:
        asked.append((title, kinds))
        return answers.pop(0), kinds

    answers = ["C:/BizHawk/EmuHawk.exe", ""]
    monkeypatch.setattr(QFileDialog, "getOpenFileName", dialog)
    assert app_module.ask_for_emuhawk() == Path("C:/BizHawk/EmuHawk.exe")
    assert app_module.ask_for_emuhawk() is None  # cancelled
    assert asked[0] == ("Where is EmuHawk.exe?", "EmuHawk (EmuHawk.exe)")
