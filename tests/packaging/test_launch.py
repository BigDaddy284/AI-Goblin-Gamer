"""The packaged app's entry point (T-621b): double-clicked, no console window stays open and
what it would print is kept in ``app.log``; from a command prompt it prints as before.

A stand-in plays Windows' console functions, so the decision and what follows from it are
checked on any machine; the real functions are only called on Windows.
"""

from __future__ import annotations

import io
import logging
import sys
from pathlib import Path

import launch
import pytest
from launch import LOG_LIMIT, let_go_of_console, open_log, opens_window


class FakeConsole:
    def __init__(self, processes: int) -> None:
        self.attached = processes
        self.freed = 0

    def processes(self) -> int:
        return self.attached

    def free(self) -> bool:
        self.freed += 1
        return True


@pytest.mark.parametrize(
    ("args", "window"),
    [
        ([], True),
        (["--window"], True),
        (["--self-check"], False),
        (["--window", "--port", "40000"], False),
        (["--check-bizhawk", "report.txt"], False),
        (["--version"], False),
    ],
)
def test_opens_window(args: list[str], window: bool) -> None:
    assert opens_window(args) is window


def test_double_clicked_lets_go_and_logs(tmp_path: Path) -> None:
    console = FakeConsole(processes=1)  # the console was made for the app alone
    log = tmp_path / "AIGoblinGamer" / "app.log"
    out, err = sys.stdout, sys.stderr
    stream = let_go_of_console(["--window"], console, log, "9.9rc1")
    try:
        assert stream is not None
        assert sys.stdout is stream
        assert sys.stderr is stream
        print("the lab says hello")
        print("an error", file=sys.stderr)
        text = log.read_text(encoding="utf-8")  # written as it goes, not only at the end
    finally:
        sys.stdout, sys.stderr = out, err
        if stream is not None:
            stream.close()
    assert console.freed == 1
    lines = text.splitlines()
    assert lines[0].startswith("--- AI Goblin Gamer 9.9rc1 started ")
    assert lines[1:] == ["the lab says hello", "an error"]


def test_from_a_command_prompt_keeps_printing(tmp_path: Path) -> None:
    console = FakeConsole(processes=2)  # the prompt shares its console
    out, err = sys.stdout, sys.stderr
    log = tmp_path / "app.log"
    assert let_go_of_console(["--window"], console, log, "1.0") is None
    assert console.freed == 0
    assert (sys.stdout, sys.stderr) == (out, err)
    assert not log.exists()


@pytest.mark.parametrize("args", [["--self-check"], ["--check-bizhawk", "r.txt"], ["--version"]])
def test_other_commands_keep_their_console(tmp_path: Path, args: list[str]) -> None:
    console = FakeConsole(processes=1)
    assert let_go_of_console(args, console, tmp_path / "app.log", "1.0") is None
    assert console.freed == 0
    assert not (tmp_path / "app.log").exists()


def test_no_console_at_all(tmp_path: Path) -> None:
    for console in (None, FakeConsole(processes=0)):
        assert let_go_of_console(["--window"], console, tmp_path / "app.log", "1.0") is None
    assert not (tmp_path / "app.log").exists()


def test_a_log_that_cant_be_opened_keeps_the_console(tmp_path: Path) -> None:
    blocker = tmp_path / "AIGoblinGamer"
    blocker.write_bytes(b"a file where the folder should be")
    console = FakeConsole(processes=1)
    out = sys.stdout
    assert let_go_of_console(["--window"], console, blocker / "app.log", "1.0") is None
    assert console.freed == 0
    assert sys.stdout is out


def test_the_log_is_added_to_and_started_afresh_when_long(tmp_path: Path) -> None:
    log = tmp_path / "app.log"
    with open_log(log) as stream:
        stream.write("first\n")
    with open_log(log) as stream:
        stream.write("second\n")
    assert log.read_text(encoding="utf-8") == "first\nsecond\n"
    log.write_text("x" * LOG_LIMIT, encoding="utf-8")
    with open_log(log) as stream:
        stream.write("still under\n")
    assert log.read_text(encoding="utf-8") == "x" * LOG_LIMIT + "still under\n"
    log.write_text("x" * (LOG_LIMIT + 1), encoding="utf-8")
    with open_log(log) as stream:
        stream.write("fresh\n")
    assert log.read_text(encoding="utf-8") == "fresh\n"


def test_run_opens_the_window_by_default(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: list[list[str]] = []

    def main(args: list[str]) -> int:
        seen.append(list(args))
        return 0

    monkeypatch.setattr("ai_goblin_gamer.cli.main", main)
    monkeypatch.setattr("ai_goblin_gamer.storage.default_folder", lambda: tmp_path / "n")
    monkeypatch.setattr(launch, "this_console", lambda: FakeConsole(processes=2))
    assert launch.run([]) == 0
    assert launch.run(["--self-check"]) == 0
    assert seen == [["--window"], ["--self-check"]]
    assert not (tmp_path / "app.log").exists()  # a shared console is kept


def test_run_double_clicked_logs_beside_the_data_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    console = FakeConsole(processes=1)
    monkeypatch.setattr("ai_goblin_gamer.cli.main", lambda args: print("window opened") or 0)
    monkeypatch.setattr("ai_goblin_gamer.storage.default_folder", lambda: tmp_path / "n")
    monkeypatch.setattr(launch, "this_console", lambda: console)
    out, err = sys.stdout, sys.stderr
    try:
        assert launch.run([]) == 0
    finally:
        for stream in {sys.stdout, sys.stderr} - {out, err}:
            stream.close()
        sys.stdout, sys.stderr = out, err
    assert console.freed == 1
    assert (tmp_path / "app.log").read_text(encoding="utf-8").endswith("\nwindow opened\n")


def test_this_console() -> None:
    console = launch.this_console()
    if sys.platform == "win32":
        assert isinstance(console, launch.WindowsConsole)
    else:
        assert console is None


@pytest.mark.skipif(sys.platform == "win32", reason="checks the refusal off Windows")
def test_windows_console_only_on_windows() -> None:
    with pytest.raises(OSError, match="only Windows"):
        launch.WindowsConsole()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows' own console functions")
def test_windows_console_counts_this_process() -> None:
    console = launch.WindowsConsole()
    assert console.processes() >= 0  # under a test runner there may be no console at all


def test_log_stream_is_text(tmp_path: Path) -> None:
    with open_log(tmp_path / "deep" / "er" / "app.log") as stream:
        assert isinstance(stream, io.TextIOBase)
        assert stream.line_buffering


def test_double_clicked_the_app_log_lands_in_app_log(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """T-623a: what the lab logs is kept in app.log when the window was double-clicked."""
    from ai_goblin_gamer import cli  # noqa: PLC0415

    log = logging.getLogger("ai_goblin_gamer")
    handlers, level = list(log.handlers), log.level

    def window(args: list[str]) -> int:
        cli.log_to_stderr()
        logging.getLogger("ai_goblin_gamer.ui.lab_worker").info("The lab starts")
        return 0

    monkeypatch.setattr("ai_goblin_gamer.cli.main", window)
    monkeypatch.setattr("ai_goblin_gamer.storage.default_folder", lambda: tmp_path / "n")
    monkeypatch.setattr(launch, "this_console", lambda: FakeConsole(processes=1))
    out, err = sys.stdout, sys.stderr
    try:
        assert launch.run([]) == 0
    finally:
        for handler in [h for h in log.handlers if h not in handlers]:
            log.removeHandler(handler)
        log.setLevel(level)
        for stream in {sys.stdout, sys.stderr} - {out, err}:
            stream.close()
        sys.stdout, sys.stderr = out, err
    lines = (tmp_path / "app.log").read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("--- AI Goblin Gamer ")
    assert lines[1].endswith(" INFO ai_goblin_gamer.ui.lab_worker: The lab starts")
