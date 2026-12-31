import contextlib
import logging
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from ai_goblin_gamer import __version__, cli
from ai_goblin_gamer.adapters.bizhawk import bridge_script
from ai_goblin_gamer.cli import PROG, main


def run_module(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "ai_goblin_gamer", *args],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_cli_version_in_process(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"{PROG} {__version__}"


def test_cli_module_version_subprocess() -> None:
    result = run_module("--version")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"{PROG} {__version__}"


def test_cli_unknown_argument_fails(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--bogus"])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert "--bogus" in captured.err
    assert "unrecognized arguments" in captured.err
    assert captured.out == ""


def test_cli_unknown_argument_subprocess() -> None:
    result = run_module("--bogus")
    assert result.returncode == 2
    assert "--bogus" in result.stderr
    assert result.stdout == ""


def test_cli_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert out.startswith(f"usage: {PROG}")
    assert "--version" in out
    assert "learns a retro game" in out


def test_cli_no_arguments(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    out = capsys.readouterr().out
    assert f"{PROG} {__version__}" in out
    assert "--help" in out


def test_cli_rejects_positional(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["play"])
    assert exc.value.code == 2
    assert "play" in capsys.readouterr().err


def test_export_bridge(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--export-bridge", str(tmp_path), "--port", "40001"]) == 0
    written = (tmp_path / "goblin_bridge.lua").read_text(encoding="utf-8")
    assert written == bridge_script()
    out = capsys.readouterr().out
    assert "--socket_ip=127.0.0.1 --socket_port=40001" in out


def test_export_bridge_needs_a_folder(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--export-bridge", str(tmp_path / "missing")])
    assert exc.value.code == 2
    assert "not a folder" in capsys.readouterr().err


@pytest.mark.parametrize("port", ["0", "70000", "abc", "-5"])
def test_bad_port(port: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--port", port])
    assert exc.value.code == 2
    assert "port" in capsys.readouterr().err


# --- --self-check (T-621a) ------------------------------------------------------------------


def tree(folder: Path) -> list[str]:
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*"))


def test_self_check_in_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "AIGoblinGamer" / "notebooks"
    monkeypatch.setattr(cli, "default_folder", lambda: folder)
    assert main(["--self-check"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"{PROG} {__version__}: checking this copy of the app"
    assert [line.split(":")[0] for line in lines[1:-1]] == [
        "PASS  Version",
        "PASS  Offline guard",
        "PASS  Window toolkit",
        "PASS  Video encoder",
        "PASS  EmuHawk script",
        "PASS  Value maps",
        "PASS  Learning engine",
        "PASS  Practice program",
        "PASS  Graphics card search",  # new (T-844)
        "PASS  Data folder",
    ]
    assert str(folder) in lines[-2]
    # was: "All 6 checks passed." (T-621a), "All 8 checks passed." (T-768), "All 9" (T-844)
    assert lines[-1] == "All 10 checks passed."
    assert tree(tmp_path) == []


def test_self_check_failing_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    file = tmp_path / "notebooks"
    file.write_text("not a folder", encoding="utf-8")
    monkeypatch.setattr(cli, "default_folder", lambda: file)
    assert main(["--self-check"]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert (
        lines[-2]
        == f"FAIL  Data folder: {file} is a file, not a folder, so notebooks can't be kept there"
    )
    # was: 5 passes, "1 of 6 checks failed." (T-621a)
    assert sum(line.startswith("PASS  ") for line in lines) == 9  # was: 7 (T-816), 8 (T-844)
    assert lines[-1] == "1 of 10 checks failed."  # was: "1 of 8" (T-816), "1 of 9" (T-844)
    assert file.read_text(encoding="utf-8") == "not a folder"


def test_self_check_takes_no_value(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--self-check", "somewhere"])
    assert exc.value.code == 2
    assert "somewhere" in capsys.readouterr().err


def test_self_check_in_a_new_process(tmp_path: Path) -> None:
    env = dict(os.environ)
    env.update(
        {
            "XDG_DATA_HOME": str(tmp_path),
            "LOCALAPPDATA": str(tmp_path),
            "QT_QPA_PLATFORM": "offscreen",
        }
    )
    result = subprocess.run(
        [sys.executable, "-m", "ai_goblin_gamer", "--self-check"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env=env,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    lines = result.stdout.splitlines()
    # the heading, ten checks and the summary (was: 8, T-621a; 10, T-768; 11, T-844)
    assert len(lines) == 12
    assert all(line.startswith("PASS  ") for line in lines[1:-1])
    assert str(tmp_path / "AIGoblinGamer" / "notebooks") in lines[-2]
    # was: "All 6 checks passed." (T-621a), "All 8 checks passed." (T-768), "All 9" (T-844)
    assert lines[-1] == "All 10 checks passed."
    assert tree(tmp_path) == []


# --- the app's log (T-623a) -----------------------------------------------------------------


@pytest.fixture
def app_log() -> logging.Logger:
    """The app's logger, with no app handler yet (the suite puts it back after each test)."""
    log = logging.getLogger("ai_goblin_gamer")
    for handler in [h for h in log.handlers if isinstance(h, cli._AppLogHandler)]:
        log.removeHandler(handler)
    return log


def test_logging_is_set_up_once_to_standard_error(
    app_log: logging.Logger, capsys: pytest.CaptureFixture[str]
) -> None:
    before = list(app_log.handlers)
    first = cli.log_to_stderr()
    assert cli.log_to_stderr() is first
    assert [h for h in app_log.handlers if h not in before] == [first]
    assert app_log.level == logging.INFO
    logging.getLogger("ai_goblin_gamer.lab").info("the lab starts")
    err = capsys.readouterr().err
    assert re.fullmatch(
        r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3} INFO ai_goblin_gamer\.lab: the lab starts\n", err
    ), err


@pytest.mark.parametrize("args", [["--version"], ["--self-check"], []])
def test_other_commands_set_no_logging_up(
    app_log: logging.Logger, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    monkeypatch.setattr(cli, "default_folder", lambda: tmp_path)
    before = list(app_log.handlers)
    with contextlib.suppress(SystemExit):
        main(args)
    assert app_log.handlers == before


def test_the_window_and_checks_set_logging_up(
    app_log: logging.Logger, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai_goblin_gamer.ui import app  # noqa: PLC0415

    monkeypatch.setattr(app, "run_window", lambda *a, **k: 0)
    monkeypatch.setattr(cli, "check_bizhawk", lambda *a: 0)
    monkeypatch.setattr(cli, "demonstrate_bizhawk", lambda *a: 0)
    for args in (["--window"], ["--check-bizhawk", "r.txt"], ["--demonstrate", "r.txt"]):
        for handler in [h for h in app_log.handlers if isinstance(h, cli._AppLogHandler)]:
            app_log.removeHandler(handler)
        assert main(args) == 0
        assert any(isinstance(h, cli._AppLogHandler) for h in app_log.handlers), args


# --- T-712: the app's log cuts a message of unbounded length ---------------------------------


def test_t6_the_app_log_cuts_a_long_message_and_leaves_one_at_the_limit(
    app_log: logging.Logger, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    assert cli.LOG_LINE_MOST == 4000
    cli.log_to_stderr()
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer")
    lab = logging.getLogger("ai_goblin_gamer.lab")
    lab.info("Recorded: %s", "x" * 9_990)  # 10,000 characters in all
    lab.info("y" * 4_000)
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 2
    head = "INFO ai_goblin_gamer.lab: "
    long, at_limit = (line.split(head, 1)[1] for line in lines)
    assert long == "Recorded: " + "x" * 3_990 + "... (6000 more characters)"
    assert at_limit == "y" * 4_000  # at the limit: left alone
    # The record itself is not changed: another handler still has the whole message.
    assert [len(r.getMessage()) for r in caplog.records] == [10_000, 4_000]


def test_t6_a_long_message_with_a_traceback_keeps_the_traceback_whole(
    app_log: logging.Logger, capsys: pytest.CaptureFixture[str]
) -> None:
    cli.log_to_stderr()
    try:
        raise ValueError("z" * 5_000)
    except ValueError:
        logging.getLogger("ai_goblin_gamer.lab").exception("failed: %s", "w" * 5_000)
    err = capsys.readouterr().err
    first, *rest = err.splitlines()
    assert first.endswith("w" * (4_000 - len("failed: ")) + "... (1008 more characters)")
    assert rest[0] == "Traceback (most recent call last):"
    assert rest[-1] == "ValueError: " + "z" * 5_000
