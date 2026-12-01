import subprocess
import sys
from pathlib import Path

import pytest

from ai_goblin_gamer import __version__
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
