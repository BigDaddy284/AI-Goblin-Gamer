"""The "Start EmuHawk" launcher in the test build (Windows only: it is a batch file).

A copy of the Python interpreter stands in for EmuHawk.exe: the launcher only has to find it,
remember it and start it; the stand-in exits at once on EmuHawk's options.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

LAUNCHER = Path(__file__).parents[2] / "packaging" / "2 - Start EmuHawk.bat"

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="a Windows batch file")


def setup(tmp_path: Path) -> tuple[Path, Path]:
    build = tmp_path / "build"
    build.mkdir()
    # Same file under a name without spaces, so the test's own command line stays simple;
    # the launcher works from its own folder (%~dp0), whatever it is called.
    shutil.copy(LAUNCHER, build / "launcher.bat")
    emu_dir = tmp_path / "Some BizHawk (copy)"
    emu_dir.mkdir()
    emu = emu_dir / "EmuHawk.exe"
    shutil.copy(sys.executable, emu)
    return build, emu


def run(build: Path, *args: str, typed: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["cmd", "/c", str(build / "launcher.bat"), *args],
        input=typed,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_dropping_emuhawk_starts_it_and_remembers_it(tmp_path: Path) -> None:
    build, emu = setup(tmp_path)
    result = run(build, str(emu))
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"Starting EmuHawk: {emu}" in result.stdout
    assert (build / "emuhawk_path.txt").read_text().strip() == str(emu)


def test_a_remembered_emuhawk_is_used_with_a_dropped_game(tmp_path: Path) -> None:
    build, emu = setup(tmp_path)
    (build / "emuhawk_path.txt").write_text(f"{emu}\n")
    game = tmp_path / "my game.bin"
    game.write_bytes(b"")  # never read by the launcher; only its path is handed on
    result = run(build, str(game))
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"Starting EmuHawk: {emu}" in result.stdout
    assert "Open ROM" not in result.stdout  # the game was handed to EmuHawk


def test_it_asks_when_it_cant_find_emuhawk(tmp_path: Path) -> None:
    build, emu = setup(tmp_path)
    (build / "emuhawk_path.txt").write_text(str(tmp_path / "gone" / "EmuHawk.exe") + "\n")
    result = run(build, typed=f'"{emu}"\n')
    assert "doesn't exist" in result.stdout
    assert "drag EmuHawk.exe into this window" in result.stdout
    assert f"Starting EmuHawk: {emu}" in result.stdout
    assert (build / "emuhawk_path.txt").read_text().strip() == str(emu)
