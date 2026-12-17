"""The runner of the seven steps on the test emulator (T-747, AC 5)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from cartridge import needs_headless, write_cartridge

from ai_goblin_gamer import headless_run
from ai_goblin_gamer.adapters.headless import MISSING
from ai_goblin_gamer.core import GameId
from ai_goblin_gamer.player.demonstration import titles
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.understanding import PLAY_START, Notebook


def _one_line(text: str) -> str:
    lines = [line for line in text.splitlines() if line.strip()]
    assert len(lines) == 1, lines
    return lines[0]


@needs_headless
@pytest.mark.slow
def test_the_seven_steps_on_our_cartridge_to_the_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rom = write_cartridge(tmp_path)
    store, log = tmp_path / "store", tmp_path / "run.log"
    code = headless_run.main(
        [
            *("--rom", str(rom), "--store", str(store), "--log", str(log)),
            *("--practise-frames", "1", "--emulator", "cynes"),
            # T-751b plan change 1 (E): the setback finder's long play now goes on past each go
            # that ends (it loads the starting point), so on our cartridge it plays its whole
            # 300,000 frames; a 6,000-frame round keeps this test near its old time. Was not given.
            *("--setback-frames", "6000"),
        ]
    )
    out = capsys.readouterr()
    assert code == 0
    for number, title in enumerate(titles(), start=1):  # T-755b plan change 4: was TITLES
        assert f"{number}. {title}: " in out.out  # every step said, whatever its outcome
    assert "Done: " in out.out
    # The log: as the window's worker writes it, in the app's own format.
    text = log.read_text(encoding="utf-8")
    assert " INFO ai_goblin_gamer.headless_run: The lab starts" in text
    assert "ai_goblin_gamer.headless_run: Lab: 1. Connect to the emulator: done" in text
    assert "ai_goblin_gamer.headless_run: Recorded: " in text
    assert "ai_goblin_gamer.headless_run: The lab finished after " in text
    assert "ai_goblin_gamer.understanding.starting: Reaching play" in text  # the lab's own lines
    # The notebook file, kept as the app keeps it.
    files = list(store.glob("NES-sha1-*.sqlite"))
    assert len(files) == 1
    digest = files[0].stem.removeprefix("NES-sha1-")
    with GameStore(store, GameId("NES", "sha1", digest)) as kept:
        notebook = Notebook.load(kept)
    assert notebook.get(PLAY_START) is not None
    assert len(notebook) > 3


def test_a_path_that_is_not_a_file_exits_with_one_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = headless_run.main(["--rom", str(tmp_path / "nothing.nes"), "--store", str(tmp_path)])
    out = capsys.readouterr()
    assert code != 0
    line = _one_line(out.err)
    assert line.startswith(f"{headless_run.PROG}: not a file: ")
    assert out.out == ""


def test_the_package_missing_exits_with_one_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "cynes", None)  # import cynes now fails, as if missing
    rom = write_cartridge(tmp_path)
    code = headless_run.main(
        ["--rom", str(rom), "--store", str(tmp_path / "store"), "--emulator", "cynes"]
    )
    out = capsys.readouterr()
    assert code != 0
    assert _one_line(out.err) == f"{headless_run.PROG}: {MISSING}"
    assert "pip install -e .[dev,headless]" in MISSING


@needs_headless
def test_a_game_the_emulator_cant_load_exits_with_one_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = tmp_path / "not-a-game.nes"
    other.write_bytes(b"no cartridge")
    log = tmp_path / "run.log"
    code = headless_run.main(
        ["--rom", str(other), "--store", str(tmp_path), "--log", str(log), "--emulator", "cynes"]
    )
    out = capsys.readouterr()
    assert code != 0
    line = _one_line(out.err)
    assert line.startswith(f"{headless_run.PROG}: the headless emulator can't run {other}: ")
    assert line.removeprefix(f"{headless_run.PROG}: ") in log.read_text(encoding="utf-8")


@needs_headless
def test_an_error_in_the_run_exits_non_zero_with_one_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: object, **__: object) -> object:
        raise RuntimeError("something broke")

    monkeypatch.setattr(headless_run, "demonstrate", broken)
    rom, log = write_cartridge(tmp_path), tmp_path / "run.log"
    code = headless_run.main(
        [
            *("--rom", str(rom), "--store", str(tmp_path / "store"), "--log", str(log)),
            *("--emulator", "cynes"),
        ]
    )
    out = capsys.readouterr()
    assert code != 0
    assert _one_line(out.err) == (
        f"{headless_run.PROG}: the run stopped with an error: RuntimeError: something broke"
    )
    text = log.read_text(encoding="utf-8")
    assert "The lab failed after " in text
    assert "Traceback" in text  # the whole story in the log


def test_practise_frames_must_be_at_least_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        headless_run.main(["--rom", "x.nes", "--store", str(tmp_path), "--practise-frames", "0"])
    assert stopped.value.code == 2
    assert "--practise-frames" in capsys.readouterr().err


def test_rom_and_store_are_required(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        headless_run.main([])
    assert stopped.value.code == 2
    assert "--rom" in capsys.readouterr().err
