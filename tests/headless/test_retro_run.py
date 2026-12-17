"""The runner with the stable-retro test emulator, and its choice of emulator (T-747b, AC 4)."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from cartridge import let_go_of_retro, needs_headless, needs_retro, write_cartridge

from ai_goblin_gamer import headless_run
from ai_goblin_gamer.adapters.retro import MISSING
from ai_goblin_gamer.core import GameId
from ai_goblin_gamer.player.demonstration import titles
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.understanding import PLAY_START, Notebook

ROOT = Path(__file__).resolve().parents[2]
BLOCK_RETRO = "import sys; sys.modules['stable_retro'] = None\n"  # as if not installed


@pytest.fixture(autouse=True)
def _let_go() -> Iterator[None]:
    yield
    let_go_of_retro()


def _one_line(text: str) -> str:
    lines = [line for line in text.splitlines() if line.strip()]
    assert len(lines) == 1, lines
    return lines[0]


def _first_log_line(log: Path) -> str:
    return log.read_text(encoding="utf-8").splitlines()[0]


@needs_retro
@pytest.mark.slow
def test_the_seven_steps_on_our_cartridge_with_stable_retro(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rom = write_cartridge(tmp_path)
    store, log = tmp_path / "store", tmp_path / "run.log"
    code = headless_run.main(
        [
            *("--rom", str(rom), "--store", str(store), "--log", str(log)),
            *("--practise-frames", "1", "--emulator", "retro"),
        ]
    )
    out = capsys.readouterr()
    assert code == 0, out.err
    assert ", with stable-retro" in out.out.splitlines()[0]
    for number, title in enumerate(titles(), start=1):  # T-755b plan change 4: was TITLES
        assert f"{number}. {title}: " in out.out  # every step said, whatever its outcome
    assert "Done: " in out.out
    text = log.read_text(encoding="utf-8")
    assert _first_log_line(log).endswith(
        "INFO ai_goblin_gamer.headless_run: The test emulator: stable-retro"
    )
    assert " INFO ai_goblin_gamer.headless_run: The lab starts" in text
    assert "ai_goblin_gamer.headless_run: Lab: 1. Connect to the emulator: done" in text
    assert "ai_goblin_gamer.headless_run: Recorded: " in text
    assert "ai_goblin_gamer.headless_run: The lab finished after " in text
    assert "ai_goblin_gamer.understanding.starting: Reaching play" in text
    files = list(store.glob("NES-sha1-*.sqlite"))
    assert len(files) == 1
    digest = files[0].stem.removeprefix("NES-sha1-")
    with GameStore(store, GameId("NES", "sha1", digest)) as kept:
        notebook = Notebook.load(kept)
    assert notebook.get(PLAY_START) is not None
    assert len(notebook) > 3


@needs_retro
def test_auto_takes_stable_retro_when_it_is_installed(tmp_path: Path) -> None:
    from ai_goblin_gamer.adapters.retro import RetroAdapter  # noqa: PLC0415

    assert headless_run.choose("auto") == "retro"
    adapter, store = headless_run._open(
        write_cartridge(tmp_path), tmp_path / "store", headless_run.choose("auto")
    )
    try:
        assert isinstance(adapter, RetroAdapter)
    finally:
        store.close()
        adapter.disconnect()


_AUTO_BLOCKED = (
    BLOCK_RETRO
    + "from ai_goblin_gamer import headless_run\n"
    + "print(headless_run.choose('auto'))\n"
    + "if len(sys.argv) > 1:\n"
    + "    adapter, store = headless_run._open(sys.argv[1], sys.argv[2], 'cynes')\n"
    + "    print(type(adapter).__name__)\n"
    + "    store.close(); adapter.disconnect()\n"
    + "print(sorted(m for m, v in sys.modules.items()"
    + " if m.split('.')[0] == 'stable_retro' and v is not None))\n"
)


def _blocked(*args: str) -> list[str]:
    done = subprocess.run(
        [sys.executable, "-c", _AUTO_BLOCKED, *args],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        cwd=ROOT,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.split()


def test_auto_takes_cynes_when_stable_retro_is_not_there() -> None:
    assert _blocked() == ["cynes", "[]"]


@needs_headless
def test_auto_opens_cynes_when_stable_retro_is_not_there(tmp_path: Path) -> None:
    rom = write_cartridge(tmp_path)
    assert _blocked(str(rom), str(tmp_path / "store")) == ["cynes", "HeadlessAdapter", "[]"]


def test_the_named_emulator_is_taken_whatever_is_installed() -> None:
    assert headless_run.choose("cynes") == "cynes"
    assert headless_run.choose("retro") == "retro"


def test_an_unknown_emulator_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        headless_run.main(["--rom", "x.nes", "--store", str(tmp_path), "--emulator", "fceux"])
    assert stopped.value.code == 2
    err = capsys.readouterr().err
    assert "--emulator" in err
    assert "invalid choice" in err


def test_stable_retro_missing_exits_with_one_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "stable_retro", None)  # import now fails, as if missing
    rom = write_cartridge(tmp_path)
    code = headless_run.main(
        ["--rom", str(rom), "--store", str(tmp_path / "store"), "--emulator", "retro"]
    )
    out = capsys.readouterr()
    assert code == 1
    assert _one_line(out.err) == f"{headless_run.PROG}: {MISSING}"
    assert "pip install -e .[dev,headless]" in MISSING


@needs_retro
def test_a_game_stable_retro_cant_load_exits_with_one_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = tmp_path / "not-a-game.nes"
    other.write_bytes(b"no cartridge")
    log = tmp_path / "run.log"
    code = headless_run.main(
        ["--rom", str(other), "--store", str(tmp_path), "--log", str(log), "--emulator", "retro"]
    )
    out = capsys.readouterr()
    assert code == 1
    line = _one_line(out.err)
    assert line.startswith(f"{headless_run.PROG}: the retro emulator can't run {other}: ")
    assert line.removeprefix(f"{headless_run.PROG}: ") in log.read_text(encoding="utf-8")
