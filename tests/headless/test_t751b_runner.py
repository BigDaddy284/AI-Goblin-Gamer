"""T-751b: the runner stands in for the user before the lab starts (AC 10).

It powers the game on and searches its way into play, says so in one line, and the lab takes
over from there. Our own tiny cartridge (``tests/support/cartridge.py``), and a copy of it
whose pad moves nothing: nothing of any game.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from cartridge import PRG_BASE, cartridge_bytes, needs_headless

from ai_goblin_gamer import headless_run
from ai_goblin_gamer.player.demonstration import TITLES, no_sign_line

INC_POSITION = 0x8060  # INC POSITION, DEC POSITION: two bytes each, in the frame interrupt
DEC_POSITION = 0x8068
NOP = 0xEA


def still_cartridge(folder: Path) -> Path:
    """Our cartridge with Right and Left moving nothing: no moment shows play."""
    whole = bytearray(cartridge_bytes())
    for at in (INC_POSITION, DEC_POSITION):
        offset = 16 + at - PRG_BASE
        whole[offset : offset + 2] = bytes([NOP, NOP])
    path = folder / "still.nes"
    path.write_bytes(bytes(whole))
    return path


def _stand_in_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if "The runner stands in for the user" in line]


@needs_headless
def test_the_stand_in_line_is_said_once_before_the_lab_starts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from cartridge import write_cartridge  # noqa: PLC0415

    seen: list[tuple[bool, int, bool]] = []

    def lab(adapter: object, **_: object) -> object:
        # the lab is handed a game the runner brought to play and did not take over itself
        seen.append(
            (
                adapter.history.from_power_on,  # type: ignore[attr-defined]
                adapter.current_frame().number,  # type: ignore[attr-defined]
                adapter.handed_over,  # type: ignore[attr-defined]
            )
        )
        raise RuntimeError("enough")

    monkeypatch.setattr(headless_run, "demonstrate", lab)
    rom, log = write_cartridge(tmp_path), tmp_path / "run.log"
    code = headless_run.main(
        [
            *("--rom", str(rom), "--store", str(tmp_path / "store"), "--log", str(log)),
            *("--emulator", "cynes"),
        ]
    )
    out = capsys.readouterr()
    assert code != 0  # the lab stood in for here stopped with an error
    (printed,) = _stand_in_lines(out.out)
    assert printed.startswith(
        "The runner stands in for the user: it powered the game on and searched its way into play ("
    )
    assert printed.endswith("); the lab takes over from there")
    text = log.read_text(encoding="utf-8")
    (logged,) = _stand_in_lines(text)
    assert logged.endswith(printed)
    assert text.index(printed) < text.index("The lab starts")
    ((from_power_on, frame, handed),) = seen
    assert from_power_on
    assert f"frame {frame})" in printed
    assert not handed


@needs_headless
def test_a_game_with_no_play_still_runs_the_lab_which_says_it_cant_steer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rom, log = still_cartridge(tmp_path), tmp_path / "run.log"
    code = headless_run.main(
        [
            *("--rom", str(rom), "--store", str(tmp_path / "store"), "--log", str(log)),
            *("--practise-frames", "1", "--emulator", "cynes"),
        ]
    )
    out = capsys.readouterr()
    assert code == 0
    (printed,) = _stand_in_lines(out.out)
    assert "(0 press(es), frame " in printed
    assert f"2. {TITLES[1]}: not done" in out.out
    frame = int(printed.split("frame ")[1].split(")")[0])
    assert f"   {no_sign_line(frame)}" in out.out
    assert "Done: 1 of 7 steps done." in out.out
    text = log.read_text(encoding="utf-8")
    assert len(_stand_in_lines(text)) == 1
    assert text.index("The runner stands in for the user") < text.index("The lab starts")
