"""T-748d5 AC 10: the runner's ``--setback-frames A,B``: the rounds of step 2's setback finder,
checked like ``--practise-frames``; the app's when not given."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from cartridge import needs_headless, write_cartridge

from ai_goblin_gamer import headless_run
from ai_goblin_gamer.player.demonstration import Demonstration, DemoSettings
from ai_goblin_gamer.understanding import FIND_ROUNDS


@pytest.fixture
def ran(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Every ``run`` main asks for, with what it was given; nothing is played."""
    calls: list[dict[str, Any]] = []

    def run_spy(rom: Path, store: Path, **options: Any) -> int:
        calls.append(options)
        return 0

    monkeypatch.setattr(headless_run, "run", run_spy)
    return calls


@pytest.mark.parametrize(
    ("given", "rounds"),
    [("60000,300000", (60_000, 300_000)), ("500", (500,)), ("1,2,3", (1, 2, 3)), (None, None)],
)
def test_good_setback_frames_are_handed_on(
    given: str | None, rounds: tuple[int, ...] | None, ran: list[dict[str, Any]], tmp_path: Path
) -> None:
    argv = ["--rom", "x.nes", "--store", str(tmp_path)]
    if given is not None:
        argv += ["--setback-frames", given]
    assert headless_run.main(argv) == 0
    (options,) = ran
    assert options["setback_rounds"] == rounds


@pytest.mark.parametrize("bad", ["0", "500,0", "", "a", "5,", ",5", "-5", "1.5", "5;6", "5 6"])
def test_bad_setback_frames_are_refused(
    bad: str, ran: list[dict[str, Any]], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        headless_run.main(["--rom", "x.nes", "--store", str(tmp_path), "--setback-frames", bad])
    assert stopped.value.code == 2
    assert "--setback-frames" in capsys.readouterr().err
    assert ran == []


def test_setback_frames_reads_whole_numbers() -> None:
    assert headless_run.setback_frames("60000,300000") == (60_000, 300_000)
    assert headless_run.setback_frames(" 7 ") == (7,)
    for bad in ("0", "", "x", "1,,2", "-1", "+1", "\u00b2", "\u0663"):
        assert headless_run.setback_frames(bad) is None, bad


@needs_headless
@pytest.mark.parametrize(("rounds", "expected"), [(None, FIND_ROUNDS), ((700, 900), (700, 900))])
def test_run_gives_the_rounds_to_the_seven_steps(
    rounds: tuple[int, ...] | None,
    expected: tuple[int, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    given: list[DemoSettings] = []

    def demonstrate_spy(adapter: Any, store: Any, settings: DemoSettings) -> Demonstration:
        given.append(settings)
        return Demonstration(())

    monkeypatch.setattr(headless_run, "_demonstrate", demonstrate_spy)
    rom = write_cartridge(tmp_path)
    code = headless_run.run(
        rom, tmp_path / "store", practise_frames=5, setback_rounds=rounds, emulator="cynes"
    )
    assert code == 0
    (settings,) = given
    assert settings.setback_rounds == expected
    assert settings.practise_frames == 5
    assert settings == DemoSettings(practise_frames=5, setback_rounds=expected)
