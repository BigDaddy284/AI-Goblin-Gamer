"""T-816: which copies a game is practised on. The engine is used only where it plays exactly
as EmuHawk does; both are made up here."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from room_game import PAD, Rooms

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage
from ai_goblin_gamer.adapters.nes_engine import BUTTONS
from ai_goblin_gamer.core import AdapterError, Button
from ai_goblin_gamer.ui.engine_copies import CHECK_STEPS, PracticeCopies

GAME = Path("a game.nes")


class Off(Rooms):
    """Plays as ``Rooms`` does, but for one thing after a while."""

    def __init__(self, what: str = "", after: int = 40) -> None:
        super().__init__()
        self.what, self.after = what, after

    def _do_screen(self) -> ScreenImage:
        shown = super()._do_screen()
        if self.what == "picture" and self.frame > self.after:
            return ScreenImage(shown.width, shown.height, b"\0" + shown.pixels[1:])
        return shown

    def _do_advance_frames(self, count: int) -> None:
        super()._do_advance_frames(count)
        if self.what == "memory" and self.frame > self.after:
            self.ram[5] = 1


class Bench:
    """Both kinds of copy, and what was asked of them."""

    def __init__(self, tmp_path: Path, engine: str = "") -> None:
        self.start = tmp_path / "start.State"
        first = Rooms()
        first.connect()
        first.take_over()
        first.save_state_file(self.start)
        self.asked: list[str] = []
        self.engine, self.library = engine, Path("dll")
        self.emuhawk_fails = 0
        self.engines: list[Rooms] = []
        self.copies = PracticeCopies(
            lambda: Path("EmuHawk.exe"),
            self.emuhawk,
            lambda index: self.asked.append(f"close {index}"),
            lambda: self.asked.append("close all"),
            lambda: self.start,
            engine_copy=self.make_engine,
            find_library=lambda exe: self.library,
        )

    def emuhawk(self, path: Path, index: int) -> EmulatorAdapter:
        self.asked.append(f"emuhawk {index}")
        if self.emuhawk_fails:
            self.emuhawk_fails -= 1
            raise AdapterError("EmuHawk did not connect")
        made = Rooms()
        made.connect()
        return made

    def make_engine(self, library: Path, path: Path) -> EmulatorAdapter:
        if self.engine == "unknown":
            raise AdapterError("Unsupported mapper")
        made = Off(self.engine)
        self.engines.append(made)
        return made


def test_a_game_that_plays_the_same_is_practised_on_the_engine(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    bench = Bench(tmp_path)
    with caplog.at_level(logging.INFO, "ai_goblin_gamer"):
        made = [bench.copies.make_copy(GAME, index) for index in range(3)]
    assert all(isinstance(copy, Off) and copy.is_connected for copy in made)
    assert bench.asked.count("emuhawk 0") == 1  # compared once, and that EmuHawk is ended
    assert bench.asked[bench.asked.index("emuhawk 0") + 1] == "close 0"
    assert not bench.engines[0].is_connected  # as is the engine it was compared with
    assert "exactly as EmuHawk does" in caplog.text
    assert not any(copy.wrote for copy in bench.engines)


@pytest.mark.parametrize("what", ["memory", "picture"])
def test_one_difference_and_the_game_is_practised_in_emuhawk(
    tmp_path: Path, what: str, caplog: pytest.LogCaptureFixture
) -> None:
    bench = Bench(tmp_path, what)
    with caplog.at_level(logging.INFO, "ai_goblin_gamer"):
        made = [bench.copies.make_copy(GAME, index) for index in range(2)]
    assert [type(copy) for copy in made] == [Rooms, Rooms]
    assert bench.asked.count("emuhawk 0") == 2  # one to compare, then the copy itself
    assert f"the {what} differs after" in caplog.text
    assert not bench.engines[0].is_connected


def test_a_difference_at_the_last_step_is_seen(tmp_path: Path) -> None:
    bench = Bench(tmp_path, "picture")
    make = bench.make_engine

    def late(library: Path, path: Path) -> EmulatorAdapter:
        made = make(library, path)
        assert isinstance(made, Off)
        made.after = 4 * CHECK_STEPS - 1
        return made

    bench.copies._engine_copy = late
    assert type(bench.copies.make_copy(GAME, 0)) is Rooms


def test_a_game_the_engine_does_not_know_is_practised_in_emuhawk(tmp_path: Path) -> None:
    bench = Bench(tmp_path, "unknown")
    assert type(bench.copies.make_copy(GAME, 0)) is Rooms
    assert bench.asked.count("emuhawk 0") == 1  # nothing extra was started


@pytest.mark.parametrize("why", ["another console", "no library", "no start"])
def test_without_an_engine_for_it_all_is_as_before(tmp_path: Path, why: str) -> None:
    bench = Bench(tmp_path)
    path = GAME
    if why == "another console":
        path = Path("a game.sfc")
    elif why == "no library":
        bench.copies._find = lambda exe: None
    else:
        bench.copies._start = lambda: None
    assert type(bench.copies.make_copy(path, 1)) is Rooms
    assert [a for a in bench.asked if a.startswith("emuhawk")] == ["emuhawk 1"]
    assert bench.engines == []


def test_an_emuhawk_that_will_not_start_decides_nothing(tmp_path: Path) -> None:
    bench = Bench(tmp_path)
    bench.emuhawk_fails = 1
    with pytest.raises(AdapterError, match="did not connect"):
        bench.copies.make_copy(GAME, 0)
    assert not any(copy.is_connected for copy in bench.engines)
    assert isinstance(bench.copies.make_copy(GAME, 0), Off)  # looked at again


def test_copies_are_ended_one_by_one_and_all_together(tmp_path: Path) -> None:
    bench = Bench(tmp_path)
    made = [bench.copies.make_copy(GAME, index) for index in range(3)]
    bench.copies.close_copy(1)
    assert [copy.is_connected for copy in made] == [True, False, True]
    again = bench.copies.make_copy(GAME, 0)  # a copy made again ends the one before
    assert not made[0].is_connected
    bench.copies.close_copies()
    assert not again.is_connected
    assert not made[2].is_connected
    assert bench.asked[-1] == "close all"


def test_only_moves_practice_makes_are_compared(tmp_path: Path) -> None:
    """EmuHawk leaves one of two opposite directions out; the engine does not (seen on our
    side: a game was taken for a different one after 23 moves)."""
    bench = Bench(tmp_path)
    held: list[frozenset[str]] = []

    class Seen(Off):
        def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
            held.append(frozenset(button.name.split()[-1] for button in pressed))
            super()._do_set_buttons(pressed)

    bench.copies._engine_copy = lambda library, path: Seen()
    bench.copies.make_copy(GAME, 0)
    assert len(set(held)) > 10
    assert not any({"Left", "Right"} <= names or {"Up", "Down"} <= names for names in held)


def test_the_made_up_pad_is_the_consoles() -> None:
    assert set(PAD) == set(BUTTONS)
