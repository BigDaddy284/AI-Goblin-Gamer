"""T-816: which copies a game is practised on. The engine is used only where it plays exactly
as EmuHawk does; both are made up here."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest
from room_game import PAD, Rooms

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.adapters.nes_engine import BUTTONS
from ai_goblin_gamer.adapters.swift.program import CardProgram
from ai_goblin_gamer.core import AdapterError, Button, Capabilities
from ai_goblin_gamer.ui.engine_copies import (
    BACK_AT,
    CHECK_STEPS,
    FAILS_MOST,
    FAILS_WITHIN,
    KEEP_AT,
    PracticeCopies,
    card_program,
)

GAME = Path("a game.nes")


class Off(Rooms):
    """Plays as ``Rooms`` does, but for one thing after a while."""

    def __init__(self, what: str = "", after: int = 40) -> None:
        super().__init__()
        self.what, self.after = what, after
        self.failed = False  # as an engine copy says of itself once anything went wrong

    def _do_screen(self) -> ScreenImage:
        shown = super()._do_screen()
        if self.what == "picture" and self.frame > self.after:
            return ScreenImage(shown.width, shown.height, b"\0" + shown.pixels[1:])
        return shown

    def _do_advance_frames(self, count: int) -> None:
        super()._do_advance_frames(count)
        if self.what == "memory" and self.frame > self.after:
            self.ram[5] = 1
        if self.what == "breaks" and self.frame > self.after:
            raise AdapterError("the practice engine stopped answering")

    def _do_load_state(self, handle: StateHandle) -> None:
        super()._do_load_state(handle)
        if self.what == "states":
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
        self.emuhawk_breaks = False
        self.now = 0.0
        self.engines: list[Off] = []
        self.copies = PracticeCopies(
            lambda: Path("EmuHawk.exe"),
            self.emuhawk,
            lambda index: self.asked.append(f"close {index}"),
            lambda: self.asked.append("close all"),
            lambda: self.start,
            engine_copy=self.make_engine,
            find_library=lambda exe: self.library,
            clock=lambda: self.now,
        )

    def emuhawk(self, path: Path, index: int) -> EmulatorAdapter:
        self.asked.append(f"emuhawk {index}")
        if self.emuhawk_fails:
            self.emuhawk_fails -= 1
            raise AdapterError("EmuHawk did not connect")
        made = Off("breaks") if self.emuhawk_breaks else Rooms()
        made.connect()
        return made

    def fail(self, index: int) -> EmulatorAdapter:
        """Copy ``index`` breaks, and the farm makes it again."""
        self.engines[-1].failed = True
        self.copies.close_copy(index)
        return self.copies.make_copy(GAME, index)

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


def test_an_engine_that_brings_back_a_moment_wrongly_is_not_used(tmp_path: Path) -> None:
    """Practice from trouble spots goes by kept moments."""
    bench = Bench(tmp_path, "states")
    assert type(bench.copies.make_copy(GAME, 0)) is Rooms


def test_an_engine_that_breaks_while_it_is_compared_is_not_used(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    bench = Bench(tmp_path, "breaks")
    with caplog.at_level(logging.INFO, "ai_goblin_gamer"):
        made = [bench.copies.make_copy(GAME, index) for index in range(3)]
    assert [type(copy) for copy in made] == [Rooms] * 3
    assert len(bench.engines) == 1  # tried once
    assert "stopped answering" in caplog.text


def test_an_emuhawk_that_breaks_while_they_are_compared_decides_nothing(tmp_path: Path) -> None:
    bench = Bench(tmp_path)
    bench.emuhawk_breaks = True
    with pytest.raises(AdapterError, match="stopped answering"):
        bench.copies.make_copy(GAME, 0)
    bench.emuhawk_breaks = False
    assert isinstance(bench.copies.make_copy(GAME, 0), Off)


def test_an_engine_that_keeps_breaking_is_given_up_for_emuhawk(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    bench = Bench(tmp_path)
    bench.copies.make_copy(GAME, 0)
    with caplog.at_level(logging.INFO, "ai_goblin_gamer"):
        again = [bench.fail(0) for _ in range(FAILS_MOST)]
    assert [type(copy) for copy in again] == [Off] * (FAILS_MOST - 1) + [Rooms]
    assert "Practice goes on in hidden EmuHawks" in caplog.text
    assert type(bench.copies.make_copy(GAME, 1)) is Rooms


def test_a_copy_that_breaks_now_and_then_is_just_made_again(tmp_path: Path) -> None:
    bench = Bench(tmp_path)
    bench.copies.make_copy(GAME, 0)
    for _ in range(3 * FAILS_MOST):
        assert isinstance(bench.fail(0), Off)
        bench.now += FAILS_WITHIN / (FAILS_MOST - 1) + 1


def test_ending_copies_that_work_counts_for_nothing(tmp_path: Path) -> None:
    bench = Bench(tmp_path)
    for _ in range(3 * FAILS_MOST):  # Pause and Learn, again and again
        assert isinstance(bench.copies.make_copy(GAME, 0), Off)
        bench.copies.close_copies()


def test_an_engine_that_no_longer_starts_is_given_up_too(tmp_path: Path) -> None:
    bench = Bench(tmp_path)
    bench.copies.make_copy(GAME, 0)

    class Dead(Off):
        def _do_connect(self) -> Capabilities:
            raise AdapterError("the practice engine could not be started")

    bench.copies._engine_copy = lambda library, path: Dead()
    for _ in range(FAILS_MOST):
        with pytest.raises(AdapterError, match="could not be started"):
            bench.copies.make_copy(GAME, 0)
    assert type(bench.copies.make_copy(GAME, 0)) is Rooms


def test_a_new_starting_point_is_looked_at_afresh(tmp_path: Path) -> None:
    """ "Take over from here" again, perhaps with EmuHawk set to its other NES engine."""
    bench = Bench(tmp_path, "memory")
    assert type(bench.copies.make_copy(GAME, 0)) is Rooms
    bench.engine = ""
    assert type(bench.copies.make_copy(GAME, 0)) is Rooms  # the same start: not asked again
    bench.start.write_bytes(bench.start.read_bytes())
    os.utime(bench.start, ns=(1, 1))
    assert isinstance(bench.copies.make_copy(GAME, 0), Off)


def test_a_difference_at_the_last_step_is_seen(tmp_path: Path) -> None:
    bench = Bench(tmp_path, "picture")
    make = bench.make_engine

    def late(library: Path, path: Path) -> EmulatorAdapter:
        made = make(library, path)
        assert isinstance(made, Off)
        made.after = 4 * (CHECK_STEPS - (BACK_AT - KEEP_AT)) - 1  # those are played twice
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


def test_the_cards_program_is_started_out_of_the_way(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ai_goblin_gamer.ui.engine_copies.ON_WINDOWS", True)
    made = card_program()
    assert isinstance(made, CardProgram)
    assert made._options == {"creationflags": 0x08000000 | 0x00004000}
    monkeypatch.setattr("ai_goblin_gamer.ui.engine_copies.ON_WINDOWS", False)
    made = card_program()
    assert isinstance(made, CardProgram)
    assert made._options == {}
