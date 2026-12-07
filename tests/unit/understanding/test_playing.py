"""T-736 Part A (AC 1): is the game still being played? Every game here is scripted in the test;
nothing in it is any real game's."""

from __future__ import annotations

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
)
from ai_goblin_gamer.understanding import (
    PLAY_START,
    Notebook,
    PlayStart,
    in_play,
    play_sign,
)
from ai_goblin_gamer.understanding.controls import Press
from ai_goblin_gamer.understanding.starting import StartPress

GAME = GameId("TEST", "crc32", "00000736")
POS, OVER, NOISE, WALL = 0, 1, 2, 3
LEFT, RIGHT = Button("Left"), Button("Right")
SIGN = (("RAM", POS, "Right", "Left"),)


class Walker(EmulatorAdapter):
    """Right and Left move a position byte one a frame (it wraps around), until the game is over:
    then the pad moves nothing. When ``RAM[WALL]`` is not 0, walking onto that position puts
    the walker back at 0, as a character hit part-way through a hold restarts at its start."""

    def __init__(self) -> None:
        super().__init__()
        self.ram = bytearray(8)
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0

    def _do_connect(self) -> Capabilities:
        return Capabilities(frozenset(Capability), (MemoryRegion("RAM", 8, True),), (LEFT, RIGHT))

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            ram = self.ram
            ram[NOISE] = (ram[NOISE] + 7) % 256
            if not ram[OVER]:
                step = (RIGHT in self.held) - (LEFT in self.held)
                ram[POS] = (ram[POS] + step) % 256
                if ram[WALL] and ram[POS] == ram[WALL]:
                    ram[POS] = 0
            self.frame += 1

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return bytes(self.ram[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.ram[address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes(3))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        self.made += 1
        handle = StateHandle(f"w{self.made}")
        self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]

    def _do_power_on(self) -> None:
        self.ram[:] = bytes(8)
        self.frame = 0


def walker(pos: int = 100, *, over: bool = False, wall: int = 0) -> Walker:
    game = Walker()
    game.connect()
    game.ram[POS], game.ram[OVER], game.ram[WALL] = pos, int(over), wall
    game.advance_frames(3)
    return game


def moment(game: Walker) -> tuple[bytes, int, set[str], bool]:
    return bytes(game.ram), game.frame, set(game.states), bool(game.held)


def test_in_play_while_the_position_follows_the_two_buttons() -> None:
    game = walker()
    before = moment(game)
    assert in_play(game, SIGN) is True
    assert moment(game) == before  # put back exactly, no button held, no state left behind
    assert len(game.write_log) == 0


def test_not_in_play_after_the_game_ends() -> None:
    game = walker(over=True)
    before = moment(game)
    assert in_play(game, SIGN) is False
    assert moment(game) == before
    assert len(game.write_log) == 0


def test_no_play_sign_cant_be_judged() -> None:
    game = walker()
    before = moment(game)
    assert in_play(game, ()) is None
    assert moment(game) == before
    assert game.made == 0  # nothing was even saved


def test_a_byte_that_wraps_around_is_read_the_right_way() -> None:
    # From 0, Left takes the position to 236 (20 down) and Right to 20: 20 is above 236 as a
    # signed step modulo 256 (40 up), so the game is in play.
    game = walker(pos=0)
    assert in_play(game, SIGN) is True


def test_a_restart_part_way_through_a_hold_is_still_play() -> None:
    """Plan change (a): holding Right from 100, the walker reaches 110 and is put back at 0,
    so after 20 frames Right has it at 10 while Left has it at 80. Read once at the end, 10 is
    below 80; frame by frame, Right's 101 is above Left's 99 at the first frame."""
    game = walker(pos=100, wall=110)
    before = moment(game)
    assert in_play(game, SIGN) is True
    assert moment(game) == before
    # The single reads at the end, as the plan first had it, would say "not in play":
    back = game.save_state()
    game.set_buttons([RIGHT])
    game.advance_frames(20)
    raised = game.ram[POS]
    game.load_state(back)
    game.set_buttons([LEFT])
    game.advance_frames(20)
    lowered = game.ram[POS]
    game.load_state(back)
    game.release_state(back)
    assert (raised, lowered) == (10, 80)


def test_comparing_the_wrong_way_round_is_not_play() -> None:
    # The sign names the raising button first: with the two buttons swapped the raised read is
    # always below the lowered one, so no frame shows play.
    game = walker()
    assert in_play(game, (("RAM", POS, "Left", "Right"),)) is False


def test_any_one_byte_that_answers_is_enough() -> None:
    game = walker()
    signs = (("RAM", NOISE, "Right", "Left"), *SIGN)
    assert in_play(game, signs) is True
    assert in_play(game, (("RAM", NOISE, "Right", "Left"),)) is False


@pytest.mark.parametrize(
    "bad",
    [(("RAM", POS, "Right"),), (("RAM", "0", "Right", "Left"),), (("RAM", True, "R", "L"),)],
)
def test_a_damaged_sign_is_refused(bad: object) -> None:
    with pytest.raises(InvalidValueError):
        in_play(walker(), bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("frames", [0, -1, True, 2.5])
def test_bad_frames_are_refused(frames: object) -> None:
    with pytest.raises(InvalidValueError):
        in_play(walker(), SIGN, frames=frames)  # type: ignore[arg-type]


def test_play_sign_reads_the_how_play_starts_finding() -> None:
    book = Notebook(GAME)
    assert play_sign(book) == ()  # missing
    way = PlayStart(
        Frame(0),
        (),
        (StartPress(Button("Right"), Press.TAP, ("Left", "Right")),),
        Frame(40),
        20,
        20,
        opposed=SIGN,
    )
    book.record(way.to_finding())
    assert book.get(PLAY_START) is not None
    assert play_sign(book) == SIGN
    with pytest.raises(InvalidValueError):
        play_sign("notebook")  # type: ignore[arg-type]
