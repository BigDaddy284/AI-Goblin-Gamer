"""Finding how play starts (T-512a), on a scripted game with opening screens."""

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
from ai_goblin_gamer.understanding import Confidence, Press
from ai_goblin_gamer.understanding.starting import PLAY_START, reach_play
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "0000512a")
SCREEN, POS, AIR, NOISE, WAIT, PREVIOUS, CHOICE = range(7)
BUTTONS = tuple(Button(n) for n in ("Left", "Right", "Jump", "Start", "Select"))
LEFT, RIGHT, JUMP, START, SELECT = BUTTONS


class Opening(EmulatorAdapter):
    """Opening screens, each left by a newly pressed button; then play, where three move."""

    def __init__(
        self, screens: tuple[Button, ...], *, dead: bool = False, menu: bool = False
    ) -> None:
        super().__init__()
        self.screens = screens
        self.dead = dead  # nothing ever responds
        self.menu = menu  # on the first screen, Left and Right change a choice once per press
        self.ram = bytearray(8)
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0

    def _do_connect(self) -> Capabilities:
        return Capabilities(frozenset(Capability), (MemoryRegion("RAM", 8, True),), BUTTONS)

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self._tick()
            self.frame += 1

    def _tick(self) -> None:
        ram = self.ram
        ram[NOISE] = (ram[NOISE] * 5 + 3) % 256
        mask = sum(1 << BUTTONS.index(b) for b in self.held)
        new = mask & ~ram[PREVIOUS]
        ram[PREVIOUS] = mask
        if self.dead:
            return
        if ram[WAIT]:
            ram[WAIT] -= 1
            return
        if ram[SCREEN] < len(self.screens):
            if self.menu and ram[SCREEN] == 0:
                for button, step in ((LEFT, 255), (RIGHT, 1), (SELECT, 2)):
                    if new & (1 << BUTTONS.index(button)):
                        ram[CHOICE] = (ram[CHOICE] + step) % 256
            if new & (1 << BUTTONS.index(self.screens[ram[SCREEN]])):
                ram[SCREEN] += 1
                ram[WAIT] = 10  # a short fade before the next screen takes input
            return
        ram[POS] = (ram[POS] + 2 * ((RIGHT in self.held) - (LEFT in self.held))) % 256
        if ram[AIR]:
            ram[AIR] -= 1
        elif JUMP in self.held:
            ram[AIR] = 12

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
        handle = StateHandle(f"s{self.made}")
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


def game(*screens: Button, dead: bool = False, menu: bool = False) -> Opening:
    adapter = Opening(screens, dead=dead, menu=menu)
    adapter.connect()
    return adapter


def test_one_opening_screen_is_left_and_play_found() -> None:
    adapter = game(START)
    start = reach_play(adapter)
    assert [(p.button, p.press) for p in start.presses] == [(START, Press.TAP)]
    assert start.responsive_before == ()  # Start acts once: holding it does no more
    assert start.responsive == ("Jump", "Left", "Right")
    assert start.found
    assert adapter.ram[SCREEN] == 1  # the game was left in play
    assert start.reached == adapter.current_frame()
    assert start.reached.number == start.frames + start.settle
    finding = start.to_finding()
    assert finding.subject == PLAY_START
    assert finding.confidence is Confidence.CONFIRMED
    assert finding.claim.startswith("Start tapped: afterwards 3 buttons steer the game")
    (evidence,) = finding.evidence
    (press,) = evidence.details["presses"]
    assert dict(press) == {
        "button": "Start",
        "press": "tapped",
        "responsive_after": ("Jump", "Left", "Right"),
    }
    assert tuple(evidence.details["responsive_before"]) == ()


def test_two_screens_in_a_row_take_two_presses_in_order() -> None:
    adapter = game(START, SELECT)
    start = reach_play(adapter)
    assert [p.button for p in start.presses] == [START, SELECT]
    assert start.presses[0].responsive_after == ()  # another opening screen
    assert start.responsive == ("Jump", "Left", "Right")
    assert adapter.ram[SCREEN] == 2


def test_presses_that_lead_nowhere_better_are_taken_back() -> None:
    # One press is allowed: Start leads to another opening screen, where no more buttons
    # respond than before, so the game is put back where it started.
    adapter = game(START, SELECT)
    start = reach_play(adapter, steps=1)
    assert start.presses == ()
    assert adapter.ram[SCREEN] == 0
    assert start.reached == Frame(0)
    assert adapter.states == {}


def test_a_menu_whose_buttons_act_once_is_not_play() -> None:
    # The first screen is a menu where Left and Right change a choice and Start begins:
    # every button there acts once, so more buttons are active on the menu than in play,
    # but none steers. Play is where holding a direction keeps moving.
    adapter = game(START, menu=True)
    start = reach_play(adapter)
    assert [p.button for p in start.presses] == [START]
    assert adapter.ram[SCREEN] == 1
    assert start.responsive == ("Jump", "Left", "Right")


def test_already_in_play_nothing_is_pressed() -> None:
    adapter = game()
    start = reach_play(adapter)
    assert start.presses == ()
    assert not start.found
    assert start.responsive == ("Jump", "Left", "Right")
    assert start.reached == Frame(0)
    assert start.describe().startswith("no press made more buttons steer; 3 already")
    assert start.to_finding().confidence is Confidence.UNKNOWN


def test_when_nothing_responds_play_is_not_found() -> None:
    adapter = game(START, dead=True)
    start = reach_play(adapter)
    assert start.presses == ()
    assert start.responsive == ()
    assert start.describe().startswith("not found:")
    finding = start.to_finding()
    assert finding.confidence is Confidence.UNKNOWN
    assert finding.claim.startswith("not found")


def test_only_buttons_are_pressed_and_nothing_is_left_behind() -> None:
    adapter = game(START, SELECT)
    reach_play(adapter)
    assert len(adapter.write_log) == 0
    assert adapter.history.clean
    assert adapter.states == {}  # every save state it made was let go


@pytest.mark.parametrize("seed", [13, 99])
def test_practice_game_play_is_reached_from_power_on(seed: int) -> None:
    adapter = PracticeAdapter(seed)
    adapter.connect()
    adapter.power_on()
    start = reach_play(adapter)
    assert start.found
    assert len(start.responsive) > len(start.responsive_before)
    assert adapter.history.clean
    assert len(adapter.write_log) == 0


@pytest.mark.parametrize(
    "bad", [{"frames": 0}, {"frames": True}, {"settle": -1}, {"steps": 0}, {"steps": 1.5}]
)
def test_bad_arguments_refused(bad: dict[str, object]) -> None:
    with pytest.raises(InvalidValueError):
        reach_play(game(START), **bad)  # type: ignore[arg-type]
