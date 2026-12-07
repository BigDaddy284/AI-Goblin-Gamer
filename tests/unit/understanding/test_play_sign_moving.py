"""T-736 Part F (AC 11): the sign of play must keep moving while held.

Every game here is scripted in the test and holds no fact of any game. ``Box`` has a title
where Select opens a box with a cursor and Start begins play. In the box Left and Right move
the cursor once per press, then again every 20 frames while held (a press counts from its
second frame held). In play Left and Right move a position one a frame while held. So the
cursor passes T-724's rule (a held button raises it, another lowers it, and held it ends
somewhere a tap doesn't) but moves at only one frame of a 20-frame hold; the position moves at
every frame.
"""

from __future__ import annotations

from typing import Any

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
from ai_goblin_gamer.understanding import Confidence, Press, learn_controls, starting
from ai_goblin_gamer.understanding.starting import (
    MIN_MOVES,
    PlayStart,
    StartPress,
    moving,
    opposed,
    reach_play,
    retrace_play,
)

SELECT, START, LEFT, RIGHT = (Button(n) for n in ("Select", "Start", "Left", "Right"))
BOX_BUTTONS = (SELECT, START, LEFT, RIGHT)  # Select first: the box is looked at first
MODE, CURSOR, POS, HELD, PAD, SPRING = range(6)
TITLE, IN_BOX, IN_PLAY = 0, 1, 2
REPEAT = 20  # frames between the cursor's moves while a direction is held


class Box(EmulatorAdapter):
    """See the module's docstring. With ``spring``, in play Left and Right move a byte of
    their own instead of the position: the first frame held it jumps 10 the button's way, then
    drifts back one a frame for the next four frames held."""

    def __init__(self, *, spring: bool = False) -> None:
        super().__init__()
        self.spring = spring
        self.ram = bytearray(8)
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0
        self._do_power_on()

    def _do_connect(self) -> Capabilities:
        return Capabilities(frozenset(Capability), (MemoryRegion("RAM", 8, True),), BOX_BUTTONS)

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GameId("TEST", "crc32", "00000736")

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self._tick()
            self.frame += 1

    def _tick(self) -> None:
        ram = self.ram
        mask = sum(1 << BOX_BUTTONS.index(b) for b in self.held)
        new = mask & ~ram[PAD]
        ram[PAD] = mask  # the game's copy of the pad: every button changes it
        way = (RIGHT in self.held) - (LEFT in self.held)
        if ram[MODE] == TITLE:
            if new & (1 << BOX_BUTTONS.index(SELECT)):
                ram[MODE] = IN_BOX
            elif new & (1 << BOX_BUTTONS.index(START)):
                ram[MODE], ram[POS] = IN_PLAY, 128
            return
        if ram[MODE] == IN_BOX:
            if new & (1 << BOX_BUTTONS.index(START)):
                ram[MODE], ram[POS], ram[HELD] = IN_PLAY, 128, 0
                return
            ram[HELD] = min(ram[HELD] + 1, 255) if way else 0
            if way and (ram[HELD] == 2 or (ram[HELD] > 2 and (ram[HELD] - 2) % REPEAT == 0)):
                ram[CURSOR] = (ram[CURSOR] + way) % 256
            return
        if not self.spring:
            ram[POS] = (ram[POS] + way) % 256
            return
        ram[HELD] = min(ram[HELD] + 1, 255) if way else 0
        if way and ram[HELD] == 1:
            ram[SPRING] = (ram[SPRING] + 10 * way) % 256
        elif way and ram[HELD] <= 5:
            ram[SPRING] = (ram[SPRING] - way) % 256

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
        handle = StateHandle(f"b{self.made}")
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


def box(**options: Any) -> Box:
    adapter = Box(**options)
    adapter.connect()
    return adapter


def pressed(adapter: Box, *buttons: Button, settle: int = 30) -> None:
    """Tap each button in turn, each followed by ``settle`` frames of nothing."""
    for button in buttons:
        adapter.set_buttons([button])
        adapter.advance_frames(1)
        adapter.set_buttons([])
        adapter.advance_frames(settle)


def as_left(adapter: Box) -> tuple[bytes, int, frozenset[Button], dict[str, object]]:
    return bytes(adapter.ram), adapter.frame, adapter.held, dict(adapter.states)


CURSOR_SIGN = (("RAM", CURSOR, "Right", "Left"),)
POS_SIGN = (("RAM", POS, "Right", "Left"),)
SPRING_SIGN = (("RAM", SPRING, "Right", "Left"),)


# --- AC 11: the way into play doesn't stop inside the box ---------------------------------------


def test_ac11_the_way_in_ends_where_the_position_moves_not_in_the_box() -> None:
    assert MIN_MOVES == 4
    adapter = box()
    start = reach_play(adapter)
    assert start.presses == (
        StartPress(SELECT, Press.TAP, ("Left", "Right"), 0),
        StartPress(START, Press.TAP, ("Left", "Right"), 0),
    )
    assert (start.start, start.reached, start.waited) == (Frame(0), Frame(100), 0)
    assert start.opposed == POS_SIGN
    assert adapter.ram[MODE] == IN_PLAY  # the game is left in play
    assert adapter.frame == 100  # each press: 20 frames, then 30 of nothing
    assert adapter.states == {}  # every save state let go
    assert len(adapter.write_log) == 0  # nothing written
    finding = start.to_finding()
    assert finding.confidence is Confidence.CONFIRMED
    assert finding.claim.endswith(
        "; there a held button raises a value another lowers (Right up, Left down)"
    )


def test_ac11_under_t724s_rule_alone_the_way_in_would_stop_in_the_box(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(starting, "MIN_MOVES", 1)  # a byte that moves at one frame counts
    adapter = box()
    start = reach_play(adapter)
    assert start.presses == (StartPress(SELECT, Press.TAP, ("Left", "Right"), 0),)
    assert (start.reached, start.opposed) == (Frame(50), CURSOR_SIGN)
    assert adapter.ram[MODE] == IN_BOX  # the lab would have kept to the box


def test_ac11_in_the_box_the_cursor_passes_t724s_rule_but_moves_at_one_frame() -> None:
    adapter = box()
    pressed(adapter, SELECT)
    assert adapter.ram[MODE] == IN_BOX
    effects = learn_controls(adapter, frames=20)
    adapter.set_buttons([])  # the trials end with the last button held
    assert opposed(effects) == CURSOR_SIGN  # T-724's rule takes it
    before = as_left(adapter)
    assert moving(adapter, CURSOR_SIGN, 20) == ()
    assert moving(adapter, CURSOR_SIGN, 20, least=2) == ()
    assert moving(adapter, CURSOR_SIGN, 20, least=1) == CURSOR_SIGN
    assert moving(adapter, CURSOR_SIGN, 42, least=3) == CURSOR_SIGN  # moved at frames 2, 22, 42
    assert moving(adapter, CURSOR_SIGN, 41, least=3) == ()
    assert moving(adapter, CURSOR_SIGN, 42, least=4) == ()
    assert as_left(adapter) == before  # put back exactly
    assert len(adapter.write_log) == 0


def test_ac11_in_play_the_position_moves_at_every_frame_held() -> None:
    adapter = box()
    pressed(adapter, START)
    assert adapter.ram[MODE] == IN_PLAY
    effects = learn_controls(adapter, frames=20)
    adapter.set_buttons([])  # the trials end with the last button held
    assert opposed(effects) == POS_SIGN
    before = as_left(adapter)
    assert moving(adapter, POS_SIGN, 20) == POS_SIGN
    assert moving(adapter, POS_SIGN, 20, least=20) == POS_SIGN  # every frame of the hold
    assert moving(adapter, POS_SIGN, 20, least=21) == ()
    assert moving(adapter, POS_SIGN, 4) == POS_SIGN  # exactly MIN_MOVES frames
    assert moving(adapter, POS_SIGN, 3) == ()
    assert as_left(adapter) == before
    assert len(adapter.write_log) == 0


def test_ac11_only_moves_the_buttons_way_count() -> None:
    """A byte that jumps the button's way and drifts back changes at five frames of each hold,
    but moves the button's way at one: it doesn't count."""
    adapter = box(spring=True)
    pressed(adapter, START)
    effects = learn_controls(adapter, frames=20)
    adapter.set_buttons([])  # the trials end with the last button held
    assert opposed(effects) == SPRING_SIGN  # held, it ends 6 the button's way; tapped, 10
    before = as_left(adapter)
    assert moving(adapter, SPRING_SIGN, 20) == ()
    assert moving(adapter, SPRING_SIGN, 20, least=1) == SPRING_SIGN
    assert moving(adapter, SPRING_SIGN, 20, least=2) == ()
    assert as_left(adapter) == before


def test_ac11_only_the_bytes_that_keep_moving_are_kept_in_order() -> None:
    adapter = box()
    pressed(adapter, START)
    places = (*CURSOR_SIGN, *POS_SIGN, ("RAM", POS, "Left", "Right"))
    assert moving(adapter, places, 20) == POS_SIGN  # the wrong way round moves the other way


def test_ac11_nothing_to_check_plays_nothing() -> None:
    adapter = box()
    before = as_left(adapter)
    assert moving(adapter, (), 20) == ()
    assert as_left(adapter) == before
    assert adapter.made == 0  # not even a save state


@pytest.mark.parametrize(
    ("frames", "least", "places"),
    [
        (0, None, POS_SIGN),
        (True, None, POS_SIGN),
        (1.5, None, POS_SIGN),
        (20, 0, POS_SIGN),
        (20, False, POS_SIGN),
        (20, "4", POS_SIGN),
        (20, None, (("RAM", POS, "Right", "Jump"),)),  # no such button
    ],
)
def test_ac11_bad_arguments_refused(frames: Any, least: Any, places: Any) -> None:
    adapter = box()
    pressed(adapter, START)
    before = as_left(adapter)
    with pytest.raises(InvalidValueError):
        moving(adapter, places, frames, least=least)
    assert as_left(adapter) == before


def test_ac11_a_kept_way_into_the_box_is_not_followed_now() -> None:
    """A way kept from before Part F that ends in the box is no longer followed (its moment's
    sign doesn't keep moving); the way found now is, and checks out."""
    adapter = box()
    into_box = PlayStart(
        Frame(0),
        (),
        (StartPress(SELECT, Press.TAP, ("Left", "Right"), 0),),
        Frame(50),
        20,
        30,
        0,
        CURSOR_SIGN,
    )
    before = as_left(adapter)
    assert not retrace_play(adapter, into_box)
    assert as_left(adapter) == before  # put back where it was
    found = reach_play(adapter)
    adapter.power_on()
    assert retrace_play(adapter, found)
    assert (adapter.ram[MODE], adapter.frame) == (IN_PLAY, 100)


def test_ac11_the_way_in_is_still_found_on_a_game_already_in_play() -> None:
    adapter = box()
    pressed(adapter, START)
    at = adapter.frame
    start = reach_play(adapter)
    assert (start.presses, start.reached, start.opposed) == ((), Frame(at), POS_SIGN)


def test_ac11_learn_controls_holds_as_long_as_the_way_in_does() -> None:
    """The replays hold each button as long as the controls were learned with (``frames``)."""
    adapter: EmulatorAdapter = box()
    start = reach_play(adapter, frames=4)  # four frames held: the position moves at four
    assert start.opposed == POS_SIGN
    adapter = box()
    assert reach_play(adapter, frames=3).opposed == ()  # three: too few anywhere
