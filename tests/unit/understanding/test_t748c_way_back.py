"""T-748c: the way back into play. When control has stayed away the lab waits (some games go on
by themselves), then runs the way-in search from the moment the game is at, and says whether
control is back (``back_into_play``). Step 3 of the plan: a sign of two pairs where only the
second steers (``control`` asks every pair).

Every game here is scripted in the test; nothing in it is any real game's. The practice game is
reached through its adapter only (in other tests); ``back_into_play`` isn't called by the app.
"""

from __future__ import annotations

import logging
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
from ai_goblin_gamer.player import learning
from ai_goblin_gamer.understanding import (
    BACK_CHECK,
    BACK_PATIENCE,
    WayBack,
    back_into_play,
    control,
    playing,
)
from ai_goblin_gamer.understanding.controls import Press
from ai_goblin_gamer.understanding.starting import PlayStart, reach_play

GAME = GameId("TEST", "crc32", "0748c001")
BUTTONS = tuple(Button(n) for n in ("Left", "Right", "Up", "Down", "Start"))
LEFT, RIGHT, UP, DOWN, START = BUTTONS
# The bytes: what part of the game it is in, the pad as last read, the place Right and Left
# steer, the place Up and Down steer, and the frames left of the wait after Start (two bytes).
PHASE, PAD, PLACE, OTHER, GAP_LOW, GAP_HIGH = range(6)
SIZE = 8
PLAY, AWAY, WAITING = 0, 1, 2  # in play; away (a screen); after Start, before play
SIGN = (("RAM", PLACE, "Right", "Left"),)


class Back(EmulatorAdapter):
    """A scripted game that starts away from play (control lost) at frame 0.

    ``back_at``: control comes back by itself at that frame (None: never). ``start``: a newly
    pressed Start on the screen away from play leads, after ``gap`` frames that take no input (a
    newly pressed button starts them again), to play. ``dead``: the screen takes no input at
    all (not even the pad's copy). ``other``: the play Start leads to is one where Up and Down
    steer ``OTHER`` and Right and Left steer nothing. ``fail_after``: advancing a frame fails
    after that many frames. In play Right raises ``PLACE`` and Left lowers it, one a frame.
    """

    def __init__(
        self,
        *,
        back_at: int | None = None,
        start: bool = False,
        gap: int = 100,
        dead: bool = False,
        other: bool = False,
        play: bool = False,
    ) -> None:
        super().__init__()
        self.back_at, self.start, self.gap = back_at, start, gap
        self.dead, self.other = dead, other
        self.ram = bytearray(SIZE)
        self.ram[PHASE] = PLAY if play else AWAY
        self.ram[PLACE] = self.ram[OTHER] = 100
        self.frame = 0
        self.advanced = 0  # every frame played, whatever played it
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0
        self.writes = 0
        self.fail_after: int | None = None

    def _do_connect(self) -> Capabilities:
        return Capabilities(frozenset(Capability), (MemoryRegion("RAM", SIZE, True),), BUTTONS)

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _set_gap(self, value: int) -> None:
        self.ram[GAP_LOW], self.ram[GAP_HIGH] = value % 256, value // 256

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            if self.fail_after is not None:
                if self.fail_after == 0:
                    raise RuntimeError("the game stopped answering")
                self.fail_after -= 1
            self._tick()
            self.frame += 1
            self.advanced += 1

    def _tick(self) -> None:
        ram = self.ram
        if ram[PHASE] == AWAY and self.back_at is not None and self.frame + 1 >= self.back_at:
            ram[PHASE] = PLAY
        if self.dead and ram[PHASE] == AWAY:
            return
        mask = sum(1 << BUTTONS.index(b) for b in self.held)
        new = mask & ~ram[PAD]
        ram[PAD] = mask  # the game's copy of the pad: every button changes it
        if ram[PHASE] == AWAY:
            if self.start and new & (1 << BUTTONS.index(START)):
                ram[PHASE] = WAITING
                self._set_gap(self.gap)
            return
        if ram[PHASE] == WAITING:
            left = ram[GAP_LOW] + 256 * ram[GAP_HIGH]
            if new:
                self._set_gap(self.gap)
            elif left:
                self._set_gap(left - 1)
            else:
                ram[PHASE] = PLAY
            return
        if self.other:
            ram[OTHER] = (ram[OTHER] + (UP in self.held) - (DOWN in self.held)) % 256
        else:
            ram[PLACE] = (ram[PLACE] + (RIGHT in self.held) - (LEFT in self.held)) % 256

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return bytes(self.ram[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.writes += 1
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


def connected(**options: Any) -> Back:
    game = Back(**options)
    game.connect()
    return game


@pytest.fixture
def searches(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Every way-in search ``back_into_play`` runs: the frame it began at."""
    began: list[int] = []
    search = reach_play

    def spy(adapter: EmulatorAdapter, **options: Any) -> PlayStart:
        began.append(adapter.current_frame().number)
        return search(adapter, **options)

    monkeypatch.setattr(playing, "reach_play", spy)
    return began


def held(game: Back) -> bool:
    found = control(game, SIGN)
    return found is not None and found.held


# --- AC 1: in control at the call ----------------------------------------------------------------


def test_ac1_in_control_at_the_call_nothing_is_played(searches: list[int]) -> None:
    game = connected(play=True)
    assert BACK_CHECK == 300
    assert BACK_PATIENCE == 1800
    assert back_into_play(game, SIGN) == WayBack(True, 0, None)
    assert game.frame == 0
    assert searches == []
    assert game.held == frozenset()
    assert game.states == {}
    assert game.writes == 0


# --- AC 2: control comes back by itself -------------------------------------------------------


def test_ac2_control_back_by_itself_after_700_frames(searches: list[int]) -> None:
    game = connected(back_at=700)
    assert not held(game)
    assert back_into_play(game, SIGN) == WayBack(True, 900, None)
    assert searches == []
    assert game.frame == 900
    assert game.ram[PHASE] == PLAY
    assert held(game)
    assert game.held == frozenset()
    assert game.states == {}
    assert game.writes == 0


def test_ac2_with_check_100_the_wait_is_700(searches: list[int]) -> None:
    game = connected(back_at=700)
    assert back_into_play(game, SIGN, check=100) == WayBack(True, 700, None)
    assert searches == []
    assert game.frame == 700


def test_ac2_control_back_at_the_last_wait_isnt_searched(searches: list[int]) -> None:
    game = connected(back_at=1800)
    assert back_into_play(game, SIGN) == WayBack(True, 1800, None)
    assert searches == []
    assert game.frame == 1800


# --- AC 3: the search from the moment after the wait ------------------------------------------


def test_ac3_never_back_by_itself_the_search_is_run_once_after_1800_frames(
    searches: list[int],
) -> None:
    game = connected(start=True)
    got = back_into_play(game, SIGN)
    assert got is not None
    assert searches == [1800]
    assert got.back is True
    assert got.waited == 1800
    assert got.way is not None
    assert got.way.start == Frame(1800)
    assert got.way.shows_play
    assert [p.button for p in got.way.presses] == [START]
    assert got.way.presses[0].press is Press.TAP
    assert got.way.presses[0].rested > 0  # the press, then a wait (the gap takes no input)
    assert game.ram[PHASE] == PLAY
    assert game.frame == got.way.reached.number
    assert held(game)
    assert game.held == frozenset()
    assert game.writes == 0


def test_ac3_without_the_press_the_screen_stays_away() -> None:
    """The screen really needs the press: frames of nothing alone never get back."""
    game = connected(start=True)
    game.advance_frames(5000)
    assert game.ram[PHASE] == AWAY
    assert not held(game)


# --- AC 4: nothing gets back ------------------------------------------------------------------


def test_ac4_a_dead_screen_isnt_got_back_from(searches: list[int]) -> None:
    game = connected(dead=True)
    got = back_into_play(game, SIGN)
    assert got is not None
    assert got.back is False
    assert got.waited == 1800
    assert got.way is not None
    assert not got.way.found
    assert not got.way.shows_play
    assert searches == [1800]
    assert game.ram[PHASE] == AWAY
    assert game.held == frozenset()
    assert game.writes == 0


# --- AC 5: the search shows play, but not the sign's own ---------------------------------------


def test_ac5_play_by_other_buttons_isnt_control_back(searches: list[int]) -> None:
    game = connected(start=True, other=True)
    got = back_into_play(game, SIGN)
    assert got is not None
    assert got.way is not None
    assert got.way.shows_play  # Up and Down oppose a byte there
    assert {(up, down) for _, _, up, down in got.way.opposed} <= {("Up", "Down"), ("Down", "Up")}
    assert game.ram[PHASE] == PLAY
    assert got.back is False  # the sign's own pair (Right, Left) pushes nothing
    assert got.waited == 1800
    assert searches == [1800]
    assert game.writes == 0


# --- AC 6: no sign, bad bounds, errors --------------------------------------------------------


def test_ac6_no_usable_sign_none_and_nothing_played(searches: list[int]) -> None:
    game = connected(start=True)
    assert back_into_play(game, ()) is None
    assert back_into_play(game, (("BUS", 0, "Right", "Left"),)) is None
    assert game.advanced == 0
    assert game.frame == 0
    assert searches == []
    assert game.states == {}
    assert game.writes == 0


@pytest.mark.parametrize("bad", [0, -1, True, False, 1.0, 300.0, "300", None])
@pytest.mark.parametrize("name", ["check", "patience"])
def test_ac6_bad_check_or_patience_is_refused(name: str, bad: object) -> None:
    game = connected(start=True)
    options: dict[str, Any] = {name: bad}
    with pytest.raises(InvalidValueError):
        back_into_play(game, SIGN, **options)
    assert game.advanced == 0
    assert game.made == 0


def test_ac6_check_and_patience_of_1_are_allowed(searches: list[int]) -> None:
    got = back_into_play(connected(dead=True), SIGN, check=1, patience=1)
    assert got is not None
    assert (got.back, got.waited) == (False, 1)
    got = back_into_play(connected(dead=True), SIGN, check=300, patience=1)
    assert got is not None
    assert (got.back, got.waited) == (False, 300)  # one wait, of check frames
    assert searches == [1, 300]


def test_ac6_the_adapter_failing_during_a_wait_raises_and_no_button_is_held(
    searches: list[int],
) -> None:
    game = connected(start=True)
    # control's first look plays 2 holds of 20 frames; the wait fails part-way through
    game.fail_after = 40 + 150
    game.set_buttons((RIGHT,))
    with pytest.raises(Exception, match="stopped answering"):
        back_into_play(game, SIGN)
    assert game.held == frozenset()
    assert searches == []
    assert game.writes == 0


def test_ac6_the_adapter_failing_during_the_search_raises_and_no_button_is_held(
    searches: list[int],
) -> None:
    game = connected(start=True)
    game.fail_after = 40 + 6 * (40 + 300) + 500
    with pytest.raises(Exception, match="stopped answering"):
        back_into_play(game, SIGN)
    assert searches == [1800]
    assert game.held == frozenset()
    assert game.writes == 0


# --- AC 7: the log lines ----------------------------------------------------------------------


def back_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("Back into play")]


def test_ac7_the_log_lines(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer")
    back_into_play(connected(play=True), SIGN)
    back_into_play(connected(back_at=700), SIGN)
    back_into_play(connected(start=True), SIGN)
    back_into_play(connected(dead=True), SIGN)
    back_into_play(connected(start=True), ())
    assert back_lines(caplog) == [
        "Back into play: control came back by itself after 0 frames",
        "Back into play: control came back by itself after 900 frames",
        "Back into play: after 1800 frames of nothing the way-in search pressed 1 button(s): "
        "control is back",
        "Back into play: after 1800 frames of nothing the way-in search pressed 0 button(s): "
        "control is still away",
    ]


# --- AC 8 (plan step 3): a sign of two pairs where only the second steers ----------------------


def test_ac8_control_asks_every_pair_of_the_sign() -> None:
    game = connected(play=True, other=True)
    first_only = (("RAM", PLACE, "Right", "Left"),)
    both = (("RAM", PLACE, "Right", "Left"), ("RAM", OTHER, "Up", "Down"))
    alone = control(game, first_only)
    assert alone is not None
    assert not alone.held  # Right and Left steer nothing here
    found = control(game, both)
    assert found is not None
    assert found.held  # only the second pair steers a byte
    assert found.moves == found.frames


def test_ac8_learning_says_the_measure_of_t748b_plan_change_1() -> None:
    # Updated on purpose by T-748b2 (the module's text says the corrected rule, AC 7). The old
    # lines were:
    #     assert "two opposed buttons of the sign" in text
    #     assert "steadily apart" in text
    text = " ".join((learning.__doc__ or "").split())
    assert "four fifths" not in text
    assert "one button of an opposed pair of the sign pushes some byte" in text
    assert "up and the other pushes it down, each against holding nothing" in text


def test_ac6_a_search_that_fails_holding_a_button_is_let_go(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whatever the search leaves held when it fails, ``back_into_play`` lets go of it."""

    def failing(adapter: EmulatorAdapter, **_options: Any) -> PlayStart:
        adapter.set_buttons((RIGHT,))
        adapter.advance_frames(1)
        raise RuntimeError("the search stopped part-way")

    monkeypatch.setattr(playing, "reach_play", failing)
    game = connected(start=True)
    with pytest.raises(RuntimeError, match="part-way"):
        back_into_play(game, SIGN)
    assert game.held == frozenset()
    assert game.writes == 0
