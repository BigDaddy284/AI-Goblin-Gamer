"""T-751b: the test stands in for the user who hands the game over; and a scripted game whose
go ends at its last setback, for the tests of a play from the user's starting point.

Since T-751b the lab starts where the user handed the game over: it never powers the game on
and never searches its way into play (the user's decision of 10 December 2026). A test that
runs the seven steps (``demonstrate``) or the window's lab on the practice game or on a scripted
game first brings the game to play itself, as the user would: ``bring_to_play`` connects when
needed, powers the game on and runs the old way-in search (``reach_play``), which stays as the
tests' and the runner's stand-in for the user.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.core import Button, Capabilities, Capability, Frame, GameId, MemoryRegion
from ai_goblin_gamer.understanding import PlayStart, reach_play

AdapterT = TypeVar("AdapterT", bound=EmulatorAdapter)


def bring_to_play(adapter: EmulatorAdapter | None) -> PlayStart | None:
    """Connect if needed, power on and search the way into play: the game is left where the
    search ends, for the lab to take over. The way the search found is returned.

    A game already handed over on this connection is left as it is (None): when the lab's work
    ends it puts the game back at the user's starting point (T-751b step 7a), from where the
    user hands it over again, and the lab does not power it on (T-751a)."""
    assert adapter is not None, "no game to bring to play"
    if not adapter.is_connected:
        adapter.connect()
    if adapter.handed_over:
        return None
    adapter.power_on()
    return reach_play(adapter)


def brought(adapter: AdapterT) -> AdapterT:
    """``bring_to_play(adapter)``, then the adapter itself: for a call that makes the game and
    hands it to the lab in one expression."""
    bring_to_play(adapter)
    return adapter


# --- a scripted game whose go ends (T-751b) ---------------------------------------------------


GAME = GameId("TEST", "crc32", "0751b001")
BUTTONS = tuple(Button(n) for n in ("Left", "Right", "Up", "A"))
LEFT, RIGHT, UP, A = BUTTONS
# The bytes: what part of the game it is in, the place Right and Left steer, a clock that runs
# in play, the count that falls by one when the character is caught, the frames left away.
PHASE, PLACE, CLOCK, COUNT, AWAY_LEFT = range(5)
SIZE = 8
PLAY, AWAY, WAITING = range(3)
GO = 3  # the count at the start of a go
SIGN = (("RAM", PLACE, "Right", "Left"),)
MOVES: tuple[tuple[Button, ...], ...] = ((LEFT,), (RIGHT,), (UP,), (LEFT, UP), (RIGHT, UP))


class FailedError(Exception):
    """The scripted emulator fails at a request the test chose."""


class Goes(EmulatorAdapter):
    """In play from frame 0: Right raises ``PLACE`` and Left lowers it, and the clock runs.
    Holding Up gets the character caught: ``COUNT`` falls by one and nothing answers for
    ``away`` frames (counted outside the memory). Then the game gives control back by itself
    unless the count has run out to 0: the go has ended and the game waits until A is held,
    when the next go starts with the count at ``GO``. With ``hazard``, a move onto a place that
    is a multiple of it gets the character caught as well. ``fail``, when given, is asked before
    each request (its name and arguments) and may raise."""

    def __init__(self, away: int = 150, hazard: int = 0) -> None:
        super().__init__()
        self.away, self.hazard = away, hazard
        self.ram = bytearray(SIZE)
        self.ram[PLACE], self.ram[COUNT] = 100, GO
        self.away_left = 0
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int, int]] = {}
        self.made = 0
        self.writes = 0
        self.powered = 0
        self.started_by_press = 0  # goes started by A after a go ended
        # frames A, the only button that answers there, was held while the go had ended
        # (``control`` holds the sign's buttons there and puts the game back: they answer nothing)
        self.a_waiting = 0
        self.fail: Callable[[str, tuple[Any, ...]], None] | None = None
        self.loads: list[str] = []
        self.advances: list[tuple[int, frozenset[Button]]] = []

    def _ask(self, name: str, *args: Any) -> None:
        if self.fail is not None:
            self.fail(name, args)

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

    def _do_power_on(self) -> None:
        self.powered += 1

    def _do_advance_frames(self, count: int) -> None:
        self._ask("advance", count)
        self.advances.append((count, self.held))
        for _ in range(count):
            self._tick()
            self.frame += 1

    def _tick(self) -> None:
        ram = self.ram
        if ram[PHASE] == WAITING:
            if A in self.held:
                self.a_waiting += 1
            if A in self.held:
                ram[PHASE], ram[COUNT] = PLAY, GO
                self.started_by_press += 1
            return
        if ram[PHASE] == AWAY:
            self.away_left -= 1
            if self.away_left == 0:
                ram[PHASE] = WAITING if ram[COUNT] == 0 else PLAY
            return
        if UP in self.held:
            ram[COUNT] = (ram[COUNT] - 1) % 256
            ram[PHASE] = AWAY
            self.away_left = self.away
            return
        moved = (RIGHT in self.held) - (LEFT in self.held)
        ram[PLACE] = (ram[PLACE] + moved) % 256
        ram[CLOCK] = (ram[CLOCK] + 1) % 256
        if self.hazard and moved and ram[PLACE] % self.hazard == 0:  # walked into a hazard
            ram[COUNT] = (ram[COUNT] - 1) % 256
            ram[PHASE] = AWAY
            self.away_left = self.away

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
        handle = StateHandle(f"g{self.made}")
        self.states[handle.id] = (bytes(self.ram), self.frame, self.away_left)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        self._ask("load", handle.id)
        self.loads.append(handle.id)
        ram, self.frame, self.away_left = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]
