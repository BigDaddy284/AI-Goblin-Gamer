"""A tiny scripted game for tests of what buttons do together (T-630a, T-630b). Its rules are
defined right here; nothing in it is any real game's."""

from __future__ import annotations

import random

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    MemoryRegion,
)

LEFT, RIGHT, UP, FIRE, TURBO, STOP, NOTHING, DICE = (
    Button(n) for n in ("Left", "Right", "Up", "Fire", "Turbo", "Stop", "Nothing", "Dice")
)
PAD = (LEFT, RIGHT, UP, FIRE, TURBO, STOP, NOTHING)
X, Y, SHOTS, TIMER, COPY, NOISE, DEAF, ROLL = range(8)


class ScriptedPad(EmulatorAdapter):
    """The rules, every frame:

    - RAM[TIMER] goes up by one, unless Stop is held: then nothing below happens either.
    - Right moves RAM[X] up, Left down, both together not at all; with Turbo held as well the
      step is 2. Turbo does nothing on its own.
    - Up moves RAM[Y] up. Fire adds one to RAM[SHOTS]. Nothing does nothing.
    - Dice writes a random number to RAM[ROLL] (the dice are not part of a save state).
    - RAM[COPY] is the buttons held, one bit each (a copy of the pad), whatever else happens.
    - With ``noisy``, RAM[NOISE] is random every frame.
    - While RAM[DEAF] is not 0 the game doesn't answer to the pad (only the timer runs).
    """

    def __init__(self, *, noisy: bool = False, buttons: tuple[Button, ...] = PAD) -> None:
        super().__init__()
        self.buttons = buttons
        self.ram = bytearray(8)
        self.ram[X] = 100
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.noisy = noisy
        self.rng = random.Random(4)
        self.loads = 0
        self.advanced = 0
        self.fail_on_load: int | None = None

    def _do_connect(self) -> Capabilities:
        return Capabilities(frozenset(Capability), (MemoryRegion("RAM", 8),), self.buttons)

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GameId("TEST", "crc32", "0badf00d")

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self.advanced += 1
            self.frame += 1
            held = self.held
            self.ram[COPY] = sum(1 << i for i, b in enumerate(self.buttons) if b in held)
            if self.noisy:
                self.ram[NOISE] = self.rng.randrange(256)
            if self.ram[DEAF]:
                self.ram[TIMER] = (self.ram[TIMER] + 1) % 256
                continue
            if STOP in held:
                continue
            self.ram[TIMER] = (self.ram[TIMER] + 1) % 256
            step = 2 if TURBO in held else 1
            if RIGHT in held and LEFT not in held:
                self.ram[X] = (self.ram[X] + step) % 256
            if LEFT in held and RIGHT not in held:
                self.ram[X] = (self.ram[X] - step) % 256
            if UP in held:
                self.ram[Y] = (self.ram[Y] + 1) % 256
            if FIRE in held:
                self.ram[SHOTS] = (self.ram[SHOTS] + 1) % 256
            if DICE in held:
                self.ram[ROLL] = self.rng.randrange(256)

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
        handle = StateHandle(f"s{len(self.states)}")
        self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        self.loads += 1
        if self.fail_on_load is not None and self.loads >= self.fail_on_load:
            self.fail_on_load = None
            raise RuntimeError("emulator stopped answering")
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]


def started(**options: object) -> ScriptedPad:
    game = ScriptedPad(**options)  # type: ignore[arg-type]
    game.connect()
    game.advance_frames(5)
    return game
