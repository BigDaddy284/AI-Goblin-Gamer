"""A scripted side-scroller for tests of the lab's player (no game facts: it is defined here).

The game: a title screen that Start leaves. Then Right and Left move a two-byte position by 2
a frame; Jump (from the ground) lifts the player for 16 frames. Enemies stand at fixed places;
touching one on the ground costs one health and knocks the player back. Reaching position 500
finishes the level. A noise byte changes every frame whatever is pressed.
"""

from __future__ import annotations

import threading

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.challenges import Challenge, Finish, Rule, RuleKind
from ai_goblin_gamer.core import (
    AdapterError,
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    MemoryRegion,
)
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    Role,
    learn_controls,
)

GAME = GameId("TEST", "crc32", "00000511")
MODE, HEALTH, POS_LO, POS_HI, AIR, LEVEL, NOISE, LIVES = range(8)
ENEMIES = (150, 300, 420)
END = 500
LEFT, RIGHT, JUMP, START = Button("Left"), Button("Right"), Button("Jump"), Button("Start")


class Scroller(EmulatorAdapter):
    def __init__(self) -> None:
        super().__init__()
        self.ram = bytearray(16)
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0
        self.enemy_width = 6
        self.doom: int | None = None  # from this frame on, health drains whatever is done
        self._reset()

    def _reset(self) -> None:
        self.ram[:] = bytes(16)
        self.ram[HEALTH], self.ram[LEVEL], self.ram[LIVES], self.ram[NOISE] = 3, 1, 2, 7
        self.frame = 0

    @property
    def pos(self) -> int:
        return self.ram[POS_LO] | self.ram[POS_HI] << 8

    @pos.setter
    def pos(self, value: int) -> None:
        self.ram[POS_LO], self.ram[POS_HI] = value & 0xFF, value >> 8

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            frozenset(Capability),
            (MemoryRegion("RAM", 16, writable=True),),
            (LEFT, RIGHT, JUMP, START),
        )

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
        ram[NOISE] = (ram[NOISE] * 5 + 1) % 256
        if ram[MODE] == 0:
            if START in self.held:
                ram[MODE] = 1
            return
        step = 2 * ((RIGHT in self.held) - (LEFT in self.held))
        self.pos = max(self.pos + step, 0)
        if ram[AIR]:
            ram[AIR] -= 1
        elif JUMP in self.held:
            ram[AIR] = 16
        if not ram[AIR] and any(abs(self.pos - e) < self.enemy_width for e in ENEMIES):
            ram[HEALTH] = max(ram[HEALTH] - 1, 0)
            self.pos = max(self.pos - 20, 0)
        if self.doom is not None and self.frame >= self.doom:
            ram[HEALTH] = max(ram[HEALTH] - 1, 0)
        if self.pos >= END:
            ram[LEVEL] += 1
            self.pos = 0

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
        self._reset()


def finding(subject: str, claim: str, level: Confidence, details: dict[str, object]) -> Finding:
    evidence = [
        Evidence(EvidenceKind.RECORDING, "seen", frames=(Frame(1),), details=details),
        Evidence(EvidenceKind.RECORDING, "seen again", frames=(Frame(2),), details=details),
    ]
    if level is Confidence.CONFIRMED:
        evidence.append(
            Evidence(EvidenceKind.EXPERIMENT, "set", trials=2, with_cheats=True, details=details)
        )
    return Finding(subject, claim, level, tuple(evidence))


def place(address: int, **extra: object) -> dict[str, object]:
    return {"region": "RAM", "address": address, "size": 1, "order": None, **extra}


def lab_notebook(game: Scroller) -> Notebook:
    """What the lab knows: the end of a level, health and lives, and its own control tests."""
    book = Notebook(GAME)
    level = place(LEVEL, value_subject="RAM 0x0005", after=2)
    book.record(finding(END_OF_LEVEL, "a level ends", Confidence.HIGH, level))
    for role, address in ((Role.HEALTH, HEALTH), (Role.LIVES, LIVES)):
        details = place(address, named=f"RAM 0x{address:04X}", role=role.value)
        claim = f"RAM 0x{address:04X} is {role.value}"
        book.record(finding(role.subject, claim, Confidence.CONFIRMED, details))
    game.power_on()
    for effect in learn_controls(game, frames=20):  # at the title screen
        book.record(effect.to_finding())
    game.set_buttons([START])
    game.advance_frames(1)
    game.set_buttons([])
    for effect in learn_controls(game, frames=20):  # while playing
        book.record(effect.to_finding())
    return book


def connected() -> Scroller:
    game = Scroller()
    game.connect()
    return game


NO_DAMAGE = Challenge("first level, no damage", Finish.LEVEL, (Rule(RuleKind.NO_DAMAGE),))


WAIT_S = 30.0  # how long a held game waits to be let go


class Gated(Scroller):
    """The scroller, holding the lab's thread at a chosen point until the test lets it go.

    ``at_power_on``: hold at that power-on (counted from ``arm()``); ``at_step``: hold before
    that call to advance frames. Records the threads that played it.
    """

    def __init__(self, *, at_power_on: int | None = None, at_step: int | None = None) -> None:
        super().__init__()
        self.at_power_on, self.at_step = at_power_on, at_step
        self.power_ons = 0
        self.steps = 0
        self.armed = False
        self.held_up = threading.Event()
        self.go = threading.Event()
        self.threads: set[threading.Thread] = set()
        self.fail_at_step: int | None = None

    def arm(self) -> None:
        self.armed = True
        self.power_ons = self.steps = 0

    def _hold(self) -> None:
        self.held_up.set()
        assert self.go.wait(WAIT_S)

    def _do_power_on(self) -> None:
        if self.armed:
            self.threads.add(threading.current_thread())
            self.power_ons += 1
            if self.power_ons == self.at_power_on:
                self._hold()
        super()._do_power_on()

    def _do_advance_frames(self, count: int) -> None:
        if self.armed:
            self.threads.add(threading.current_thread())
            self.steps += 1
            if self.steps == self.at_step:
                self._hold()
            if self.steps == self.fail_at_step:
                raise AdapterError("the emulator stopped answering")
        super()._do_advance_frames(count)


def gated(**kwargs: int) -> Gated:
    game = Gated(**kwargs)
    game.connect()
    return game
