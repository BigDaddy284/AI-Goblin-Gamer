"""A scripted game for tests of the network player and its practice (T-734). Its rules are
defined right here; nothing in it is any real game's.

The player stands on a line at X (0 to 255), starting at 60; Right and Left move it one a
frame. Walking into the pit (X at most 20) costs a life and puts it back at 60. Spikes (X at
least 200) cost one health and knock it back 10. In the target zone (X from 100 to 130),
holding Fire charges up: after 16 frames in a row the score goes up by one and the charge
starts again; leaving the zone or letting go of Fire empties it. After ``rises_per_level``
rises of the score in a level, the level count goes up, the screen changes colour and the
player is back at 60. With no lives left nothing moves any more.

With ``health_costs_lives`` (T-736), health running out costs a life too: whenever health is 0
at a frame, a life goes, health is back to 3 and the player back at 60. The lab's notebook of
such a game (``lab_notebook``) then also knows the sign of play (Right raises X, Left lowers
it) and that lives go down when health is held at 0, as the lab finds them itself.
"""

from __future__ import annotations

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    MemoryRegion,
)
from ai_goblin_gamer.understanding import (
    GAME_SCORE,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    PlayStart,
    Role,
    learn_controls,
)

GAME = GameId("TEST", "crc32", "00000734")
X, LIVES, HEALTH, LEVEL, CHARGE, RISES, NOISE, SCORE = 0, 2, 3, 4, 5, 6, 7, 9
# Nothing lives at RAM 0x0001, beside the position: what the buttons move, and the byte beside
# it, are where an explorer looks for something new; the score is kept well away from it.
START, PIT, SPIKES = 60, 20, 200
ZONE = (100, 130)
CHARGE_FRAMES = 16
LEFT, RIGHT, FIRE = Button("Left"), Button("Right"), Button("Fire")
COLOURS = ((0, 0, 0), (200, 40, 40), (40, 200, 40), (40, 40, 200), (200, 200, 40))


class Charger(EmulatorAdapter):
    def __init__(
        self,
        *,
        rises_per_level: int = 10,
        screens: bool = True,
        zone: tuple[int, int] = ZONE,
        charge_frames: int = CHARGE_FRAMES,
        health_costs_lives: bool = False,
    ) -> None:
        super().__init__()
        self.ram = bytearray(16)
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0
        self.rises_per_level = rises_per_level
        self.screens = screens
        self.zone, self.charge_frames = zone, charge_frames
        self.health_costs_lives = health_costs_lives
        self._reset()

    def _reset(self) -> None:
        self.ram[:] = bytes(16)
        self.ram[X], self.ram[LIVES], self.ram[HEALTH], self.ram[LEVEL] = START, 3, 3, 1
        self.frame = 0

    def _do_connect(self) -> Capabilities:
        supported = (
            frozenset(Capability) if self.screens else frozenset(Capability) - {Capability.SCREEN}
        )
        return Capabilities(
            supported, (MemoryRegion("RAM", 16, writable=True),), (LEFT, RIGHT, FIRE)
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
        ram[NOISE] = (ram[NOISE] * 5 + 3) % 256
        if ram[LIVES] == 0:
            return
        if self.health_costs_lives and ram[HEALTH] == 0:
            ram[LIVES] -= 1
            ram[HEALTH], ram[X], ram[CHARGE] = 3, START, 0
            return
        step = (RIGHT in self.held) - (LEFT in self.held)
        ram[X] = min(max(ram[X] + step, 0), 255)
        if ram[X] <= PIT:
            ram[LIVES] -= 1
            ram[X], ram[CHARGE] = START, 0
            return
        if ram[X] >= SPIKES:
            ram[HEALTH] = max(ram[HEALTH] - 1, 0)
            ram[X] -= 10
        if self.zone[0] <= ram[X] <= self.zone[1] and FIRE in self.held:
            ram[CHARGE] += 1
            if ram[CHARGE] >= self.charge_frames:
                ram[CHARGE] = 0
                ram[SCORE] = (ram[SCORE] + 1) % 256
                ram[RISES] += 1
        else:
            ram[CHARGE] = 0
        if ram[RISES] >= self.rises_per_level:
            ram[LEVEL] += 1
            ram[RISES], ram[X], ram[CHARGE] = 0, START, 0

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return bytes(self.ram[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.ram[address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        colour = bytes(COLOURS[self.ram[LEVEL] % len(COLOURS)])
        return ScreenImage(2, 2, colour * 4)

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        self.made += 1
        handle = StateHandle(f"c{self.made}")
        self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]

    def _do_power_on(self) -> None:
        self._reset()


def place(address: int, **extra: object) -> dict[str, object]:
    return {"region": "RAM", "address": address, "size": 1, "order": None, **extra}


def role_finding(role: Role, address: int, *, runs_out: bool = False) -> Finding:
    details = place(address, named=f"RAM 0x{address:04X}", role=role.value)
    evidence: tuple[Evidence, ...] = (
        Evidence(EvidenceKind.RECORDING, "seen", frames=(Frame(1),), details=details),
        Evidence(EvidenceKind.RECORDING, "seen again", frames=(Frame(2),), details=details),
        Evidence(EvidenceKind.EXPERIMENT, "set", trials=2, with_cheats=True, details=details),
    )
    if runs_out:  # lives went down with health held at 0 (T-736)
        relation = {
            **details,
            "relation": "at limit",
            "limit": "lowest",
            "value_subject": f"RAM 0x{HEALTH:04X}",
            "value": 0,
        }
        evidence += (
            Evidence(
                EvidenceKind.RECORDING,
                "went down with health held at 0",
                frames=(Frame(3),),
                details=relation,
            ),
        )
    return Finding(
        role.subject, f"RAM 0x{address:04X} is {role.value}", Confidence.CONFIRMED, evidence
    )


def score_finding(address: int = SCORE) -> Finding:
    subject = f"RAM 0x{address:04X}"
    evidence = tuple(
        Evidence(
            EvidenceKind.RECORDING,
            f"at frame {k} {subject} went from {k - 1} to {k}, with no scene change",
            frames=(Frame(k),),
            details=place(address, kind="game score", value_subject=subject, before=k - 1, after=k),
        )
        for k in (1, 2, 3)
    )
    claim = f"{subject}: never went down, and went up 3 times with no scene change"
    return Finding(GAME_SCORE, claim, Confidence.HIGH, evidence)


def lab_notebook(game: Charger, *, score: bool = True) -> Notebook:
    """What the lab knows: lives, health, the game score, and its own control tests."""
    book = Notebook(GAME)
    for address, low in ((LIVES, 1), (HEALTH, 0)):
        seen = place(address, kind="bounded value", min=low, max=3)
        evidence = tuple(
            Evidence(EvidenceKind.RECORDING, "seen", frames=(Frame(k),), details=seen)
            for k in (1, 2)
        )
        book.record(
            Finding(
                f"RAM 0x{address:04X}",
                f"it takes values from {low} to 3",
                Confidence.HIGH,
                evidence,
            )
        )
    book.record(role_finding(Role.LIVES, LIVES, runs_out=game.health_costs_lives))
    book.record(role_finding(Role.HEALTH, HEALTH))
    if game.health_costs_lives:  # the sign of play, as the lab finds it on its way in (T-736)
        way = PlayStart(
            Frame(0),
            ("Left", "Right"),  # they steer from the start: no press is needed
            (),
            Frame(0),
            20,
            0,
            opposed=(("RAM", X, "Right", "Left"),),
        )
        book.record(way.to_finding())
    if score:
        book.record(score_finding())
    back = game.save_state()
    for effect in learn_controls(game, frames=20):
        book.record(effect.to_finding())
    game.load_state(back)
    game.release_state(back)
    return book


def connected(**options: object) -> Charger:
    game = Charger(**options)  # type: ignore[arg-type]
    game.connect()
    return game
