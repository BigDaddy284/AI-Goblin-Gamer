"""The player keeps the only-certain-hits rule (T-508b3), on a scripted gate game.

A wall at x=40 opens only while the opponent attacks (rest, punch, rest, kick, over and
over), and every attack hurts a player standing near the wall. So the way on costs one hit,
and which kind it is depends on when the player goes through. Health and the level end are
named by hand-made findings, as other player tests do; the kinds of hit are found by the
lab's own find_hit_kinds on the lab's own recorded plays.
"""

from __future__ import annotations

import itertools
import random

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.challenges import Challenge, Finish, Outcome, Rule, RuleKind
from ai_goblin_gamer.cheats import CheatEngine
from ai_goblin_gamer.core import Button, Capabilities, Capability, Frame, GameId, MemoryRegion
from ai_goblin_gamer.observation.recording import FrameRecord, Recorder, Recording
from ai_goblin_gamer.player import AttemptSettings, HitGuard, PlayerSettings, aims_for, attempt
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    HIT_KIND,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    Role,
    Watched,
    find_hit_kinds,
    learn_controls,
)

GAME = GameId("TEST", "crc32", "0508b300")
HEALTH, ACTION, PX, LEVEL, INVULNERABLE, NOISE, CLOCK, LIVES = range(8)
REST, PUNCH, KICK = 0, 1, 2
BUTTONS = tuple(Button(n) for n in ("Left", "Right"))
LEFT, RIGHT = BUTTONS
CYCLE = (REST,) * 20 + (PUNCH,) * 8 + (REST,) * 20 + (KICK,) * 8
WALL, NEAR, FAR, GOAL = 40, (36, 43), 44, 1


class Gate(EmulatorAdapter):
    def __init__(self) -> None:
        super().__init__()
        self.ram = bytearray(16)
        self.frame = 0
        self.action = REST
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int, int]] = {}
        self.made = 0

    def _do_connect(self) -> Capabilities:
        return Capabilities(frozenset(Capability), (MemoryRegion("RAM", 16, True),), BUTTONS)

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
        ram[NOISE] = (ram[NOISE] * 77 + 13 + self.frame) % 256
        ram[CLOCK] = (ram[CLOCK] + 1) % 256
        x = ram[PX] + 2 * ((RIGHT in self.held) - (LEFT in self.held))
        if ram[PX] < WALL <= x and self.action == REST:
            x = WALL - 1  # the wall stays shut while the opponent rests
        ram[PX] = min(100, max(0, x))
        if ram[INVULNERABLE]:
            ram[INVULNERABLE] -= 1
        near = NEAR[0] <= ram[PX] <= NEAR[1]
        if self.action != REST and near and not ram[INVULNERABLE]:
            ram[HEALTH] = max(0, ram[HEALTH] - (1 if self.action == PUNCH else 2))
            ram[INVULNERABLE] = 30
        if ram[PX] >= FAR:
            ram[LEVEL] = GOAL
        self.action = CYCLE[self.frame % len(CYCLE)]
        ram[ACTION] = self.action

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
        self.states[handle.id] = (bytes(self.ram), self.frame, self.action)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame, self.action = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]

    def _do_power_on(self) -> None:
        self.ram[:] = bytes(16)
        self.ram[HEALTH], self.ram[PX], self.ram[LIVES] = 30, 20, 3
        self.frame, self.action = 0, REST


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


def wander(game: Gate, seed: int, frames: int = 1200) -> Recording:
    """One of the lab's exploring plays: Left, Right or nothing, a while each."""
    game.power_on()
    choose = random.Random(seed)
    recorder = Recorder(game, ["RAM"], screen=False)
    recorder.start()
    held: list[Button] = []
    for k in range(frames):
        if k % 12 == 0:
            held = choose.choice([[LEFT], [RIGHT], [RIGHT], []])
        if game.ram[PX] >= FAR - 2:
            held = [LEFT]  # back to the opponent: the plays are about meeting it
        recorder.step(held)
    return recorder.recording


def lab_notebook(game: Gate) -> Notebook:
    book = Notebook(GAME)
    level = place(LEVEL, value_subject="RAM 0x0003", after=GOAL)
    book.record(finding(END_OF_LEVEL, "a level ends", Confidence.HIGH, level))
    for role, address in ((Role.HEALTH, HEALTH), (Role.LIVES, LIVES)):
        details = place(address, named=f"RAM 0x{address:04X}", role=role.value)
        claim = f"RAM 0x{address:04X} is {role.value}"
        book.record(finding(role.subject, claim, Confidence.CONFIRMED, details))
    game.power_on()
    for effect in learn_controls(game, frames=20):  # what the buttons do
        book.record(effect.to_finding())
    kinds = find_hit_kinds(book, [wander(game, 1), wander(game, 2)])
    assert kinds[0].subject == f"{HIT_KIND}RAM 0x{ACTION:04X}"  # what the lab found, first
    book.record(kinds[0])
    return book


def connected() -> Gate:
    game = Gate()
    game.connect()
    return game


def only(*allowed: int) -> Challenge:
    kinds = f"{HIT_KIND}RAM 0x{ACTION:04X}"
    rule = Rule(RuleKind.ONLY_HITS, hits=kinds, allowed=allowed)
    return Challenge("through the gate", Finish.LEVEL, (rule,))


def kinds_taken(records: tuple[FrameRecord, ...]) -> list[int]:
    """The opponent's action just before each hit in a recorded run."""
    return [
        a.memory["RAM"][ACTION]
        for a, b in itertools.pairwise(records)
        if b.memory["RAM"][HEALTH] < a.memory["RAM"][HEALTH]
    ]


SETTINGS = AttemptSettings(
    player=PlayerSettings(move_frames=4, depth=2, beam=3, pairs=False, revisits=True),
    tries=3,
    max_frames=1500,
)


# --- counted runs -----------------------------------------------------------------------------


def test_allowing_only_punches_the_player_goes_through_on_a_punch() -> None:
    game = connected()
    book = lab_notebook(game)
    report = attempt(game, CheatEngine(game), book, only(PUNCH), settings=SETTINGS)
    run = report.proven
    assert run is not None, report.lines
    assert run.record is not None
    taken = kinds_taken(run.record.recording.records)
    assert taken
    assert set(taken) == {PUNCH}
    assert len(game.write_log) == 0


def test_allowing_only_kicks_the_player_goes_through_on_a_kick() -> None:
    game = connected()
    book = lab_notebook(game)
    report = attempt(game, CheatEngine(game), book, only(KICK), settings=SETTINGS)
    run = report.proven
    assert run is not None, report.lines
    assert run.record is not None
    taken = kinds_taken(run.record.recording.records)
    assert taken
    assert set(taken) == {KICK}


def test_the_guard_is_described_and_left_out_when_the_kinds_are_unknown() -> None:
    game = connected()
    book = lab_notebook(game)
    aims = aims_for(only(PUNCH), book)
    assert aims.hits is not None
    assert "lets RAM 0x0000 go down only while RAM 0x0001 is 1" in aims.describe()
    bare = Notebook(GAME)
    for f in book:
        if not f.subject.startswith(HIT_KIND):
            bare.record(f)
    assert aims_for(only(PUNCH), bare).hits is None
    settings = AttemptSettings(player=SETTINGS.player, tries=2, max_frames=600)
    report = attempt(game, CheatEngine(game), bare, only(PUNCH), settings=settings)
    assert len(report.runs) == 1
    assert report.runs[0].verdict.outcome is Outcome.CANT_BE_JUDGED
    assert "kinds of hit" in report.runs[0].verdict.reason


# --- the guard, frame by frame ----------------------------------------------------------------


def frames(*states: tuple[int, int]) -> list[FrameRecord]:
    """(health, action) on each frame."""
    records = []
    for k, (hp, action) in enumerate(states):
        ram = bytearray(16)
        ram[HEALTH], ram[ACTION] = hp, action
        records.append(FrameRecord(Frame(k), frozenset(), {"RAM": bytes(ram)}))
    return records


GUARD = HitGuard(
    Watched("health", "RAM", HEALTH, 1, None), Watched("action", "RAM", ACTION, 1, None), (PUNCH,)
)


def test_the_guard_rejects_exactly_what_the_referee_would_fail() -> None:
    assert not GUARD.broken(frames((5, PUNCH), (4, REST)))  # punch the frame before: allowed
    assert GUARD.broken(frames((5, KICK), (3, KICK)))
    assert GUARD.broken(frames((5, REST), (4, PUNCH)))  # the frame before is what counts
    assert not GUARD.broken(frames((5, KICK), (6, KICK)))  # health going up is fine
    assert not GUARD.broken(frames((5, KICK), (5, KICK)))
    assert not GUARD.broken(frames((5, KICK)))
    elsewhere = FrameRecord(Frame(9), frozenset(), {"VRAM": bytes(16)})
    assert not GUARD.broken([*frames((5, KICK)), elsewhere])  # not recorded: nothing to see
