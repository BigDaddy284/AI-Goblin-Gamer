"""The player aims for a good particular-way score (T-508c2), on a scripted grab game.

The player walks towards an opponent who can't be passed and can't be left more than 40
behind. Grab works when the opponent is within 20 and throws the opponent 40 further on; three
grabs finish the level. With ``hurts``,
standing within 4 of the opponent costs health every frame. The values, the level end and
health are named by hand-made findings, as other player tests do, with the lab's own control
tests.
"""

from __future__ import annotations

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.challenges import Better, Challenge, Finish, Rule, RuleKind, Way
from ai_goblin_gamer.cheats import CheatEngine
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
)
from ai_goblin_gamer.observation.recording import FrameRecord
from ai_goblin_gamer.player import AttemptSettings, PlayerSettings, WayAim, aims_for, attempt
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    Role,
    Watched,
    learn_controls,
)

GAME = GameId("TEST", "crc32", "0508c200")
PX, OX, GRABS, LEVEL, HEALTH, NOISE = range(6)
BUTTONS = tuple(Button(n) for n in ("Left", "Right", "Grab"))
LEFT, RIGHT, GRAB = BUTTONS
REACH, THROW, CLOSE = 20, 40, 4


class Grabber(EmulatorAdapter):
    def __init__(self, *, hurts: bool = False) -> None:
        super().__init__()
        self.hurts = hurts
        self.ram = bytearray(16)
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.before: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int, frozenset[Button]]] = {}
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
        if ram[LEVEL]:
            return
        x = ram[PX] + (RIGHT in self.held) - (LEFT in self.held)
        # The opponent can't be passed, and the screen keeps the two within 40 of each other.
        ram[PX] = min(ram[OX], max(ram[OX] - THROW, x))
        if GRAB in self.held and GRAB not in self.before and ram[OX] - ram[PX] <= REACH:
            ram[GRABS] += 1
            ram[OX] = min(250, ram[PX] + THROW)
            if ram[GRABS] >= 3:
                ram[LEVEL] = 1
        if self.hurts and ram[OX] - ram[PX] <= CLOSE:
            ram[HEALTH] = max(0, ram[HEALTH] - 1)
        self.before = self.held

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
        self.states[handle.id] = (bytes(self.ram), self.frame, self.before)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame, self.before = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]

    def _do_power_on(self) -> None:
        self.ram[:] = bytes(16)
        self.ram[PX], self.ram[OX], self.ram[HEALTH] = 30, 70, 200
        self.frame, self.before = 0, frozenset()


def seen(subject: str, claim: str, level: Confidence, details: dict[str, object]) -> Finding:
    evidence = [
        Evidence(EvidenceKind.RECORDING, "seen", frames=(Frame(n),), details=details)
        for n in (1, 2)
    ]
    if level is Confidence.CONFIRMED:
        evidence.append(
            Evidence(EvidenceKind.EXPERIMENT, "set", trials=2, with_cheats=True, details=details)
        )
    return Finding(subject, claim, level, tuple(evidence))


def place(address: int, **extra: object) -> dict[str, object]:
    return {"region": "RAM", "address": address, "size": 1, "order": None, **extra}


def name(address: int) -> str:
    return f"RAM 0x{address:04X}"


def lab_notebook(game: Grabber, *, values: tuple[int, ...] = (PX, OX, GRABS)) -> Notebook:
    book = Notebook(GAME)
    book.record(seen(END_OF_LEVEL, "a level ends", Confidence.HIGH, place(LEVEL, after=1)))
    for address in values:
        book.record(seen(name(address), "a value", Confidence.HIGH, place(address, kind="counter")))
    health = place(HEALTH, named=name(HEALTH), role="health")
    book.record(seen(Role.HEALTH.subject, "RAM 0x0004 is health", Confidence.CONFIRMED, health))
    game.power_on()
    for effect in learn_controls(game, frames=20):
        book.record(effect.to_finding())
    return book


def connected(*, hurts: bool = False) -> Grabber:
    game = Grabber(hurts=hurts)
    game.connect()
    return game


def grab_far(better: Better, *rules: Rule) -> Challenge:
    way = Way(name(PX), name(GRABS), better, apart_from=name(OX))
    return Challenge("grab", Finish.LEVEL, (Rule(RuleKind.WAY, way=way), *rules))


SETTINGS = AttemptSettings(
    player=PlayerSettings(move_frames=4, depth=2, beam=3, pairs=False, revisits=True),
    tries=3,
    max_frames=1200,
)


def distances(game: Grabber, book: Notebook, challenge: Challenge) -> list[int]:
    report = attempt(game, CheatEngine(game), book, challenge, settings=SETTINGS)
    run = report.proven
    assert run is not None, report.lines
    score = run.verdict.score
    assert score is not None
    assert score.note is None
    assert any("score:" in line for line in report.lines)
    return [v for _, v in score.moments]


# --- counted runs -----------------------------------------------------------------------------


def test_as_high_as_possible_every_grab_is_from_the_edge_of_reach() -> None:
    game = connected()
    measured = distances(game, lab_notebook(game), grab_far(Better.HIGHER))
    assert len(measured) == 3
    assert all(d >= REACH - 3 for d in measured), measured


def test_as_low_as_possible_every_grab_is_from_close_in() -> None:
    game = connected()
    measured = distances(game, lab_notebook(game), grab_far(Better.LOWER))
    assert len(measured) == 3
    assert all(d <= 3 for d in measured), measured


def test_a_rule_wins_over_the_score() -> None:
    game = connected(hurts=True)
    challenge = grab_far(Better.LOWER, Rule(RuleKind.NO_DAMAGE))
    measured = distances(game, lab_notebook(game), challenge)  # proven: no damage held
    assert len(measured) == 3
    assert all(d > CLOSE for d in measured), measured


def test_a_way_it_cant_measure_is_left_out_and_the_run_still_judged() -> None:
    game = connected()
    book = lab_notebook(game, values=(PX, GRABS))  # where the opponent is isn't known
    assert aims_for(grab_far(Better.HIGHER), book).way is None
    report = attempt(game, CheatEngine(game), book, grab_far(Better.HIGHER), settings=SETTINGS)
    run = report.runs[-1]
    assert run.verdict.score is not None
    assert run.verdict.score.note == "the lab hasn't found RAM 0x0001"


def test_the_aim_is_described() -> None:
    game = connected()
    aims = aims_for(grab_far(Better.HIGHER), lab_notebook(game))
    assert aims.way is not None
    assert (
        "aims to keep the distance from RAM 0x0000 to RAM 0x0001 high each time RAM 0x0002 goes up"
    ) in aims.describe()


# --- counting moments, frame by frame ---------------------------------------------------------


def frames(*states: tuple[int, int, int, frozenset[Button]]) -> list[FrameRecord]:
    """(player x, opponent x, grabs, buttons held) on each frame."""
    records = []
    for k, (px, ox, grabs, held) in enumerate(states):
        ram = bytearray(16)
        ram[PX], ram[OX], ram[GRABS] = px, ox, grabs
        records.append(FrameRecord(Frame(k), held, {"RAM": bytes(ram)}))
    return records


def watch(address: int) -> Watched:
    return Watched(name(address), "RAM", address, 1, None)


NONE: frozenset[Button] = frozenset()
G = frozenset({GRAB})


def test_moments_are_counted_as_the_referee_counts_them() -> None:
    by_value = WayAim(watch(PX), True, watch(OX), when=watch(GRABS))
    run = frames((10, 30, 0, NONE), (12, 60, 1, G), (12, 60, 1, NONE), (40, 60, 2, G))
    assert by_value.score(run) == 20 + 48  # the distance on the frame before each rise
    lower = WayAim(watch(PX), False, when=watch(GRABS))
    assert lower.score(run) == (255 - 10) + (255 - 12)  # every moment counts, closer more
    by_button = WayAim(watch(PX), True, button="Grab")
    held = frames((5, 0, 0, NONE), (6, 0, 0, G), (7, 0, 0, G), (8, 0, 0, NONE), (9, 0, 0, G))
    assert by_button.score(held) == 5 + 8  # held on is not pressed again
    elsewhere = FrameRecord(Frame(9), G, {"VRAM": bytes(16)})
    assert by_button.score([*frames((5, 0, 0, NONE)), elsewhere]) == 5
    assert by_value.score([*frames((5, 9, 0, NONE)), elsewhere]) == 0


def test_a_way_aim_needs_exactly_one_kind_of_moment() -> None:
    with pytest.raises(InvalidValueError):
        WayAim(watch(PX), True)
    with pytest.raises(InvalidValueError):
        WayAim(watch(PX), True, when=watch(GRABS), button="Grab")
