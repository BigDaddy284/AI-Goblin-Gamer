"""Kinds of hit (T-508b1), on a scripted fighting game recorded by the lab's Recorder.

The opponent stands still and cycles through rest, punch, rest, kick. A punch or a kick that
lands while the player is close takes health; after a hit the player can't be hurt for a
while. A clock ticks and a random number churns. Health is named by a hand-made finding, as
the lab's role naming would leave it.
"""

from __future__ import annotations

import random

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
from ai_goblin_gamer.observation.recording import Recorder, Recording
from ai_goblin_gamer.understanding import (
    HIT_KIND,
    HITS,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    Role,
    find_hit_kinds,
)

GAME = GameId("TEST", "crc32", "0508b100")
HEALTH, ACTION, PX, OX, INVULNERABLE, NOISE, CLOCK, LIVES, HURT_ANYWHERE = range(9)
REST, PUNCH, KICK = 0, 1, 2
BUTTONS = tuple(Button(n) for n in ("Left", "Right"))
LEFT, RIGHT = BUTTONS
CYCLE = (REST,) * 24 + (PUNCH,) * 6 + (REST,) * 24 + (KICK,) * 6


class Fight(EmulatorAdapter):
    def __init__(
        self, *, anywhere: bool = False, gentle: bool = False, hidden: bool = False
    ) -> None:
        super().__init__()
        self.hidden = hidden  # the opponent's action is kept off the memory the lab sees
        self.action = REST
        self.anywhere = anywhere  # every attack lands wherever the player is
        self.gentle = gentle  # attacks never land
        self.ram = bytearray(16)
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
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
        step = 2 * ((RIGHT in self.held) - (LEFT in self.held))
        ram[PX] = min(120, max(20, ram[PX] + step))
        if ram[INVULNERABLE]:
            ram[INVULNERABLE] -= 1
        # The hit comes from the action already under way (the frame before shows it).
        close = abs(ram[PX] - ram[OX]) <= 10 or self.anywhere
        if self.action != REST and close and not ram[INVULNERABLE] and not self.gentle:
            ram[HEALTH] -= 1 if self.action == PUNCH else 2
            ram[INVULNERABLE] = 20
            if ram[HEALTH] <= 0 or ram[HEALTH] > 200:
                ram[HEALTH], ram[LIVES] = 40, max(0, ram[LIVES] - 1)
        self.action = CYCLE[self.frame % len(CYCLE)]
        ram[ACTION] = REST if self.hidden else self.action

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
        self.action = CYCLE[(self.frame - 1) % len(CYCLE)] if self.frame else REST

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]

    def _do_power_on(self) -> None:
        self.action = REST
        self.ram[:] = bytes(16)
        self.ram[HEALTH], self.ram[PX], self.ram[OX], self.ram[LIVES] = 40, 50, 70, 3
        self.frame = 0


def plays(count: int = 2, frames: int = 900, **options: bool) -> list[Recording]:
    """The lab wandering about: each play holds Left, Right or nothing for a while."""
    adapter = Fight(**options)
    adapter.connect()
    recordings = []
    for seed in range(count):
        adapter.power_on()
        choose = random.Random(seed)
        recorder = Recorder(adapter, ["RAM"], screen=False)
        recorder.start()
        held: list[Button] = []
        for k in range(frames):
            if k % 15 == 0:
                held = choose.choice([[LEFT], [RIGHT], [], [RIGHT]])
            recorder.step(held)
        recordings.append(recorder.recording)
    return recordings


def named(role: Role, address: int) -> Finding:
    details = {"region": "RAM", "address": address, "size": 1, "order": None}
    details |= {"named": f"RAM 0x{address:04X}", "role": role.value}
    seen = tuple(
        Evidence(EvidenceKind.RECORDING, "seen", frames=(Frame(n),), details=details)
        for n in (1, 2)
    )
    return Finding(role.subject, f"RAM 0x{address:04X} is {role.value}", Confidence.HIGH, seen)


def notebook(*, health: bool = True) -> Notebook:
    book = Notebook(GAME)
    if health:
        book.record(named(Role.HEALTH, HEALTH))
    book.record(named(Role.LIVES, LIVES))
    return book


def subject(address: int) -> str:
    return f"{HIT_KIND}RAM 0x{address:04X}"


# --- normal use ------------------------------------------------------------------------------


def test_the_opponents_action_is_found_first_with_its_kinds_and_counts() -> None:
    recordings = plays()
    found = find_hit_kinds(notebook(), recordings)
    first = found[0]
    assert first.subject == subject(ACTION)
    assert first.confidence is Confidence.HIGH
    details = [dict(e.details) for e in first.evidence]
    assert len(details) == 2  # one per play with hits
    assert {tuple(d["values"]) for d in details} == {(PUNCH, KICK)}
    assert all(d["rank"] == 1 for d in details)
    counts = dict(zip(details[0]["values"], details[0]["counts"], strict=True))
    # The counts are every hit in both plays, split by what the opponent was doing.
    at = [v for d in details for v in d["at"]]
    assert counts == {PUNCH: at.count(PUNCH), KICK: at.count(KICK)}
    assert sum(len(e.frames) for e in first.evidence) == len(at)
    assert "health (RAM 0x0000) went down only while RAM 0x0001 was 1 (" in first.claim
    assert all(not e.with_cheats for e in first.evidence)


def test_noise_clock_timer_and_roles_are_not_kinds_of_hit() -> None:
    found = find_hit_kinds(notebook(), plays())
    subjects = {f.subject for f in found}
    for address in (NOISE, CLOCK, INVULNERABLE, HEALTH, LIVES, OX):
        assert subject(address) not in subjects


def test_where_the_player_stood_is_not_a_kind_when_hits_land_anywhere() -> None:
    found = find_hit_kinds(notebook(), plays(anywhere=True))
    assert found[0].subject == subject(ACTION)
    assert subject(PX) not in {f.subject for f in found}


def test_a_value_already_named_for_a_role_is_not_a_kind_of_hit() -> None:
    book = notebook()
    book.record(named(Role.CONTINUES, ACTION))  # named elsewhere: it is that role, not a cause
    found = find_hit_kinds(book, plays())
    assert subject(ACTION) not in {f.subject for f in found}


def test_hits_in_one_play_only_are_medium() -> None:
    (only,) = plays(count=1)
    found = find_hit_kinds(notebook(), [only])
    assert found[0].subject == subject(ACTION)
    assert found[0].confidence is Confidence.MEDIUM


def test_plays_with_cheats_mark_the_evidence() -> None:
    found = find_hit_kinds(notebook(), plays(), with_cheats=True)
    assert found[0].found_with_cheats
    assert all(e.with_cheats for e in found[0].evidence)


def test_plays_without_hits_are_left_out_of_the_evidence() -> None:
    quiet = plays(count=1, gentle=True)
    found = find_hit_kinds(notebook(), [*quiet, *plays()])
    assert found[0].subject == subject(ACTION)
    assert len(found[0].evidence) == 2


# --- not found --------------------------------------------------------------------------------


def test_without_health_named_nothing_is_found() -> None:
    (found,) = find_hit_kinds(notebook(health=False), plays())
    assert found.subject == HITS
    assert found.confidence is Confidence.UNKNOWN
    assert "health isn't named" in found.evidence[0].summary


def test_too_few_hits_is_not_found() -> None:
    (found,) = find_hit_kinds(notebook(), plays(count=1, frames=70))
    assert found.subject == HITS
    assert "at least 4 are needed" in found.evidence[0].summary
    (none,) = find_hit_kinds(notebook(), plays(count=1, gentle=True))
    assert "went down 0 time(s)" in none.evidence[0].summary
    (empty,) = find_hit_kinds(notebook(), [])
    assert empty.subject == HITS


def test_with_no_value_that_tells_hits_apart_nothing_is_invented() -> None:
    (found,) = find_hit_kinds(notebook(), plays(hidden=True))
    assert found.subject == HITS
    assert found.claim.startswith("not found")
    assert not found.evidence[0].supports
    assert "hits seen; no value held only a few uncommon values" in found.evidence[0].summary


# --- invalid input ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "call",
    [
        lambda r: find_hit_kinds("book", r),  # type: ignore[arg-type]
        lambda r: find_hit_kinds(notebook(), "plays"),  # type: ignore[arg-type]
        lambda r: find_hit_kinds(notebook(), [*r, "play"]),  # type: ignore[list-item]
        lambda r: find_hit_kinds(notebook(), r, with_cheats=1),  # type: ignore[arg-type]
    ],
)
def test_bad_arguments_are_refused(call: object) -> None:
    with pytest.raises(InvalidValueError):
        call(plays(count=1, frames=60))  # type: ignore[operator]
