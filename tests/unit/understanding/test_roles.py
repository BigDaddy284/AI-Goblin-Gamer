"""Naming values (health, lives, continues) from the lab's own relationships."""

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
from ai_goblin_gamer.observation.recording import Recorder
from ai_goblin_gamer.understanding import (
    BIG_CHANGE,
    Candidate,
    CandidateKind,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    MappingSettings,
    Notebook,
    RelationKind,
    Relationship,
    Role,
    find_candidates,
    find_events,
    find_progress,
    find_relationships,
    map_game,
    name_values,
    record_roles,
    role_place,
)
from ai_goblin_gamer.understanding.countdowns import COUNTDOWN
from ai_goblin_gamer.understanding.relationships import Support

GAME = GameId("TEST", "crc32", "00000502")
HEALTH, LIVES, CONTINUES, LEVEL = "RAM 0x0001", "RAM 0x0002", "RAM 0x0003", "RAM 0x0010"


def value(address: int) -> Finding:
    return Candidate(
        CandidateKind.BOUNDED, "RAM", address, 1, None, "moves", (), 100, {"min": 0, "max": 5}
    ).to_finding()


def progress(subject: str = LEVEL) -> Finding:
    return Finding(
        f"progress: {subject}",
        "goes up only when the screen changes scene",
        Confidence.MEDIUM,
        (Evidence(EvidenceKind.RECORDING, "went up", frames=(Frame(5),)),),
    )


def link(source: str, *downs: str, limit: str = "lowest", times: int = 2) -> Finding:
    effect = tuple(sorted((who, "goes down") for who in downs))
    supports = tuple(
        Support((Frame(10 * (k + 1)),), f"seen at {10 * (k + 1)}", value=0) for k in range(times)
    )
    return Relationship(
        RelationKind.AT_LIMIT, effect, None, source, limit, 0, supports
    ).to_finding()


def notebook(*findings: Finding, addresses: tuple[int, ...] = (1, 2, 3, 0x10)) -> Notebook:
    book = Notebook(GAME)
    for address in addresses:
        book.record(value(address))
    book.record(progress())
    for finding in findings:
        book.record(finding)
    return book


def roles(book: Notebook) -> dict[Role, Finding]:
    return {Role(f.subject.removeprefix("role: ")): f for f in name_values(book)}


def test_health_then_lives_then_game_over() -> None:
    found = roles(notebook(link(HEALTH, LIVES), link(LIVES, LEVEL)))
    assert found[Role.HEALTH].claim == f"{HEALTH} is health: when it runs out, {LIVES} goes down"
    assert found[Role.LIVES].claim == f"{LIVES} is lives: when it runs out, the game starts over"
    assert found[Role.CONTINUES].confidence is Confidence.UNKNOWN
    assert found[Role.HEALTH].confidence is Confidence.HIGH
    details = found[Role.HEALTH].evidence[0].details
    assert (details["named"], details["region"], details["address"], details["size"]) == (
        HEALTH,
        "RAM",
        1,
        1,
    )
    assert details["via"] == f"relationship: {LIVES} goes down when {HEALTH} is at 0"
    # Lives rests on both links: two evidence each.
    assert len(found[Role.LIVES].evidence) == 4


def test_health_lives_continues() -> None:
    found = roles(notebook(link(HEALTH, LIVES), link(LIVES, CONTINUES), link(CONTINUES, LEVEL)))
    chain = (Role.HEALTH, Role.LIVES, Role.CONTINUES)
    assert [found[r].claim.split(" is ")[0] for r in chain] == [HEALTH, LIVES, CONTINUES]


def test_health_also_at_its_lowest_when_the_game_starts_over() -> None:
    # At game over health is at its lowest too; that is because the last life went with it.
    found = roles(notebook(link(HEALTH, LIVES), link(HEALTH, LEVEL), link(LIVES, LEVEL)))
    assert found[Role.HEALTH].claim.startswith(f"{HEALTH} is health")
    assert found[Role.LIVES].claim.startswith(f"{LIVES} is lives")


def test_lives_alone() -> None:
    found = roles(notebook(link(LIVES, LEVEL)))
    assert found[Role.LIVES].claim == f"{LIVES} is lives: when it runs out, the game starts over"
    assert found[Role.HEALTH].confidence is Confidence.UNKNOWN


def test_two_values_without_a_game_over_are_health_and_lives() -> None:
    found = roles(notebook(link(HEALTH, LIVES)))
    assert found[Role.LIVES].claim == f"{LIVES} is lives: it goes down when {HEALTH} runs out"


def pad_copy(subject: str) -> Finding:
    return Finding(
        f"input copy: {subject}",
        "every button changes it, so it is a copy of the pad, not a game value",
        Confidence.CONFIRMED,
        (Evidence(EvidenceKind.EXPERIMENT, "Left held changed it", trials=2),),
    )


def test_a_copy_of_the_pad_is_never_a_role() -> None:
    # Seen by watching: when a counter is at its lowest, the pad copy goes down. The pad copy
    # is not a game value, so nothing is named from it (T-512b2a).
    found = roles(notebook(link(HEALTH, LIVES), pad_copy(LIVES)))
    assert all(f.confidence is Confidence.UNKNOWN for f in found.values())
    found = roles(notebook(link(LIVES, LEVEL), pad_copy(LIVES)))
    assert found[Role.LIVES].confidence is Confidence.UNKNOWN
    # The link that doesn't involve the copy still counts.
    found = roles(notebook(link(HEALTH, LIVES), link(LIVES, LEVEL), pad_copy(CONTINUES)))
    assert found[Role.LIVES].claim.startswith(f"{LIVES} is lives")


def test_not_sure_names_nothing() -> None:
    two_targets = roles(notebook(link(HEALTH, LIVES), link(HEALTH, CONTINUES)))
    assert all(f.confidence is Confidence.UNKNOWN for f in two_targets.values())
    highest = roles(notebook(link(HEALTH, LIVES, limit="highest")))
    assert all(f.confidence is Confidence.UNKNOWN for f in highest.values())
    one_time = roles(notebook(link(HEALTH, LIVES, times=1)))
    assert one_time[Role.HEALTH].confidence is Confidence.MEDIUM  # one sighting: medium
    unknown_place = roles(notebook(link(HEALTH, LIVES), addresses=(2, 0x10)))
    assert all(f.confidence is Confidence.UNKNOWN for f in unknown_place.values())


def test_contradicted_links_are_coincidences() -> None:
    contradicted = link(HEALTH, LIVES).with_evidence(
        Evidence(EvidenceKind.EXPERIMENT, "set it; nothing", trials=2, supports=False)
    )
    found = roles(notebook(contradicted))
    assert all(f.confidence is Confidence.UNKNOWN for f in found.values())


def test_confirmed_only_when_every_link_is_confirmed() -> None:
    def confirmed(finding: Finding) -> Finding:
        check = Evidence(EvidenceKind.EXPERIMENT, "set it; it followed", trials=2, with_cheats=True)
        return finding.with_evidence(check, confidence=Confidence.CONFIRMED)

    found = roles(notebook(confirmed(link(HEALTH, LIVES)), link(LIVES, LEVEL)))
    assert found[Role.HEALTH].confidence is Confidence.CONFIRMED
    assert found[Role.LIVES].confidence is Confidence.HIGH  # one of its links is only high
    assert not found[Role.HEALTH].found_with_cheats  # its watched evidence was clean
    both = roles(notebook(confirmed(link(HEALTH, LIVES)), confirmed(link(LIVES, LEVEL))))
    assert both[Role.LIVES].confidence is Confidence.CONFIRMED


def test_imported_or_cheat_only_relationships_are_not_used() -> None:
    plain = link(HEALTH, LIVES)
    imported = Finding(plain.subject, plain.claim, plain.confidence, plain.evidence, imported=True)
    assert all(f.confidence is Confidence.UNKNOWN for f in roles(notebook(imported)).values())
    cheats = plain.marked_with_cheats()
    assert all(f.confidence is Confidence.UNKNOWN for f in roles(notebook(cheats)).values())


def test_record_roles_never_replaces_a_named_role() -> None:
    book = notebook(link(HEALTH, LIVES), link(LIVES, LEVEL))
    recorded = record_roles(book)
    assert set(recorded) == {r.subject for r in Role}
    place = role_place(book, Role.HEALTH)
    assert place is not None
    assert place[0] == HEALTH
    assert place[2] is Confidence.HIGH
    assert role_place(book, Role.CONTINUES) is None
    named = book.get(Role.HEALTH.subject)
    emptied = Notebook(GAME)
    for finding in book:
        if not finding.subject.startswith("relationship: "):
            emptied.record(finding)
    record_roles(emptied)
    assert emptied.get(Role.HEALTH.subject) == named
    with pytest.raises(InvalidValueError):
        name_values("notebook")  # type: ignore[arg-type]


# --- a scripted game, watched by the lab's own pipeline -------------------------------------

H, L, LV, LT = 1, 2, 0x10, 0x11


class Scripted(EmulatorAdapter):
    """A hazard takes health every 10 frames; at zero a life goes and health refills; when
    the lives run out the game starts over at level 1. A level lasts 100 frames."""

    def __init__(self) -> None:
        super().__init__()
        self.ram = bytearray(32)
        self.ram[H], self.ram[L], self.ram[LV] = 5, 5, 1
        self.frame = 0
        self.states: dict[str, tuple[bytes, int]] = {}

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            frozenset(Capability), (MemoryRegion("RAM", 32, writable=True),), (Button("A"),)
        )

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            ram = self.ram
            self.frame += 1
            ram[LT] += 1
            if ram[LT] >= 100:
                ram[LT], ram[LV] = 0, ram[LV] + 1
            if self.frame % 10 == 0:
                ram[H] -= 1
                if ram[H] == 0:
                    ram[H], ram[L] = 5, ram[L] - 1
                    if ram[L] == 0:
                        ram[L], ram[LV], ram[LT] = 5, 1, 0

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return bytes(self.ram[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.ram[address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(2, 2, bytes([60 * self.ram[LV] % 256]) * 12)

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        pass

    def _do_save_state(self) -> StateHandle:
        handle = StateHandle(f"s{len(self.states)}")
        self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram


def test_the_lab_names_health_and_lives_by_watching() -> None:
    game = Scripted()
    game.connect()
    recorder = Recorder(game, ["RAM"], screen=True)
    recorder.start()
    for _ in range(1250):
        recorder.step([])
    recording = recorder.recording
    candidates = find_candidates(recording, "RAM")
    events = find_events(recording, candidates)
    book = Notebook(GAME)
    for c in candidates:
        book.record(c.to_finding())
    for r in find_relationships([(recording, events)], candidates):
        book.record(r.to_finding())
    for p in find_progress([recording], candidates):
        book.record(p.to_finding())
    found = roles(book)
    assert found[Role.HEALTH].claim.startswith("RAM 0x0001 is health")
    assert found[Role.LIVES].claim.startswith("RAM 0x0002 is lives")
    assert found[Role.CONTINUES].confidence is Confidence.UNKNOWN


def test_mapping_session_names_values() -> None:
    game = Scripted()
    game.connect()
    book = Notebook(GAME)
    report = map_game(game, book, MappingSettings(probe_frames=60, play_frames=600, plays=2))
    assert {r.subject for r in Role} <= set(report.recorded)
    for role in Role:
        assert book.get(role.subject) is not None


def confirmed_link(source: str, *downs: str) -> Finding:
    check = Evidence(EvidenceKind.EXPERIMENT, "held it there; it followed", trials=2)
    return link(source, *downs).with_evidence(check, confidence=Confidence.CONFIRMED)


@pytest.mark.parametrize("first", [True, False])
def test_the_best_supported_chain_names_the_roles(first: bool) -> None:
    # Two unrelated chains of the same shape: the one the experiment confirmed names the
    # roles, whichever is found first (T-512b2c).
    timer, score = "RAM 0x0004", "RAM 0x0005"
    watched, checked = link(timer, score), confirmed_link(HEALTH, LIVES)
    pair = (watched, checked) if first else (checked, watched)
    found = roles(notebook(*pair, addresses=(1, 2, 4, 5, 0x10)))
    assert found[Role.HEALTH].claim.startswith(f"{HEALTH} is health")
    assert found[Role.HEALTH].confidence is Confidence.CONFIRMED
    assert found[Role.LIVES].claim.startswith(f"{LIVES} is lives")


def test_a_steady_countdown_is_never_health() -> None:
    clock = Finding(
        f"{COUNTDOWN}{HEALTH}",
        "it goes down one step every 4 frames, like a clock",
        Confidence.MEDIUM,
        (Evidence(EvidenceKind.RECORDING, "fell every 4 frames", frames=(Frame(4),)),),
    )
    found = roles(notebook(link(HEALTH, LIVES), clock))
    assert all(f.confidence is Confidence.UNKNOWN for f in found.values())
    found = roles(notebook(link(HEALTH, LIVES), link(LIVES, LEVEL), clock))
    assert found[Role.LIVES].claim.startswith(f"{LIVES} is lives")
    assert not found[Role.HEALTH].claim.startswith(HEALTH)


def big_change_link(source: str) -> Finding:
    supports = tuple(Support((Frame(10 * (k + 1)),), "seen", value=0) for k in range(2))
    return Relationship(
        RelationKind.AT_LIMIT, BIG_CHANGE, None, source, "lowest", 0, supports
    ).to_finding()


def test_t4_a_big_change_is_never_a_value_that_goes_down() -> None:
    """T-711 T4 (AC 4): "many values change at once when X is at its lowest" names nothing:
    the big change is not a value, so it is neither what runs out nor what it costs; the
    roles from the other links are as without it."""
    alone = roles(notebook(big_change_link(HEALTH)))
    assert all(f.confidence is Confidence.UNKNOWN for f in alone.values())
    book = notebook(link(HEALTH, LIVES), link(LIVES, LEVEL), big_change_link(HEALTH))
    with_it = roles(book)
    without = roles(notebook(link(HEALTH, LIVES), link(LIVES, LEVEL)))
    assert {r: (f.claim, f.confidence) for r, f in with_it.items()} == {
        r: (f.claim, f.confidence) for r, f in without.items()
    }
    assert record_roles(book)  # recorded without an error
