from __future__ import annotations

import dataclasses
from collections.abc import Callable

import pytest

from ai_goblin_gamer.cheats import CheatKind, CheatStatus, propose_cheats
from ai_goblin_gamer.core import Frame, GameId, InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord, Recording
from ai_goblin_gamer.understanding import (
    BIG_CHANGE,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    MappingSettings,
    Notebook,
    RelationKind,
    Relationship,
    find_candidates,
    find_events,
    find_relationships,
    map_game,
)
from ai_goblin_gamer.understanding.relationships import Support
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "00000000")


def build(columns: dict[int, Callable[[int], int]], frames: int = 400) -> Recording:
    recording = Recording(GAME, ("RAM",))
    for i in range(frames + 1):
        ram = bytearray(16)
        for address, value in columns.items():
            ram[address] = value(i) & 0xFF
        recording._append(FrameRecord(Frame(i), frozenset(), {"RAM": bytes(ram)}))
    return recording


def findings_of(recording: Recording) -> list[Finding]:
    return [c.to_finding() for c in find_candidates(recording, "RAM")]


def by_id(findings: list[Finding]) -> dict[str, object]:
    return {c.id: c for c in propose_cheats(findings)}


def test_switch_gives_a_lock_at_each_value() -> None:
    cheats = propose_cheats(findings_of(build({2: lambda i: 4 if (i // 50) % 2 else 0})))
    assert [(c.id, c.kind, c.address, c.data) for c in cheats] == [
        ("lock-ram-2-0", CheatKind.LOCK, 2, b"\x00"),
        ("lock-ram-2-4", CheatKind.LOCK, 2, b"\x04"),
    ]
    assert cheats[0].description == "keep RAM 0x0002 at 0, one of its two values"
    assert all(c.finding == "RAM 0x0002" and c.status is CheatStatus.UNTESTED for c in cheats)


def test_bounded_value_held_high_and_low() -> None:
    cheats = propose_cheats(findings_of(build({3: lambda i: [3, 2, 1, 2, 3, 0][(i // 40) % 6]})))
    assert [(c.id, c.kind, c.data) for c in cheats] == [
        ("hold-ram-3-3", CheatKind.HOLD, b"\x03"),
        ("hold-ram-3-0", CheatKind.HOLD, b"\x00"),
    ]
    assert cheats[0].description == "keep RAM 0x0003 at 3, its highest seen value"


@pytest.mark.parametrize("order", ["little", "big"])
def test_numbers_encoded_exactly(order: str) -> None:
    def value(i: int) -> int:
        return 300 + 5 * i

    shifts = (0, 8) if order == "little" else (8, 0)
    columns = {6 + k: (lambda i, s=s: value(i) >> s) for k, s in enumerate(shifts)}
    cheats = propose_cheats(findings_of(build(columns)))  # type: ignore[arg-type]
    top = value(400)
    expected = top.to_bytes(2, order)  # type: ignore[arg-type]
    assert [(c.kind, c.address, c.data) for c in cheats] == [
        (CheatKind.HOLD, 6, expected),
        (CheatKind.HOLD, 6, (300).to_bytes(2, order)),  # type: ignore[arg-type]
        (CheatKind.SET_ONCE, 6, expected),
    ]
    assert cheats[2].description == f"set RAM 0x0006 at {top}, its highest seen value"


def test_counter_frozen_at_first_value() -> None:
    (cheat,) = propose_cheats(findings_of(build({9: lambda i: 200 - i // 7})))
    assert (cheat.kind, cheat.data) == (CheatKind.HOLD, bytes([200]))
    assert cheat.description == "keep RAM 0x0009 at 200, to stop it counting"


def health(i: int) -> int:
    if i < 150:
        return 3 - sum(1 for f in (40, 80, 120) if f <= i)
    if i < 310:
        return 3 - sum(1 for f in (200, 240, 280) if f <= i)
    return 3


def test_relationship_at_a_limit_gives_a_set_once() -> None:
    recording = build({2: health, 3: lambda i: 5 - sum(1 for f in (150, 310) if f <= i)})
    candidates = find_candidates(recording, "RAM")
    relations = find_relationships([(recording, find_events(recording, candidates))], candidates)
    findings = [c.to_finding() for c in candidates] + [r.to_finding() for r in relations]
    cheats = {c.id: c for c in propose_cheats(findings)}
    trigger = cheats["set-ram-2-0"]
    assert trigger.kind is CheatKind.SET_ONCE
    assert trigger.finding.startswith("relationship:")
    assert trigger.description == "set RAM 0x0002 at 0, the value at which the event happened"
    without_value = [r.to_finding() for r in relations]
    assert propose_cheats(without_value) == ()  # the value's own finding is needed


def test_findings_never_used() -> None:
    base = findings_of(build({3: lambda i: [3, 2, 1, 2, 3, 0][(i // 40) % 6]}))[0]
    assert propose_cheats([dataclasses.replace(base, imported=True)]) == ()
    assert propose_cheats([base.marked_with_cheats()]) == ()
    assert propose_cheats([dataclasses.replace(base, confidence=Confidence.GUESS)]) == ()
    search = Evidence(EvidenceKind.RECORDING, "looked", supports=False)
    assert propose_cheats([Finding("events", "not found", Confidence.UNKNOWN, (search,))]) == ()
    bare = Finding(
        "RAM 0x0001", "it moves", Confidence.MEDIUM, (Evidence(EvidenceKind.MEMORY_CHANGE, "x"),)
    )
    assert propose_cheats([bare]) == ()  # no details: skipped, not guessed
    with pytest.raises(InvalidValueError):
        propose_cheats(["RAM 0x0001"])  # type: ignore[list-item]


def test_values_that_do_not_fit_are_skipped() -> None:
    finding = Finding(
        "RAM 0x0001",
        "it ranges",
        Confidence.MEDIUM,
        (
            Evidence(
                EvidenceKind.RECORDING,
                "x",
                details={
                    "kind": "bounded value",
                    "region": "RAM",
                    "address": 1,
                    "size": 1,
                    "order": None,
                    "min": -1,
                    "max": 300,
                },
            ),
        ),
    )
    assert propose_cheats([finding]) == ()


def test_stable_and_unique() -> None:
    findings = findings_of(
        build({2: lambda i: 4 if (i // 50) % 2 else 0, 9: lambda i: 200 - i // 7})
    )
    first = propose_cheats(findings)
    assert first == propose_cheats(list(reversed(findings)))
    assert len({c.id for c in first}) == len(first)


def test_practice_mapping_gives_valid_proposals() -> None:
    adapter = PracticeAdapter(12)
    adapter.connect()
    notebook = Notebook(adapter.game_id())
    map_game(
        adapter, notebook, MappingSettings(probe_frames=60, play_frames=300, control_frames=10)
    )
    cheats = propose_cheats(notebook)
    assert cheats
    for cheat in cheats:
        region = adapter.capabilities.region(cheat.region)
        region.check_range(cheat.address, len(cheat.data))
        assert notebook.get(cheat.finding) is not None
    assert adapter.write_log.is_clean


def test_t4_a_big_change_gives_only_the_cheats_of_real_values() -> None:
    """T-711 T4 (AC 4): a relationship whose effect or cause is a big change. "Many values" is
    never taken for a place: the "at its limit" one still gives its set-once cheat for the
    value at its limit (a real place), the "follows" one gives none, and nothing fails."""
    recording = build({2: health})
    values = [c.to_finding() for c in find_candidates(recording, "RAM")]
    supports = tuple(Support((Frame(f),), f"seen at {f}", value=0, delay=5) for f in (150, 310))
    at_limit = Relationship(
        RelationKind.AT_LIMIT, BIG_CHANGE, None, "RAM 0x0002", "lowest", 0, supports
    ).to_finding()
    follows = Relationship(
        RelationKind.FOLLOWS, (("RAM 0x0002", "goes down"),), BIG_CHANGE, None, None, None, supports
    ).to_finding()
    caused = Relationship(
        RelationKind.FOLLOWS, BIG_CHANGE, (("RAM 0x0002", "goes down"),), None, None, None, supports
    ).to_finding()
    plain = {c.id for c in propose_cheats(values)}
    cheats = {c.id: c for c in propose_cheats([*values, at_limit, follows, caused])}
    assert set(cheats) - plain == {"set-ram-2-0"}
    assert cheats["set-ram-2-0"].finding == at_limit.subject
    assert at_limit.subject == "relationship: many values change at once when RAM 0x0002 is at 0"
    assert propose_cheats([at_limit, follows, caused]) == ()  # no place for "many values"


# --- T-717: any region name makes valid cheat ids -----------------------------------------------

ODD = "Odd (name) #2 / x"


Proposed = list[tuple[str, CheatKind, int, bytes, str, str]]


def proposed_with(region: str) -> Proposed:
    """Every kind of proposal (lock, hold, set once, from a value and from a relationship),
    from one recording whose memory area is called ``region``."""
    columns: dict[int, Callable[[int], int]] = {
        2: health,
        3: lambda i: 5 - sum(1 for f in (150, 310) if f <= i),
        5: lambda i: 4 if (i // 70) % 2 else 0,
        6: lambda i: (300 + 5 * i) & 0xFF,
        7: lambda i: (300 + 5 * i) >> 8,
        9: lambda i: 200 - i // 7,
    }
    recording = Recording(GAME, (region,))
    for i in range(401):
        ram = bytearray(16)
        for address, value in columns.items():
            ram[address] = value(i) & 0xFF
        recording._append(FrameRecord(Frame(i), frozenset(), {region: bytes(ram)}))
    candidates = find_candidates(recording, region)
    relations = find_relationships([(recording, find_events(recording, candidates))], candidates)
    findings = [c.to_finding() for c in candidates] + [r.to_finding() for r in relations]
    cheats = propose_cheats(findings)
    slug = "odd-name-2-x" if region == ODD else "ram"
    for cheat in cheats:
        prefix = cheat.id.split("-")[0]
        assert cheat.id.startswith(f"{prefix}-{slug}-")
        assert len(cheat.id) <= 48
    return [
        (
            c.id.replace(slug, "AREA"),
            c.kind,
            c.address,
            c.data,
            c.finding.replace(region, "AREA"),
            c.description.replace(region, "AREA"),
        )
        for c in cheats
    ]


def test_t5_an_odd_region_name_proposes_what_a_plain_one_proposes() -> None:
    odd, ram = proposed_with(ODD), proposed_with("ram")
    assert odd == ram
    assert {kind for _, kind, *_ in odd} == set(CheatKind)
    assert any(finding.startswith("relationship:") for *_, finding, _ in odd)
