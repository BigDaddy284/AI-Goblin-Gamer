from __future__ import annotations

from collections.abc import Callable

import pytest

from ai_goblin_gamer.core import Frame, GameId, InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord, Recorder, Recording
from ai_goblin_gamer.understanding import (
    Confidence,
    EvidenceKind,
    RelationKind,
    find_candidates,
    find_events,
    find_relationships,
)
from ai_goblin_gamer.understanding.relationships import Observation
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "00000000")
HEALTH, LIVES = "RAM 0x0002", "RAM 0x0003"


def build(columns: dict[int, Callable[[int], int]], frames: int = 400) -> Recording:
    recording = Recording(GAME, ("RAM",))
    for i in range(frames + 1):
        ram = bytearray(16)
        for address, value in columns.items():
            ram[address] = value(i) & 0xFF
        recording._append(FrameRecord(Frame(i), frozenset(), {"RAM": bytes(ram)}))
    return recording


def health(i: int) -> int:
    # Hit at 40, 80, 120 (now 0); at 150 a life goes and health refills; again from 200.
    if i < 150:
        return 3 - sum(1 for f in (40, 80, 120) if f <= i)
    if i < 310:
        return 3 - sum(1 for f in (200, 240, 280) if f <= i)
    return 3


def lives(i: int) -> int:
    return 5 - sum(1 for f in (150, 310) if f <= i)


def observe(*recordings: Recording) -> tuple[list[Observation], tuple]:  # type: ignore[type-arg]
    candidates = find_candidates(recordings[0], "RAM")
    return [(r, find_events(r, candidates)) for r in recordings], candidates


def test_value_at_its_limit() -> None:
    observations, candidates = observe(build({2: health, 3: lives}))
    found = find_relationships(observations, candidates)
    (relation,) = [r for r in found if r.kind is RelationKind.AT_LIMIT]
    assert relation.effect == ((HEALTH, "goes up"), (LIVES, "goes down"))
    assert (relation.value_subject, relation.limit, relation.value) == (HEALTH, "lowest", 0)
    assert relation.claim() == (
        f"{HEALTH} goes up and {LIVES} goes down only when {HEALTH} is at its lowest value (0), "
        "every time (2 times)"
    )
    finding = relation.to_finding()
    assert finding.confidence is Confidence.HIGH
    assert [e.frames for e in finding.evidence] == [(Frame(150),), (Frame(310),)]
    assert all(e.kind is EvidenceKind.RECORDING for e in finding.evidence)
    # Health going down is not always followed by losing a life within 60 frames.
    assert not [
        r for r in found if r.kind is RelationKind.FOLLOWS and r.cause == ((HEALTH, "goes down"),)
    ]


# Irregular moments on purpose: a value that steps at a steady interval looks like a clock,
# and clocks are not events.
def a(i: int) -> int:
    return sum(1 for f in (50, 140, 250) if f <= i)


def b(i: int) -> int:
    return sum(1 for f in (60, 152, 261) if f <= i)


def test_follows_with_delays() -> None:
    observations, candidates = observe(build({4: a, 5: b}, frames=300))
    (relation,) = find_relationships(observations, candidates)
    assert relation.kind is RelationKind.FOLLOWS
    assert relation.cause == (("RAM 0x0004", "goes up"),)
    assert relation.effect == (("RAM 0x0005", "goes up"),)
    assert [s.delay for s in relation.supports] == [10, 12, 11]
    assert relation.claim() == (
        "after RAM 0x0004 goes up, RAM 0x0005 goes up follows within 10-12 frames, "
        "every time (3 times)"
    )
    assert relation.subject == "relationship: after RAM 0x0004 goes up, RAM 0x0005 goes up"
    finding = relation.to_finding()
    assert finding.evidence[0].frames == (Frame(50), Frame(60))
    assert finding.evidence[0].details["delay"] == 10
    assert not find_relationships(observations, candidates, within=11)  # 12 is too late


def test_steady_delay_claim() -> None:
    observations, candidates = observe(
        build({4: a, 5: lambda i: sum(1 for f in (60, 150, 260) if f <= i)}, frames=300)
    )
    (relation,) = find_relationships(observations, candidates)
    assert "follows 10 frames later" in relation.claim()


def test_something_that_happens_all_the_time_is_not_credited() -> None:
    observations, candidates = observe(build({4: a, 6: lambda i: i // 20}, frames=300))
    assert all(
        r.effect != (("RAM 0x0006", "goes up"),)
        for r in find_relationships(observations, candidates)
    )


def test_one_contradiction_anywhere_removes_it() -> None:
    first = build({4: a, 5: b}, frames=300)
    second = build({4: lambda i: int(i >= 100), 5: lambda i: 0}, frames=300)
    observations, candidates = observe(first, second)
    assert len(find_relationships(observations[:1], candidates)) == 1  # holds in the first
    assert find_relationships(observations, candidates) == ()


def test_no_room_to_see_is_not_a_contradiction() -> None:
    first = build({4: a, 5: b}, frames=300)
    late = build({4: lambda i: int(i >= 280), 5: lambda i: 0}, frames=300)
    observations, candidates = observe(first, late)
    (relation,) = find_relationships(observations, candidates)
    assert len(relation.supports) == 3


def test_value_at_its_limit_too_often_is_not_credited() -> None:
    # Byte 7 sits at 0 most of the time; the event at 100 and 200 happens with it at 0.
    observations, candidates = observe(
        build(
            {
                7: lambda i: 1 if 30 <= i < 60 else 0,
                8: lambda i: sum(1 for f in (100, 200) if f <= i),
            }
        )
    )
    assert all(
        r.kind is not RelationKind.AT_LIMIT for r in find_relationships(observations, candidates)
    )


def test_invalid_inputs() -> None:
    observations, candidates = observe(build({4: a, 5: b}, frames=300))
    for within in (0, -5, 2.5, True):
        with pytest.raises(InvalidValueError):
            find_relationships(observations, candidates, within=within)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        find_relationships([("recording", ())], candidates)  # type: ignore[list-item]
    with pytest.raises(InvalidValueError):
        find_relationships([(observations[0][0], ("kind",))], candidates)  # type: ignore[list-item]
    with pytest.raises(InvalidValueError):
        find_relationships([(Recording(GAME, ("RAM",)), ())], candidates)
    with pytest.raises(InvalidValueError):
        find_relationships(observations, ["RAM 0x0004"])  # type: ignore[list-item]
    assert find_relationships([], []) == ()


def test_practice_game_black_box() -> None:
    adapter = PracticeAdapter(9)
    adapter.connect()
    region = adapter.capabilities.regions[0].name
    buttons = adapter.capabilities.buttons
    start = adapter.save_state()
    recordings = []
    for offset in (0, 13):
        adapter.load_state(start)
        recorder = Recorder(adapter, [region], screen=False)
        recorder.start()
        for i in range(900):
            recorder.step([buttons[((i + offset) // 25) % len(buttons)]] if i % 4 else [])
        recordings.append(recorder.recording)
    candidates = find_candidates(recordings[0], region)
    observations = [(r, find_events(r, candidates)) for r in recordings]
    found = find_relationships(observations, candidates)
    assert found == find_relationships(observations, candidates)
    for relation in found:
        finding = relation.to_finding()
        assert finding.confidence <= Confidence.HIGH
        assert len(finding.evidence) >= 2
