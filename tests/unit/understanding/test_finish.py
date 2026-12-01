"""Progress values and the end-of-level signal, from hand-made recordings."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from ai_goblin_gamer.adapters import ScreenImage
from ai_goblin_gamer.core import Frame, GameId, InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord, Recording
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    Candidate,
    CandidateKind,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    MappingSettings,
    Notebook,
    Rise,
    end_of_level,
    end_of_level_not_found,
    find_candidates,
    find_progress,
    map_game,
)
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "00000407")
FRAMES = 400
DARK = ScreenImage(2, 2, bytes(12))
LIGHT = ScreenImage(2, 2, b"\xff" * 12)

LEVEL_UPS = (70, 150, 260, 380)
GAME_OVER = 330
FLAG_CHANGES = (100, 200)
FLASHES = (*LEVEL_UPS, *FLAG_CHANGES)


def level(i: int) -> int:
    value = 1 + sum(1 for f in LEVEL_UPS[:3] if f <= i)
    if i >= GAME_OVER:
        value = 1 + (i >= LEVEL_UPS[3])
    return value


def number(i: int) -> int:
    return 254 + sum(1 for f in (150, 260) if f <= i)


COLUMNS: dict[int, Callable[[int], int]] = {
    1: lambda i: 16 * (level(i) - 1),  # moves with the level, but in steps of 16
    2: level,
    3: lambda i: 1 if FLAG_CHANGES[0] <= i < FLAG_CHANGES[1] else 0,  # up and down: a flag
    4: lambda i: 10 * sum(1 for f in (50, 120, 300) if f <= i),  # up without a scene change
    5: lambda i: 0 if i < 70 else (2 if i < 200 else 1),  # drops to a middle value
    6: lambda i: number(i) & 0xFF,  # a two-byte number, little end first
    7: lambda i: number(i) >> 8,
}


def flash(i: int) -> ScreenImage:
    return LIGHT if any(f <= i < f + 8 for f in FLASHES) else DARK  # a new scene, briefly


def build(every: int | None = 1) -> Recording:
    recording = Recording(GAME, ("RAM",))
    for i in range(FRAMES + 1):
        ram = bytearray(16)
        for address, value in COLUMNS.items():
            ram[address] = value(i) & 0xFF
        shot = flash(i) if every is not None and i % every == 0 else None
        recording._append(FrameRecord(Frame(i), frozenset(), {"RAM": bytes(ram)}, shot))
    return recording


def candidate(
    address: int, size: int = 1, kind: CandidateKind = CandidateKind.BOUNDED, **details: Any
) -> Candidate:
    return Candidate(
        kind, "RAM", address, size, "little" if size > 1 else None, "moves", (), FRAMES, details
    )


CANDIDATES = (
    candidate(1),
    candidate(2),
    candidate(3),
    candidate(4),
    candidate(5),
    candidate(6, 2, CandidateKind.NUMBER),
)


def test_progress_values_found_best_first() -> None:
    progress = find_progress([build()], CANDIDATES)
    # 0x0001 rises just as often but in steps of 16, so the count of levels comes first.
    assert [p.subject for p in progress] == [
        "progress: RAM 0x0002",
        "progress: RAM 0x0001",
        "progress: RAM 0x0006-0x0007",
    ]
    best, sixteens, other = progress
    assert (sixteens.rises[0].before, sixteens.rises[0].after) == (0, 16)
    assert best.rises == (
        Rise(Frame(70), Frame(70), 1, 2),
        Rise(Frame(150), Frame(150), 2, 3),
        Rise(Frame(260), Frame(260), 3, 4),
        Rise(Frame(380), Frame(380), 1, 2),
    )
    assert best.drops == 1
    assert [(r.before, r.after) for r in other.rises] == [(254, 255), (255, 256)]
    assert other.drops == 0


def test_progress_finding_and_evidence() -> None:
    best = find_progress([build()], CANDIDATES)[0]
    finding = best.to_finding()
    assert finding.subject == "progress: RAM 0x0002"
    assert finding.confidence is Confidence.HIGH
    assert finding.claim == (
        "goes up only when the screen changes scene (4 times), otherwise holds still, and "
        "only drops back to its start (1 time): it looks like progress"
    )
    first = finding.evidence[0]
    assert first.kind is EvidenceKind.RECORDING
    assert first.supports
    assert first.frames == (Frame(70),)
    assert (
        first.summary == "at frame 70 RAM 0x0002 went from 1 to 2, with a scene change at frame 70"
    )
    assert dict(first.details) == {
        "kind": "progress",
        "region": "RAM",
        "address": 2,
        "size": 1,
        "order": None,
        "before": 1,
        "after": 2,
    }


def test_one_rise_is_medium() -> None:
    recording = Recording(GAME, ("RAM",))
    for i in range(120):
        ram = bytearray(16)
        ram[2] = 1 if i < 70 else 2
        recording._append(FrameRecord(Frame(i), frozenset(), {"RAM": bytes(ram)}, flash(i)))
    (progress,) = find_progress([recording], [candidate(2)])
    assert progress.to_finding().confidence is Confidence.MEDIUM
    assert "(1 time)" in progress.claim()


def test_screens_every_few_frames_still_line_up() -> None:
    progress = find_progress([build(every=4)], CANDIDATES)
    assert progress[0].subject == "progress: RAM 0x0002"
    assert all(abs(r.cut.number - r.frame.number) <= 2 + 4 for r in progress[0].rises)


def test_every_recording_must_agree() -> None:
    other = Recording(GAME, ("RAM",))
    for i in range(200):
        ram = bytearray(16)
        ram[2] = 1 if i < 90 else 2  # goes up here without any scene change
        other._append(FrameRecord(Frame(i), frozenset(), {"RAM": bytes(ram)}, DARK))
    subjects = [p.subject for p in find_progress([build(), other], CANDIDATES)]
    assert "progress: RAM 0x0002" not in subjects


def test_no_screens_means_nothing_found() -> None:
    assert find_progress([build(every=None)], CANDIDATES) == ()
    assert find_progress([], CANDIDATES) == ()


def test_clocks_are_never_progress() -> None:
    clock = candidate(2, kind=CandidateKind.COUNTER, interval=60)
    assert find_progress([build()], [clock]) == ()


def test_lab_found_candidates_give_the_same_answer() -> None:
    recording = build()
    found = find_candidates(recording, "RAM")
    subjects = [p.subject for p in find_progress([recording], found)]
    assert subjects[0] == "progress: RAM 0x0002"
    assert "progress: RAM 0x0003" not in subjects
    assert "progress: RAM 0x0004" not in subjects
    assert "progress: RAM 0x0005" not in subjects


def test_end_of_level_names_the_best_progress_value() -> None:
    finding = end_of_level(find_progress([build()], CANDIDATES))
    assert finding is not None
    assert finding.subject == END_OF_LEVEL
    assert (
        finding.claim == "a level ends when RAM 0x0002 goes up with a scene change (seen 4 times)"
    )
    assert finding.confidence is Confidence.HIGH
    assert len(finding.evidence) == 4
    details = finding.evidence[0].details
    assert details["value_subject"] == "RAM 0x0002"
    assert (details["region"], details["address"], details["size"]) == ("RAM", 2, 1)
    assert end_of_level(()) is None


def test_not_found_is_said_plainly() -> None:
    finding = end_of_level_not_found(600)
    assert finding.subject == END_OF_LEVEL
    assert finding.confidence is Confidence.UNKNOWN
    assert finding.claim.startswith("not found")
    (search,) = finding.evidence
    assert not search.supports
    assert "600 frames" in search.summary


def test_bad_input_refused() -> None:
    with pytest.raises(InvalidValueError):
        find_progress(["recording"], CANDIDATES)  # type: ignore[list-item]
    with pytest.raises(InvalidValueError):
        find_progress([build()], ["candidate"])  # type: ignore[list-item]
    one = Recording(GAME, ("RAM",))
    one._append(FrameRecord(Frame(0), frozenset(), {"RAM": bytes(16)}, DARK))
    with pytest.raises(InvalidValueError):
        find_progress([one], CANDIDATES)
    with pytest.raises(InvalidValueError):
        end_of_level(["progress"])  # type: ignore[list-item]


QUICK = MappingSettings(probe_frames=60, play_frames=300, plays=2, control_frames=15)


def test_mapping_session_records_the_end_of_level_finding() -> None:
    adapter = PracticeAdapter(11)
    adapter.connect()
    notebook = Notebook(adapter.game_id())
    report = map_game(adapter, notebook, QUICK)
    finding = notebook.get(END_OF_LEVEL)
    assert finding is not None
    assert END_OF_LEVEL in report.recorded
    if report.progress:
        assert finding.confidence >= Confidence.MEDIUM
        assert {f"progress: {p.candidate.subject}" for p in report.progress} <= set(report.recorded)
    else:
        assert finding.confidence is Confidence.UNKNOWN


def test_mapping_never_replaces_a_seen_end_of_level_with_not_found() -> None:
    adapter = PracticeAdapter(11)
    adapter.connect()
    notebook = Notebook(adapter.game_id())
    seen = Finding(
        END_OF_LEVEL,
        "a level ends when RAM 0x0001 goes up with a scene change (seen 2 times)",
        Confidence.HIGH,
        (
            Evidence(EvidenceKind.RECORDING, "seen once", frames=(Frame(5),)),
            Evidence(EvidenceKind.RECORDING, "seen twice", frames=(Frame(9),)),
        ),
    )
    notebook.record(seen)
    map_game(adapter, notebook, QUICK)
    kept = notebook.get(END_OF_LEVEL)
    assert kept is not None
    assert kept.confidence >= Confidence.MEDIUM
