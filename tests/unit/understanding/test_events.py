from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from ai_goblin_gamer.adapters import ScreenImage
from ai_goblin_gamer.core import Frame, GameId, InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord, Recorder, Recording
from ai_goblin_gamer.understanding import (
    Candidate,
    CandidateKind,
    Confidence,
    EvidenceKind,
    candidate_series,
    find_candidates,
    find_events,
)
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "00000000")
FRAMES = 300
DARK = ScreenImage(2, 2, bytes(12))
LIGHT = ScreenImage(2, 2, b"\xff" * 12)


def build(
    columns: dict[int, Callable[[int], int]],
    screen: Callable[[int], ScreenImage] | None = None,
) -> Recording:
    recording = Recording(GAME, ("RAM",))
    for i in range(FRAMES + 1):
        ram = bytearray(16)
        for address, value in columns.items():
            ram[address] = value(i) & 0xFF
        shot = screen(i) if screen else None
        recording._append(FrameRecord(Frame(i), frozenset(), {"RAM": bytes(ram)}, shot))
    return recording


def hits(i: int) -> int:
    return sum(1 for f in (50, 120, 200) if f <= i)


COLUMNS: dict[int, Callable[[int], int]] = {
    0: lambda i: i,  # frame counter: ignored
    1: lambda i: 100 - i // 60,  # regular timer: ignored
    2: lambda i: 5 - hits(i),  # drops at 50, 120, 200
    3: lambda i: 1 if 90 <= i < 160 or i >= 260 else 3,  # down twice, up once
    4: lambda i: 0 if i < 250 else 1,  # rises once, alone
    5: lambda i: (i * 7) % 13,  # changes all the time: ignored
}


def test_candidate_series_any_size_and_order() -> None:
    recording = build({4: lambda i: i * 3, 5: lambda i: (i * 3) >> 8, 6: lambda i: (i * 3) >> 16})
    little = Candidate(CandidateKind.NUMBER, "RAM", 4, 3, "little", "x", (), 1)
    assert candidate_series(recording, little).tolist() == [i * 3 for i in range(FRAMES + 1)]
    big = Candidate(CandidateKind.NUMBER, "RAM", 5, 2, "big", "x", (), 1)
    expected = [((i * 3 >> 8) & 0xFF) * 256 + ((i * 3 >> 16) & 0xFF) for i in range(FRAMES + 1)]
    assert candidate_series(recording, big).tolist() == expected
    single = Candidate(CandidateKind.BOUNDED, "RAM", 4, 1, None, "x", (), 1)
    assert candidate_series(recording, single).tolist() == [
        (i * 3) & 0xFF for i in range(FRAMES + 1)
    ]
    with pytest.raises(InvalidValueError):
        candidate_series(
            recording, Candidate(CandidateKind.BOUNDED, "RAM", 15, 2, "little", "x", (), 1)
        )
    with pytest.raises(InvalidValueError):
        candidate_series(
            recording, Candidate(CandidateKind.BOUNDED, "VRAM", 0, 1, None, "x", (), 1)
        )
    with pytest.raises(InvalidValueError):
        candidate_series(recording, "RAM 0x0004")  # type: ignore[arg-type]


def test_events_grouped_by_what_moved() -> None:
    recording = build(COLUMNS)
    kinds = find_events(recording, find_candidates(recording, "RAM"))
    signatures = {k.signature: k for k in kinds}
    drop = signatures[(("RAM 0x0002", "goes down"),)]
    assert [o.frames for o in drop.occurrences] == [(Frame(50),), (Frame(120),), (Frame(200),)]
    assert kinds[0] is drop  # most often seen first
    toggle_down = signatures[(("RAM 0x0003", "goes down"),)]
    assert [o.frames for o in toggle_down.occurrences] == [(Frame(90),), (Frame(260),)]
    assert len(signatures[(("RAM 0x0003", "goes up"),)].occurrences) == 1
    assert signatures[(("RAM 0x0004", "goes up"),)].occurrences[0].frames == (Frame(250),)
    subjects = {who for k in kinds for who, _ in k.signature}
    assert subjects == {"RAM 0x0002", "RAM 0x0003", "RAM 0x0004"}  # clocks and noise ignored


def test_changes_close_together_are_one_occurrence() -> None:
    recording = build(
        {
            2: lambda i: 5 - hits(i),
            6: lambda i: sum(1 for f in (51, 121, 205) if f <= i),  # 1, 1 and 5 frames later
        }
    )
    kinds = {k.signature: k for k in find_events(recording, find_candidates(recording, "RAM"))}
    together = kinds[(("RAM 0x0002", "goes down"), ("RAM 0x0006", "goes up"))]
    assert [o.frames for o in together.occurrences] == [
        (Frame(50), Frame(51)),
        (Frame(120), Frame(121)),
    ]
    assert len(kinds[(("RAM 0x0002", "goes down"),)].occurrences) == 1  # at 200
    assert len(kinds[(("RAM 0x0006", "goes up"),)].occurrences) == 1  # at 205
    assert together.claim() == (
        "RAM 0x0002 goes down and RAM 0x0006 goes up at the same moment, seen 2 times"
    )
    wider = {
        k.signature for k in find_events(recording, find_candidates(recording, "RAM"), window=5)
    }
    assert wider == {(("RAM 0x0002", "goes down"), ("RAM 0x0006", "goes up"))}
    exact = find_events(recording, find_candidates(recording, "RAM"), window=0)
    assert all(len(k.signature) == 1 for k in exact)


def test_screen_cuts_join_value_changes() -> None:
    recording = build(
        {4: lambda i: 0 if i < 150 else 1}, screen=lambda i: DARK if i < 150 else LIGHT
    )
    (kind,) = find_events(recording, find_candidates(recording, "RAM"))
    assert kind.signature == (("RAM 0x0004", "goes up"), ("the screen", "cuts"))
    finding = kind.to_finding()
    assert finding.confidence is Confidence.MEDIUM
    assert finding.evidence[0].summary == "at frame 150: RAM 0x0004 0 to 1, the screen cut"
    assert find_events(recording, [], screen_cut=1.0)[0].signature == (("the screen", "cuts"),)


def test_findings() -> None:
    recording = build(COLUMNS)
    kinds = find_events(recording, find_candidates(recording, "RAM"))
    finding = kinds[0].to_finding()
    assert finding.subject == "event: RAM 0x0002 goes down"
    assert finding.claim == "RAM 0x0002 goes down, seen 3 times"
    assert finding.confidence is Confidence.HIGH
    assert len(finding.evidence) == 3
    assert all(e.kind is EvidenceKind.RECORDING for e in finding.evidence)
    assert finding.evidence[1].frames == (Frame(120),)
    assert finding.evidence[1].details["changes"] == (
        {"subject": "RAM 0x0002", "frame": 120, "before": 4, "after": 3},
    )
    once = next(k for k in kinds if len(k.occurrences) == 1).to_finding()
    assert once.confidence is Confidence.MEDIUM


def test_rare_threshold() -> None:
    recording = build(COLUMNS)
    candidates = find_candidates(recording, "RAM")
    strict = {who for k in find_events(recording, candidates, rare=0.005) for who, _ in k.signature}
    assert strict == {"RAM 0x0004"}  # changed once in 300 steps; the others more often
    loose = {who for k in find_events(recording, candidates, rare=1.0) for who, _ in k.signature}
    assert "RAM 0x0005" in loose
    assert "RAM 0x0000" not in loose  # clocks never count


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window": -1},
        {"window": 1.5},
        {"window": True},
        {"rare": 0},
        {"rare": 1.5},
        {"rare": True},
        {"screen_cut": 0},
        {"screen_cut": "half"},
    ],
)
def test_invalid_settings(kwargs: dict[str, object]) -> None:
    with pytest.raises(InvalidValueError):
        find_events(build({}), [], **kwargs)  # type: ignore[arg-type]


def test_invalid_candidates_and_short_recordings() -> None:
    with pytest.raises(InvalidValueError):
        find_events(build({}), ["RAM 0x0001"])  # type: ignore[list-item]
    short = Recording(GAME, ("RAM",))
    short._append(FrameRecord(Frame(0), frozenset(), {"RAM": bytes(4)}))
    assert find_events(short, []) == ()
    assert find_events(build({}), []) == ()


def test_practice_game_black_box() -> None:
    adapter = PracticeAdapter(8)
    adapter.connect()
    region = adapter.capabilities.regions[0].name
    recorder = Recorder(adapter, [region], screen=True, screen_every=1)
    recorder.start()
    buttons = adapter.capabilities.buttons
    for i in range(900):
        recorder.step([buttons[(i // 25) % len(buttons)]] if i % 5 else [])
    recording = recorder.recording
    candidates = find_candidates(recording, region)
    kinds = find_events(recording, candidates)
    assert kinds == find_events(recording, candidates)
    for kind in kinds:
        finding = kind.to_finding()
        assert finding.confidence in (Confidence.MEDIUM, Confidence.HIGH)
        assert len(finding.evidence) == len(kind.occurrences)
    frames = np.array([o.frames[0].number for k in kinds for o in k.occurrences])
    assert len(frames) == len(set(frames.tolist()))  # every occurrence is its own moment
