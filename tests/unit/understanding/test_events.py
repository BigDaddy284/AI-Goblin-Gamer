from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from ai_goblin_gamer.adapters import ScreenImage
from ai_goblin_gamer.core import Frame, GameId, InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord, Recorder, Recording
from ai_goblin_gamer.understanding import (
    BIG_CHANGE,
    MANY,
    MOST_TOGETHER,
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


# --- T-711: a big change is one kind --------------------------------------------------------


def together(addresses: range, at: tuple[int, ...]) -> dict[int, Callable[[int], int]]:
    """Columns that each go up by one at every frame of ``at`` (irregular moments, so no
    column looks like a clock)."""
    return {a: (lambda i: sum(1 for f in at if f <= i)) for a in addresses}


def wide(columns: dict[int, Callable[[int], int]], size: int = 64) -> Recording:
    recording = Recording(GAME, ("RAM",))
    for i in range(FRAMES + 1):
        ram = bytearray(size)
        for address, value in columns.items():
            ram[address] = value(i) & 0xFF
        recording._append(FrameRecord(Frame(i), frozenset(), {"RAM": bytes(ram)}))
    return recording


def test_t3_twenty_five_values_at_once_are_a_big_change() -> None:
    """T3 (AC 3): 25 values changing in one window give the kind "many values change at once",
    and its finding's evidence holds the counts and the first 24 changes only."""
    assert MOST_TOGETHER == 24
    recording = wide(together(range(25), (40, 170)))
    (kind,) = find_events(recording, find_candidates(recording, "RAM"))
    assert kind.signature == BIG_CHANGE == ((MANY, "change at once"),)
    assert kind.subject == "event: many values change at once"
    assert kind.claim() == "many values change at once, seen 2 times"
    finding = kind.to_finding()
    assert finding.confidence is Confidence.HIGH
    first = finding.evidence[0]
    assert first.summary == "at frame 40: 25 values changed at once"
    assert first.frames == (Frame(40),)
    assert first.details["values"] == 25
    assert first.details["count"] == 25
    changes = first.details["changes"]
    assert len(changes) == 24  # the first 24 only
    assert changes[0] == {"subject": "RAM 0x0000", "frame": 40, "before": 0, "after": 1}
    assert changes[-1]["subject"] == "RAM 0x0017"
    assert finding.evidence[1].summary == "at frame 170: 25 values changed at once"


def test_t3_twenty_four_values_at_once_are_an_ordinary_kind() -> None:
    """T3 (AC 3): 24 values give the ordinary kind, with its 24 parts."""
    recording = wide(together(range(24), (40, 170)))
    (kind,) = find_events(recording, find_candidates(recording, "RAM"))
    assert kind.signature == tuple((f"RAM 0x{a:04X}", "goes up") for a in range(24))
    assert len(kind.signature) == 24
    assert kind.subject.startswith("event: RAM 0x0000 goes up, RAM 0x0001 goes up, ")
    evidence = kind.to_finding().evidence[0]
    assert evidence.summary.startswith("at frame 40: RAM 0x0000 0 to 1, RAM 0x0001 0 to 1, ")
    assert len(evidence.details["changes"]) == 24
    assert "values" not in evidence.details
    assert "count" not in evidence.details


def test_t3_two_big_changes_of_different_values_are_one_kind_seen_twice() -> None:
    """T3 (AC 3): different values, and a different number of them, are the same big change."""
    columns = together(range(30), (40,))  # 30 values at 40
    columns |= together(range(32, 60), (170,))  # 28 others at 170
    recording = wide(columns)
    (kind,) = find_events(recording, find_candidates(recording, "RAM"))
    assert kind.signature == BIG_CHANGE
    assert len(kind.occurrences) == 2
    assert kind.claim() == "many values change at once, seen 2 times"
    first, second = kind.to_finding().evidence
    assert first.summary == "at frame 40: 30 values changed at once"
    assert (first.details["values"], first.details["count"]) == (30, 30)
    assert second.summary == "at frame 170: 28 values changed at once"
    assert (second.details["values"], second.details["count"]) == (28, 28)
    assert {c["subject"] for c in second.details["changes"]} == {
        f"RAM 0x{a:04X}" for a in range(32, 56)
    }


def test_t3_the_screen_is_not_one_of_the_values() -> None:
    """24 values and a scene cut are 24 values: the ordinary kind, the cut a part of it."""
    columns = together(range(24), (100,))
    recording = Recording(GAME, ("RAM",))
    for i in range(FRAMES + 1):
        ram = bytearray(64)
        for address, value in columns.items():
            ram[address] = value(i) & 0xFF
        shot = DARK if i < 100 else LIGHT
        recording._append(FrameRecord(Frame(i), frozenset(), {"RAM": bytes(ram)}, shot))
    (kind,) = find_events(recording, find_candidates(recording, "RAM"))
    assert len(kind.signature) == 25
    assert ("the screen", "cuts") in kind.signature
    assert kind.occurrences[0].values == 24


def test_t3_a_value_changing_twice_counts_once() -> None:
    """Different values are counted, not changes: 24 values, one of them twice, is ordinary."""
    columns = together(range(23), (100,))
    columns[23] = lambda i: sum(1 for f in (100, 101) if f <= i)
    recording = wide(columns)
    (kind,) = find_events(recording, find_candidates(recording, "RAM"))
    assert kind.signature != BIG_CHANGE
    assert len(kind.occurrences[0].changes) == 25
    assert kind.occurrences[0].values == 24


def test_t3_a_big_change_counts_its_values_and_its_changes_apart() -> None:
    """T3 (AC 3): 25 values, one of them changing twice in the window: 26 changes. The line
    says 25 values; the details hold 25 values and a count of 26 changes."""
    columns = together(range(24), (100,))
    columns[24] = lambda i: sum(1 for f in (100, 101) if f <= i)
    recording = wide(columns)
    (kind,) = find_events(recording, find_candidates(recording, "RAM"))
    assert kind.signature == BIG_CHANGE
    (evidence,) = kind.to_finding().evidence
    assert evidence.summary == "at frame 100: 25 values changed at once"
    assert evidence.details["values"] == 25
    assert evidence.details["count"] == 26
    assert len(evidence.details["changes"]) == 24
    assert evidence.frames == (Frame(100), Frame(101))


# --- T-712: an ordinary event's evidence line names at most MOST_TOGETHER changes -------------


def test_t7_25_changes_of_5_values_name_24_and_count_the_last() -> None:
    """T7 (AC 7): five values each going up at five frames close together (uneven gaps, so not
    clocks): one ordinary occurrence (5 values) of 25 changes. The line names the first 24 and
    "and 1 more change"; the details keep all 25."""
    at = (100, 102, 103, 105, 106)
    recording = wide(together(range(5), at))
    (kind,) = find_events(recording, find_candidates(recording, "RAM"))
    assert kind.signature == tuple((f"RAM 0x{a:04X}", "goes up") for a in range(5))
    (occurrence,) = kind.occurrences
    assert (len(occurrence.changes), occurrence.values) == (25, 5)
    (evidence,) = kind.to_finding().evidence
    by_frame = [(f, a) for f in at for a in range(5)]  # changes in order: frame, then value
    named = [f"RAM 0x{a:04X} {at.index(f)} to {at.index(f) + 1}" for f, a in by_frame[:24]]
    assert evidence.summary == "at frame 100: " + ", ".join(named) + ", and 1 more change"
    assert len(evidence.details["changes"]) == 25  # every change, as before
    assert evidence.details["changes"][24] == {
        "subject": "RAM 0x0004",
        "frame": 106,
        "before": 4,
        "after": 5,
    }
    assert "values" not in evidence.details  # those are a big change's
    assert "count" not in evidence.details
    assert evidence.frames == tuple(Frame(f) for f in at)


def test_t7_more_changes_are_counted_in_the_plural_and_a_few_are_as_before() -> None:
    """A long line names 24 and counts the rest ("and 26 more changes"); 3 changes are written
    whole, character for character as before T-712; and 24 exactly are all named."""
    long = wide(together(range(5), (100, 102, 103, 105, 106, 108, 109, 111, 112, 114)))
    (kind,) = find_events(long, find_candidates(long, "RAM"))
    (evidence,) = kind.to_finding().evidence
    assert evidence.summary.endswith(", and 26 more changes")
    assert evidence.summary.count(" to ") == 24
    assert len(evidence.details["changes"]) == 50
    few = build({2: lambda i: 5 - hits(i), 6: lambda i: sum(1 for f in (51, 121) if f <= i)})
    kinds = {k.signature: k for k in find_events(few, find_candidates(few, "RAM"))}
    together_kind = kinds[(("RAM 0x0002", "goes down"), ("RAM 0x0006", "goes up"))]
    lines = [e.summary for e in together_kind.to_finding().evidence]
    assert lines == [
        "at frame 50: RAM 0x0002 5 to 4, RAM 0x0006 0 to 1",
        "at frame 120: RAM 0x0002 4 to 3, RAM 0x0006 1 to 2",
    ]
    exact = wide(together(range(4), (100, 102, 103, 105, 106, 108)))  # 4 values, 24 changes
    (kind,) = find_events(exact, find_candidates(exact, "RAM"))
    (evidence,) = kind.to_finding().evidence
    assert evidence.summary.count(" to ") == 24
    assert "more change" not in evidence.summary
