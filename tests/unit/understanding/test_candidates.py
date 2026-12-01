from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import pytest

from ai_goblin_gamer.core import Frame, GameId, InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord, Recorder, Recording
from ai_goblin_gamer.understanding import (
    Candidate,
    CandidateKind,
    Confidence,
    EvidenceKind,
    find_candidates,
)
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "00000000")
FRAMES = 300
START = 100  # first frame number, so evidence frames are visibly real frame numbers


def build(columns: dict[int, Callable[[int], int]], size: int = 32) -> Recording:
    """A recording where byte ``a`` holds ``columns[a](i)`` at record ``i`` (others stay 7)."""
    recording = Recording(GAME, ("RAM",))
    for i in range(FRAMES + 1):
        ram = bytearray([7] * size)
        for address, value in columns.items():
            ram[address] = value(i) & 0xFF
        recording._append(FrameRecord(Frame(START + i), frozenset(), {"RAM": bytes(ram)}))
    return recording


def by_address(found: tuple[Candidate, ...]) -> dict[int, Candidate]:
    return {c.address: c for c in found}


def number_bytes(
    value: Callable[[int], int], size: int, order: str
) -> dict[int, Callable[[int], int]]:
    shifts = [8 * k for k in range(size)]
    if order == "big":
        shifts.reverse()

    def byte(shift: int) -> Callable[[int], int]:
        return lambda i: value(i) >> shift

    return {k: byte(shift) for k, shift in enumerate(shifts)}


def test_counters() -> None:
    found = by_address(
        find_candidates(
            build(
                {
                    0: lambda i: i,  # frame counter, wraps past 255
                    1: lambda i: 200 - i // 4,  # down every 4 frames
                    2: lambda i: sum(1 for j in (3, 10, 50, 51, 200) if j <= i),  # irregular
                    3: lambda i: 2 * (i // 10),  # step 2 every 10 frames
                }
            ),
            "RAM",
        )
    )
    assert set(found) == {0, 1, 2, 3}
    frame = found[0]
    assert frame.kind is CandidateKind.COUNTER
    assert frame.claim == "counts up by 1 every frame"
    assert frame.details["step"] == 1
    assert frame.details["interval"] == 1
    assert frame.details["changes"] == FRAMES
    assert frame.change_frames[:3] == (Frame(START + 1), Frame(START + 2), Frame(START + 3))
    assert found[1].claim == "counts down by 1 every 4 frames"
    assert found[2].claim == "counts up by 1 at irregular times"
    assert found[2].details["interval"] is None
    assert found[2].change_frames == tuple(Frame(START + j) for j in (3, 10, 50, 51, 200))
    assert found[3].claim == "counts up by 2 every 10 frames"


def test_bounded_values() -> None:
    found = by_address(
        find_candidates(
            build(
                {
                    4: lambda i: 3 if i < 100 else (2 if i < 200 else 3),  # two changes only
                    5: lambda i: (i // 20) % 2,  # toggle
                    6: lambda i: [0, 4, 9, 4][(i // 30) % 4],
                    7: lambda i: (i * 37) % 100,  # many values
                }
            ),
            "RAM",
        )
    )
    assert all(c.kind is CandidateKind.BOUNDED for c in found.values())
    assert found[4].claim == "switches between 2 and 3"
    assert found[4].details["changes"] == 2
    assert found[5].claim == "switches between 0 and 1"
    assert found[6].claim == "takes 3 values: 0, 4, 9"
    assert found[6].details["values"] == [0, 4, 9]
    assert found[7].claim.startswith("ranges from 0 to 99 (100 different values)")
    assert "values" not in found[7].details


def test_little_endian_number() -> None:
    climb = number_bytes(lambda i: 200 + 3 * i, 2, "little")
    found = find_candidates(build({10 + k: f for k, f in climb.items()}), "RAM")
    assert len(found) == 1
    number = found[0]
    assert (number.kind, number.address, number.size, number.order) == (
        CandidateKind.NUMBER,
        10,
        2,
        "little",
    )
    assert number.subject == "RAM 0x000A-0x000B"
    assert (number.details["first"], number.details["last"]) == (200, 200 + 3 * FRAMES)
    assert (number.details["min"], number.details["max"]) == (200, 200 + 3 * FRAMES)
    assert "2 bytes (low byte first)" in number.claim


def test_big_endian_number_falling() -> None:
    fall = number_bytes(lambda i: 5000 - 7 * i, 2, "big")
    found = find_candidates(build({20 + k: f for k, f in fall.items()}), "RAM")
    assert len(found) == 1
    assert (found[0].address, found[0].size, found[0].order) == (20, 2, "big")
    assert (found[0].details["first"], found[0].details["last"]) == (5000, 5000 - 7 * FRAMES)
    assert "high byte first" in found[0].claim


def test_three_byte_number() -> None:
    big = number_bytes(lambda i: 65_400 + 997 * i, 3, "little")
    found = find_candidates(build({12 + k: f for k, f in big.items()}), "RAM")
    assert [(c.kind, c.address, c.size) for c in found] == [(CandidateKind.NUMBER, 12, 3)]
    assert found[0].details["last"] == 65_400 + 997 * FRAMES


def test_long_chains_are_cut_without_sharing_bytes() -> None:
    huge = number_bytes(lambda i: 0xFFFF_FF00 + 40_000_019 * i, 5, "little")
    found = find_candidates(build({0 + k: f for k, f in huge.items()}), "RAM")
    numbers = [c for c in found if c.kind is CandidateKind.NUMBER]
    assert numbers[0].size == 4
    covered = [a for c in found for a in range(c.address, c.address + c.size)]
    assert len(covered) == len(set(covered))


def test_high_byte_jumping_without_carries_is_not_a_number() -> None:
    found = by_address(
        find_candidates(
            build(
                {
                    8: lambda i: i,  # wraps at 256 (one carry moment)
                    9: lambda i: (i // 30) * 5,  # moves often, never with the carry
                }
            ),
            "RAM",
        )
    )
    assert found[8].kind is CandidateKind.COUNTER
    assert found[9].kind is not CandidateKind.NUMBER
    assert found[9].size == 1


def test_constant_bytes_are_not_candidates() -> None:
    assert find_candidates(build({}), "RAM") == ()


def test_findings_with_evidence() -> None:
    candidate = find_candidates(build({0: lambda i: i}), "RAM")[0]
    finding = candidate.to_finding()
    assert finding.subject == "RAM 0x0000"
    assert finding.claim == "it counts up by 1 every frame"
    assert finding.confidence is Confidence.MEDIUM
    (evidence,) = finding.evidence
    assert evidence.kind is EvidenceKind.RECORDING
    assert evidence.summary == f"watched {FRAMES} frames: it counts up by 1 every frame"
    assert len(evidence.frames) == 10
    assert evidence.details["address"] == 0
    assert evidence.details["region"] == "RAM"
    assert evidence.details["kind"] == "counter"


def test_edges() -> None:
    single = Recording(GAME, ("RAM",))
    single._append(FrameRecord(Frame(0), frozenset(), {"RAM": b"\x01\x02"}))
    assert find_candidates(single, "RAM") == ()
    with pytest.raises(InvalidValueError):
        find_candidates(build({}), "VRAM")
    with pytest.raises(InvalidValueError):
        find_candidates(build({}), 3)  # type: ignore[arg-type]
    one_byte = Recording(GAME, ("R",))
    for i in range(5):
        one_byte._append(FrameRecord(Frame(i), frozenset(), {"R": bytes([i])}))
    assert [c.claim for c in find_candidates(one_byte, "R")] == ["counts up by 1 every frame"]


def test_practice_game_black_box() -> None:
    adapter = PracticeAdapter(5)
    adapter.connect()
    region = adapter.capabilities.regions[0].name
    recorder = Recorder(adapter, [region], screen=False)
    recorder.start()
    buttons = adapter.capabilities.buttons
    for i in range(600):
        recorder.step([buttons[(i // 40) % len(buttons)]] if i % 3 else [])
    recording = recorder.recording
    found = find_candidates(recording, region)
    assert found == find_candidates(recording, region)  # deterministic
    assert found
    memory = np.stack([np.frombuffer(r.memory[region], dtype=np.uint8) for r in recording.records])
    never = set(np.flatnonzero((memory == memory[0]).all(axis=0)).tolist())
    for candidate in found:
        finding = candidate.to_finding()
        assert finding.confidence is Confidence.MEDIUM
        assert finding.evidence[0].frames
        covered = set(range(candidate.address, candidate.address + candidate.size))
        assert covered - never  # something it covers did change


def test_speed() -> None:
    def column(a: int) -> Callable[[int], int]:
        return lambda i: (i * a) // 7

    columns = {a: column(a) for a in range(0, 2048, 3)}
    recording = build(columns, size=2048)
    started = time.monotonic()
    find_candidates(recording, "RAM")
    assert time.monotonic() - started < 1.0


def test_neighbours_that_reset_each_other_are_not_a_number() -> None:
    # Byte 16 drops by one now and then and refills to 3 when byte 17 drops: a pair that
    # moves together but jumps far as a number, so it isn't one.
    def low(i: int) -> int:
        return 3 - (i % 40) // 10

    def high(i: int) -> int:
        return 9 - i // 40

    found = by_address(find_candidates(build({16: low, 17: high}), "RAM"))
    assert set(found) == {16, 17}
    assert all(c.size == 1 for c in found.values())


def test_number_with_varying_speed_and_pauses() -> None:
    speeds = [0, 1, 2, 3, 4, 0, 0, 5, 2, 1]

    def position(i: int) -> int:
        return 240 + sum(speeds[j % len(speeds)] for j in range(i))

    found = find_candidates(build(number_bytes(position, 2, "little")), "RAM")
    assert [(c.kind, c.address, c.size) for c in found] == [(CandidateKind.NUMBER, 0, 2)]
    assert found[0].details["first"] == 240
    assert found[0].details["last"] == position(FRAMES)
