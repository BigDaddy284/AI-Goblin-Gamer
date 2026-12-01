from __future__ import annotations

import time

import pytest

from ai_goblin_gamer.core import Capability, Frame, GameId, InvalidValueError
from ai_goblin_gamer.observation.memory_changes import ByteChange, MemoryChanges, diff_memory
from ai_goblin_gamer.observation.recording import FrameRecord, Recorder, Recording
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "00000000")
EVENT_STEPS = (3, 7, 8)


def build(columns: list[list[int]], region: str = "RAM") -> Recording:
    """A recording whose byte ``a`` takes the values ``columns[a]`` frame by frame."""
    frames = len(columns[0])
    recording = Recording(GAME, (region,))
    for i in range(frames):
        memory = {region: bytes(col[i] for col in columns)}
        recording._append(FrameRecord(Frame(i), frozenset(), memory))
    return recording


def known() -> MemoryChanges:
    n = 10
    constant = [5] * n
    counter = [i for i in range(n)]
    wrapping = [(250 + i) % 256 for i in range(n)]
    events_only = [0, 0, 0, 1, 1, 1, 1, 2, 3, 3]  # changes at steps 3, 7, 8
    events_and_more = [0, 1, 1, 2, 2, 2, 2, 3, 4, 4]  # changes at 1, 3, 7, 8
    toggle = [i % 2 for i in range(n)]
    return MemoryChanges(
        build([constant, counter, wrapping, events_only, events_and_more, toggle]), "RAM"
    )


def test_change_counts_and_never_changed() -> None:
    changes = known()
    assert list(changes.change_counts()) == [0, 9, 9, 3, 4, 9]
    assert changes.never_changed() == [0]
    assert (changes.steps, changes.size) == (9, 6)


def test_changed_between_and_at() -> None:
    changes = known()
    assert changes.changed_between(0, 0) == []
    assert changes.changed_between(0, 2) == [1, 2, 4]
    assert changes.changed_at(3) == [1, 2, 3, 4, 5]
    assert changes.changed_at(1) == [1, 2, 4, 5]


def test_changed_only_at() -> None:
    changes = known()
    assert changes.changed_only_at(EVENT_STEPS) == [3]
    assert changes.changed_only_at([3]) == []


def test_steady_counters() -> None:
    changes = known()
    assert changes.steady_counters() == [1, 2]
    assert changes.steady_counters(2) == []


def test_history_range_distinct() -> None:
    changes = known()
    assert changes.history(3) == (0, 0, 0, 1, 1, 1, 1, 2, 3, 3)
    assert changes.value_range(2) == (0, 255)
    assert changes.distinct_values(5) == (0, 1)


@pytest.mark.parametrize("bad", [-1, 10, True, 1.0])
def test_index_bounds(bad: object) -> None:
    changes = known()
    with pytest.raises(InvalidValueError):
        changes.changed_between(0, bad)  # type: ignore[arg-type]


def test_step_zero_and_empty_steps_refused() -> None:
    changes = known()
    with pytest.raises(InvalidValueError):
        changes.changed_at(0)
    with pytest.raises(InvalidValueError):
        changes.changed_only_at([])
    with pytest.raises(InvalidValueError):
        changes.changed_only_at([0, 3])


@pytest.mark.parametrize("bad", [-1, 6, False])
def test_address_bounds(bad: object) -> None:
    with pytest.raises(InvalidValueError):
        known().history(bad)  # type: ignore[arg-type]


def test_region_must_be_recorded() -> None:
    with pytest.raises(InvalidValueError):
        MemoryChanges(build([[1, 2]]), "VRAM")


def test_single_record() -> None:
    changes = MemoryChanges(build([[1], [2]]), "RAM")
    assert changes.steps == 0
    assert changes.never_changed() == [0, 1]
    assert changes.steady_counters() == []


def test_diff_memory() -> None:
    before = {"A": b"\x00\x01\x02", "B": b"\x09"}
    after = {"A": b"\x00\x05\x02", "B": b"\x08"}
    assert diff_memory(before, after) == (
        ByteChange("A", 1, 1, 5),
        ByteChange("B", 0, 9, 8),
    )
    assert diff_memory(before, before) == ()
    with pytest.raises(InvalidValueError):
        diff_memory(before, {"A": b"\x00\x01\x02"})
    with pytest.raises(InvalidValueError):
        diff_memory(before, {"A": b"\x00", "B": b"\x09"})


def practice_recording(frames: int) -> tuple[Recording, str]:
    adapter = PracticeAdapter(3, frozenset(Capability))
    adapter.connect()
    region = adapter.capabilities.regions[0].name
    recorder = Recorder(adapter, [region], screen=False)
    recorder.start()
    buttons = adapter.capabilities.buttons
    for i in range(frames):
        recorder.step([buttons[i % len(buttons)]] if i % 3 == 0 else [])
    return recorder.recording, region


def test_practice_counts_match_brute_force() -> None:
    recording, region = practice_recording(200)
    changes = MemoryChanges(recording, region)
    records = recording.records
    brute = [
        sum(
            records[i].memory[region][a] != records[i - 1].memory[region][a]
            for i in range(1, len(records))
        )
        for a in range(changes.size)
    ]
    assert list(changes.change_counts()) == brute
    assert changes.steady_counters()  # some byte ticks every frame; which one is not assumed


def test_analysis_speed() -> None:
    recording, region = practice_recording(600)
    started = time.monotonic()
    changes = MemoryChanges(recording, region)
    changes.change_counts()
    changes.steady_counters()
    changes.changed_only_at([5, 50])
    assert time.monotonic() - started < 1.0
