"""Recording tests. The practice adapter is used as a black box: no game knowledge here."""

from __future__ import annotations

import dataclasses
import time

import pytest

from ai_goblin_gamer.core import (
    AdapterError,
    Button,
    Capability,
    CapabilityError,
    Frame,
    InvalidValueError,
)
from ai_goblin_gamer.observation.recording import FrameRecord, Recorder
from practice_adapter import PracticeAdapter

ALL = frozenset(Capability)


def connected(caps: frozenset[Capability] = ALL, seed: int = 0) -> PracticeAdapter:
    adapter = PracticeAdapter(seed, caps)
    adapter.connect()
    return adapter


def some_inputs(adapter: PracticeAdapter, count: int) -> list[frozenset[Button]]:
    buttons = adapter.capabilities.buttons
    return [frozenset(b for j, b in enumerate(buttons) if (i >> j) & 1) for i in range(count)]


def test_baseline_and_steps() -> None:
    adapter = connected()
    recorder = Recorder(adapter)
    baseline = recorder.start()
    assert baseline.inputs == frozenset()
    plan = some_inputs(adapter, 50)
    for held in plan:
        record = recorder.step(held)
        assert record.inputs == held
        for region in adapter.capabilities.regions:
            assert record.memory[region.name] == adapter.read_memory(region.name, 0, region.size)
        assert record.screen == adapter.screen()
    recording = recorder.recording
    assert len(recording) == 51
    frames = [r.frame.number for r in recording.records]
    assert frames == list(range(frames[0], frames[0] + 51))
    assert list(recording.inputs()) == plan
    assert recording.game == adapter.game_id()


def test_screen_every_n() -> None:
    adapter = connected()
    recorder = Recorder(adapter, screen_every=5)
    recorder.start()
    for _ in range(12):
        recorder.step()
    with_screen = [i for i, r in enumerate(recorder.recording.records) if r.screen is not None]
    assert with_screen == [0, 5, 10]


def test_region_subset_and_unknown() -> None:
    adapter = connected()
    name = adapter.capabilities.regions[0].name
    recorder = Recorder(adapter, [name], screen=False)
    assert set(recorder.start().memory) == {name}
    with pytest.raises(InvalidValueError):
        Recorder(adapter, ["no such region"])
    with pytest.raises(InvalidValueError):
        Recorder(adapter, [name, name])


@pytest.mark.parametrize("missing", [Capability.FRAME_ADVANCE, Capability.INPUT])
def test_required_capabilities(missing: Capability) -> None:
    with pytest.raises(CapabilityError):
        Recorder(connected(ALL - {missing}))


def test_without_screen() -> None:
    adapter = connected(ALL - {Capability.SCREEN})
    recorder = Recorder(adapter)
    assert recorder.start().screen is None
    with pytest.raises(CapabilityError):
        Recorder(adapter, screen=True)


def test_without_memory_reads() -> None:
    adapter = connected(ALL - {Capability.READ_MEMORY, Capability.WRITE_MEMORY})
    recorder = Recorder(adapter)
    assert recorder.start().memory == {}


@pytest.mark.parametrize("every", [0, -1, 1.5, True])
def test_bad_screen_every(every: object) -> None:
    with pytest.raises(InvalidValueError):
        Recorder(connected(), screen_every=every)  # type: ignore[arg-type]


def test_recording_never_writes() -> None:
    adapter = connected()
    recorder = Recorder(adapter)
    recorder.start()
    for held in some_inputs(adapter, 40):
        recorder.step(held)
    assert adapter.write_log.is_clean


def test_timeline_jump_refused() -> None:
    adapter = connected()
    recorder = Recorder(adapter, screen=False)
    recorder.start()
    handle = adapter.save_state()
    for _ in range(5):
        recorder.step()
    adapter.load_state(handle)
    with pytest.raises(AdapterError, match="jumped"):
        recorder.step()
    assert len(recorder.recording) == 6


def test_step_before_start() -> None:
    recorder = Recorder(connected())
    with pytest.raises(InvalidValueError):
        recorder.step()
    with pytest.raises(InvalidValueError):
        _ = recorder.recording


def test_replay_reproduces_memory() -> None:
    first = connected(seed=8)
    recorder = Recorder(first, screen=False)
    recorder.start()
    for held in some_inputs(first, 120):
        recorder.step(held)
    original = recorder.recording

    second = connected(seed=8)
    replayer = Recorder(second, screen=False)
    replayer.start()
    for held in original.inputs():
        replayer.step(held)
    assert [r.memory for r in replayer.recording.records] == [r.memory for r in original.records]


def test_records_are_immutable() -> None:
    recorder = Recorder(connected(), screen=False)
    record = recorder.start()
    with pytest.raises(dataclasses.FrozenInstanceError):
        record.frame = Frame(9)  # type: ignore[misc]
    with pytest.raises(TypeError):
        record.memory["x"] = b""  # type: ignore[index]
    assert isinstance(recorder.recording.records, tuple)


def test_frame_record_validates() -> None:
    with pytest.raises(InvalidValueError):
        FrameRecord(0, frozenset(), {})  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        FrameRecord(Frame(0), frozenset({"A"}), {})  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        FrameRecord(Frame(0), frozenset(), {"RAM": bytearray(1)})  # type: ignore[dict-item]


def test_recording_speed() -> None:
    adapter = connected()
    recorder = Recorder(adapter)
    recorder.start()
    started = time.monotonic()
    for _ in range(600):
        recorder.step()
    assert time.monotonic() - started < 10
