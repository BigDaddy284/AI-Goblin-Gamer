"""T-729 Part A: each recording's bytes are stacked once, and the naming step says how far it
has got (A1, A4, A5). Numbers are written out by hand; no fact of any game."""

from __future__ import annotations

import random
import re
from collections import Counter

import numpy as np
import numpy.typing as npt
import pytest

from ai_goblin_gamer.adapters import ScreenImage
from ai_goblin_gamer.core import Frame, GameId, InvalidValueError
from ai_goblin_gamer.observation import recording as recording_module
from ai_goblin_gamer.observation.memory_changes import MemoryChanges
from ai_goblin_gamer.observation.recording import FrameRecord, Recording
from ai_goblin_gamer.understanding import MappingSettings, Notebook, map_game
from ai_goblin_gamer.understanding import mapping as mapping_module
from ai_goblin_gamer.understanding.candidates import find_candidates
from ai_goblin_gamer.understanding.events import (
    TELL_EVERY_S,
    Change,
    Occurrence,
    find_events,
    value_series,
)
from ai_goblin_gamer.understanding.finish import find_progress
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "00000729")


def record(recording: Recording, i: int, memory: dict[str, bytes]) -> None:
    recording._append(FrameRecord(Frame(i), frozenset(), memory))


def three() -> Recording:
    recording = Recording(GAME, ("Work", "Other"))
    record(recording, 0, {"Work": b"\x01\x02\x03", "Other": b"\x00"})
    record(recording, 1, {"Work": b"\x01\x05\x03", "Other": b"\x00"})
    record(recording, 2, {"Work": b"\xff\x05\x00", "Other": b"\x07"})
    return recording


# --- A1: Recording.values ------------------------------------------------------------------


def test_a1_values_are_the_areas_bytes_one_row_per_record() -> None:
    recording = three()
    values = recording.values("Work")
    assert values.dtype == np.uint8
    assert values.tolist() == [[1, 2, 3], [1, 5, 3], [255, 5, 0]]
    assert recording.values("Other").tolist() == [[0], [0], [7]]


def test_a1_the_same_array_until_a_record_is_appended() -> None:
    recording = three()
    first = recording.values("Work")
    assert recording.values("Work") is first  # kept: the same object
    record(recording, 3, {"Work": b"\x09\x08\x07", "Other": b"\x01"})
    after = recording.values("Work")
    assert after is not first
    assert after.tolist() == [[1, 2, 3], [1, 5, 3], [255, 5, 0], [9, 8, 7]]
    assert first.tolist() == [[1, 2, 3], [1, 5, 3], [255, 5, 0]]  # the old one is untouched
    assert recording.values("Work") is after


def test_a1_the_array_is_read_only() -> None:
    values = three().values("Work")
    assert not values.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        values[0, 0] = 9


def test_a1_an_area_not_recorded_and_an_empty_recording_are_refused() -> None:
    with pytest.raises(InvalidValueError, match="'Bus' was not recorded"):
        three().values("Bus")
    with pytest.raises(InvalidValueError, match="the recording is empty"):
        Recording(GAME, ("Work",)).values("Work")
    # MemoryChanges refuses them as it did before, through it.
    with pytest.raises(InvalidValueError, match="'Bus' was not recorded"):
        MemoryChanges(three(), "Bus")
    with pytest.raises(InvalidValueError, match="the recording is empty"):
        MemoryChanges(Recording(GAME, ("Work",)), "Work")


def test_a1_memory_changes_shares_the_recordings_array() -> None:
    recording = three()
    assert MemoryChanges(recording, "Work").values is recording.values("Work")


# --- A3's third part: Occurrence.frames worked out once ------------------------------------


def test_a3_an_occurrences_frames_are_the_same_value_in_the_same_order_and_made_once() -> None:
    changes = (
        Change("RAM 0x0001", Frame(12), 0, 1),
        Change("RAM 0x0002", Frame(10), 4, 3),
        Change("RAM 0x0003", Frame(12), 7, 8),
        Change("the screen", Frame(11), 0, 1),
    )
    occurrence = Occurrence(changes)
    assert occurrence.frames == (Frame(10), Frame(11), Frame(12))
    assert occurrence.frames is occurrence.frames  # worked out once, when it was made
    assert occurrence == Occurrence(changes)  # compared by its changes, as before
    assert "frames" not in repr(occurrence)


# --- A4: values found unchanged ------------------------------------------------------------


def old_value_series(
    recording: Recording, region: str, address: int, size: int, order: str | None
) -> list[int]:
    """main's way: stack the area's bytes at every record again, then take the columns."""
    values = np.stack([np.frombuffer(r.memory[region], dtype=np.uint8) for r in recording.records])
    series = np.zeros(len(values), dtype=np.int64)
    for k in range(size):
        shift = 8 * k if order != "big" else 8 * (size - 1 - k)
        series += values[:, address + k].astype(np.int64) << shift
    return [int(v) for v in series]


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("size", [1, 2, 3, 4])
@pytest.mark.parametrize("order", [None, "big"])
def test_a4_value_series_is_as_the_old_way(seed: int, size: int, order: str | None) -> None:
    rng = random.Random(seed)
    recording = Recording(GAME, ("RAM",))
    for i in range(50):
        record(recording, i, {"RAM": bytes(rng.randrange(256) for _ in range(12))})
    for address in range(12 - size + 1):
        assert value_series(recording, "RAM", address, size, order).tolist() == (
            old_value_series(recording, "RAM", address, size, order)
        )


# --- A5: telling how far it has got --------------------------------------------------------


class Ticking:
    """A clock that moves on ``step`` seconds each time it is read."""

    def __init__(self, step: float) -> None:
        self.now, self.step, self.read = 0.0, step, 0

    def __call__(self) -> float:
        self.now += self.step
        self.read += 1
        return self.now


def moving(frames: int = 300, seed: int = 5) -> Recording:
    """16 bytes, most changing at a few drawn moments, two following a clock; the screen cuts
    whenever byte 3 goes up."""
    rng = random.Random(seed)
    moments = {a: sorted(rng.sample(range(1, frames), 3)) for a in range(2, 16)}
    recording = Recording(GAME, ("RAM",))
    ram = bytearray(16)
    for i in range(frames + 1):
        ram[0] = i % 256
        ram[1] = (i // 4) % 256
        for address, at in moments.items():
            if i in at:
                ram[address] = (ram[address] + 1) % 256
        shade = 255 if ram[3] % 2 else 0
        screen = ScreenImage(2, 2, bytes([shade]) * 12)
        recording._append(FrameRecord(Frame(i), frozenset(), {"RAM": bytes(ram)}, screen))
    return recording


def test_a5_find_events_tells_value_v_of_n_every_10_seconds_and_finds_the_same() -> None:
    recording = moving()
    candidates = find_candidates(recording, "RAM")
    n = len(candidates)
    assert n == 16
    quiet = find_events(recording, candidates)
    told: list[str] = []
    assert find_events(recording, candidates, progress=told.append, clock=lambda: 5.0) == quiet
    assert told == []  # a clock that stands still: nothing to tell
    clock = Ticking(4.0)  # 10 seconds go by every third reading
    assert find_events(recording, candidates, progress=told.append, clock=clock) == quiet
    assert clock.read == 1 + n  # once as it begins, once before each value
    # It began at 4 s; value V is read at 4 + 4V s: told at values 3, 6, 9, 12 and 15
    # (16, 28, 40, 52 and 64 s), each 12 s after the last.
    assert told == [
        "value 3 of 16",
        "value 6 of 16",
        "value 9 of 16",
        "value 12 of 16",
        "value 15 of 16",
    ]
    assert TELL_EVERY_S == 10.0


def test_a5_find_progress_tells_value_v_of_n_and_finds_the_same() -> None:
    recordings = [moving(seed=5), moving(seed=6)]
    candidates = find_candidates(recordings[0], "RAM")
    quiet = find_progress(recordings, candidates)
    told: list[str] = []
    clock = Ticking(4.0)
    assert find_progress(recordings, candidates, progress=told.append, clock=clock) == quiet
    assert told == [
        "value 3 of 16",
        "value 6 of 16",
        "value 9 of 16",
        "value 12 of 16",
        "value 15 of 16",
    ]
    assert find_progress(recordings, candidates, clock=Ticking(11.0)) == quiet  # nothing told


def test_a5_nothing_is_told_without_progress_and_bad_tellers_are_refused() -> None:
    recording = moving()
    candidates = find_candidates(recording, "RAM")
    clock = Ticking(100.0)
    find_events(recording, candidates, clock=clock)
    find_progress([recording], candidates, clock=clock)
    assert clock.read == 0  # without progress the clock isn't even read
    for call in (
        lambda **kw: find_events(recording, candidates, **kw),
        lambda **kw: find_progress([recording], candidates, **kw),
    ):
        with pytest.raises(InvalidValueError, match="progress must be callable"):
            call(progress="say")
        with pytest.raises(InvalidValueError, match="clock"):
            call(clock=5.0)

    def broken(_text: str) -> None:
        raise RuntimeError("the window has gone")

    with pytest.raises(RuntimeError, match="the window has gone"):
        find_events(recording, candidates, progress=broken, clock=Ticking(11.0))
    with pytest.raises(RuntimeError, match="the window has gone"):
        find_progress([recording], candidates, progress=broken, clock=Ticking(11.0))


QUICK = MappingSettings(probe_frames=60, play_frames=300, plays=2, control_frames=15)


def test_a5_map_game_tells_the_stage_before_the_value(monkeypatch: pytest.MonkeyPatch) -> None:
    """``map_game`` hands find_events and find_progress its ``progress``, with the stage before
    what they tell ("looking for events, value V of N"); what is recorded is the same as with
    the real clock."""
    practice = PracticeAdapter(11)
    practice.connect()
    plain = Notebook(practice.game_id())
    before = map_game(practice, plain, QUICK)
    seconds = iter(range(0, 10**9, 11))

    def ticking(name: str) -> object:
        real = getattr(mapping_module, name)

        def call(*args: object, **kwargs: object) -> object:
            return real(*args, clock=lambda: float(next(seconds)), **kwargs)

        return call

    monkeypatch.setattr(mapping_module, "find_events", ticking("find_events"))
    monkeypatch.setattr(mapping_module, "find_progress", ticking("find_progress"))
    heard: list[str] = []
    notebook = Notebook(practice.game_id())
    report = map_game(practice, notebook, QUICK, progress=heard.append)
    n = len(report.candidates)
    events = [h for h in heard if h.startswith("looking for events, ")]
    progress = [h for h in heard if h.startswith("looking for progress, ")]
    assert events
    assert progress
    assert all(re.fullmatch(rf"looking for events, value \d+ of {n}", t) for t in events)
    assert all(re.fullmatch(rf"looking for progress, value \d+ of {n}", t) for t in progress)
    stage = heard.index("looking for events")
    assert heard[stage + 1].startswith("looking for events, value ")  # told after the stage
    assert report.events == before.events
    assert report.progress == before.progress
    assert report.relationships == before.relationships
    assert [(f.subject, f.claim, f.confidence) for f in notebook] == [
        (f.subject, f.claim, f.confidence) for f in plain
    ]


def test_a2_map_game_stacks_each_recordings_area_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A2 on the practice game too (quick; the large area's test is ``slow``): a spy counts
    every stacking by recording and area, each recording's list of records kept so its id
    can't be reused."""
    real = recording_module._stacked
    calls: Counter[tuple[int, str]] = Counter()
    kept: dict[int, object] = {}

    def spy(records: list[FrameRecord], region: str) -> npt.NDArray[np.uint8]:
        kept[id(records)] = records
        calls[(id(records), region)] += 1
        return real(records, region)

    monkeypatch.setattr(recording_module, "_stacked", spy)
    practice = PracticeAdapter(11)
    practice.connect()
    map_game(practice, Notebook(practice.game_id()), QUICK)
    assert calls
    assert max(calls.values()) == 1
