"""T-729 Part A: the naming step on a large memory area takes seconds, not hours.

The scripted emulator here holds no fact of any game. It has a small area ("Work", 2,048
bytes) and a large one ("Bus", 65,536 bytes). Bus shows Work at four offsets, and holds a
stretch of 16,384 bytes that switches between four seeded contents at seeded uneven moments
(about 3 switches in 100 frames), as a window onto other memory that can be switched would.
Work has about 300 changing bytes: clocks, values that change rarely, values the buttons move.
"""

from __future__ import annotations

import random
import time
from collections import Counter

import numpy as np
import numpy.typing as npt
import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    MemoryRegion,
)
from ai_goblin_gamer.observation import recording as recording_module
from ai_goblin_gamer.observation.recording import FrameRecord
from ai_goblin_gamer.understanding import Notebook, map_game

WORK = 2048
BUS = 65536
WORK_AT = (0x0000, 0x0800, 0x1000, 0x1800)  # Bus shows Work at these offsets
WINDOW_AT, WINDOW = 0x8000, 16384  # the stretch of Bus that switches
CLOCKS = range(0, 40)  # one up every frame
RARE = range(100, 320)  # each changes at a few seeded moments
MOVED = range(400, 440)  # five for each of eight buttons, up while it is held
BUTTONS = tuple(Button(name) for name in ("A", "B", "Up", "Down", "Left", "Right", "C", "D"))
SCHEDULE = 4096  # the seeded schedules repeat after this many frames


class BigBus(EmulatorAdapter):
    """Two areas, one large, as described in the module's notes."""

    def __init__(self, seed: int = 29) -> None:
        super().__init__()
        rng = random.Random(seed)
        self.banks = [bytes(rng.randrange(256) for _ in range(WINDOW)) for _ in range(4)]
        self.rare: dict[int, list[int]] = {}
        for address in RARE:
            for _ in range(rng.randint(2, 6)):
                self.rare.setdefault(rng.randrange(1, SCHEDULE), []).append(address)
        self.switches: dict[int, int] = {}
        frame = 0
        while frame < SCHEDULE:
            frame += rng.randint(5, 60)  # uneven: about 3 switches in 100 frames
            self.switches[frame] = rng.randrange(4)
        self.static = bytes(rng.randrange(256) for _ in range(BUS))
        self.frame = 0
        self.work = bytearray(WORK)
        self.bank = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[int, bytes, int]] = {}

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            frozenset(Capability),
            (MemoryRegion("Work", WORK, writable=True), MemoryRegion("Bus", BUS)),
            BUTTONS,
        )

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GameId("TEST", "crc32", "0b16b005")

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self.frame += 1
            at = self.frame % SCHEDULE
            for address in CLOCKS:
                self.work[address] = (self.work[address] + 1) % 256
            for address in self.rare.get(at, ()):
                self.work[address] = (self.work[address] + 7) % 256
            for k, button in enumerate(BUTTONS):
                if button in self.held:
                    for address in MOVED[5 * k : 5 * k + 5]:
                        self.work[address] = (self.work[address] + 1) % 256
            if at in self.switches:
                self.bank = self.switches[at]

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _bus(self) -> bytes:
        bus = bytearray(self.static)
        for at in WORK_AT:
            bus[at : at + WORK] = self.work
        bus[WINDOW_AT : WINDOW_AT + WINDOW] = self.banks[self.bank]
        return bytes(bus)

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        data = bytes(self.work) if region == "Work" else self._bus()
        return data[address : address + length]

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        raise AssertionError("mapping never writes")

    def _do_screen(self) -> ScreenImage:
        shade = (self.bank * 60) % 256
        return ScreenImage(2, 2, bytes([shade]) * 12)

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = frozenset(pressed)

    def _do_save_state(self) -> StateHandle:
        handle = StateHandle(f"s{len(self.states)}")
        self.states[handle.id] = (self.frame, bytes(self.work), self.bank)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        frame, work, bank = self.states[handle.id]
        self.frame, self.work, self.bank = frame, bytearray(work), bank


@pytest.mark.slow
def test_a2_a3_naming_on_a_large_area_takes_seconds_and_stacks_each_area_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A3: ``map_game`` with default settings finishes in under 120 seconds on the large area
    (on main it ran for more than 10 minutes, as in the user's run). A2: the bytes of each
    recording's area are stacked at most once (a spy counts every stacking by recording and
    area; each recording's list of records is kept so its id can't be reused)."""
    real = recording_module._stacked
    calls: Counter[tuple[int, str]] = Counter()
    kept: dict[int, object] = {}

    def spy(records: list[FrameRecord], region: str) -> npt.NDArray[np.uint8]:
        kept[id(records)] = records
        calls[(id(records), region)] += 1
        return real(records, region)

    monkeypatch.setattr(recording_module, "_stacked", spy)
    game = BigBus()
    game.connect()
    notebook = Notebook(game.game_id())
    told: list[str] = []
    began = time.monotonic()
    report = map_game(game, notebook, progress=told.append)
    took = time.monotonic() - began
    assert took < 120, f"the naming step took {took:.1f} s"
    assert report.watched == ("Work", "Bus")
    assert calls  # the spy saw the stacking
    assert max(calls.values()) == 1, [k for k, n in calls.items() if n > 1]
    # Every value of Bus's window and of Work's four copies was a candidate: a large area.
    assert len(report.candidates) > WINDOW
    assert report.kinds >= 1
    print(  # for the completion report: the true numbers, and the time
        f"\ncandidates {len(report.candidates)}, kinds {report.kinds}, compared "
        f"{report.compared}, events {len(report.events)}, relationships "
        f"{len(report.relationships)}, findings {len(report.recorded)}, {took:.1f} s"
    )
