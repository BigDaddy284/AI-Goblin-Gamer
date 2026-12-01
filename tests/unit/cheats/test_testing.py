"""Cheat testing against a scripted game whose rules are defined here."""

from __future__ import annotations

import random
from typing import Any

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.cheats import (
    Cheat,
    CheatEngine,
    CheatKind,
    CheatStatus,
    make_cheat,
    propose_cheats,
    try_cheat,
)
from ai_goblin_gamer.core import (
    AdapterError,
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
)
from ai_goblin_gamer.understanding import (
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    MappingSettings,
    Notebook,
    map_game,
)
from practice_adapter import PracticeAdapter

DRAIN, MIRROR, MASTER, RESET, COUNTER, NOISE = range(6)


class Scripted(EmulatorAdapter):
    def __init__(self) -> None:
        super().__init__()
        self.ram = bytearray([200, 50, 50, 0, 0, 0, 0, 0])
        self.frame = 0
        self.states: dict[str, tuple[bytes, int]] = {}
        self.noise = random.Random(4)
        self.fail_on_load: int | None = None
        self.loads = 0

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            frozenset(Capability), (MemoryRegion("RAM", 8, writable=True),), (Button("A"),)
        )

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GameId("TEST", "crc32", "00000002")

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self.ram[DRAIN] = max(0, self.ram[DRAIN] - 1)
            if self.frame % 10 == 0:
                self.ram[MASTER] = max(0, self.ram[MASTER] - 1)
            self.ram[MIRROR] = self.ram[MASTER]
            self.ram[RESET] = 0
            self.ram[COUNTER] = (self.ram[COUNTER] + 1) % 256
            self.ram[NOISE] = self.noise.randrange(256)
            self.frame += 1

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return bytes(self.ram[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.ram[address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes(3))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        pass

    def _do_save_state(self) -> StateHandle:
        handle = StateHandle(f"s{len(self.states)}")
        self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        self.loads += 1
        if self.fail_on_load == self.loads:
            raise RuntimeError("emulator went quiet")
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram


FINDING = Finding(
    "RAM 0x0000", "it moves", Confidence.MEDIUM, (Evidence(EvidenceKind.MEMORY_CHANGE, "moved"),)
)


def cheat(address: int, kind: CheatKind = CheatKind.HOLD, value: int = 99) -> Cheat:
    return make_cheat(
        FINDING,
        id=f"c-{address}-{kind.name.lower().replace('_', '-')}",
        kind=kind,
        region="RAM",
        address=address,
        data=bytes([value]),
        description=f"keep RAM {address} at {value}",
    )


@pytest.fixture
def game() -> Scripted:
    g = Scripted()
    g.connect()
    g.advance_frames(3)
    return g


def run(game: Scripted, c: Cheat, **kwargs: Any) -> Any:
    return try_cheat(game, CheatEngine(game), c, frames=20, **kwargs)


def test_hold_that_works(game: Scripted) -> None:
    result = run(game, cheat(DRAIN))
    assert result.works is True
    assert result.cheat.status is CheatStatus.WORKS
    assert result.reason == (
        "the value stayed at the cheat's value (or within one frame's normal change of it) "
        "after 20 of 20 frames"
    )
    (evidence,) = result.cheat.test_evidence
    assert evidence.kind is EvidenceKind.EXPERIMENT
    assert evidence.trials == 2
    assert evidence.with_cheats
    assert evidence.supports


def test_hold_judged_within_one_frames_normal_change(game: Scripted) -> None:
    # The draining byte drops by one during each frame, so after a frame it shows 98, not
    # 99. One frame's normal change is 1, so that still counts as held.
    result = run(game, cheat(DRAIN))
    assert result.cheat.test_evidence[0].details["tolerance"] == (1,)


def test_mirror_byte_hold_fails(game: Scripted) -> None:
    result = run(game, cheat(MIRROR))
    assert result.works is False
    assert result.cheat.status is CheatStatus.FAILED
    assert result.reason.endswith("after 0 of 20 frames")
    assert not result.cheat.test_evidence[0].supports
    assert result.cheat.test_evidence[0].details["frames_held"] == 0


def test_set_once(game: Scripted) -> None:
    taken = run(game, cheat(COUNTER, CheatKind.SET_ONCE, 200))
    assert taken.works is True
    assert taken.reason == (
        "after the first frame the value had moved on from the one set, unlike without it"
    )
    refused = run(game, cheat(RESET, CheatKind.SET_ONCE, 7))
    assert refused.works is False
    assert refused.reason == "the game put the old value straight back"
    kept = run(game, cheat(7, CheatKind.SET_ONCE, 5))  # an untouched byte keeps what's set
    assert kept.works is True
    assert kept.reason == "after the first frame the value was still the one set"


def test_cannot_tell_when_plays_differ(game: Scripted) -> None:
    result = run(game, cheat(NOISE))
    assert result.works is None
    assert result.cheat.status is CheatStatus.UNTESTED
    assert "didn't repeat" in result.reason


def test_restored_and_off_with_clean_history(game: Scripted) -> None:
    before = (bytes(game.ram), game.frame)
    engine = CheatEngine(game)
    try_cheat(game, engine, cheat(DRAIN), frames=10)
    assert (bytes(game.ram), game.frame) == before
    assert not engine.any_on
    assert game.frame_hooks == ()
    assert game.history.clean  # back on the untouched timeline
    assert not game.write_log.is_clean  # the session did write, and says so
    assert {w.source for w in game.write_log.records} == {"cheat:c-0-hold"}


def test_hold_with_the_value_the_game_keeps_works(game: Scripted) -> None:
    # Holding the draining byte at 0, where the game leaves it, is shown after every frame.
    assert run(game, cheat(DRAIN, value=0)).works is True


def test_refusals(game: Scripted) -> None:
    engine = CheatEngine(game)
    engine.switch_on(cheat(DRAIN))
    with pytest.raises(InvalidValueError, match="every other cheat off"):
        try_cheat(game, engine, cheat(MIRROR))
    engine.all_off()
    for kwargs in ({"frames": 0}, {"frames": True}, {"repeats": 1}, {"frames": 3, "inputs": [[]]}):
        with pytest.raises(InvalidValueError):
            try_cheat(game, engine, cheat(MIRROR), **kwargs)
    with pytest.raises(InvalidValueError):
        try_cheat(game, engine, "cheat")  # type: ignore[arg-type]


def test_failure_mid_test_restores(game: Scripted) -> None:
    before = (bytes(game.ram), game.frame)
    engine = CheatEngine(game)
    game.fail_on_load = 3
    with pytest.raises(AdapterError, match="went quiet"):
        try_cheat(game, engine, cheat(DRAIN), frames=5)
    assert (bytes(game.ram), game.frame) == before
    assert not engine.any_on


def test_practice_proposals_tested() -> None:
    adapter = PracticeAdapter(13)
    adapter.connect()
    notebook = Notebook(adapter.game_id())
    map_game(
        adapter, notebook, MappingSettings(probe_frames=60, play_frames=300, control_frames=10)
    )
    engine = CheatEngine(adapter)
    results = [try_cheat(adapter, engine, c, frames=30) for c in propose_cheats(notebook)[:12]]
    assert results
    for result in results:
        assert result.works is not None
        assert result.cheat.tested
    assert any(r.works for r in results)
    assert all(w.source.startswith("cheat:") for w in adapter.write_log.records)
    assert adapter.history.clean
