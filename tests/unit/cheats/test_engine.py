"""The cheat engine against a scripted game whose byte 0 drops by one every frame."""

from __future__ import annotations

from typing import Any

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.cheats import (
    Cheat,
    CheatEngine,
    CheatKind,
    CheatsOnError,
    make_cheat,
)
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    CapabilityError,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
    NotConnectedError,
)
from ai_goblin_gamer.observation.experiments import Experiment
from ai_goblin_gamer.observation.recording import Recorder
from ai_goblin_gamer.understanding import Confidence, Evidence, EvidenceKind, Finding

DRAIN = 0  # drops by one every frame
FLAG = 1


class Draining(EmulatorAdapter):
    def __init__(self, caps: frozenset[Capability] | None = None) -> None:
        super().__init__()
        self.ram = bytearray([100, 0, 0, 0])
        self.frame = 0
        self.at_frame_start: list[int] = []
        self.states: dict[str, tuple[bytes, int]] = {}
        self.caps = frozenset(Capability) if caps is None else caps

    def _do_connect(self) -> Capabilities:
        writes = Capability.WRITE_MEMORY in self.caps
        return Capabilities(
            self.caps,
            (MemoryRegion("RAM", 4, writable=writes), MemoryRegion("ROM", 4)),
            (Button("A"),),
        )

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GameId("TEST", "crc32", "00000001")

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self.at_frame_start.append(self.ram[DRAIN])
            self.ram[DRAIN] = max(0, self.ram[DRAIN] - 1)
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
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram


FINDING = Finding(
    "RAM 0x0000",
    "it counts down",
    Confidence.MEDIUM,
    (Evidence(EvidenceKind.MEMORY_CHANGE, "it went down every frame"),),
)


def cheat(**change: Any) -> Cheat:
    fields: dict[str, Any] = {
        "id": "hold-full",
        "kind": CheatKind.HOLD,
        "region": "RAM",
        "address": DRAIN,
        "data": b"\x63",
        "description": "keep RAM 0x0000 at 99",
    }
    fields.update(change)
    return make_cheat(FINDING, **fields)


@pytest.fixture
def game() -> Draining:
    g = Draining()
    g.connect()
    return g


def test_needs_memory_writing() -> None:
    game = Draining(frozenset(Capability) - {Capability.WRITE_MEMORY})
    game.connect()
    with pytest.raises(CapabilityError, match="can't write"):
        CheatEngine(game)


def test_hold_applies_however_frames_advance(game: Draining) -> None:
    engine = CheatEngine(game)
    engine.switch_on(cheat())
    assert game.ram[DRAIN] == 99  # written at once
    game.advance_frames(10)
    recorder = Recorder(game, ["RAM"], screen=False)
    recorder.start()
    for _ in range(10):
        recorder.step()
    Experiment(game, ["RAM"], screen=False).run([[]] * 10)
    assert game.at_frame_start == [99] * 30
    sources = {w.source for w in game.write_log.records}
    assert sources == {"cheat:hold-full"}
    assert len(game.write_log) == 1 + 30
    assert engine.active == (cheat(),)
    assert engine.any_on


def test_set_once_written_once(game: Draining) -> None:
    engine = CheatEngine(game)
    engine.switch_on(cheat(id="refill", kind=CheatKind.SET_ONCE, data=b"\x50"))
    game.advance_frames(5)
    assert game.at_frame_start == [80, 79, 78, 77, 76]
    assert len(game.write_log) == 1
    assert not engine.any_on
    assert game.frame_hooks == ()


def test_lock_and_switch_off_one(game: Draining) -> None:
    engine = CheatEngine(game)
    engine.switch_on(cheat())
    engine.switch_on(cheat(id="flag-on", kind=CheatKind.LOCK, address=FLAG, data=b"\x01"))
    game.advance_frames(2)
    assert engine.switch_off("hold-full")
    assert not engine.switch_off("hold-full")
    game.ram[FLAG] = 0
    game.advance_frames(3)
    assert game.ram[FLAG] == 1  # still locked
    assert game.at_frame_start == [99, 99, 98, 97, 96]
    assert [c.id for c in engine.active] == ["flag-on"]


@pytest.mark.parametrize(
    "bad",
    [
        {"region": "ROM"},
        {"region": "VRAM"},
        {"address": 4},
        {"address": 3, "data": b"\x01\x02"},
    ],
)
def test_refused_before_writing(game: Draining, bad: dict[str, Any]) -> None:
    engine = CheatEngine(game)
    with pytest.raises(InvalidValueError):
        engine.switch_on(cheat(**bad))
    assert game.write_log.is_clean
    assert not engine.any_on


def test_failed_cheats_and_non_cheats_refused(game: Draining) -> None:
    engine = CheatEngine(game)
    failed = cheat().with_result(
        False, [Evidence(EvidenceKind.EXPERIMENT, "didn't hold", trials=2, supports=False)]
    )
    with pytest.raises(InvalidValueError, match="failed"):
        engine.switch_on(failed)
    with pytest.raises(InvalidValueError):
        engine.switch_on("hold-full")  # type: ignore[arg-type]
    assert game.write_log.is_clean


def test_all_off_and_verified(game: Draining) -> None:
    engine = CheatEngine(game)
    engine.switch_on(cheat())
    game.advance_frames(3)
    proof = engine.all_off()
    assert proof.writes == len(game.write_log) == 4
    assert proof.frame == Frame(3)
    game.advance_frames(5)
    assert len(game.write_log) == 4
    engine.verify_off(proof)  # passes


def test_verify_off_catches_every_way_cheats_could_still_be_on(game: Draining) -> None:
    engine = CheatEngine(game)
    proof = engine.all_off()
    engine.switch_on(cheat())
    with pytest.raises(CheatsOnError, match="still on"):
        engine.verify_off(proof)
    proof = engine.all_off()
    game.add_frame_hook(lambda: None)
    with pytest.raises(CheatsOnError, match="before every frame"):
        engine.verify_off(proof)
    game._frame_hooks.clear()
    engine.switch_on(cheat(id="once", kind=CheatKind.SET_ONCE))
    with pytest.raises(CheatsOnError, match="1 memory write"):
        engine.verify_off(proof)
    with pytest.raises(InvalidValueError):
        engine.verify_off("proof")  # type: ignore[arg-type]


def test_listeners_hear_on_and_off(game: Draining) -> None:
    engine = CheatEngine(game)
    heard: list[bool] = []
    engine.add_listener(heard.append)
    engine.switch_on(cheat())
    engine.switch_on(cheat(id="flag-on", kind=CheatKind.LOCK, address=FLAG, data=b"\x01"))
    engine.switch_on(cheat(id="once", kind=CheatKind.SET_ONCE))
    engine.switch_off("hold-full")
    engine.switch_off("flag-on")
    engine.all_off()
    assert heard == [True, False]
    with pytest.raises(InvalidValueError):
        engine.add_listener("banner")  # type: ignore[arg-type]


def test_reconnect_drops_cheats(game: Draining) -> None:
    engine = CheatEngine(game)
    heard: list[bool] = []
    engine.add_listener(heard.append)
    engine.switch_on(cheat())
    game.disconnect()
    game.connect()
    assert engine.active == ()
    assert heard == [True, False]
    game.advance_frames(2)
    assert len(game.write_log) == 1


def test_writes_taint_history(game: Draining) -> None:
    clean = game.save_state()
    engine = CheatEngine(game)
    engine.switch_on(cheat())
    game.advance_frames(1)
    assert not game.history.clean
    assert {w.source for w in game.history.writes} == {"cheat:hold-full"}
    engine.all_off()
    game.load_state(clean)
    assert game.history.clean


def test_not_connected(game: Draining) -> None:
    engine = CheatEngine(game)
    game.disconnect()
    with pytest.raises(NotConnectedError):
        engine.switch_on(cheat())
