from __future__ import annotations

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.cheats import (
    Cheat,
    CheatEngine,
    CheatKind,
    explore_with_cheats,
    make_cheat,
    propose_cheats,
    recheck_without_cheats,
    try_cheat,
)
from ai_goblin_gamer.core import (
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

QUICK = MappingSettings(probe_frames=60, play_frames=200, control_frames=10)


class Hidden(EmulatorAdapter):
    """Byte 0 counts down every 10 frames from 200; only while it is 0 does byte 1 blink."""

    def __init__(self) -> None:
        super().__init__()
        self.ram = bytearray([200, 0, 0, 0])
        self.frame = 0
        self.states: dict[str, tuple[bytes, int]] = {}

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            frozenset(Capability), (MemoryRegion("RAM", 4, writable=True),), (Button("A"),)
        )

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GameId("TEST", "crc32", "00000003")

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            if self.frame % 10 == 0:
                self.ram[0] = max(0, self.ram[0] - 1)
            self.ram[1] = (self.frame // 5) % 2 if self.ram[0] == 0 else 0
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


def hold_zero(adapter: EmulatorAdapter, engine: CheatEngine) -> Cheat:
    finding = Finding(
        "RAM 0x0000",
        "it counts down",
        Confidence.MEDIUM,
        (Evidence(EvidenceKind.MEMORY_CHANGE, "it went down"),),
    )
    cheat = make_cheat(
        finding,
        id="hold-zero",
        kind=CheatKind.HOLD,
        region="RAM",
        address=0,
        data=b"\x00",
        description="keep RAM 0x0000 at 0",
    )
    return try_cheat(adapter, engine, cheat, frames=20).cheat


def test_what_only_cheats_reveal_stays_marked() -> None:
    game = Hidden()
    game.connect()
    clean_start = game.save_state()
    engine = CheatEngine(game)
    cheat = hold_zero(game, engine)
    notebook = Notebook(game.game_id())
    report = explore_with_cheats(game, engine, notebook, [cheat], QUICK)
    assert report.with_cheats
    blink = notebook.get("RAM 0x0001")
    assert blink is not None
    assert blink.found_with_cheats
    assert all(e.with_cheats for f in notebook for e in f.evidence)
    assert not engine.any_on
    assert game.frame_hooks == ()
    assert (game.frame, bytes(game.ram)) == (0, bytes([200, 0, 0, 0]))

    writes = len(game.write_log)
    recheck = recheck_without_cheats(game, engine, notebook, clean_start, QUICK)
    assert len(game.write_log) == writes
    assert "RAM 0x0001" in recheck.still_marked
    assert notebook.get("RAM 0x0001").found_with_cheats  # type: ignore[union-attr]
    assert "button A held, from frame 0" in recheck.cleared
    assert not notebook.get("button A held, from frame 0").found_with_cheats  # type: ignore[union-attr]
    assert set(recheck.cleared) | set(recheck.still_marked) == {f.subject for f in notebook}


def test_clean_findings_are_never_replaced() -> None:
    game = Hidden()
    game.connect()
    engine = CheatEngine(game)
    notebook = Notebook(game.game_id())
    map_game(game, notebook, QUICK)
    clean_counter = notebook.get("RAM 0x0000")
    assert clean_counter is not None
    assert not clean_counter.found_with_cheats
    explore_with_cheats(game, engine, notebook, [hold_zero(game, engine)], QUICK)
    assert notebook.get("RAM 0x0000") == clean_counter


def test_refusals() -> None:
    game = Hidden()
    game.connect()
    engine = CheatEngine(game)
    notebook = Notebook(game.game_id())
    working = hold_zero(game, engine)
    untested = make_cheat(
        Finding("x", "y", Confidence.MEDIUM, (Evidence(EvidenceKind.MEMORY_CHANGE, "z"),)),
        id="u",
        kind=CheatKind.HOLD,
        region="RAM",
        address=2,
        data=b"\x01",
        description="d",
    )
    failed = untested.with_result(
        False, [Evidence(EvidenceKind.EXPERIMENT, "no", trials=2, supports=False)]
    )
    for bad in ([], [untested], [failed], ["hold-zero"]):
        with pytest.raises(InvalidValueError):
            explore_with_cheats(game, engine, notebook, bad, QUICK)  # type: ignore[arg-type]
    assert len(notebook) == 0
    engine.switch_on(working)
    with pytest.raises(InvalidValueError, match="off first"):
        explore_with_cheats(game, engine, notebook, [working], QUICK)
    clean = game.save_state()  # saved with a cheat on: its past has writes
    with pytest.raises(InvalidValueError, match="every cheat must be off"):
        recheck_without_cheats(game, engine, notebook, clean, QUICK)
    engine.all_off()
    with pytest.raises(InvalidValueError, match="writes in its past"):
        recheck_without_cheats(game, engine, notebook, clean, QUICK)


def test_practice_game_round_trip() -> None:
    adapter = PracticeAdapter(14)
    adapter.connect()
    clean_start = adapter.save_state()
    engine = CheatEngine(adapter)
    first = Notebook(adapter.game_id())
    map_game(adapter, first, QUICK)
    working = [
        r.cheat
        for r in (try_cheat(adapter, engine, c, frames=20) for c in propose_cheats(first)[:8])
        if r.works
    ]
    assert working
    notebook = Notebook(adapter.game_id())
    explore_with_cheats(adapter, engine, notebook, working[:2], QUICK)
    assert notebook
    assert all(e.with_cheats for f in notebook for e in f.evidence)
    recheck = recheck_without_cheats(adapter, engine, notebook, clean_start, QUICK)
    assert recheck.cleared  # much of what was seen holds without cheats too
    for subject in recheck.cleared:
        finding = notebook.get(subject)
        assert finding is not None
        assert not finding.found_with_cheats
    assert adapter.history.clean
