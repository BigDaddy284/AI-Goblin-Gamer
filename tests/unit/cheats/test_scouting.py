"""The scouting run, against a scripted game defined here.

The game: three levels, each longer than the player's health lasts (a hazard drains it, and
at zero the game starts over at level 1). The buttons move a position. After the last level
the credits roll and ignore every button. The screen changes with the level. So the lab can
only see past level 1 with a cheat that keeps health up.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.cheats import (
    Cheat,
    CheatEngine,
    CheatKind,
    CheatStatus,
    ScoutingRun,
    ScoutSettings,
    load_scouting_runs,
    propose_cheats,
    save_scouting_run,
    scout,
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
    StorageError,
)
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.understanding import (
    END_OF_GAME,
    END_OF_LEVEL,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    MappingSettings,
    Notebook,
    map_game,
)
from practice_adapter import PracticeAdapter

LEVEL, HEALTH, POS, MODE, TIMER, CREDIT = range(6)
PLAY, CREDITS = 0, 1
LEVEL_FRAMES, HAZARD_EVERY, FULL = 80, 12, 5
LEFT, RIGHT = Button("Left"), Button("Right")
ROUTE = "the route"


class Scripted(EmulatorAdapter):
    def __init__(self) -> None:
        super().__init__()
        self.ram = bytearray(16)
        self.ram[LEVEL], self.ram[HEALTH] = 1, FULL
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.fail_on_load: int | None = None
        self.loads = 0

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            frozenset(Capability), (MemoryRegion("RAM", 16, writable=True),), (LEFT, RIGHT)
        )

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GameId("TEST", "crc32", "00000409")

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            ram = self.ram
            if ram[MODE] == PLAY:
                ram[TIMER] += 1
                ram[POS] = (ram[POS] + (RIGHT in self.held) - (LEFT in self.held)) % 256
                if ram[TIMER] % HAZARD_EVERY == 0:
                    ram[HEALTH] = max(0, ram[HEALTH] - 1)
                if ram[HEALTH] == 0:  # start over
                    ram[LEVEL], ram[HEALTH], ram[TIMER] = 1, FULL, 0
                elif ram[TIMER] >= LEVEL_FRAMES:
                    ram[TIMER] = 0
                    if ram[LEVEL] < 3:
                        ram[LEVEL] += 1
                    else:
                        ram[MODE] = CREDITS
            else:
                ram[CREDIT] = (ram[CREDIT] + 1) % 256
            self.frame += 1

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return bytes(self.ram[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.ram[address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        credits = self.ram[MODE] == CREDITS
        shade = 200 + self.ram[CREDIT] % 32 if credits else 50 * self.ram[LEVEL]
        return ScreenImage(2, 2, bytes([shade]) * 12)

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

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


QUICK_MAP = MappingSettings(probe_frames=60, play_frames=300, plays=2, control_frames=10)
SETTINGS = ScoutSettings(frames=1200, chunk=400, ending_frames=120)


def prepared() -> tuple[Scripted, CheatEngine, Notebook, Cheat]:
    """A clean mapping session, then the lab's own 'keep health at its highest' cheat, tested."""
    game = Scripted()
    game.connect()
    notebook = Notebook(game.game_id())
    map_game(game, notebook, QUICK_MAP)
    level = notebook.get(END_OF_LEVEL)
    assert level is not None
    assert level.confidence is Confidence.UNKNOWN  # no level is ever finished without help
    engine = CheatEngine(game)
    (proposal,) = [
        c
        for c in propose_cheats(notebook)
        if c.kind is CheatKind.HOLD and c.address == HEALTH and c.data == bytes([FULL])
    ]
    tested = try_cheat(game, engine, proposal, frames=40)
    assert tested.works is True, tested.reason
    return game, engine, notebook, tested.cheat


def snapshot(game: Scripted) -> tuple[bytes, int, object]:
    return bytes(game.ram), game.frame, game.history


def test_scouting_sees_the_route_and_the_ending() -> None:
    game, engine, notebook, cheat = prepared()
    before = snapshot(game)
    run = scout(game, engine, notebook, [cheat], SETTINGS)

    assert run.counts is False
    assert run.label == "scouting run (cheated on purpose, only to scout); it never counts"
    assert run.reason == "cheated on purpose, only to scout"
    assert run.cheats == (cheat.id,)
    assert run.start_frame == before[1]
    assert run.ending_seen
    assert run.frames_played == 400  # the credits were seen after the first chunk
    assert [value for _, value in run.route] == [2, 3]
    assert run.route[1][0] - run.route[0][0] == LEVEL_FRAMES

    for subject in (END_OF_LEVEL, END_OF_GAME, ROUTE):
        finding = notebook.get(subject)
        assert finding is not None, subject
        assert finding.confidence >= Confidence.MEDIUM
        assert finding.found_with_cheats, subject
        assert subject in run.recorded
    route = notebook.get(ROUTE)
    assert route is not None
    assert route.claim == "RAM 0x0000 went to 2 then 3, seen while scouting with cheats"

    assert snapshot(game) == before  # back at the start, on its clean timeline
    assert game.history.clean
    assert not engine.any_on
    assert game.frame_hooks == ()
    assert {w.source for w in game.write_log.records} == {f"cheat:{cheat.id}"}


def test_a_small_budget_stops_before_the_ending() -> None:
    game, engine, notebook, cheat = prepared()
    run = scout(game, engine, notebook, [cheat], ScoutSettings(frames=100, chunk=50))
    assert run.frames_played == 100
    assert not run.ending_seen
    assert [value for _, value in run.route] == [2]
    assert notebook.get(END_OF_GAME).confidence is Confidence.UNKNOWN  # type: ignore[union-attr]
    assert not engine.any_on


def test_clean_findings_are_never_replaced() -> None:
    game, engine, notebook, cheat = prepared()
    clean = Finding(
        END_OF_LEVEL,
        "a level ends when RAM 0x0000 goes up with a scene change (seen 2 times)",
        Confidence.HIGH,
        tuple(
            Evidence(
                EvidenceKind.RECORDING,
                f"seen at frame {f}",
                frames=(Frame(f),),
                details={
                    "kind": "progress",
                    "region": "RAM",
                    "address": LEVEL,
                    "size": 1,
                    "order": None,
                    "before": v - 1,
                    "after": v,
                    "value_subject": "RAM 0x0000",
                },
            )
            for f, v in ((80, 2), (160, 3))
        ),
    )
    notebook.record(clean)
    run = scout(game, engine, notebook, [cheat], SETTINGS)
    assert notebook.get(END_OF_LEVEL) == clean
    assert END_OF_LEVEL not in run.recorded
    assert run.ending_seen


def test_refusals() -> None:
    game, engine, notebook, cheat = prepared()
    writes = len(game.write_log)
    untested = Cheat(
        "keep-health", CheatKind.HOLD, "RAM", HEALTH, bytes([FULL]), "RAM 0x0001", "keep it"
    )
    failed = untested.with_result(
        False,
        [Evidence(EvidenceKind.EXPERIMENT, "failed", trials=2, supports=False, with_cheats=True)],
    )
    for cheats, match in (
        ([], "at least one"),
        ([untested], "untested"),
        ([failed], "failed"),
        (["cheat"], "expected a Cheat"),
    ):
        with pytest.raises(InvalidValueError, match=match):
            scout(game, engine, notebook, cheats, SETTINGS)  # type: ignore[arg-type]
    assert len(game.write_log) == writes  # nothing was played by a refused run
    engine.switch_on(cheat)  # switching on writes once; the refused run must add nothing
    writes = len(game.write_log)
    with pytest.raises(InvalidValueError, match="other cheats off"):
        scout(game, engine, notebook, [cheat], SETTINGS)
    assert len(game.write_log) == writes
    engine.all_off()
    with pytest.raises(InvalidValueError, match="another game"):
        scout(game, engine, Notebook(GameId("TEST", "crc32", "99999999")), [cheat], SETTINGS)
    with pytest.raises(InvalidValueError):
        scout(game, engine, "notebook", [cheat], SETTINGS)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        scout(game, engine, notebook, [cheat], "settings")  # type: ignore[arg-type]
    for bad in ({"frames": 0}, {"chunk": 1}, {"block": True}, {"ending_frames": 0}, {"seed": "x"}):
        with pytest.raises(InvalidValueError):
            ScoutSettings(**bad)
    assert len(game.write_log) == writes  # nothing was played by a refused run


def test_a_run_always_says_what_it_is() -> None:
    with pytest.raises(InvalidValueError, match="labelled"):
        ScoutingRun(("c",), 0, 10, (), False, label="a real run")
    with pytest.raises(InvalidValueError, match="labelled"):
        ScoutingRun(("c",), 0, 10, (), False, reason="for fun")
    with pytest.raises(InvalidValueError, match="names the cheats"):
        ScoutingRun((), 0, 10, (), False)


def test_failure_mid_run_restores_and_reraises() -> None:
    game, engine, notebook, cheat = prepared()
    before = snapshot(game)
    game.fail_on_load = game.loads + 2
    with pytest.raises(AdapterError, match="went quiet"):
        scout(game, engine, notebook, [cheat], SETTINGS)
    assert snapshot(game) == before
    assert not engine.any_on


def test_store_round_trip(tmp_path: Path) -> None:
    game, engine, notebook, cheat = prepared()
    run = scout(game, engine, notebook, [cheat], SETTINGS)
    with GameStore(tmp_path, game.game_id()) as store:
        assert save_scouting_run(store, run) == "000001"
        assert save_scouting_run(store, run) == "000002"
        assert load_scouting_runs(store) == (run, run)
        assert all(not r.counts for r in load_scouting_runs(store))
        with pytest.raises(InvalidValueError):
            save_scouting_run(store, "run")  # type: ignore[arg-type]
        store.put("scouting run", "000003", {"label": "x"})
        with pytest.raises(StorageError, match="damaged"):
            load_scouting_runs(store)


def test_practice_game_scouting_keeps_every_rule() -> None:
    adapter = PracticeAdapter(13)
    adapter.connect()
    notebook = Notebook(adapter.game_id())
    map_game(adapter, notebook, QUICK_MAP)
    engine = CheatEngine(adapter)
    working = []
    for proposal in propose_cheats(notebook)[:12]:
        if proposal.kind is CheatKind.SET_ONCE:
            continue
        tested = try_cheat(adapter, engine, proposal, frames=30)
        if tested.cheat.status is CheatStatus.WORKS:
            working.append(tested.cheat)
    assert working
    frame = adapter.current_frame()
    history = adapter.history
    clean_before = {f.subject for f in notebook if f.confidence > Confidence.UNKNOWN}
    run = scout(
        adapter,
        engine,
        notebook,
        working[:2],
        ScoutSettings(frames=600, chunk=300, ending_frames=60),
    )
    assert not run.counts
    assert run.frames_played <= 600
    assert adapter.current_frame() == frame
    assert adapter.history == history
    assert not engine.any_on
    assert all(w.source.startswith("cheat:") for w in adapter.write_log.records)
    for subject in run.recorded:
        finding = notebook.get(subject)
        assert finding is not None
        assert finding.found_with_cheats or subject in clean_before
