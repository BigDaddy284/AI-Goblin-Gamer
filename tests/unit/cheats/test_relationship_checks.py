"""Checking relationships by setting values, against a scripted game defined here.

The game: a value (RAM 0) counts down from a starting value, one step every 8 frames. The
frame after it reaches 0, an event byte (RAM 1) goes up and the value starts again from a
new starting value (irregular, so the event byte isn't a clock). In decoy mode the event
comes on a hidden schedule that lines up with the value reaching 0 when nothing interferes,
so watching can't tell the two games apart but setting the value can.
"""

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
    CheckOutcome,
    check_relationship,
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
from ai_goblin_gamer.observation.recording import Recorder
from ai_goblin_gamer.understanding import (
    MANY,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    MappingSettings,
    Notebook,
    RelationKind,
    find_candidates,
    find_events,
    find_relationships,
    map_game,
)
from practice_adapter import PracticeAdapter

VALUE, EVENT = 0, 1
RELATION = "relationship: RAM 0x0001 goes up when RAM 0x0000 is at 0"


class Scripted(EmulatorAdapter):
    def __init__(self, mode: str = "real") -> None:
        super().__init__()
        self.mode = mode
        self.ram = bytearray(8)
        self.ram[VALUE] = 5
        self.start_value = 5
        self.tick = 0
        self.frame = 0
        self.states: dict[str, tuple[bytes, int, int, int]] = {}
        self.noise = random.Random(9)
        self.fail_on_load: int | None = None
        self.loads = 0

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            frozenset(Capability), (MemoryRegion("RAM", 8, writable=True),), (Button("A"),)
        )

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GameId("TEST", "crc32", "00000406")

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            if self.mode == "decoy":
                fire = self.tick == 8 * self.start_value
            else:
                fire = self.ram[VALUE] == 0
            if fire:
                self.ram[EVENT] += 1
                self.start_value = 3 + (self.ram[EVENT] * 5) % 4
                self.ram[VALUE] = self.start_value
                self.tick = 0
            else:
                self.tick += 1
                if self.tick % 8 == 0:
                    self.ram[VALUE] = max(0, self.ram[VALUE] - 1)
            if self.mode == "noisy" and self.noise.random() < 0.3:
                self.ram[EVENT] = (self.ram[EVENT] + 1) % 256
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
        self.states[handle.id] = (bytes(self.ram), self.frame, self.tick, self.start_value)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        self.loads += 1
        if self.fail_on_load == self.loads:
            raise RuntimeError("emulator went quiet")
        ram, self.frame, self.tick, self.start_value = self.states[handle.id]
        self.ram[:] = ram


def learn(game: EmulatorAdapter, frames: int = 300) -> Notebook:
    """What the lab learns by watching: candidates, events and relationships."""
    recorder = Recorder(game, ["RAM"], screen=False)
    recorder.start()
    for _ in range(frames):
        recorder.step([])
    recording = recorder.recording
    candidates = find_candidates(recording, "RAM")
    events = find_events(recording, candidates)
    notebook = Notebook(game.game_id())
    relationships = find_relationships([(recording, events)], candidates)
    for finding in (
        *(c.to_finding() for c in candidates),
        *(e.to_finding() for e in events),
        *(r.to_finding() for r in relationships),
    ):
        notebook.record(finding)
    return notebook


def working_set_cheat(game: EmulatorAdapter, engine: CheatEngine, notebook: Notebook) -> Cheat:
    """The lab's own set-once cheat for the relationship, tested from the current moment."""
    (proposal,) = [
        c
        for c in propose_cheats(notebook)
        if c.finding == RELATION and c.kind is CheatKind.SET_ONCE
    ]
    result = try_cheat(game, engine, proposal, frames=20)
    assert result.works is True, result.reason
    return result.cheat


def far_from_the_event(game: Scripted) -> None:
    """Move on (no writes) to a moment where the natural event is over 20 frames away, and
    where the value the event restarts from differs from the value at that moment (so the
    set-once cheat's test can see the game take the value)."""
    while not (
        game.tick == 8
        and game.start_value >= 5
        and 3 + ((game.ram[EVENT] + 1) * 5) % 4 != game.ram[VALUE]
    ):
        game.advance_frames(1)


def prepared(mode: str = "real") -> tuple[Scripted, CheatEngine, Notebook, Cheat]:
    game = Scripted(mode)
    game.connect()
    notebook = learn(game)
    far_from_the_event(game)
    engine = CheatEngine(game)
    return game, engine, notebook, working_set_cheat(game, engine, notebook)


def check(game: Scripted, engine: CheatEngine, notebook: Notebook, c: Cheat, **kw: Any) -> Any:
    return check_relationship(game, engine, notebook, RELATION, c, frames=20, **kw)


def test_watching_finds_the_relationship_with_effect_and_limit() -> None:
    game = Scripted()
    game.connect()
    finding = learn(game).get(RELATION)
    assert finding is not None
    assert finding.confidence is Confidence.HIGH
    details = finding.evidence[0].details
    assert details["relation"] == RelationKind.AT_LIMIT.value
    assert details["limit"] == "lowest"
    assert details["value_subject"] == "RAM 0x0000"
    assert details["value"] == 0
    assert details["effect"] == (("RAM 0x0001", "goes up"),)


def test_confirmed_when_setting_the_value_brings_the_event() -> None:
    game, engine, notebook, c = prepared()
    start = game.frame
    result = check(game, engine, notebook, c)
    assert result.outcome is CheckOutcome.CONFIRMED
    assert result.finding.confidence is Confidence.CONFIRMED
    assert notebook.get(RELATION) == result.finding
    assert not result.finding.found_with_cheats  # the watched evidence was clean
    evidence = result.finding.evidence[-1]
    assert evidence.kind is EvidenceKind.EXPERIMENT
    assert evidence.supports
    assert evidence.with_cheats
    assert evidence.trials == 2
    assert evidence.frames == (Frame(start + 1),)
    assert evidence.details["set"] == 0
    assert evidence.details["seen_with"] == (1,)
    assert evidence.details["seen_without"] == ()
    assert result.reason == (
        "from a save state, set RAM 0x0000 at 0 and played 20 frames, 2 times each with and "
        f"without: RAM 0x0001 goes up followed at frame {start + 1} every time with it, "
        "and never without"
    )


def test_contradicted_when_the_event_only_lined_up() -> None:
    game, engine, notebook, c = prepared("decoy")
    before = notebook.get(RELATION)
    assert before is not None
    assert before.confidence is Confidence.HIGH
    result = check(game, engine, notebook, c)
    assert result.outcome is CheckOutcome.CONTRADICTED
    assert result.finding.confidence is Confidence.MEDIUM
    assert result.finding.contradicted
    evidence = result.finding.evidence[-1]
    assert not evidence.supports
    assert evidence.with_cheats
    assert evidence.frames == ()
    assert result.reason.endswith("RAM 0x0001 goes up never followed")


def test_cant_tell_when_the_event_comes_anyway() -> None:
    game, engine, notebook, c = prepared()
    game.advance_frames(8 * game.start_value - game.tick - 10)  # the event is 10 frames away
    before = notebook.get(RELATION)
    result = check(game, engine, notebook, c)
    assert result.outcome is CheckOutcome.CANT_TELL
    assert "happened without the cheat too" in result.reason
    assert notebook.get(RELATION) == before == result.finding


def test_cant_tell_when_plays_differ() -> None:
    game, engine, notebook, c = prepared()
    game.mode = "noisy"
    before = notebook.get(RELATION)
    result = check(game, engine, notebook, c)
    assert result.outcome is CheckOutcome.CANT_TELL
    assert result.reason == "the plays didn't repeat exactly, so the check can't tell"
    assert notebook.get(RELATION) == before


def _replace_effect(notebook: Notebook, effect: Any) -> None:
    finding = notebook.get(RELATION)
    assert finding is not None
    evidence = tuple(
        Evidence(
            e.kind,
            e.summary,
            e.frames,
            e.trials,
            e.state,
            e.supports,
            e.with_cheats,
            {**e.details, "effect": effect},
        )
        for e in finding.evidence
    )
    notebook.record(Finding(finding.subject, finding.claim, finding.confidence, evidence))


def test_cant_tell_without_a_watchable_effect() -> None:
    game, engine, notebook, c = prepared()
    writes = len(game.write_log)
    _replace_effect(notebook, [["RAM 0x0000", "goes up"]])
    assert "which the cheat itself writes" in check(game, engine, notebook, c).reason
    _replace_effect(notebook, [["RAM 0x0007", "goes up"]])
    result = check(game, engine, notebook, c)
    assert result.outcome is CheckOutcome.CANT_TELL
    assert "doesn't say where RAM 0x0007 is" in result.reason
    _replace_effect(notebook, None)
    assert "doesn't say what the event looks like" in check(game, engine, notebook, c).reason
    _replace_effect(notebook, [["RAM 0x0001"]])
    assert "isn't readable" in check(game, engine, notebook, c).reason
    assert len(game.write_log) == writes  # nothing was played


def test_restored_off_and_only_cheat_writes() -> None:
    game, engine, notebook, c = prepared()
    assert game.history.clean
    before = (bytes(game.ram), game.frame, game.tick)
    check(game, engine, notebook, c)
    assert (bytes(game.ram), game.frame, game.tick) == before
    assert not engine.any_on
    assert game.frame_hooks == ()
    assert game.history.clean
    assert {w.source for w in game.write_log.records} == {f"cheat:{c.id}"}


def test_failure_mid_check_restores() -> None:
    game, engine, notebook, c = prepared()
    before = (bytes(game.ram), game.frame)
    game.fail_on_load = game.loads + 3
    with pytest.raises(AdapterError, match="went quiet"):
        check(game, engine, notebook, c)
    assert (bytes(game.ram), game.frame) == before
    assert not engine.any_on
    assert notebook.get(RELATION) is not None
    assert notebook.get(RELATION).confidence is Confidence.HIGH  # type: ignore[union-attr]


def test_refusals() -> None:
    game, engine, notebook, c = prepared()
    relation = notebook.get(RELATION)
    assert relation is not None
    for kwargs in ({"frames": 0}, {"frames": True}, {"repeats": 1}, {"frames": 3, "inputs": [[]]}):
        with pytest.raises(InvalidValueError):
            check_relationship(game, engine, notebook, RELATION, c, **kwargs)
    with pytest.raises(InvalidValueError, match="no finding about"):
        check_relationship(game, engine, notebook, "relationship: nothing", c)
    with pytest.raises(InvalidValueError, match="not a relationship"):
        check_relationship(game, engine, notebook, "RAM 0x0000", c)
    with pytest.raises(InvalidValueError, match="expected a Cheat"):
        check(game, engine, notebook, "cheat")  # type: ignore[arg-type]
    untested = make_cheat(
        relation,
        id="set-again",
        kind=CheatKind.SET_ONCE,
        region="RAM",
        address=VALUE,
        data=b"\x00",
        description="set RAM 0x0000 at 0",
    )
    with pytest.raises(InvalidValueError, match="untested"):
        check(game, engine, notebook, untested)
    failed = untested.with_result(
        False,
        [
            Evidence(
                EvidenceKind.EXPERIMENT, "it failed", trials=2, supports=False, with_cheats=True
            )
        ],
    )
    assert failed.status is CheatStatus.FAILED
    with pytest.raises(InvalidValueError, match="failed"):
        check(game, engine, notebook, failed)
    hold = make_cheat(
        relation,
        id="hold-it",
        kind=CheatKind.HOLD,
        region="RAM",
        address=VALUE,
        data=b"\x00",
        description="keep RAM 0x0000 at 0",
    ).with_result(True, c.test_evidence)
    with pytest.raises(InvalidValueError, match="set-once"):
        check(game, engine, notebook, hold)
    other_value = make_cheat(
        relation,
        id="set-other",
        kind=CheatKind.SET_ONCE,
        region="RAM",
        address=VALUE,
        data=b"\x02",
        description="set RAM 0x0000 at 2",
    ).with_result(True, c.test_evidence)
    with pytest.raises(InvalidValueError, match="doesn't put RAM 0x0000 at 0"):
        check(game, engine, notebook, other_value)
    value_finding = notebook.get("RAM 0x0000")
    assert value_finding is not None
    wrong_finding = make_cheat(
        value_finding,
        id="set-wrong",
        kind=CheatKind.SET_ONCE,
        region="RAM",
        address=VALUE,
        data=b"\x00",
        description="set RAM 0x0000 at 0",
    ).with_result(True, c.test_evidence)
    with pytest.raises(InvalidValueError, match="wasn't made from"):
        check(game, engine, notebook, wrong_finding)
    engine.switch_on(hold)
    with pytest.raises(InvalidValueError, match="every other cheat off"):
        check(game, engine, notebook, c)
    engine.all_off()
    imported = Finding(
        relation.subject, relation.claim, relation.confidence, relation.evidence, imported=True
    )
    notebook.record(imported)
    with pytest.raises(InvalidValueError, match="lab's own findings"):
        check(game, engine, notebook, c)


def test_follows_relationships_are_refused_with_a_reason() -> None:
    game, engine, notebook, c = prepared()
    relation = notebook.get(RELATION)
    assert relation is not None
    follows = Finding(
        "relationship: after A, B",
        "after A, B follows",
        Confidence.HIGH,
        tuple(
            Evidence(e.kind, e.summary, e.frames, details={**e.details, "relation": "follows"})
            for e in relation.evidence
        ),
    )
    notebook.record(follows)
    with pytest.raises(InvalidValueError, match="stays at high"):
        check_relationship(game, engine, notebook, follows.subject, c)


def test_practice_game_checks_keep_every_rule() -> None:
    adapter = PracticeAdapter(13)
    adapter.connect()
    notebook = Notebook(adapter.game_id())
    map_game(
        adapter, notebook, MappingSettings(probe_frames=60, play_frames=300, control_frames=10)
    )
    engine = CheatEngine(adapter)
    before = adapter.history
    frame = adapter.current_frame()
    for proposal in propose_cheats(notebook):
        if proposal.kind is not CheatKind.SET_ONCE or not proposal.finding.startswith(
            "relationship:"
        ):
            continue
        tested = try_cheat(adapter, engine, proposal, frames=30)
        if tested.works is not True:
            continue
        result = check_relationship(
            adapter, engine, notebook, proposal.finding, tested.cheat, frames=30
        )
        assert isinstance(result.outcome, CheckOutcome)
        assert notebook.get(proposal.finding) == result.finding
        if result.outcome is CheckOutcome.CONFIRMED:
            assert result.finding.confidence is Confidence.CONFIRMED
    assert not engine.any_on
    assert adapter.current_frame() == frame
    assert adapter.history == before
    assert all(w.source.startswith("cheat:") for w in adapter.write_log.records)


def test_t4_a_big_change_is_not_watched_for_and_no_memory_is_read() -> None:
    """T-711 T4 (AC 4): an effect that is a big change ("many values change at once") is never
    looked up as a place: the check can't tell, and nothing is played, read or written."""
    game, engine, notebook, c = prepared()
    _replace_effect(notebook, [[MANY, "change at once"]])
    reads: list[str] = []
    real = game._do_read_memory

    def counted(region: str, address: int, length: int) -> bytes:
        reads.append(region)
        return real(region, address, length)

    game._do_read_memory = counted  # type: ignore[method-assign]
    writes, frame = len(game.write_log), game.frame
    result = check(game, engine, notebook, c)
    assert result.outcome is CheckOutcome.CANT_TELL
    assert result.reason == (
        "the event is many values changing at once, not the same ones each time, so it can't "
        "be watched for"
    )
    assert reads == []
    assert len(game.write_log) == writes
    assert game.frame == frame
    assert notebook.get(RELATION) == result.finding  # nothing recorded
