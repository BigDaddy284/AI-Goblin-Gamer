"""The counted challenge, and the same run with a cheat on (T-512d)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.challenges import (
    Challenge,
    CountedRun,
    Finish,
    Outcome,
    Rule,
    RuleKind,
    needs,
)
from ai_goblin_gamer.cheats import (
    Cheat,
    CheatEngine,
    CheatStatus,
    check_limits,
    find_running_out_costs,
    infinite_lives,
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
from ai_goblin_gamer.observation.memory_changes import ByteChange
from ai_goblin_gamer.player import AttemptSettings, attempt, explore_inputs
from ai_goblin_gamer.player.reaching import reach_further, recheck_further
from ai_goblin_gamer.player.showing import replay_with_cheat
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    Candidate,
    CandidateKind,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    MappingSettings,
    Notebook,
    RelationKind,
    Relationship,
    learn_controls,
    map_game,
    reach_play,
    record_roles,
    rejudge_end_of_level,
)
from ai_goblin_gamer.understanding.controls import ControlEffect, Press
from ai_goblin_gamer.understanding.relationships import Support
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "512d0000")
X, LEVEL, LIVES = 0x10, 0x20, 0x30
END = 60
NAMES = {a: f"RAM 0x{a:04X}" for a in (X, LEVEL, LIVES)}
CHALLENGE = Challenge(
    "first level, no lives lost, no cheats",
    Finish.LEVEL,
    (Rule(RuleKind.NO_LIVES_LOST), Rule(RuleKind.NO_CHEATS)),
)


class Walk(EmulatorAdapter):
    """Right walks a step a frame; at x 60 the level ends. Nothing takes a life."""

    def __init__(self) -> None:
        super().__init__()
        self.ram = bytearray(64)
        self.ram[LIVES] = 3
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            frozenset(Capability),
            (MemoryRegion("RAM", 64, True),),
            (Button("Left"), Button("Right")),
        )

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            if Button("Right") in self.held:
                self.ram[X] += 1
            elif Button("Left") in self.held and self.ram[X]:
                self.ram[X] -= 1
            if self.ram[X] >= END:
                self.ram[X], self.ram[LEVEL] = 0, self.ram[LEVEL] + 1
            self.frame += 1

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return bytes(self.ram[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.ram[address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes([self.ram[LEVEL] * 90, 0, 0]))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        self.made += 1
        handle = StateHandle(f"s{self.made}")
        self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]

    def _do_power_on(self) -> None:
        self.ram[:] = bytes(64)
        self.ram[LIVES] = 3
        self.frame = 0


def value(address: int, low: int, high: int) -> Finding:
    return Candidate(
        CandidateKind.BOUNDED,
        "RAM",
        address,
        1,
        None,
        "moves",
        (),
        100,
        {"min": low, "max": high, "distinct": high - low + 1},
    ).to_finding()


def notebook() -> Notebook:
    """Lives confirmed (its link checked by experiment), the level end seen, Right moves x."""
    book = Notebook(GAME)
    place = {"region": "RAM", "address": LEVEL, "size": 1, "order": None}
    for finding in (
        value(X, 0, 59),
        value(LEVEL, 0, 1),
        value(LIVES, 1, 3),
        ControlEffect(
            Button("Right"),
            Press.HOLD,
            Frame(0),
            "s0",
            20,
            2,
            True,
            (ByteChange("RAM", X, 0, 20),),
            (("RAM", X),),
            0.0,
            1,
        ).to_finding(),
        Finding(
            END_OF_LEVEL,
            f"a level ends when {NAMES[LEVEL]} goes up with a scene change (seen 1 time)",
            Confidence.MEDIUM,
            (
                Evidence(
                    EvidenceKind.RECORDING,
                    "went up with a scene change",
                    frames=(Frame(60),),
                    details={**place, "value_subject": NAMES[LEVEL]},
                ),
            ),
        ),
        Finding(
            f"progress: {NAMES[LEVEL]}",
            "goes up only when the screen changes scene",
            Confidence.MEDIUM,
            (
                Evidence(
                    EvidenceKind.RECORDING,
                    "went up",
                    frames=(Frame(60),),
                    details={**place, "kind": "progress", "before": 0, "after": 1},
                ),
            ),
        ),
    ):
        book.record(finding)
    supports = tuple(Support((Frame(100 * (k + 1)),), "seen", value=0) for k in range(2))
    link = Relationship(
        RelationKind.AT_LIMIT,
        ((NAMES[LEVEL], "goes down"),),
        None,
        NAMES[LIVES],
        "lowest",
        0,
        supports,
    ).to_finding()
    check = Evidence(EvidenceKind.EXPERIMENT, "set it to 0; the game started over", trials=2)
    book.record(link.with_evidence(check, confidence=Confidence.CONFIRMED))
    record_roles(book)
    return book


def passing_run() -> tuple[Walk, CheatEngine, Notebook, CountedRun]:
    game = Walk()
    game.connect()
    game.power_on()
    start = game.save_state()
    book, engine = notebook(), CheatEngine(game)
    report = attempt(game, engine, book, CHALLENGE, start=start)
    run = report.proven
    assert run is not None, report.lines
    return game, engine, book, run


def working_cheat(game: Walk, engine: CheatEngine, book: Notebook) -> Cheat:
    made = infinite_lives(book)
    assert made is not None
    cheat = try_cheat(game, engine, made, frames=30).cheat
    assert cheat.status is CheatStatus.WORKS
    return cheat


def test_the_same_run_with_a_cheat_on_fails_for_the_cheat() -> None:
    game, engine, book, run = passing_run()
    assert run.passed
    assert run.proof is not None
    assert run.proof.holds
    cheat = working_cheat(game, engine, book)
    cheated = replay_with_cheat(game, engine, book, run, cheat)
    assert cheated.verdict.outcome is Outcome.FAILED
    assert "memory was written" in cheated.verdict.reason
    assert f"cheat:{cheat.id}" in cheated.verdict.reason
    assert cheated.verdict.rule == Rule(RuleKind.NO_CHEATS).describe()
    assert cheated.inputs == run.inputs
    assert not engine.any_on
    assert not game.frame_hooks


def test_the_replay_without_the_cheat_still_passes() -> None:
    # So the failure above is the cheat's, nothing else's.
    *_, run = passing_run()
    assert run.proof is not None
    assert run.proof.verdict is not None
    assert run.proof.verdict.outcome is Outcome.PASSED


def test_refusals() -> None:
    game, engine, book, run = passing_run()
    made = infinite_lives(book)
    assert made is not None
    with pytest.raises(InvalidValueError):
        replay_with_cheat(game, engine, book, run, made)  # untested
    failed = made.with_result(
        False, [Evidence(EvidenceKind.EXPERIMENT, "didn't hold", trials=2, supports=False)]
    )
    with pytest.raises(InvalidValueError):
        replay_with_cheat(game, engine, book, run, failed)
    cheat = working_cheat(game, engine, book)
    with pytest.raises(InvalidValueError):
        replay_with_cheat(game, engine, book, replace(run, inputs=()), cheat)
    game.release_state(StateHandle(run.start))
    with pytest.raises(InvalidValueError):
        replay_with_cheat(game, engine, book, run, cheat)
    with pytest.raises(InvalidValueError):
        replay_with_cheat(game, engine, book, "run", cheat)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        replay_with_cheat(game, engine, book, run, "cheat")  # type: ignore[arg-type]


def test_a_finish_seen_only_with_cheats_cant_be_judged() -> None:
    # Tightened in T-512d: the referee won't count on what was seen only with cheats on.
    book = notebook()
    level = book.get(END_OF_LEVEL)
    assert level is not None
    book.record(level.marked_with_cheats())
    finish = needs(CHALLENGE, book)[0]
    assert not finish.met
    assert "only with cheats on" in finish.reason


@pytest.mark.parametrize("seed", [13, 99])
def test_practice_game_challenge_passes_and_fails_with_a_cheat(seed: int) -> None:
    adapter = PracticeAdapter(seed)
    adapter.connect()
    adapter.power_on()
    way = reach_play(adapter)
    start = adapter.save_state()  # the clean start: only the lab's buttons on the way here
    assert adapter.state_history(start).clean_start
    book = Notebook(adapter.game_id())
    book.record(way.to_finding())  # T-736: the sign of play, as step 2 records it
    for effect in learn_controls(adapter, frames=20):
        book.record(effect.to_finding())
    plays = [explore_inputs(adapter, book, 900) for _ in range(2)]
    map_game(adapter, book, MappingSettings(play_frames=900, plays=2), inputs=plays)
    engine = CheatEngine(adapter)
    check_limits(adapter, engine, book, frames=120)
    find_running_out_costs(adapter, engine, book, plays[0])
    # T-736: the lives cheat's test plays step 2's first exploring play, from the clean start
    reach = reach_further(adapter, engine, book, frames=4500, inputs=plays[0], start=start)
    rejudge_end_of_level(book, reach.recordings, with_cheats=True)
    recheck_further(adapter, book, frames=4500)
    report = attempt(
        adapter, engine, book, CHALLENGE, start=start, settings=AttemptSettings(max_frames=3000)
    )
    run = report.proven
    assert run is not None, report.lines
    assert run.record is not None
    assert run.record.writes == ()
    assert run.proof is not None
    assert "no state loaded and nothing written" in run.proof.reason
    assert reach.cheat is not None
    cheated = replay_with_cheat(adapter, engine, book, run, reach.cheat)
    assert cheated.verdict.outcome is Outcome.FAILED
    assert f"cheat:{reach.cheat.id}" in cheated.verdict.reason
    assert not engine.any_on


def test_a_role_found_only_with_cheats_cant_be_judged() -> None:
    book = notebook()
    lives = book.get("role: lives")
    assert lives is not None
    assert needs(CHALLENGE, book)[1].met
    book.record(lives.marked_with_cheats())
    rule = needs(CHALLENGE, book)[1]
    assert not rule.met
    assert "only with cheats on" in rule.reason
