"""The player plays bonus stages for real (T-508d3), on a scripted three-stage course.

Stage 0: walk right 30 to reach stage 1. Stage 1 lasts 300 frames whatever the player does
(walking collects coins), and a tap of Start ends it at once. Stage 2 is walked again, to
stage 3. The level end is named by a hand-made finding, as other player tests do; the
stages are found by the lab's own find_stages.
"""

from __future__ import annotations

import random

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.challenges import (
    Challenge,
    Finish,
    Outcome,
    Rule,
    RuleKind,
    RunRecord,
    judge,
)
from ai_goblin_gamer.cheats import CheatEngine
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
)
from ai_goblin_gamer.observation.recording import FrameRecord, Recording
from ai_goblin_gamer.player import (
    AttemptSettings,
    PlayerSettings,
    StageGuard,
    aims_for,
    attempt,
)
from ai_goblin_gamer.understanding import (
    END_OF_GAME,
    END_OF_LEVEL,
    STAGES,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    Watched,
    find_stages,
)

GAME = GameId("TEST", "crc32", "0508d300")
PROGRESS, PX, TIMER, COINS, NOISE = range(5)
BUTTONS = tuple(Button(n) for n in ("Left", "Right", "Jump", "Start"))
LEFT, RIGHT, JUMP, START = BUTTONS
WALK, BONUS = 30, 300


class Course(EmulatorAdapter):
    def __init__(self) -> None:
        super().__init__()
        self.ram = bytearray(16)
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.before: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int, frozenset[Button]]] = {}
        self.made = 0

    def _do_connect(self) -> Capabilities:
        return Capabilities(frozenset(Capability), (MemoryRegion("RAM", 16, True),), BUTTONS)

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self._tick()
            self.frame += 1

    def _next(self) -> None:
        self.ram[PROGRESS] += 1
        self.ram[PX] = 0
        if self.ram[PROGRESS] == 1:
            self.ram[TIMER] = BONUS & 0xFF
            self.ram[TIMER + 8] = BONUS >> 8

    def _tick(self) -> None:
        ram = self.ram
        ram[NOISE] = (ram[NOISE] * 77 + 13 + self.frame) % 256
        pressed = self.held - self.before
        self.before = self.held
        if ram[PROGRESS] >= 3:
            return
        step = (RIGHT in self.held) - (LEFT in self.held)
        ram[PX] = min(250, max(0, ram[PX] + step))
        if ram[PROGRESS] == 1:
            if ram[PX] % 8 == 0 and step:
                ram[COINS] += 1
            left = ram[TIMER] + (ram[TIMER + 8] << 8) - 1
            ram[TIMER], ram[TIMER + 8] = left & 0xFF, left >> 8
            if left <= 0 or START in pressed:
                self._next()
        elif ram[PX] >= WALK:
            self._next()

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return bytes(self.ram[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.ram[address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes(3))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        self.made += 1
        handle = StateHandle(f"s{self.made}")
        self.states[handle.id] = (bytes(self.ram), self.frame, self.before)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame, self.before = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]

    def _do_power_on(self) -> None:
        self.ram[:] = bytes(16)
        self.frame, self.before = 0, frozenset()


PLACE = {"region": "RAM", "address": PROGRESS, "size": 1, "order": None}


def seen(subject: str, claim: str, details: dict[str, object]) -> Finding:
    evidence = tuple(
        Evidence(EvidenceKind.RECORDING, "seen", frames=(Frame(n),), details=details)
        for n in (1, 2)
    )
    return Finding(subject, claim, Confidence.HIGH, evidence)


def level_end() -> Notebook:
    book = Notebook(GAME)
    details = {**PLACE, "value_subject": "RAM 0x0000", "after": 1}
    book.record(seen(END_OF_LEVEL, "a level ends when RAM 0x0000 goes up", details))
    return book


def connected() -> Course:
    game = Course()
    game.connect()
    return game


def lab_notebook(game: Course) -> Notebook:
    """The level end, and the stages the lab found by walking the course."""
    book = level_end()
    for found in find_stages(game, book, [[RIGHT]] * 420, wait=600):
        book.record(found)
    return book


def bonus_start(game: Course) -> StateHandle:
    """A clean start at the bonus stage: walked to from power-on, nothing written."""
    game.power_on()
    game.set_buttons(frozenset({RIGHT}))
    while game.read_memory("RAM", PROGRESS, 1)[0] == 0:
        game.advance_frames(1)
    game.set_buttons(frozenset())
    return game.save_state()


def for_real(frames: int = 10) -> Challenge:
    return Challenge("bonus for real", Finish.LEVEL, (Rule(RuleKind.FOR_REAL, frames),))


def longest_idle(inputs: tuple[tuple[str, ...], ...]) -> int:
    longest = run = 0
    for held in inputs:
        run = 0 if held else run + 1
        longest = max(longest, run)
    return longest


SETTINGS = AttemptSettings(
    player=PlayerSettings(move_frames=4, depth=2, beam=3, pairs=False),
    tries=1,
    max_frames=400,
)


# --- counted runs -----------------------------------------------------------------------------


def test_the_player_plays_the_bonus_stage_through_and_the_pass_stands() -> None:
    game = connected()
    book = lab_notebook(game)
    start = bonus_start(game)
    report = attempt(game, CheatEngine(game), book, for_real(), settings=SETTINGS, start=start)
    run = report.proven
    assert run is not None, report.lines
    assert all("Start" not in held for held in run.inputs)
    assert longest_idle(run.inputs) <= 10
    assert len(run.inputs) == BONUS  # the stage ran its whole length
    assert len(game.write_log) == 0


def test_without_the_rule_the_same_player_skips() -> None:
    game = connected()
    book = lab_notebook(game)
    start = bonus_start(game)
    challenge = Challenge("anyhow", Finish.LEVEL, (Rule(RuleKind.NO_REWINDS),))
    report = attempt(game, CheatEngine(game), book, challenge, settings=SETTINGS, start=start)
    run = report.proven
    assert run is not None, report.lines
    assert any("Start" in held for held in run.inputs)
    assert len(run.inputs) < 10
    # The same run, judged as played for real, fails on the skip.
    assert run.record is not None
    verdict = judge(for_real(), book, run.record)
    assert verdict.outcome is Outcome.FAILED
    assert "which skips it" in verdict.reason


def test_the_guard_is_described_and_left_out_when_there_is_nothing_to_keep_to() -> None:
    game = connected()
    book = lab_notebook(game)
    aims = aims_for(for_real(), book)
    assert aims.for_real is not None
    assert aims.for_real.bonus == {1: frozenset({"Start"})}
    assert aims.for_real.frames == 10
    assert (
        "plays the stages at RAM 0x0000 1 (skipped by Start) for real: never more than 10 "
        "frames with nothing pressed, and no skips"
    ) in aims.describe()
    assert (
        aims_for(Challenge("x", Finish.LEVEL, (Rule(RuleKind.NO_REWINDS),)), book).for_real is None
    )
    unlooked = level_end()
    assert aims_for(for_real(), unlooked).for_real is None
    no_bonus = level_end()
    for found in find_stages(game, no_bonus, [[RIGHT]] * 20, wait=60, short=30):  # stage 0 only
        no_bonus.record(found)
    assert no_bonus.get(STAGES) is not None
    assert aims_for(for_real(), no_bonus).for_real is None


def test_without_a_look_at_stages_the_run_cant_be_judged() -> None:
    game = connected()
    book = level_end()
    start = bonus_start(game)
    settings = AttemptSettings(player=SETTINGS.player, tries=2, max_frames=60)
    report = attempt(game, CheatEngine(game), book, for_real(), settings=settings, start=start)
    assert len(report.runs) == 1
    assert report.runs[0].verdict.outcome is Outcome.CANT_BE_JUDGED
    assert "looked for stages" in report.runs[0].verdict.reason


# --- the guard, frame by frame ----------------------------------------------------------------

STAGE = Watched("RAM 0x0000", "RAM", PROGRESS, 1, None)
GUARD = StageGuard(STAGE, {1: frozenset({"Start"})}, 3)


def frames(*steps: tuple[int, tuple[Button, ...]]) -> list[FrameRecord]:
    """(stage, buttons held) on each frame."""
    records = []
    for k, (stage, held) in enumerate(steps):
        ram = bytearray(16)
        ram[PROGRESS] = stage
        records.append(FrameRecord(Frame(k), frozenset(held), {"RAM": bytes(ram)}))
    return records


def test_the_guard_counts_idle_frames_in_bonus_stages_only() -> None:
    assert GUARD.idle_after(frames((1, ()), (1, ()), (1, ()), (1, ()))) == 3
    assert GUARD.idle_after(frames((1, ()), (1, ()), (1, ()), (1, ()), (1, ()))) is None
    assert GUARD.idle_after(frames((1, ()), (1, ()), (1, (LEFT,)), (1, ()))) == 1
    assert GUARD.idle_after(frames((0, ()), (0, ()), (0, ()), (0, ()), (0, ()))) == 0
    assert GUARD.idle_after(frames((1, ()), (1, ())), idle=2) == 3  # carried in
    assert GUARD.idle_after(frames((1, ()), (1, ())), idle=3) is None
    assert GUARD.idle_after(frames((0, ()), (1, ())), idle=3) == 0  # pressed outside the bonus
    elsewhere = FrameRecord(Frame(9), frozenset(), {"VRAM": bytes(16)})
    assert GUARD.idle_after([elsewhere, *frames((1, ()))]) == 0  # not recorded: nothing seen


def test_the_guard_breaks_on_a_skip_button_pressed_in_the_bonus_stage() -> None:
    assert GUARD.idle_after(frames((1, ()), (1, (START,)))) is None
    assert GUARD.idle_after(frames((1, ()), (1, (START, LEFT)))) is None
    assert GUARD.idle_after(frames((0, ()), (1, (START,)))) == 0  # pressed in stage 0
    assert GUARD.idle_after(frames((2, ()), (2, (START,)))) == 0


@pytest.mark.parametrize(
    "make",
    [
        lambda: StageGuard("progress", {1: frozenset()}, 3),  # type: ignore[arg-type]
        lambda: StageGuard(STAGE, {1: {"Start"}}, 3),  # type: ignore[dict-item]
        lambda: StageGuard(STAGE, {"1": frozenset()}, 3),  # type: ignore[dict-item]
        lambda: StageGuard(STAGE, {True: frozenset()}, 3),
        lambda: StageGuard(STAGE, {1: frozenset({1})}, 3),  # type: ignore[arg-type]
        lambda: StageGuard(STAGE, [1], 3),  # type: ignore[arg-type]
        lambda: StageGuard(STAGE, {1: frozenset()}, 0),
        lambda: StageGuard(STAGE, {1: frozenset()}, True),
    ],
)
def test_bad_guards_refused(make: object) -> None:
    with pytest.raises(InvalidValueError):
        make()  # type: ignore[operator]


def test_the_guard_breaks_on_exactly_the_runs_the_referee_fails() -> None:
    book = level_end()
    book.record(
        Finding(
            STAGES,
            "the stage at RAM 0x0000 1 ends on its own",
            Confidence.HIGH,
            (
                Evidence(
                    EvidenceKind.EXPERIMENT,
                    "looked",
                    trials=2,
                    details={"kind": "stages", "values": (0, 1, 2)},
                ),
            ),
        )
    )
    stage_details = {**PLACE, "kind": "stage", "value": 1, "ends_after": 300}
    stage_details["skips"] = ("Start",)
    book.record(
        Finding(
            "stage: RAM 0x0000 at 1",
            "the stage at RAM 0x0000 1 ends on its own",
            Confidence.HIGH,
            (Evidence(EvidenceKind.EXPERIMENT, "left alone", trials=2, details=stage_details),),
        )
    )
    ending = {**PLACE, "value_subject": "RAM 0x0000", "value": 2, "check": "ignores every button"}
    book.record(seen(END_OF_GAME, "the game ends", ending))
    challenge = Challenge("for real", Finish.GAME, (Rule(RuleKind.FOR_REAL, 3),))
    guard = aims_for(challenge, book).for_real
    assert guard is not None
    choose = random.Random(508)
    outcomes = set()
    for _ in range(300):
        stage, steps = choose.choice((0, 1)), []
        for _ in range(40):
            if choose.random() < 0.08:
                stage = choose.choice((0, 1, 2))
            held = choose.choice(((), (), (LEFT,), (RIGHT,), (LEFT, RIGHT), (START,)))
            if START in held and choose.random() < 0.8:
                held = (RIGHT,)  # skips are rarer than pauses
            steps.append((stage, held))
        steps[0] = (steps[0][0], ())
        records = frames(*steps)
        recording = Recording(GAME, ("RAM",))
        for record in records:
            recording._append(record)
        run = RunRecord(recording, writes=(), clean_start=True, ending_frame=records[-1].frame)
        verdict = judge(challenge, book, run)
        broken = guard.idle_after(records) is None
        assert (verdict.outcome is Outcome.FAILED) == broken, (steps, verdict.reason)
        assert verdict.outcome is not Outcome.CANT_BE_JUDGED, verdict.unmet
        outcomes.add(verdict.outcome)
    assert outcomes == {Outcome.PASSED, Outcome.FAILED}
