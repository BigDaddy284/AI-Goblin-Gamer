"""T-748d6 (AC 1 to 5): where step 2 proved the value that goes down at a setback, practice sees
that value instead of lives and health, is penalised when it goes down a little, and an attempt
ends there, as with lives; where none is proven, practice is as before.

Every game and notebook here is the test's own; nothing in it is any real game's.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Mapping
from pathlib import Path

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.cheats import CheatEngine, infinite_lives
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    MemoryRegion,
)
from ai_goblin_gamer.player import learning as learning_module
from ai_goblin_gamer.player.learning import (
    LIVES_PENALTY,
    LOST_CHECKS,
    SETBACK_PENALTY,
    GameEnvironment,
    practise,
)
from ai_goblin_gamer.player.observing import SETBACK, named_values, observation_spec
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.understanding import (
    GAME_SCORE,
    Confidence,
    Control,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    ProofVerdict,
    Role,
    SetbackCandidate,
    SetbackProof,
    SetbackRound,
    SetbackSearch,
    setback_place,
)
from ai_goblin_gamer.understanding import SETBACK as SETBACK_SUBJECT
from ai_goblin_gamer.understanding.starting import SMALL_FALL

GAME = GameId("TEST", "crc32", "0748d6a1")
LIVES, HEALTH, PROGRESS, SCORE, COUNT, MOVED = range(6)
LEFT, RIGHT = Button("Left"), Button("Right")
COUNT_START = 40
LOWEST, HIGHEST = 31, 47  # the count's range in the setback finding: no other range is this
FRAMES = 2  # each action's frames here


class Puppet(EmulatorAdapter):
    """Memory changes when the test's script says, at the end of the frame it names; Right adds
    one to ``MOVED`` every frame."""

    def __init__(self, script: Mapping[int, Mapping[int, int]] | None = None) -> None:
        super().__init__()
        self.ram = bytearray(16)
        self.ram[LIVES], self.ram[HEALTH], self.ram[PROGRESS], self.ram[SCORE] = 3, 3, 1, 10
        self.ram[COUNT] = COUNT_START
        self.script = dict(script or {})
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0

    def _do_connect(self) -> Capabilities:
        return Capabilities(frozenset(Capability), (MemoryRegion("RAM", 16, True),), (LEFT, RIGHT))

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self.frame += 1
            if RIGHT in self.held:
                self.ram[MOVED] = (self.ram[MOVED] + 1) % 256
            for address, value in self.script.get(self.frame, {}).items():
                self.ram[address] = value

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
        handle = StateHandle(f"p{self.made}")
        self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]


def at(address: int, **extra: object) -> dict[str, object]:
    return {"region": "RAM", "address": address, "size": 1, "order": None, **extra}


def seen_twice(subject: str, claim: str, details: Mapping[str, object]) -> Finding:
    evidence = tuple(
        Evidence(EvidenceKind.RECORDING, "seen", frames=(Frame(k),), details=details)
        for k in (1, 2)
    )
    return Finding(subject, claim, Confidence.HIGH, evidence)


def old_notebook(*, lives: bool = True, health: bool = True) -> Notebook:
    """Lives and health named (by the older, indirect method), a progress value, the game
    score; no setback finding."""
    book = Notebook(GAME)
    named = [(Role.LIVES, LIVES, 1)] if lives else []
    named += [(Role.HEALTH, HEALTH, 0)] if health else []
    for role, address, low in named:
        seen = at(address, kind="bounded value", min=low, max=3)
        book.record(seen_twice(f"RAM 0x{address:04X}", f"from {low} to 3", seen))
        details = at(address, named=f"RAM 0x{address:04X}", role=role.value)
        evidence = (Evidence(EvidenceKind.EXPERIMENT, "set", trials=2, details=details),)
        book.record(Finding(role.subject, f"it is {role.value}", Confidence.CONFIRMED, evidence))
    book.record(
        seen_twice(
            "RAM 0x0002", "it takes 3 values", at(PROGRESS, kind="bounded value", min=1, max=3)
        )
    )
    book.record(
        seen_twice("progress: RAM 0x0002", "looks like progress", at(PROGRESS, kind="progress"))
    )
    book.record(
        seen_twice(
            GAME_SCORE,
            "RAM 0x0003: never went down",
            at(SCORE, kind="game score", value_subject="RAM 0x0003"),
        )
    )
    return book


def setback_finding() -> Finding:
    """The finding the setback finder makes when it proves ``COUNT`` (a search of the test's own:
    one round, one candidate, proved)."""
    candidate = SetbackCandidate("RAM", COUNT, 5, 0, 0, 0, (0, 1, 2, 3, 4), LOWEST, HIGHEST)
    proof = SetbackProof(ProofVerdict.PROVED, (0, 1), 12, 6, 0, 0, 6, 1_200)
    played = SetbackRound(60_000, 0, 60_000, 600, 7, 1, False, (candidate,), (proof,))
    finding = SetbackSearch((played,)).to_finding()
    assert finding.confidence is Confidence.CONFIRMED
    return finding


def new_notebook(**options: bool) -> Notebook:
    book = old_notebook(**options)
    book.record(setback_finding())
    return book


def env_for(
    book: Notebook, script: Mapping[int, Mapping[int, int]] | None = None, **options: object
) -> tuple[Puppet, GameEnvironment]:
    game = Puppet(script)
    game.connect()
    env = GameEnvironment(game, book, start=game.save_state(), action_frames=FRAMES, **options)  # type: ignore[arg-type]
    return game, env


# --- AC 1: what the network sees -----------------------------------------------------------------


def test_ac1_the_setback_value_first_then_progress_and_score_neither_lives_nor_health() -> None:
    book = new_notebook()
    assert setback_place(book) is not None
    values = named_values(book)
    assert [v.label for v in values] == [SETBACK, "progress: RAM 0x0002", "game score"]
    assert SETBACK == "setback"
    setback = values[0]
    assert (setback.watched.region, setback.watched.address, setback.watched.size) == (
        "RAM",
        COUNT,
        1,
    )
    assert setback.watched.subject == "RAM 0x0004"
    assert (setback.low, setback.high) == (LOWEST, HIGHEST)  # the finding's min and max
    # the progress value and the score exactly as without the setback value
    assert values[1:] == named_values(old_notebook())[2:]
    game = Puppet()
    game.connect()
    names = observation_spec(game, book, ("nothing",)).names()
    assert "value setback (RAM 0x0004)" in names
    assert not any(name.startswith(("value lives", "value health")) for name in names)
    assert [n for n in names if n.startswith("value ")] == [
        "value setback (RAM 0x0004)",
        "value progress: RAM 0x0002 (RAM 0x0002)",
        "value game score (RAM 0x0003)",
    ]


def test_ac1_without_a_proven_setback_value_exactly_as_before() -> None:
    before = named_values(old_notebook())
    assert [v.label for v in before] == ["lives", "health", "progress: RAM 0x0002", "game score"]
    game = Puppet()
    game.connect()
    spec = observation_spec(game, old_notebook(), ("nothing",))
    unproven = dataclasses.replace(setback_finding(), confidence=Confidence.HIGH)
    imported = dataclasses.replace(setback_finding(), imported=True)
    not_found = dataclasses.replace(setback_finding(), confidence=Confidence.UNKNOWN)
    for finding in (unproven, imported, not_found):
        book = old_notebook()
        book.record(finding)
        assert setback_place(book) is None
        assert named_values(book) == before
        assert observation_spec(game, book, ("nothing",)) == spec


def test_ac1_the_range_is_the_findings_own() -> None:
    finding = setback_finding()
    recording, experiment = finding.evidence
    details = {**recording.details, "min": 12, "max": 200}
    book = old_notebook()
    book.record(
        dataclasses.replace(
            finding, evidence=(dataclasses.replace(recording, details=details), experiment)
        )
    )
    (setback, *_) = named_values(book)
    assert (setback.low, setback.high) == (12, 200)


# --- AC 2: the attempt score ---------------------------------------------------------------------


def one_step(count: int) -> tuple[float, bool, GameEnvironment]:
    """One step of nothing held where the count goes to ``count`` at the step's last frame."""
    _, env = env_for(new_notebook(), {FRAMES: {COUNT: count}})
    env.reset()
    _, reward, done = env.step(0)
    return reward, done, env


def test_ac2_down_by_one_costs_five_and_ends_the_attempt() -> None:
    assert SETBACK_PENALTY == -5.0
    reward, done, env = one_step(COUNT_START - 1)
    assert (reward, done) == (SETBACK_PENALTY, True)
    assert env.attempts == [SETBACK_PENALTY]
    assert env.game_attempts == [SETBACK_PENALTY]


def test_ac2_down_by_three_costs_five_once() -> None:
    assert one_step(COUNT_START - 3)[:2] == (SETBACK_PENALTY, True)


def test_ac2_down_by_small_fall_costs_five() -> None:
    assert SMALL_FALL == 16
    assert one_step(COUNT_START - SMALL_FALL)[:2] == (SETBACK_PENALTY, True)


@pytest.mark.parametrize("fall", [SMALL_FALL + 1, SMALL_FALL + 2, COUNT_START])
def test_ac2_a_bigger_fall_is_nothing_and_the_attempt_goes_on(fall: int) -> None:
    assert one_step(COUNT_START - fall)[:2] == (0.0, False)


@pytest.mark.parametrize("rise", [1, 3, 100])
def test_ac2_up_is_nothing(rise: int) -> None:
    assert one_step(COUNT_START + rise)[:2] == (0.0, False)


def test_ac2_lives_and_health_moving_change_nothing() -> None:
    _, env = env_for(new_notebook(), {FRAMES: {LIVES: 1, HEALTH: 0}, 2 * FRAMES: {LIVES: 0}})
    env.reset()
    assert [env.step(0)[1:] for _ in range(2)] == [(0.0, False), (0.0, False)]
    # the same script without the setback value: lives and health count as before
    _, old = env_for(old_notebook(), {FRAMES: {LIVES: 1, HEALTH: 0}})
    old.reset()
    assert old.step(0)[1:] == (LIVES_PENALTY - 1.0, True)


def test_ac2_one_setback_with_progress_and_score_in_the_same_step() -> None:
    _, env = env_for(new_notebook(), {FRAMES: {COUNT: COUNT_START - 1, PROGRESS: 2, SCORE: 11}})
    env.reset()
    assert env.step(0)[1:] == (SETBACK_PENALTY + 2.0, True)


# --- AC 3: the attempt's end ---------------------------------------------------------------------


def test_ac3_the_attempt_ends_at_the_setback_and_the_next_starts_from_the_start() -> None:
    game, env = env_for(new_notebook(), {3 * FRAMES: {COUNT: COUNT_START - 1}})
    env.reset()
    steps = [env.step(0)[1:] for _ in range(3)]
    assert steps == [(0.0, False), (0.0, False), (SETBACK_PENALTY, True)]
    assert env.attempts == [SETBACK_PENALTY]
    game.script = {}
    env.reset()
    assert (game.frame, game.ram[COUNT]) == (0, COUNT_START)  # from the start
    assert env.frames == 0
    assert env.step(0)[1:] == (0.0, False)


def test_ac3_with_a_cheat_on_a_setback_does_not_end_the_attempt() -> None:
    book = new_notebook()
    script = {FRAMES: {COUNT: COUNT_START - 1}}
    game = Puppet(script)
    game.connect()
    engine = CheatEngine(game)
    cheat = infinite_lives(book)  # the cheats still go by lives as named (T-750)
    assert cheat is not None
    env = GameEnvironment(
        game,
        book,
        start=game.save_state(),
        action_frames=FRAMES,
        episode_frames=3 * FRAMES,
        cheat=cheat,
        engine=engine,
    )
    env.reset()
    steps = [env.step(0)[1:] for _ in range(3)]
    assert steps == [(SETBACK_PENALTY, False), (0.0, False), (0.0, True)]  # ends by its length
    assert not engine.any_on


def ended_game(monkeypatch: pytest.MonkeyPatch, env: GameEnvironment) -> None:
    """Control is away at every check, one check every step."""
    monkeypatch.setattr(learning_module, "PLAY_CHECK", FRAMES)
    monkeypatch.setattr(learning_module, "control", lambda *_, **__: Control(0, 1, 0))
    env.sign = (("RAM", MOVED, "Right", "Left"),)


def test_ac3_the_game_ending_at_the_setbacks_step_costs_five_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert LOST_CHECKS == 4
    _, env = env_for(new_notebook(), {LOST_CHECKS * FRAMES: {COUNT: COUNT_START - 1}})
    ended_game(monkeypatch, env)
    env.reset()
    steps = [env.step(0)[1:] for _ in range(LOST_CHECKS)]
    assert steps == [(0.0, False)] * (LOST_CHECKS - 1) + [(SETBACK_PENALTY, True)]
    assert env.ended_games == 1
    assert env.game_attempts == [SETBACK_PENALTY]


def test_ac3_the_game_ending_at_another_step_costs_its_own_five(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # without a setback: the game's end alone, as before
    _, env = env_for(new_notebook())
    ended_game(monkeypatch, env)
    env.reset()
    steps = [env.step(0)[1:] for _ in range(LOST_CHECKS)]
    assert steps == [(0.0, False)] * (LOST_CHECKS - 1) + [(LIVES_PENALTY, True)]
    # with a cheat on, a setback at step 2 and the game ending at step 4: each its own -5
    book = new_notebook()
    game = Puppet({2 * FRAMES: {COUNT: COUNT_START - 1}})
    game.connect()
    engine = CheatEngine(game)
    cheat = infinite_lives(book)
    assert cheat is not None
    env = GameEnvironment(
        game, book, start=game.save_state(), action_frames=FRAMES, cheat=cheat, engine=engine
    )
    ended_game(monkeypatch, env)
    env.reset()
    steps = [env.step(0)[1:] for _ in range(LOST_CHECKS)]
    assert steps == [(0.0, False), (SETBACK_PENALTY, False), (0.0, False), (LIVES_PENALTY, True)]
    assert env.game_attempts == [SETBACK_PENALTY + LIVES_PENALTY]


# --- AC 4: the log line --------------------------------------------------------------------------


def test_ac4_the_line_with_a_proven_setback_value_once(caplog: pytest.LogCaptureFixture) -> None:
    _, env = env_for(new_notebook())
    with caplog.at_level(logging.INFO, logger=learning_module.LOG.name):
        env.reset()
        env.reset()
    said = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Practice: ")]
    assert said == ["Practice: a setback costs 5 (RAM 0x0004 going down, proven in step 2)"]


def test_ac4_the_line_without_one(caplog: pytest.LogCaptureFixture) -> None:
    cases = [
        (old_notebook(), "lives RAM 0x0000, health RAM 0x0001"),
        (old_notebook(health=False), "lives RAM 0x0000, health not named"),
        (old_notebook(lives=False, health=False), "lives not named, health not named"),
    ]
    for book, named in cases:
        caplog.clear()
        _, env = env_for(book)
        with caplog.at_level(logging.INFO, logger=learning_module.LOG.name):
            env.reset()
            env.reset()
        said = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Practice: ")]
        assert said == [f"Practice: no proven setback value; lives and health as named: {named}"]


# --- AC 5: a network kept from before ------------------------------------------------------------


def test_ac5_a_network_that_sees_lives_and_health_is_not_used_once_a_setback_is_proven(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    game = Puppet()
    game.connect()
    engine = CheatEngine(game)
    start = game.save_state()
    with GameStore(tmp_path, GAME) as store:
        first = practise(game, engine, old_notebook(), start=start, frames=16, store=store)
        assert any(name.startswith("value lives") for name in first.network.inputs)
        again = practise(game, engine, old_notebook(), start=start, frames=16, store=store)
        assert again.fresh is None  # the kept one, the same layout
        told: list[str] = []
        with caplog.at_level(logging.INFO, logger=learning_module.LOG.name):
            later = practise(
                game,
                engine,
                new_notebook(),
                start=start,
                frames=16,
                store=store,
                progress=told.append,
            )
    assert later.fresh is not None
    assert later.fresh.startswith("the kept network can't be used: ")
    assert f"practice: starting a new network ({later.fresh})" in told
    assert f"Practice starts a new network: {later.fresh}" in caplog.messages
    assert "value setback (RAM 0x0004)" in later.network.inputs
    assert not any(n.startswith(("value lives", "value health")) for n in later.network.inputs)
    # and a network given from before is not used either
    given = practise(game, engine, new_notebook(), start=start, frames=16, network=first.network)
    assert given.fresh == "the network from before sees the game another way"
    assert len(game.write_log) == 0


def test_the_setback_subject_is_the_finders() -> None:
    assert new_notebook().get(SETBACK_SUBJECT) is not None
