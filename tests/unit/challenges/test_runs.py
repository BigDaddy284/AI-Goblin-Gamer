"""Counted runs, against a scripted game defined here.

The game: two levels of 60 frames each, then credits that ignore every button. Every 20
frames a hazard comes (when the level timer reaches 10, 30 and 50); holding Down dodges it,
otherwise health drops by one. Left and Right move a position. Power-on restarts it all.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable
from pathlib import Path

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.challenges import (
    POWER_ON,
    Challenge,
    CountedRun,
    Finish,
    Outcome,
    Rule,
    RuleKind,
    load_counted_runs,
    play_counted_run,
    save_counted_run,
)
from ai_goblin_gamer.cheats import Cheat, CheatEngine, CheatKind, CheatsOnError
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    CapabilityError,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
    StorageError,
)
from ai_goblin_gamer.observation.recording import FrameRecord
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.understanding import (
    END_OF_GAME,
    END_OF_LEVEL,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    Role,
)

GAME = GameId("TEST", "crc32", "00000505")
LEVEL, HEALTH, TIMER, MODE, CREDIT, POS = range(6)
PLAY, CREDITS = range(2)
LENGTH = 60
DOWN, LEFT, RIGHT = Button("Down"), Button("Left"), Button("Right")


class Scripted(EmulatorAdapter):
    def __init__(self, capabilities: frozenset[Capability] = frozenset(Capability)) -> None:
        super().__init__()
        self.supported = capabilities
        self.ram = bytearray(16)
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self._reset()

    def _reset(self) -> None:
        self.ram[:] = bytes(16)
        self.ram[LEVEL], self.ram[HEALTH] = 1, 5
        self.frame = 0
        self.held = frozenset()

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            self.supported, (MemoryRegion("RAM", 16, writable=True),), (DOWN, LEFT, RIGHT)
        )

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            ram = self.ram
            if ram[MODE] == PLAY:
                ram[TIMER] += 1
                ram[POS] = (ram[POS] + (RIGHT in self.held) - (LEFT in self.held)) % 256
                if ram[TIMER] % 20 == 10 and DOWN not in self.held:
                    ram[HEALTH] = max(ram[HEALTH] - 1, 0)
                if ram[TIMER] >= LENGTH:
                    ram[TIMER] = 0
                    if ram[LEVEL] < 2:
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
        return ScreenImage(1, 1, bytes(3))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        handle = StateHandle(f"s{len(self.states)}")
        self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram

    def _do_power_on(self) -> None:
        self._reset()


def place(address: int, **extra: object) -> dict[str, object]:
    return {"region": "RAM", "address": address, "size": 1, "order": None, **extra}


def finding(subject: str, claim: str, level: Confidence, details: dict[str, object]) -> Finding:
    evidence = [
        Evidence(EvidenceKind.RECORDING, "seen", frames=(Frame(1),), details=details),
        Evidence(EvidenceKind.RECORDING, "seen again", frames=(Frame(2),), details=details),
    ]
    if level is Confidence.CONFIRMED:
        evidence.append(
            Evidence(EvidenceKind.EXPERIMENT, "set", trials=2, with_cheats=True, details=details)
        )
    return Finding(subject, claim, level, tuple(evidence))


def lab_notebook() -> Notebook:
    """What the lab has found: where progress is (it was seen reach 2) and health, confirmed."""
    book = Notebook(GAME)
    level = place(LEVEL, value_subject="RAM 0x0000", after=2)
    book.record(
        finding(END_OF_LEVEL, "a level ends when RAM 0x0000 goes up", Confidence.HIGH, level)
    )
    health = place(HEALTH, named="RAM 0x0001", role=Role.HEALTH.value)
    book.record(finding(Role.HEALTH.subject, "RAM 0x0001 is health", Confidence.CONFIRMED, health))
    return book


def connected(capabilities: frozenset[Capability] = frozenset(Capability)) -> Scripted:
    game = Scripted(capabilities)
    game.connect()
    return game


def careful(record: FrameRecord) -> Iterable[Button] | None:
    if record.memory["RAM"][MODE] == CREDITS:
        return None
    return (DOWN, RIGHT)


def careless(record: FrameRecord) -> Iterable[Button] | None:
    return (RIGHT,)


NO_DAMAGE = Challenge("no damage", Finish.LEVEL, (Rule(RuleKind.NO_DAMAGE),))
NO_REWINDS = Challenge(
    "no damage, no rewinds",
    Finish.LEVEL,
    (Rule(RuleKind.NO_DAMAGE), Rule(RuleKind.NO_REWINDS)),
)


def play(
    game: Scripted,
    challenge: Challenge = NO_DAMAGE,
    player: object = careful,
    notebook: Notebook | None = None,
    **kwargs: object,
) -> CountedRun:
    book = notebook if notebook is not None else lab_notebook()
    return play_counted_run(
        game,
        CheatEngine(game),
        book,
        challenge,
        player,  # type: ignore[arg-type]
        **kwargs,  # type: ignore[arg-type]
    )


# --- normal use ---------------------------------------------------------------------------


def test_a_careful_player_passes_from_power_on() -> None:
    game = connected()
    game.advance_frames(37)  # wherever the game was, power-on starts it again
    run = play(game)
    assert run.passed
    assert run.verdict.frame == Frame(LENGTH)
    assert run.start == POWER_ON
    assert run.start_frame == 0
    assert run.inputs == (("Down", "Right"),) * LENGTH  # it stopped as the level ended
    record = run.record
    assert record is not None
    assert record.clean_start
    assert record.writes == ()
    assert record.rewinds == ()
    held = [tuple(sorted(b.name for b in r.inputs)) for r in record.recording.records[1:]]
    assert held == list(run.inputs)  # every input is on the recording, in order
    assert game.ram[LEVEL] == 2


def test_a_careless_player_fails_at_the_first_hit() -> None:
    run = play(connected(), player=careless)
    assert run.verdict.outcome is Outcome.FAILED
    assert run.verdict.frame == Frame(10)
    assert run.verdict.rule == "no damage"
    assert "went down from 5 to 4" in run.verdict.reason
    assert len(run.inputs) == LENGTH  # the run still plays to the finish


def test_a_run_from_a_clean_save_state_passes() -> None:
    game = connected()
    game.power_on()
    game.advance_frames(5)
    handle = game.save_state()
    game.advance_frames(20)
    run = play(game, start=handle)
    assert run.passed
    assert run.start == handle.id
    assert run.start_frame == 5
    assert len(run.inputs) == LENGTH - 5


def test_a_dirty_start_state_is_refused_before_any_frame() -> None:
    game = connected()
    game.power_on()
    engine = CheatEngine(game)
    cheat = Cheat("health", CheatKind.SET_ONCE, "RAM", HEALTH, b"\x09", "health", "set health")
    engine.switch_on(cheat)
    handle = game.save_state()
    frame = game.current_frame()
    with pytest.raises(InvalidValueError, match="clean start"):
        play(game, start=handle)
    assert game.current_frame() == frame


def test_a_state_from_before_power_on_is_not_a_clean_start() -> None:
    game = connected()  # connected mid-game: its past is unknown
    handle = game.save_state()
    with pytest.raises(InvalidValueError, match="clean start"):
        play(game, start=handle)


def test_a_cheat_left_on_is_switched_off_and_the_run_still_counts() -> None:
    game = connected()
    engine = CheatEngine(game)
    hold = Cheat("health", CheatKind.HOLD, "RAM", HEALTH, b"\x09", "health", "hold health")
    engine.switch_on(hold)
    assert engine.any_on
    run = play_counted_run(game, engine, lab_notebook(), NO_DAMAGE, careful)
    assert not engine.any_on
    assert game.frame_hooks == ()
    assert run.passed
    assert game.ram[HEALTH] == 5  # nothing held it during the run


def test_a_frame_hook_that_writes_during_the_run_fails_it() -> None:
    game = connected()

    def sneaky() -> None:
        game.write_memory("RAM", HEALTH, b"\x05", source="sneaky")

    def player(record: FrameRecord) -> Iterable[Button]:
        if record.frame == Frame(20):
            game.add_frame_hook(sneaky)
        return (DOWN,)

    run = play(game, player=player)
    assert run.verdict.outcome is Outcome.FAILED
    assert run.verdict.rule == "no cheats"
    assert "memory was written (RAM 0x0001, by sneaky)" in run.verdict.reason
    assert run.record is not None
    assert len(run.record.writes) == len(run.inputs) - 20


def test_something_left_running_before_every_frame_fails_even_without_a_write() -> None:
    game = connected()

    def player(record: FrameRecord) -> Iterable[Button]:
        if record.frame == Frame(3):
            game.add_frame_hook(lambda: None)
        return (DOWN,)

    run = play(game, player=player)
    assert run.verdict.outcome is Outcome.FAILED
    assert run.verdict.rule == "no cheats"
    assert "something still runs before every frame" in run.verdict.reason


def test_a_hook_running_before_the_run_refuses_it() -> None:
    game = connected()
    game.add_frame_hook(lambda: None)
    with pytest.raises(CheatsOnError):
        play(game)


def test_loading_an_earlier_state_is_a_rewind_and_ends_the_run() -> None:
    game = connected()
    saved: list[StateHandle] = []

    def player(record: FrameRecord) -> Iterable[Button]:
        if record.frame == Frame(8):
            saved.append(game.save_state())
        if record.frame == Frame(30):
            game.load_state(saved[0])
        return (DOWN,)

    run = play(game, NO_REWINDS, player)
    assert run.record is not None
    assert run.record.rewinds == (Frame(30),)
    assert len(run.inputs) == 30
    assert run.verdict.outcome is Outcome.FAILED
    assert run.verdict.rule == "no rewinds"
    assert run.verdict.frame == Frame(30)


def test_a_rewind_still_fails_without_the_no_rewinds_rule() -> None:
    game = connected()
    saved: list[StateHandle] = []

    def player(record: FrameRecord) -> Iterable[Button]:
        if record.frame == Frame(2):
            saved.append(game.save_state())
        if record.frame == Frame(40):
            game.load_state(saved[0])
        return (DOWN,)

    run = play(game, player=player)
    assert run.verdict.outcome is Outcome.FAILED
    assert run.verdict.reason.endswith("the finish wasn't reached")


def test_memory_changed_behind_the_runs_back_is_a_rewind() -> None:
    game = connected()

    def player(record: FrameRecord) -> Iterable[Button]:
        if record.frame == Frame(12):
            game.ram[POS] = 99  # the moment is no longer the one the run left
        return (DOWN,)

    run = play(game, NO_REWINDS, player)
    assert run.record is not None
    assert run.record.rewinds == (Frame(12),)
    assert run.verdict.outcome is Outcome.FAILED


def test_thinking_ahead_that_comes_back_is_not_a_rewind() -> None:
    game = connected()

    def thinker(record: FrameRecord) -> Iterable[Button]:
        here = game.save_state()
        game.set_buttons([])
        game.advance_frames(15)  # imagine a future...
        game.load_state(here)  # ...and come back to exactly this moment
        return (DOWN,)

    run = play(game, NO_REWINDS, thinker)
    assert run.passed
    assert run.record is not None
    assert run.record.rewinds == ()
    assert len(run.inputs) == LENGTH  # imagined futures are not part of the run


def test_max_frames_stops_the_run() -> None:
    run = play(connected(), max_frames=30)
    assert len(run.inputs) == 30
    assert run.verdict.outcome is Outcome.FAILED
    assert run.verdict.reason.endswith("the finish wasn't reached")


def test_the_player_can_stop() -> None:
    def quitter(record: FrameRecord) -> Iterable[Button] | None:
        return None if record.frame == Frame(7) else (DOWN,)

    run = play(connected(), player=quitter)
    assert len(run.inputs) == 7
    assert run.verdict.outcome is Outcome.FAILED


def test_finish_the_game_looks_for_the_ending_after_the_run() -> None:
    game = connected()
    notebook = lab_notebook()
    challenge = Challenge("beat it unhurt", Finish.GAME, (Rule(RuleKind.NO_DAMAGE),))
    run = play(game, challenge, careful, notebook, max_frames=500, ending_frames=40)
    assert len(run.inputs) == 2 * LENGTH  # the player stopped when the credits came
    assert run.passed
    assert run.verdict.frame == Frame(2 * LENGTH)
    assert notebook.get(END_OF_GAME) is not None
    assert game.current_frame() == Frame(2 * LENGTH)  # the look put the game back
    assert game.write_log.is_clean


def test_finish_the_game_with_the_ending_never_seen_cant_be_judged() -> None:
    def early(record: FrameRecord) -> Iterable[Button] | None:
        return None if record.frame == Frame(30) else (DOWN,)

    challenge = Challenge("beat it", Finish.GAME)
    run = play(connected(), challenge, early, max_frames=500, ending_frames=40)
    assert run.verdict.outcome is Outcome.CANT_BE_JUDGED
    assert "hasn't seen the ending" in run.verdict.reason


def test_finish_the_game_not_reached_fails_once_the_ending_is_known() -> None:
    game = connected()
    notebook = lab_notebook()
    challenge = Challenge("beat it", Finish.GAME)
    assert play(game, challenge, careful, notebook, max_frames=500, ending_frames=40).passed

    def early(record: FrameRecord) -> Iterable[Button] | None:
        return None if record.frame == Frame(30) else (DOWN,)

    run = play(game, challenge, early, notebook, max_frames=500, ending_frames=40)
    assert len(run.inputs) == 30
    assert run.verdict.outcome is Outcome.FAILED
    assert run.verdict.reason.endswith("the finish wasn't reached")


def test_fresh_notebook_rule(tmp_path: Path) -> None:
    challenge = Challenge("first sight", Finish.LEVEL, (Rule(RuleKind.FRESH_NOTEBOOK),))
    assert play(connected(), challenge).passed
    with GameStore(tmp_path, GAME) as store:
        lab_notebook().save(store)
        known = Notebook.load(store)
    run = play(connected(), challenge, notebook=known)
    assert run.verdict.outcome is Outcome.FAILED
    assert run.verdict.rule == "first time seeing the game"


def test_unconfirmed_health_cant_be_judged() -> None:
    notebook = Notebook(GAME)
    level = place(LEVEL, value_subject="RAM 0x0000", after=2)
    notebook.record(finding(END_OF_LEVEL, "a level ends", Confidence.HIGH, level))
    health = place(HEALTH, named="RAM 0x0001", role=Role.HEALTH.value)
    notebook.record(finding(Role.HEALTH.subject, "RAM 0x0001 is health", Confidence.HIGH, health))
    run = play(connected(), notebook=notebook)
    assert run.verdict.outcome is Outcome.CANT_BE_JUDGED
    assert not run.passed


# --- storage ------------------------------------------------------------------------------


def test_counted_runs_round_trip(tmp_path: Path) -> None:
    game = connected()
    runs = [play(game), play(game, player=careless)]
    with GameStore(tmp_path, GAME) as store:
        keys = [save_counted_run(store, r) for r in runs]
        assert keys == ["000001", "000002"]
        loaded = load_counted_runs(store)
    assert loaded == tuple(dataclasses.replace(r, record=None) for r in runs)
    assert loaded[0].passed
    assert not loaded[1].passed


def test_a_damaged_counted_run_is_refused(tmp_path: Path) -> None:
    with GameStore(tmp_path, GAME) as store:
        save_counted_run(store, play(connected()))
        record = store.get("challenge run", "000001")
        assert record is not None
        record["verdict"]["outcome"] = "maybe"
        store.put("challenge run", "000001", record)
        with pytest.raises(StorageError, match="damaged"):
            load_counted_runs(store)
        store.put("challenge run", "000001", {"start": POWER_ON})
        with pytest.raises(StorageError, match="damaged"):
            load_counted_runs(store)
    with GameStore(tmp_path, GAME) as store, pytest.raises(InvalidValueError):
        save_counted_run(store, "run")  # type: ignore[arg-type]


# --- invalid input ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "change",
    [
        {"challenge": "no damage"},
        {"notebook": "notebook"},
        {"player": "me"},
        {"max_frames": 0},
        {"max_frames": True},
        {"max_frames": 2.5},
        {"start": "s0"},
        {"notebook": Notebook(GameId("TEST", "crc32", "99999999"))},
    ],
)
def test_bad_arguments_refused(change: dict[str, object]) -> None:
    game = connected()
    arguments: dict[str, object] = {
        "adapter": game,
        "engine": CheatEngine(game),
        "notebook": lab_notebook(),
        "challenge": NO_DAMAGE,
        "player": careful,
        **change,
    }
    with pytest.raises(InvalidValueError):
        play_counted_run(**arguments)  # type: ignore[arg-type]
    assert game.current_frame() == Frame(0)  # refused before anything was played


def test_a_player_must_return_buttons() -> None:
    with pytest.raises(InvalidValueError, match="Buttons"):
        play(connected(), player=lambda record: ["Down"])


def test_finish_the_game_needs_save_states() -> None:
    game = connected(frozenset(Capability) - {Capability.SAVE_STATES})
    with pytest.raises(CapabilityError):
        play(game, Challenge("beat it", Finish.GAME))


def test_power_on_needs_the_emulator_to_support_it() -> None:
    game = connected(frozenset(Capability) - {Capability.POWER_ON})
    with pytest.raises(CapabilityError):
        play(game)
