"""T-755a AC 6 and 7: the finish "get as far as you can", reached at a counted run's last frame.

The game is the test's own (``Walk``): a setback value at RAM 0 (from 3), which falls by one at
a given frame if asked; a progress value at RAM 1 (from 1), which goes up at a given frame. The
lab's notebook holds the setback value proven and, unless asked not to, the progress value seen
going up as a level's end. Nothing in it is any real game's.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.challenges import (
    Challenge,
    CountedRun,
    Finish,
    Need,
    Outcome,
    Rule,
    RuleKind,
    challenge_from_record,
    challenge_to_record,
    judge,
    load_counted_runs,
    needs,
    offer_finishes,
    play_counted_run,
    prove_counted_run,
    save_counted_run,
)
from ai_goblin_gamer.cheats import Cheat, CheatEngine, CheatKind
from ai_goblin_gamer.core import Button, Capabilities, Capability, Frame, GameId, MemoryRegion
from ai_goblin_gamer.observation.recording import FrameRecord
from ai_goblin_gamer.player.showing import replay_with_cheat
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.ui.challenge_options import FINISH_TEXT
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    SETBACK,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
)

GAME = GameId("TEST", "crc32", "0755a0f1")
LIVES, PROGRESS = 0, 1
RIGHT, A = Button("Right"), Button("A")
FAR = Challenge(
    "get as far as you can without losing a life, no cheats",
    Finish.FAR,
    (Rule(RuleKind.NO_LIVES_LOST), Rule(RuleKind.NO_CHEATS)),
)
LEVEL = Challenge(
    "finish a level without losing a life, no cheats",
    Finish.LEVEL,
    (Rule(RuleKind.NO_LIVES_LOST), Rule(RuleKind.NO_CHEATS)),
)
NEED = Need(
    "get as far as you can", True, "nothing to find: the run goes on for as long as it is played"
)


class Walk(EmulatorAdapter):
    def __init__(self, *, fall: int | None = None, rise: int = 100) -> None:
        super().__init__()
        self.fall, self.rise = fall, rise
        self.ram = bytearray(16)
        self.ram[LIVES], self.ram[PROGRESS] = 3, 1
        self.frame = 0
        self.states: dict[str, tuple[bytes, int]] = {}

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            frozenset(Capability), (MemoryRegion("RAM", 16, writable=True),), (RIGHT, A)
        )

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self.frame += 1
            if self.frame == self.fall:
                self.ram[LIVES] -= 1
            if self.frame == self.rise:
                self.ram[PROGRESS] += 1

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
        handle = StateHandle(f"w{len(self.states)}")
        self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram

    def _do_power_on(self) -> None:
        pass


def walk(*, fall: int | None = None, rise: int = 100) -> tuple[Walk, StateHandle]:
    game = Walk(fall=fall, rise=rise)
    game.connect()
    game.take_over()  # the test stands in for the user: the game is handed over at frame 0
    return game, game.save_state()


def setback_finding() -> Finding:
    details = {"named": "RAM 0x0000", "region": "RAM", "address": LIVES, "size": 1}
    return Finding(
        SETBACK,
        "RAM 0x0000 goes down at a setback",
        Confidence.CONFIRMED,
        (
            Evidence(EvidenceKind.RECORDING, "it fell", frames=(Frame(300),), details=details),
            Evidence(EvidenceKind.EXPERIMENT, "avoided", trials=2, details=details),
        ),
    )


def level_finding() -> Finding:
    details = {
        "region": "RAM",
        "address": PROGRESS,
        "size": 1,
        "order": None,
        "value_subject": "RAM 0x0001",
        "after": 2,
    }
    return Finding(
        END_OF_LEVEL,
        "a level ends when RAM 0x0001 goes up",
        Confidence.HIGH,
        tuple(
            Evidence(EvidenceKind.RECORDING, f"seen {n}", frames=(Frame(n),), details=details)
            for n in (1, 2)
        ),
    )


def notebook(*, setback: bool = True, level: bool = True) -> Notebook:
    book = Notebook(GAME)
    if setback:
        book.record(setback_finding())
    if level:
        book.record(level_finding())
    return book


def steps(
    count: int, write_at: int | None = None, game: Walk | None = None
) -> Callable[[FrameRecord], Iterable[Button] | None]:
    """The lab's player stand-in: Right for ``count`` frames, then it stops; at ``write_at``
    it writes RAM 5 itself, as nothing but a cheat may."""
    given = [0]

    def player(record: FrameRecord) -> Iterable[Button] | None:
        if given[0] >= count:
            return None
        if write_at is not None and given[0] == write_at and game is not None:
            game.write_memory("RAM", 5, b"\x01", source="the test")
        given[0] += 1
        return (RIGHT,)

    return player


def run_far(
    game: Walk,
    start: StateHandle,
    book: Notebook,
    player: Callable[[FrameRecord], Iterable[Button] | None],
    challenge: Challenge = FAR,
    *,
    max_frames: int = 36_000,
) -> tuple[CountedRun, CheatEngine]:
    engine = CheatEngine(game)
    run = play_counted_run(
        game, engine, book, challenge, player, start=start, max_frames=max_frames
    )
    return run, engine


HOLD = Cheat(
    "hold-the-setback-value",
    CheatKind.HOLD,
    "RAM",
    LIVES,
    b"\x03",
    SETBACK,
    "no setback counts: keep RAM 0x0000 (what goes down at a setback) at 3",
).with_result(
    True,
    (Evidence(EvidenceKind.EXPERIMENT, "held, no go ended", trials=1, with_cheats=True),),
)


# --- AC 6: the need, and counted runs ------------------------------------------------------------


@pytest.mark.parametrize("book", [notebook(), notebook(setback=False, level=False), Notebook(GAME)])
def test_ac6_the_need_is_always_met(book: Notebook) -> None:
    assert Finish.FAR.value == "get as far as you can"
    assert needs(FAR, book)[0] == NEED
    assert needs(Challenge("x", Finish.FAR), book)[0] == NEED


def test_ac6_a_run_of_500_inputs_passes_at_its_last_frame_and_is_proved() -> None:
    game, start = walk()
    book = notebook()
    run, engine = run_far(game, start, book, steps(500))
    assert len(run.inputs) == 500  # the level value's rise at frame 100 did not end it
    assert game.ram[PROGRESS] == 2
    assert run.verdict.outcome is Outcome.PASSED
    assert run.verdict.frame == Frame(500)
    assert run.verdict.reason == "got as far as frame 500; every rule held on every frame"
    assert run.record is not None
    assert judge(FAR, book, run.record) == run.verdict
    proved = prove_counted_run(game, engine, book, run)
    assert proved.proof is not None
    assert proved.proof.holds
    assert proved.proven


def test_ac6_it_plays_until_max_frames_and_needs_no_level_end() -> None:
    game, start = walk()
    book = notebook(level=False)
    run, _ = run_far(game, start, book, steps(10_000), max_frames=321)
    assert len(run.inputs) == 321
    assert run.verdict.outcome is Outcome.PASSED
    assert run.verdict.reason == "got as far as frame 321; every rule held on every frame"


def test_ac6_the_setback_value_falling_fails_as_no_lives_lost_does() -> None:
    game, start = walk(fall=200, rise=400)
    book = notebook()
    run, _ = run_far(game, start, book, steps(500))
    assert run.verdict.outcome is Outcome.FAILED
    assert run.verdict.frame == Frame(200)
    assert run.verdict.rule == Rule(RuleKind.NO_LIVES_LOST).describe()
    assert len(run.inputs) == 500
    level_game, level_start = walk(fall=200, rise=400)
    level_run, _ = run_far(level_game, level_start, notebook(), steps(500), LEVEL)
    assert level_run.verdict.outcome is Outcome.FAILED
    assert (run.verdict.frame, run.verdict.rule, run.verdict.reason) == (
        level_run.verdict.frame,
        level_run.verdict.rule,
        level_run.verdict.reason,
    )


def test_ac6_with_the_lives_value_unknown_it_cant_be_judged() -> None:
    game, start = walk()
    run, _ = run_far(game, start, notebook(setback=False), steps(500))
    assert run.verdict.outcome is Outcome.CANT_BE_JUDGED
    assert run.verdict.unmet
    assert all(u.startswith(Rule(RuleKind.NO_LIVES_LOST).describe()) for u in run.verdict.unmet)


def test_ac6_a_player_that_stops_at_once_fails_nothing_was_played() -> None:
    for book in (notebook(), notebook(setback=False)):
        game, start = walk()
        run, _ = run_far(game, start, book, steps(0))
        assert run.inputs == ()
        assert run.verdict.outcome is Outcome.FAILED
        assert run.verdict.reason == "nothing was played"
        assert run.verdict.frame == Frame(0)
        assert run.verdict.rule == "get as far as you can"


def test_ac6_a_run_with_a_memory_write_never_passes() -> None:
    game, start = walk()
    run, _ = run_far(game, start, notebook(), steps(500, write_at=50, game=game))
    assert run.verdict.outcome is Outcome.FAILED
    assert "memory was written" in run.verdict.reason
    assert run.verdict.rule == Rule(RuleKind.NO_CHEATS).describe()


def test_ac6_the_replay_with_a_cheat_on_fails() -> None:
    game, start = walk()
    book = notebook()
    run, engine = run_far(game, start, book, steps(500))
    assert run.passed
    cheated = replay_with_cheat(game, engine, book, run, HOLD)
    assert cheated.verdict.outcome is Outcome.FAILED
    assert "memory was written" in cheated.verdict.reason
    assert cheated.verdict.rule == Rule(RuleKind.NO_CHEATS).describe()
    assert cheated.inputs == run.inputs
    assert not engine.any_on


def test_ac6_a_time_limit_and_no_rewinds_are_judged_as_for_any_challenge() -> None:
    timed = Challenge(
        "far within 300 frames",
        Finish.FAR,
        (Rule(RuleKind.TIME_LIMIT, 300), Rule(RuleKind.NO_REWINDS), Rule(RuleKind.NO_CHEATS)),
    )
    game, start = walk()
    run, _ = run_far(game, start, notebook(), steps(500), timed)
    assert run.verdict.outcome is Outcome.FAILED
    assert run.verdict.rule == Rule(RuleKind.TIME_LIMIT, 300).describe()
    game, start = walk()
    short, _ = run_far(game, start, notebook(), steps(250), timed)
    assert short.verdict.outcome is Outcome.PASSED
    assert short.verdict.reason == "got as far as frame 250; every rule held on every frame"


# --- AC 7: records, the offer and the words shown -----------------------------------------------


def test_ac7_a_far_challenge_goes_to_a_record_and_back_the_same() -> None:
    record = challenge_to_record(FAR)
    assert record["finish"] == "get as far as you can"
    assert challenge_from_record(record) == FAR


def test_ac7_a_far_run_is_kept_and_loaded_the_same(tmp_path: Path) -> None:
    game, start = walk()
    run, _ = run_far(game, start, notebook(), steps(50))
    with GameStore(tmp_path, GAME) as store:
        key = save_counted_run(store, run)
        loaded = load_counted_runs(store)[key]
    assert loaded.challenge == FAR
    assert loaded.verdict == run.verdict
    assert loaded.inputs == run.inputs


def test_ac7_offer_finishes_gives_what_it_gave() -> None:
    assert offer_finishes(Notebook(GAME)) == ()
    assert offer_finishes(notebook(level=False)) == ()
    assert offer_finishes(notebook()) == (Finish.LEVEL,)
    assert Finish.FAR not in offer_finishes(notebook())


def test_ac7_the_words_shown_for_a_kept_far_challenge() -> None:
    assert FINISH_TEXT[Finish.FAR] == "Get as far as you can"
    assert set(FINISH_TEXT) == set(Finish)
