"""T-751e: a counted run says where it started: power-on, or the user's starting point.

Against the scripted side-scroller of ``tests/helpers/scroller_game.py`` (no game facts). The
test stands in for the user: it brings the game to a moment and hands it over (``take_over``).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest
from hand_over import bring_to_play
from scroller_game import GAME, RIGHT, Scroller, lab_notebook

from ai_goblin_gamer.adapters import StateHandle
from ai_goblin_gamer.challenges import (
    POWER_ON,
    USER_START,
    Challenge,
    CountedRun,
    Finish,
    load_counted_runs,
    play_counted_run,
    prove_counted_run,
    save_counted_run,
    started_from,
)
from ai_goblin_gamer.challenges.runs import GONE, RUNS, _begin
from ai_goblin_gamer.cheats import CheatEngine
from ai_goblin_gamer.core import Button, InvalidValueError, StorageError
from ai_goblin_gamer.observation.recording import FrameRecord
from ai_goblin_gamer.player import demonstration
from ai_goblin_gamer.player.demonstration import DemoSettings, StepOutcome, demonstrate
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.ui.runs_view import details, start_text
from ai_goblin_gamer.understanding import Notebook, hand_over
from practice_adapter import PracticeAdapter

CHALLENGE = Challenge("a level, no cheats", Finish.LEVEL, ())
FRAMES = 40


class Asked(Scroller):
    """The scroller, recording every call the lab makes of the emulator itself."""

    def __init__(self) -> None:
        super().__init__()
        self.asked: list[str] = []
        self.loaded: list[str] = []
        self.powered = 0

    def __getattribute__(self, name: str) -> Any:
        if name.startswith("_do_"):
            object.__getattribute__(self, "asked").append(name)
        return object.__getattribute__(self, name)

    def _do_load_state(self, handle: StateHandle) -> None:
        self.loaded.append(handle.id)
        super()._do_load_state(handle)

    def _do_power_on(self) -> None:
        self.powered += 1
        super()._do_power_on()


def right_for(frames: int) -> Any:
    """The lab's stand-in player: Right for ``frames`` frames, then stop."""
    count = [0]

    def player(_record: FrameRecord) -> Iterable[Button] | None:
        count[0] += 1
        return [RIGHT] if count[0] <= frames else None

    return player


def game_and_book() -> tuple[Asked, Notebook, CheatEngine]:
    game = Asked()
    game.connect()
    book = lab_notebook(game)  # powers on and learns the controls: nothing written
    return game, book, CheatEngine(game)


def handed_over() -> tuple[Asked, Notebook, CheatEngine, StateHandle]:
    """The user hands the game over a few frames into play; the lab saves that moment."""
    game, book, engine = game_and_book()
    game.advance_frames(5)
    game.take_over()
    return game, book, engine, game.save_state()


def run_from(
    game: Asked, book: Notebook, engine: CheatEngine, start: StateHandle | None
) -> CountedRun:
    return play_counted_run(game, engine, book, CHALLENGE, right_for(FRAMES), start=start)


# --- AC 1: the origin, and its words ----------------------------------------------------------


def test_ac1_a_run_from_a_state_saved_after_the_hand_over_is_from_the_users_starting_point() -> (
    None
):
    game, book, engine, start = handed_over()
    run = run_from(game, book, engine, start)
    assert run.start == start.id
    assert run.origin == USER_START == "the user's starting point"
    assert started_from(run) == f"your starting point (save state {start.id})"
    assert game.loaded[-1] == start.id
    assert game.powered == 1  # only lab_notebook's, before the hand-over


def test_ac1_a_run_from_a_power_on_says_power_on() -> None:
    game, book, engine = game_and_book()
    run = run_from(game, book, engine, None)
    assert run.start == POWER_ON
    assert run.origin == POWER_ON
    assert started_from(run) == "power-on"


def test_ac1_a_state_saved_after_a_power_on_is_from_power_on() -> None:
    game, book, engine = game_and_book()
    game.power_on()
    start = game.save_state()
    run = run_from(game, book, engine, start)
    assert run.origin == POWER_ON
    assert started_from(run) == f"save state {start.id}"


def test_ac1_a_run_of_unknown_origin_words_its_save_state() -> None:
    game, book, engine, start = handed_over()
    run = CountedRun(CHALLENGE, start.id, 5, (), run_from(game, book, engine, start).verdict)
    assert run.origin == ""
    assert started_from(run) == f"save state {start.id}"


def test_ac1_a_run_read_back_from_storage_keeps_its_origin(tmp_path: Path) -> None:
    game, book, engine, start = handed_over()
    ours = run_from(game, book, engine, start)
    with GameStore(tmp_path, GAME) as store:
        key = save_counted_run(store, ours)
        assert store.get(RUNS, key)["origin"] == USER_START  # type: ignore[index]
        back = load_counted_runs(store)[key]
        assert back.origin == USER_START
        assert started_from(back) == f"your starting point (save state {start.id})"


def test_ac1_a_power_on_run_read_back_keeps_its_origin(tmp_path: Path) -> None:
    game, book, engine = game_and_book()
    run = run_from(game, book, engine, None)
    with GameStore(tmp_path, GAME) as store:
        key = save_counted_run(store, run)
        assert load_counted_runs(store)[key].origin == POWER_ON


def test_ac1_a_run_kept_before_t751e_reads_no_origin(tmp_path: Path) -> None:
    game, book, engine, start = handed_over()
    run = run_from(game, book, engine, start)
    with GameStore(tmp_path, GAME) as store:
        key = save_counted_run(store, run)
        record = dict(store.get(RUNS, key))  # type: ignore[arg-type]
        del record["origin"]  # as a run kept before T-751e was
        store.put(RUNS, key, record)
        back = load_counted_runs(store)[key]
        assert back.origin == ""
        assert started_from(back) == f"save state {start.id}"


@pytest.mark.parametrize("damaged", ["somewhere", 3, None, "unknown"])
def test_ac1_a_damaged_origin_is_refused(tmp_path: Path, damaged: object) -> None:
    game, book, engine, start = handed_over()
    run = run_from(game, book, engine, start)
    with GameStore(tmp_path, GAME) as store:
        key = save_counted_run(store, run)
        record = dict(store.get(RUNS, key))  # type: ignore[arg-type]
        record["origin"] = damaged
        store.put(RUNS, key, record)
        with pytest.raises(StorageError, match="origin"):
            load_counted_runs(store)


# --- AC 2: the replay's reason, the Runs list and a run's details ------------------------------


def test_ac2_the_replay_reason_and_the_runs_words_say_your_starting_point() -> None:
    game, book, engine, start = handed_over()
    run = run_from(game, book, engine, start)
    words = f"your starting point (save state {start.id})"
    proven = prove_counted_run(game, engine, book, run)
    assert proven.proof is not None
    assert proven.proof.holds
    assert proven.proof.reason.startswith(f"{FRAMES} inputs replayed from {words} with no state")
    assert start_text(run) == words  # the Runs list's Start column
    assert f"Started from {words} at frame {run.start_frame}; {FRAMES} frames of inputs" in (
        details(run)
    )


def test_ac2_a_power_on_runs_words_are_unchanged() -> None:
    game, book, engine = game_and_book()
    run = run_from(game, book, engine, None)
    proven = prove_counted_run(game, engine, book, run)
    assert proven.proof is not None
    assert "replayed from power-on with no state" in proven.proof.reason
    assert start_text(run) == "power-on"


# --- AC 3: a start that is gone ----------------------------------------------------------


def test_ac3_a_replay_whose_start_is_gone_says_so_and_asks_nothing_of_the_game() -> None:
    game, book, engine, start = handed_over()
    run = run_from(game, book, engine, start)
    other = Asked()  # another connection (EmuHawk closed and opened again): the state is gone
    other.connect()
    other.asked.clear()
    with pytest.raises(InvalidValueError) as raised:
        prove_counted_run(other, CheatEngine(other), book, run)
    assert str(raised.value) == GONE
    assert GONE == (
        "this run started from a starting point that is gone (it lasts while EmuHawk stays "
        "connected): it can't be replayed now"
    )
    assert other.asked == []
    assert other.loaded == []
    assert other.powered == 0


def test_ac3_a_released_start_is_gone_too() -> None:
    game, book, engine, start = handed_over()
    run = run_from(game, book, engine, start)
    game.release_state(start)
    game.asked.clear()
    with pytest.raises(InvalidValueError, match="a starting point that is gone"):
        prove_counted_run(game, engine, book, run)
    assert game.asked == []


def test_ac3_a_power_on_run_is_never_gone() -> None:
    game, book, engine = game_and_book()
    run = run_from(game, book, engine, None)
    other = Asked()
    other.connect()
    proven = prove_counted_run(other, CheatEngine(other), lab_notebook(other), run)
    assert proven.proof is not None
    assert proven.proof.holds


# --- AC 5: the referee is untouched ---------------------------------------------------------


REFUSED = (
    "that save state isn't a clean start "
    "(not from power-on or the user's starting point, or written to on the way)"
)


def test_ac5_a_state_written_to_after_the_hand_over_is_still_refused() -> None:
    game, book, engine, _start = handed_over()
    game.write_memory("RAM", 9, b"\x01", source="test")
    dirty = game.save_state()
    with pytest.raises(InvalidValueError) as raised:
        _begin(game, dirty)
    assert str(raised.value) == REFUSED
    with pytest.raises(InvalidValueError) as again:
        run_from(game, book, engine, dirty)
    assert str(again.value) == REFUSED


def test_ac5_a_state_saved_before_any_start_is_still_refused() -> None:
    game = Asked()
    game.connect()  # neither a power-on nor a hand-over: its past is unknown
    unknown = game.save_state()
    with pytest.raises(InvalidValueError) as raised:
        _begin(game, unknown)
    assert str(raised.value) == REFUSED


# --- check round 1 (AC 4, C11): the real demonstration's starting point, and a dirty start ------

SHORT = DemoSettings(
    explore_frames=60,
    limit_frames=20,
    reach_frames=60,
    attempt_frames=60,
    tries=1,
    practise_frames=200,
    reach_most=60,
    setback_rounds=(1_000,),
)


def test_ac4_the_real_demonstration_gives_the_starting_point_step_2_saved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    game = PracticeAdapter(7)
    bring_to_play(game)  # the test stands in for the user (T-751b's helper)
    found: list[bool] = []  # step 2 has looked at the handed-over game
    saved: list[StateHandle] = []  # the states saved after that, in order
    look, save = hand_over, game.save_state  # what step 2 calls, from where it is made

    def looking(adapter: Any) -> Any:
        try:
            return look(adapter)
        finally:
            found.append(True)

    def saving() -> StateHandle:
        handle = save()
        if found:
            saved.append(handle)
        return handle

    monkeypatch.setattr(demonstration, "hand_over", looking)
    monkeypatch.setattr(game, "save_state", saving)
    result = demonstrate(game, settings=SHORT)
    assert result.steps[1].outcome is StepOutcome.DONE
    assert result.start is not None
    assert result.start == saved[0]  # step 2's: the first state saved once the game was handed over
    assert game.state_history(result.start).origin == USER_START
    assert game.state_history(result.start).clean_start


class Frozen(Scroller):
    """The scroller with nothing ever moving: the lab can't steer it, so step 2 saves no
    starting point."""

    def _do_advance_frames(self, count: int) -> None:
        self.frame += count


def test_ac4_a_demonstration_that_saved_no_starting_point_gives_none() -> None:
    game = Frozen()
    game.connect()
    result = demonstrate(game, settings=SHORT)
    assert result.steps[1].outcome is StepOutcome.NOT_DONE
    assert result.start is None
    assert game.handed_over


def test_c11_a_replay_from_a_known_state_that_isnt_a_clean_start_says_so() -> None:
    game, book, engine, start = handed_over()
    run = run_from(game, book, engine, start)
    game.write_memory("RAM", 9, b"\x01", source="test")
    dirty = game.save_state()
    crafted = dataclasses.replace(run, start=dirty.id)  # a damaged or crafted kept run
    replayed = prove_counted_run(game, engine, book, crafted)
    assert not replayed.proven
    assert replayed.proof is not None
    assert replayed.proof.reason == f"can't start the replay the same way: {REFUSED}"
    assert replayed.proof.verdict is None
