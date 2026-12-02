"""Watching counted runs (T-616b): every real frame of a run and of its replay, nothing else.

Played on the test scroller (tests/helpers) by a player that thinks ahead before each move.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable, Sequence
from typing import Any

import pytest
from scroller_game import HEALTH, JUMP, NO_DAMAGE, POS_LO, RIGHT, Scroller, connected, lab_notebook

from ai_goblin_gamer.challenges import (
    CountedRun,
    RunMoment,
    play_counted_run,
    prove_counted_run,
    watching_runs,
)
from ai_goblin_gamer.cheats import CheatEngine
from ai_goblin_gamer.core import Button, InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord
from ai_goblin_gamer.player import Option, think_ahead

MOVES = [Option.hold("run", [RIGHT], 4), Option.hold("jump", [RIGHT, JUMP], 4)]


def forward_unhurt(records: Sequence[FrameRecord]) -> float | None:
    ram = [r.memory["RAM"] for r in records]
    return None if ram[-1][HEALTH] < ram[0][HEALTH] else float(ram[-1][POS_LO])


class Thinker:
    def __init__(self, game: Scroller) -> None:
        self.game = game
        self.queue: list[frozenset[Button]] = []

    def __call__(self, record: FrameRecord) -> Iterable[Button] | None:
        if not self.queue:
            plan = think_ahead(self.game, MOVES, forward_unhurt)
            if plan.choice is None:
                return None
            self.queue = list(plan.choice.steps)
        return self.queue.pop(0)


def run_once(listen: list[RunMoment] | None) -> tuple[Scroller, CountedRun]:
    game = connected()
    book = lab_notebook(game)  # leaves the scroller playing, just after Start
    engine = CheatEngine(game)

    def play() -> CountedRun:
        return play_counted_run(
            game, engine, book, NO_DAMAGE, Thinker(game), start=game.save_state(), max_frames=40
        )

    if listen is None:
        return game, play()
    with watching_runs(listen.append):
        return game, play()


def test_every_real_frame_of_a_run_once_numbered_from_0() -> None:
    told: list[RunMoment] = []
    game, run = run_once(told)
    assert [m.number for m in told] == list(range(len(run.inputs) + 1))
    assert all(m.challenge == NO_DAMAGE and not m.replay for m in told)
    frames = [m.record.frame.number for m in told]
    assert frames == list(range(frames[0], frames[0] + len(run.inputs) + 1))  # no imagined frame
    assert [tuple(sorted(b.name for b in m.record.inputs)) for m in told[1:]] == list(run.inputs)
    replayed: list[RunMoment] = []
    with watching_runs(replayed.append):
        proven = prove_counted_run(game, CheatEngine(game), lab_notebook(connected()), run)
    assert proven.proof is not None
    assert [m.number for m in replayed] == [m.number for m in told]
    assert all(m.replay for m in replayed)
    assert [m.record.memory for m in replayed] == [m.record.memory for m in told]  # the same run


def test_watching_changes_nothing_and_stays_on_its_thread() -> None:
    told: list[RunMoment] = []
    _, watched = run_once(told)
    _, quiet = run_once(None)
    assert len(told) == len(watched.inputs) + 1  # closed: the quiet run told nobody
    assert (watched.inputs, watched.verdict) == (quiet.inputs, quiet.verdict)
    elsewhere: list[RunMoment] = []
    with watching_runs(elsewhere.append):
        thread = threading.Thread(target=lambda: run_once(None))
        thread.start()
        thread.join()
    assert elsewhere == []  # a run on another thread isn't told here
    outer: list[RunMoment] = []
    inner: list[RunMoment] = []
    with watching_runs(outer.append):
        with watching_runs(inner.append):
            run_once(None)
        assert outer == []
        assert inner
    run_once(None)  # closed: nobody told
    assert len(inner) == len(quiet.inputs) + 1


def test_a_listener_error_stops_the_run_and_reaches_the_caller() -> None:
    def broken(_moment: RunMoment) -> None:
        raise RuntimeError("the window fell over")

    game = connected()
    book = lab_notebook(game)
    with watching_runs(broken), pytest.raises(RuntimeError, match="fell over"):
        play_counted_run(game, CheatEngine(game), book, NO_DAMAGE, Thinker(game), max_frames=10)
    assert game.held == frozenset()  # the buttons were let go


ANY: Any = "print"


def test_a_listener_must_be_a_function() -> None:
    with pytest.raises(InvalidValueError), watching_runs(ANY):
        pass
