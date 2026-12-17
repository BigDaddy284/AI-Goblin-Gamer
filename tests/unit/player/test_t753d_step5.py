"""T-753d AC 6 to 8: the demonstration's step 5 with a proven setback value and a level's end
builds the run before it plays it: ``find_clean_line``, then the line's inputs played as the
counted run from the starting point, judged by the referee and replayed for proof.

The game is the tests' own ``Course`` (from ``test_t753d_clean_line``); the notebook is made by
hand as steps 2 and 3 would leave it: the setback value RAM 0x0000 proven, the level's end at
RAM 0x0001 seen only with the cheat on. Steps 5 to 7 run on the demonstration's own state.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from ai_goblin_gamer.adapters import StateHandle
from ai_goblin_gamer.challenges import Outcome, needs, play_counted_run, prove_counted_run
from ai_goblin_gamer.challenges.runs import USER_START
from ai_goblin_gamer.cheats import Cheat, CheatEngine, CheatKind
from ai_goblin_gamer.core import Frame
from ai_goblin_gamer.player import demonstration
from ai_goblin_gamer.player.clean_run import CLEAN_BUDGET, CLEAN_STEP, CleanLine, find_clean_line
from ai_goblin_gamer.player.demonstration import (
    CHALLENGE,
    NOW_CHALLENGE,
    NOW_CLEAN_LINE,
    PLAY_CLEAN,
    TITLES,
    DemoSettings,
    DemoStep,
    StepOutcome,
)
from ai_goblin_gamer.player.player import AttemptReport
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    SETBACK,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
)


def _sibling() -> Any:
    """The game of ``test_t753d_clean_line``, loaded from beside this file (the tests are not a
    package)."""
    path = Path(__file__).with_name("test_t753d_clean_line.py")
    spec = importlib.util.spec_from_file_location("t753d_clean_line_game", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_GAME = _sibling()
GAME, LEVEL, MOVES, VALUE, Course = (
    _GAME.GAME,
    _GAME.LEVEL,
    _GAME.MOVES,
    _GAME.VALUE,
    _GAME.Course,
)

RISE = 7 * CLEAN_STEP  # the level value rises at the end of the line's seventh step
HOLD = Cheat(
    "hold-the-setback-value",
    CheatKind.HOLD,
    "RAM",
    VALUE,
    b"\x05",
    SETBACK,
    "no setback counts: keep RAM 0x0000 (what goes down at a setback) at 5",
).with_result(
    True,
    (Evidence(EvidenceKind.EXPERIMENT, "held, no go ended", trials=1, with_cheats=True),),
)


def setback_finding() -> Finding:
    details = {"named": "RAM 0x0000", "region": "RAM", "address": VALUE, "size": 1}
    return Finding(
        SETBACK,
        "RAM 0x0000 goes down at a setback",
        Confidence.CONFIRMED,
        (
            Evidence(EvidenceKind.RECORDING, "it fell", frames=(Frame(300),), details=details),
            Evidence(EvidenceKind.EXPERIMENT, "avoided", trials=2, details=details),
        ),
    )


def level_finding(**changes: Any) -> Finding:
    details = {
        "kind": "progress",
        "region": "RAM",
        "address": LEVEL,
        "size": 1,
        "order": "little",
        "before": 1,
        "after": 2,
        "value_subject": "RAM 0x0001",
    }
    details.update(changes.pop("details", {}))
    evidence = tuple(
        Evidence(
            EvidenceKind.RECORDING,
            f"rise {n}",
            frames=(Frame(n),),
            with_cheats=True,
            details=details,
        )
        for n in (1, 2)
    )
    return Finding(
        END_OF_LEVEL,
        changes.pop("claim", "a level ends when RAM 0x0001 goes up"),
        changes.pop("confidence", Confidence.HIGH),
        evidence,
        imported=changes.pop("imported", False),
    )


def notebook(*, setback: bool = True, level: Finding | bool | None = True) -> Notebook:
    book = Notebook(GAME)
    if setback:
        book.record(setback_finding())
    if level is True:
        book.record(level_finding())
    elif isinstance(level, Finding):
        book.record(level)
    return book


class Told:
    def __init__(self) -> None:
        self.said: list[str] = []
        self.now: list[str] = []
        self.decided: list[str] = []


def state_at_step_5(
    book: Notebook, **game: Any
) -> tuple[demonstration._Run, Any, StateHandle, Told]:
    told = Told()
    course = Course(**{"rise": RISE, **game})
    course.connect()
    course.take_over()  # the test stands in for the user
    start = course.save_state()
    state = demonstration._Run(
        course,
        DemoSettings(far=False),  # T-755b: today's steps, as this test pins them
        told.said.append,
        lambda _book: None,
        told.decided.append,
        None,
        told.now.append,
    )
    state.notebook, state.engine, state.start, state.cheat = book, CheatEngine(course), start, HOLD
    state.steps = [
        DemoStep(n, TITLES[n - 1], StepOutcome.DONE, ("as the test made it",)) for n in (1, 2, 3, 4)
    ]
    course.log.clear()
    return state, course, start, told


def the_line(moves: Any, **game: Any) -> CleanLine:
    """The line the lab finds on the same game with ``moves``, found here again by the test."""
    course = Course(**{"rise": RISE, **game})
    course.connect()
    course.take_over()
    start = course.save_state()
    return find_clean_line(
        course,
        moves,
        {"region": "RAM", "address": VALUE, "size": 1},
        {"region": "RAM", "address": LEVEL, "size": 1, "order": "little"},
        start=start,
    )


# --- AC 6: found ------------------------------------------------------------------------------


def test_ac6_found_the_run_is_built_played_judged_and_proven(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    book = notebook()
    state, course, start, told = state_at_step_5(book)
    _, chosen = demonstration._sign_and_moves(state)
    asked: list[Any] = []

    def spy(*args: Any, **kwargs: Any) -> CleanLine:
        asked.append((args, kwargs))
        return find_clean_line(*args, **kwargs)

    monkeypatch.setattr(demonstration, "find_clean_line", spy)
    assert demonstration._challenge(state) is True
    ((args, kwargs),) = asked
    assert args[0] is course
    assert args[1] == chosen  # step 2's moves
    assert dict(args[2]) == {"named": "RAM 0x0000", "region": "RAM", "address": 0, "size": 1}
    assert dict(args[3])["region"] == "RAM"
    assert dict(args[3])["address"] == LEVEL
    assert kwargs["start"] == start
    assert set(kwargs) == {"start", "progress"}  # the default budget and seed
    line = the_line(chosen)
    assert line.found
    assert len(line.inputs) == RISE
    step = state.steps[-1]
    assert step.number == 5
    assert step.outcome is StepOutcome.DONE
    run = state.run
    assert run is not None
    # the counted run: from the starting point, no look-ahead load, no rewind, the line's inputs
    assert run.start == start.id
    assert run.origin == USER_START
    assert run.start_frame == 0
    assert run.looked_ahead == ()
    assert run.rewinds == ()
    assert run.inputs == line.inputs
    assert run.verdict.outcome is Outcome.PASSED
    assert run.proof is not None
    assert run.proof.holds
    assert run.proven
    assert step.lines == (
        "looked ahead with save states for a line of play with no setback: found one of "
        f"672 frames after trying {line.played:,} frames ({line.backs} step"
        f"{'s' * (line.backs != 1)} taken back)",
        "passed: finish a level at frame 672; every rule held on every frame",
        "replay: 672 inputs replayed from your starting point (save state c0) with no state "
        "loaded and nothing written; the referee gave the same verdict (passed)",
    )
    assert told.decided == [PLAY_CLEAN]
    assert told.now[0] == NOW_CLEAN_LINE
    assert told.now[-1] == NOW_CHALLENGE
    assert NOW_CLEAN_LINE == (
        "step 5 of 7: looking ahead with save states for a line of play with no setback"
    )
    assert told.said[-1] == step.text()
    assert len(course.write_log) == 0  # nothing written, in the search or the run
    assert course.history.clean


def test_ac6_the_level_finding_gains_evidence_without_cheats_and_the_need_is_met() -> None:
    book = notebook()
    state, _, _, _ = state_at_step_5(book)
    before = book.get(END_OF_LEVEL)
    assert before is not None
    assert before.found_with_cheats
    unmet = needs(CHALLENGE, book)[0]
    assert unmet.met is False
    assert "only with cheats on" in unmet.reason
    demonstration._challenge(state)
    after = book.get(END_OF_LEVEL)
    assert after is not None
    assert after.evidence[:2] == before.evidence  # the place still read from the first
    assert len(after.evidence) == 3
    new = after.evidence[-1]
    assert new.kind is EvidenceKind.RECORDING
    assert new.with_cheats is False
    assert new.supports
    assert new.summary == (
        "in the lab's own play with no cheat on, RAM 0x0001 went from 1 to 2 at frame 672"
    )
    assert new.frames == (Frame(672),)
    assert dict(new.details) == {
        "kind": "progress",
        "region": "RAM",
        "address": LEVEL,
        "size": 1,
        "order": "little",
        "before": 1,
        "after": 2,
        "value_subject": "RAM 0x0001",
    }
    assert after.found_with_cheats is False
    assert after.claim == before.claim
    assert after.confidence is Confidence.HIGH
    met = needs(CHALLENGE, book)[0]
    assert met.met is True
    assert met.reason == "the lab has seen a level end: a level ends when RAM 0x0001 goes up"


def test_ac6_steps_6_and_7_done_as_today() -> None:
    book = notebook()
    state, _, _, _ = state_at_step_5(book)
    assert demonstration._challenge(state)
    assert demonstration._verdicts(state)
    assert demonstration._replay(state)
    six, seven = state.steps[5], state.steps[6]
    assert six.outcome is StepOutcome.DONE
    assert six.lines[0] == (
        "verdict: passed: finish a level at frame 672; every rule held on every frame"
    )
    assert six.lines[1].startswith("the same inputs with hold-the-setback-value on: failed: ")
    assert state.cheated is not None
    assert state.cheated.inputs == state.run.inputs  # type: ignore[union-attr]
    assert state.cheated.verdict.outcome is Outcome.FAILED
    assert seven.outcome is StepOutcome.DONE
    assert seven.lines == (
        "672 inputs replayed from your starting point (save state c0) with no state loaded and "
        "nothing written; the referee gave the same verdict (passed)",
    )


def test_ac6_the_counted_run_plays_the_line_with_no_state_loaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    book = notebook()
    state, course, start, _ = state_at_step_5(book)
    seen: dict[str, Any] = {}

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen["loads"] = course.state_loads
        seen["log"] = len(course.log)
        seen["kwargs"] = kwargs
        run = play_counted_run(*args, **kwargs)
        seen["after"] = course.state_loads
        seen["entries"] = course.log[seen["log"] :]
        return run

    monkeypatch.setattr(demonstration, "play_counted_run", spy)
    assert demonstration._challenge(state)
    assert seen["kwargs"]["start"] == start
    assert seen["kwargs"]["max_frames"] == RISE
    assert seen["after"] - seen["loads"] == 1  # the start, and no other state
    assert [e for e in seen["entries"] if e[0] == "load"] == [("load", start.id)]
    assert not [e for e in seen["entries"] if e[0] in ("save", "release")]


# --- AC 6: not found --------------------------------------------------------------------------


def test_ac6_not_found_the_line_word_for_word_and_steps_6_and_7_skipped() -> None:
    book = notebook()
    state, course, _, told = state_at_step_5(book, wall=500)
    assert demonstration._challenge(state) is False
    step = state.steps[-1]
    assert step.outcome is StepOutcome.NOT_DONE
    played = int(step.lines[0].split(" in ")[1].split(" frames")[0].replace(",", ""))
    assert played >= CLEAN_BUDGET
    assert step.lines == (
        f"no line of play to a level's end with no setback was found in {played:,} frames tried "
        "(the longest got to frame 288)",
    )
    assert state.run is None
    finding = book.get(END_OF_LEVEL)
    assert finding is not None
    assert finding.found_with_cheats  # nothing seen without cheats, nothing added
    assert len(finding.evidence) == 2
    assert NOW_CHALLENGE not in told.now
    state.skip_rest(f"step {len(state.steps)} wasn't done")
    assert [s.outcome for s in state.steps[5:]] == [StepOutcome.SKIPPED] * 2
    assert course.frame == 0  # the game back at the starting point


def test_ac6_progress_said_as_what_the_lab_is_doing() -> None:
    book = notebook()
    state, _, _, told = state_at_step_5(book, rise=60 * CLEAN_STEP, hazards={})
    demonstration._challenge(state)
    said = [t for t in told.now if t.startswith(f"{NOW_CLEAN_LINE}: ")]
    assert said == [f"{NOW_CLEAN_LINE}: a line of 4,800 frames so far, 57,600 frames tried"]


# --- AC 7: a line whose counted run does not pass ------------------------------------------------


def test_ac7_a_line_whose_counted_run_fails_is_not_called_a_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The game plays differently the second time: once the counted run begins, the hazard
    at frame 300 costs the setback value whatever is held."""
    book = notebook()
    state, course, _, _ = state_at_step_5(book)

    def harsh(*args: Any, **kwargs: Any) -> Any:
        course.hazards = {300: 0}
        original = course._do_set_buttons

        def never_a(pressed: Any) -> None:
            original(frozenset(b for b in pressed if b.name != "A"))

        course._do_set_buttons = never_a
        try:
            return play_counted_run(*args, **kwargs)
        finally:
            course._do_set_buttons = original

    proven: list[Any] = []

    def prove(*args: Any, **kwargs: Any) -> Any:
        proven.append(args)
        return prove_counted_run(*args, **kwargs)

    monkeypatch.setattr(demonstration, "play_counted_run", harsh)
    monkeypatch.setattr(demonstration, "prove_counted_run", prove)
    assert demonstration._challenge(state) is False
    step = state.steps[-1]
    assert step.outcome is StepOutcome.NOT_DONE
    run = state.run
    assert run is not None
    assert run.verdict.outcome is Outcome.FAILED
    assert not run.passed
    assert not run.proven
    assert run.proof is None
    assert proven == []  # a failed run is not replayed for proof, as an attempt does
    assert step.lines[0].startswith("looked ahead with save states")
    assert step.lines[1:] == ("failed: at frame 300: lives (RAM 0x0000) went down from 5 to 4",)


# --- AC 8: without a proven setback value or a level's end place: attempt as today -------------


def unchanged_paths() -> list[tuple[str, Callable[[], Notebook]]]:
    return [
        ("no setback value", lambda: notebook(setback=False)),
        ("no level's end", lambda: notebook(level=None)),
        ("the level's end imported", lambda: notebook(level=level_finding(imported=True))),
        ("the level's end a guess", lambda: notebook(level=guess())),
        ("no region", lambda: notebook(level=level_finding(details={"region": 7}))),
        ("no address", lambda: notebook(level=level_finding(details={"address": "1"}))),
        ("address a bool", lambda: notebook(level=level_finding(details={"address": True}))),
        ("size not a number", lambda: notebook(level=level_finding(details={"size": "1"}))),
    ]


def guess() -> Finding:
    found = level_finding()
    return Finding(found.subject, found.claim, Confidence.GUESS, found.evidence)


@pytest.mark.parametrize(
    "make", [m for _, m in unchanged_paths()], ids=[n for n, _ in unchanged_paths()]
)
def test_ac8_attempt_runs_exactly_as_today(
    monkeypatch: pytest.MonkeyPatch, make: Callable[[], Notebook]
) -> None:
    book = make()
    state, _, start, told = state_at_step_5(book)
    asked: list[tuple[Any, ...]] = []
    report = AttemptReport((), ("attempt 1 (as the test says): can't be judged: the test's own",))

    def attempt(*args: Any, **kwargs: Any) -> AttemptReport:
        asked.append((args, kwargs))
        return report

    def never(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("find_clean_line was asked")

    monkeypatch.setattr(demonstration, "attempt", attempt)
    monkeypatch.setattr(demonstration, "find_clean_line", never)
    assert demonstration._challenge(state) is False
    ((args, kwargs),) = asked
    assert args[3] is CHALLENGE
    assert kwargs["start"] == start
    assert kwargs["settings"].tries == DemoSettings().tries
    assert kwargs["settings"].max_frames == DemoSettings().attempt_frames
    assert told.now == [NOW_CHALLENGE]
    assert told.decided == [PLAY_CLEAN]
    assert state.steps[-1].lines == report.lines


def test_ac8_no_starting_point_attempt_as_today(monkeypatch: pytest.MonkeyPatch) -> None:
    state, _, _, _ = state_at_step_5(notebook())
    state.start = None
    asked: list[Any] = []

    def attempt(*_args: Any, **kwargs: Any) -> AttemptReport:
        asked.append(kwargs)
        return AttemptReport((), ())

    monkeypatch.setattr(demonstration, "attempt", attempt)
    monkeypatch.setattr(demonstration, "find_clean_line", None)
    demonstration._challenge(state)
    assert asked[0]["start"] is None


def test_ac8_a_level_end_at_medium_seen_only_with_cheats_takes_the_new_path() -> None:
    found = level_finding()
    medium = Finding(found.subject, found.claim, Confidence.MEDIUM, found.evidence)
    state, _, _, _ = state_at_step_5(notebook(level=medium))
    assert demonstration._challenge(state) is True
    assert state.steps[-1].lines[0].startswith("looked ahead with save states")
