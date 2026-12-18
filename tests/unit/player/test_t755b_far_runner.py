"""T-755b: the seven steps no longer need a level's end. With ``DemoSettings.far`` (the default)
step 3 makes and tests the cheat and plays nothing more; step 5 looks ahead for the longest line
of play with no setback in ``far_frames`` frames, plays it as the counted run "get as far as you
can without losing a life, no cheats" and proves it by replay. With ``far`` False every step is
as before (the existing runner tests, given ``far=False``).

The games are the tests' own: T-751b's ``Goes`` and T-753b's ``Scenes`` (from ``hand_over`` and
``test_t753b_step3``) for whole runs and step 3, T-753d's ``Course`` (from
``test_t753d_clean_line``, through ``test_t753d_step5``'s helpers) for step 5. Nothing in them is
any real game's.
"""

from __future__ import annotations

import dataclasses
import importlib.util
from pathlib import Path
from typing import Any

import pytest
from hand_over import MOVES, SIGN, Goes, bring_to_play

from ai_goblin_gamer.adapters import StateHandle
from ai_goblin_gamer.challenges import Finish, Outcome, RuleKind, lives_place
from ai_goblin_gamer.challenges.runs import USER_START
from ai_goblin_gamer.cheats import Cheat, CheatEngine, CheatKind, CheatStatus
from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.player import demonstration, reaching
from ai_goblin_gamer.player.clean_run import CLEAN_STEP, CleanLine, find_clean_line
from ai_goblin_gamer.player.demonstration import (
    CHALLENGE,
    CHALLENGE_FAR,
    FAR_TITLES,
    NO_FAR_VALUE,
    NOW_CHALLENGE,
    NOW_CLEAN_LINE,
    NOW_SCOUTING,
    PLAY_CLEAN,
    TITLES,
    DemoSettings,
    DemoStep,
    StepOutcome,
    demonstrate,
    far_line,
    no_far_line,
    run_plan,
    titles,
)
from ai_goblin_gamer.player.reaching import Reach, ReachOutcome, reach_further
from ai_goblin_gamer.ui.session_view import rule_lines, step_label, stopped_label
from ai_goblin_gamer.understanding import (
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    Role,
    setback_place,
)


def _sibling(name: str) -> Any:
    """A test module beside this file, loaded by path (the tests are not a package)."""
    path = Path(__file__).with_name(name)
    spec = importlib.util.spec_from_file_location(f"t755b_{path.stem}", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STEP3 = _sibling("test_t753b_step3.py")  # Scenes, SETTINGS, the cheat's lines
STEP5 = _sibling("test_t753d_step5.py")  # Course, the notebook made by hand, HOLD
SMALL = 20_000  # step 5's budget in the whole runs here (the lab's is 600,000)
SETTINGS = dataclasses.replace(STEP3.SETTINGS, far=True, far_frames=SMALL)
TESTED = "made and tested the cheat; nothing more was asked"


def whole(game: Goes, settings: DemoSettings = SETTINGS, **told: Any) -> Any:
    bring_to_play(game)  # the test stands in for the user
    return demonstrate(game, settings=settings, **told)


def lines_of(step: DemoStep) -> list[str]:
    return list(step.lines)


class Refused:
    """Functions that must not be asked: each raises, and is listed in ``asked``."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *where: tuple[Any, str]) -> None:
        self.asked: list[str] = []
        for module, name in where:
            monkeypatch.setattr(module, name, self._refuse(name))

    def _refuse(self, name: str) -> Any:
        def refused(*_a: Any, **_k: Any) -> Any:
            self.asked.append(name)
            raise AssertionError(f"{name} was asked")

        return refused


# --- build plan step 2: the settings and the challenge -------------------------------------------


def test_step2_far_is_the_default_with_600_000_frames() -> None:
    plan = DemoSettings()
    assert plan.far is True
    assert plan.far_frames == 600_000
    assert DemoSettings(far=False).far is False
    assert DemoSettings(far_frames=CLEAN_STEP).far_frames == CLEAN_STEP


@pytest.mark.parametrize(
    "bad", [CLEAN_STEP - 1, 0, -1, True, False, 1.5, 600_000.0, "600000", None]
)
def test_step2_far_frames_is_checked(bad: Any) -> None:
    with pytest.raises(InvalidValueError, match="far_frames must be a whole number of at least 96"):
        DemoSettings(far_frames=bad)


@pytest.mark.parametrize("bad", [1, 0, "yes", None, 1.0])
def test_step2_far_is_true_or_false(bad: Any) -> None:
    with pytest.raises(InvalidValueError, match="far must be True or False"):
        DemoSettings(far=bad)


def test_step2_the_challenge() -> None:
    assert CHALLENGE_FAR.name == "get as far as you can without losing a life, no cheats"
    assert CHALLENGE_FAR.finish is Finish.FAR
    assert [r.kind for r in CHALLENGE_FAR.rules] == [RuleKind.NO_LIVES_LOST, RuleKind.NO_CHEATS]
    assert CHALLENGE.finish is Finish.LEVEL  # the old one is kept, for far=False


# --- build plan step 3: the titles ---------------------------------------------------------------


def test_step3_the_titles() -> None:
    assert (
        TITLES[0],
        TITLES[1],
        "Make an infinite-lives cheat and test it",
        TITLES[3],
        'Run the challenge "get as far as you can without losing a life, no cheats" from a '
        "clean start",
        TITLES[5],
        TITLES[6],
    ) == FAR_TITLES
    assert titles(DemoSettings()) == FAR_TITLES
    assert titles(DemoSettings(far=False)) == TITLES
    assert TITLES[2] == (
        "Make an infinite-lives cheat, test it, and reach somewhere new with it"
    )  # as before


def test_step3_a_whole_run_says_the_far_titles_and_without_far_the_old_ones() -> None:
    far = whole(STEP3.Scenes(hazard=64))
    assert tuple(s.title for s in far.steps) == FAR_TITLES
    old = whole(STEP3.Scenes(hazard=64), dataclasses.replace(SETTINGS, far=False))
    assert tuple(s.title for s in old.steps) == TITLES


# --- build plan step 4: step 3 makes and tests the cheat, nothing more ---------------------------


def handed(game: Goes) -> StateHandle:
    bring_to_play(game)
    return game.save_state()


def test_step4_scout_false_returns_once_the_cheat_is_tested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    game = STEP3.Logged()
    start = handed(game)
    book = STEP3.setback_book(game)
    refused = Refused(
        monkeypatch,
        (reaching, "find_level_end"),
        (reaching, "_learn"),
        (reaching, "_play_with"),
        (reaching, "practise"),
        (reaching, "Recorder"),
        (reaching, "search_lives"),  # the no-setback cheat works: the lives search is not run
    )
    tested: list[int] = []
    real = getattr(reaching, "test_setback_hold")  # noqa: B009 - not exported

    def spied(*args: Any, **kwargs: Any) -> Any:
        result = real(*args, **kwargs)
        tested.append(len(game.requests))
        return result

    monkeypatch.setattr(reaching, "test_setback_hold", spied)
    engine = CheatEngine(game)
    game.requests.clear()
    reach = reach_further(
        game, engine, book, opposed=SIGN, moves=MOVES, start=start, scout=False, frames=60
    )
    assert refused.asked == []
    assert reach.outcome is ReachOutcome.TESTED
    assert reach.outcome.value == TESTED
    assert reach.line == TESTED
    assert reach.cheat is not None
    assert reach.cheat.status is CheatStatus.WORKS
    assert reach.setback is not None
    assert reach.setbacks == (reach.setback,)
    assert reach.setback.cheat == reach.cheat
    assert reach.lives == ()
    assert reach.level is None
    assert reach.recordings == ()
    assert reach.practice is None
    assert reach.frames == 0
    # nothing was asked of the emulator after the cheat's test
    assert tested == [len(game.requests)]
    assert not engine.any_on


def test_step4_scout_true_is_as_before(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default plays on: the unbroken play is asked (T-753b's path)."""
    game = STEP3.Scenes(hazard=64)
    start = handed(game)
    book = STEP3.setback_book(game)
    asked: list[int] = []
    real = getattr(reaching, "find_level_end")  # noqa: B009 - not exported

    def spied(*args: Any, **kwargs: Any) -> Any:
        asked.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(reaching, "find_level_end", spied)
    reach = reach_further(
        game, CheatEngine(game), book, opposed=SIGN, moves=MOVES, start=start, level_frames=8_000
    )
    assert asked == [1]
    assert reach.outcome is ReachOutcome.REACHED_NEW


def test_step4_a_reach_the_cheats_making_gives_is_returned_as_before() -> None:
    """No proven value and nothing named lives: the lives search finds none; ``NO_CHEAT`` as
    before, with or without ``scout``."""
    game = Goes()
    start = handed(game)
    book = Notebook(game.game_id())
    first = reach_further(
        game, CheatEngine(game), book, opposed=SIGN, moves=MOVES, start=start, scout=False
    )
    second = reach_further(game, CheatEngine(game), book, opposed=SIGN, moves=MOVES, start=start)
    assert first == second
    assert first.outcome is ReachOutcome.NO_CHEAT
    assert first.cheat is None


@pytest.mark.parametrize("bad", [0, 1, None, "no", 0.0])
def test_step4_scout_is_checked_before_anything_is_played(bad: Any) -> None:
    game = STEP3.Logged()
    start = handed(game)
    book = STEP3.setback_book(game)
    game.requests.clear()
    with pytest.raises(InvalidValueError, match="scout must be True or False"):
        reach_further(
            game, CheatEngine(game), book, opposed=SIGN, moves=MOVES, start=start, scout=bad
        )
    assert [r for r in game.requests if r[0] in ("advance", "write", "save", "load")] == []


def test_step4_step_3_with_far_its_lines_and_nothing_more(monkeypatch: pytest.MonkeyPatch) -> None:
    refused = Refused(
        monkeypatch,
        (demonstration, "practise"),
        (reaching, "find_level_end"),
        (reaching, "_learn"),
        (reaching, "_play_with"),
        (demonstration, "recheck_further"),
        (demonstration, "rejudge_end_of_level"),
    )
    asked: list[dict[str, Any]] = []
    real = getattr(demonstration, "reach_further")  # noqa: B009 - not exported

    def spied(*args: Any, **kwargs: Any) -> Any:
        asked.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(demonstration, "reach_further", spied)
    told: list[str] = []
    result = whole(STEP3.Scenes(hazard=64), now=told.append)
    assert refused.asked == []
    ((kwargs,),) = [asked]
    assert kwargs["scout"] is False
    three = result.steps[2]
    assert three.title == "Make an infinite-lives cheat and test it"
    assert three.outcome is StepOutcome.DONE
    assert lines_of(three) == [STEP3.CHEAT, STEP3.WORKS]  # the cheat lines, nothing else
    assert result.cheat is not None
    assert result.cheat.status is CheatStatus.WORKS
    assert NOW_SCOUTING in told
    assert not any(t.startswith("step 3 of 7: practising") for t in told)
    assert not any(t.startswith("step 3 of 7: one unbroken play") for t in told)


# --- build plan step 5: step 3 not done ----------------------------------------------------------

FAILED_CHEAT = Cheat(
    "infinite-lives", CheatKind.HOLD, "RAM", 3, b"\x03", "lives", "keep RAM 0x0003 at 3"
).with_result(
    False, (Evidence(EvidenceKind.EXPERIMENT, "the go still ended", trials=1, supports=False),)
)


def test_step5_step_3_not_done_but_a_value_proven_steps_4_to_7_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cheat made does not work: step 3 is not done; the value is proven and there is a
    starting point, so steps 4 to 7 run. Step 6 is as today with the cheat made: a cheat not
    shown to work is refused, so step 6 is not done; the run was proved, so step 7 still runs
    (plan change 2)."""
    monkeypatch.setattr(
        demonstration,
        "reach_further",
        lambda *_a, **_k: Reach(ReachOutcome.CHEAT_FAILED, FAILED_CHEAT),
    )
    result = whole(STEP3.Scenes(hazard=64))
    outcomes = [s.outcome for s in result.steps]
    assert outcomes[2] is StepOutcome.NOT_DONE
    assert lines_of(result.steps[2]) == [
        "the infinite-lives cheat didn't hold",
        "cheat: keep RAM 0x0003 at 3 (failed)",
    ]
    assert outcomes[3:5] == [StepOutcome.DONE, StepOutcome.DONE]
    assert result.run is not None
    assert result.run.proven
    assert outcomes[5] is StepOutcome.NOT_DONE
    assert lines_of(result.steps[5]) == [
        "stopped: cheat 'infinite-lives' is failed; only a cheat shown to work is used"
    ]
    assert outcomes[6] is StepOutcome.DONE
    assert result.steps[6].lines == (result.run.proof.reason,)
    assert not result.complete  # steps 3 and 6 were not done


def test_step5_and_7_no_cheat_made_step_6_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        demonstration, "reach_further", lambda *_a, **_k: Reach(ReachOutcome.NO_CHEAT, None)
    )
    result = whole(STEP3.Scenes(hazard=64))
    outcomes = [s.outcome for s in result.steps]
    assert outcomes[2] is StepOutcome.NOT_DONE
    assert lines_of(result.steps[2]) == ["no infinite-lives cheat: lives isn't named"]
    assert outcomes[3:5] == [StepOutcome.DONE, StepOutcome.DONE]  # the run, played and proved
    assert result.run is not None
    assert result.run.proven
    assert result.cheat is None
    assert outcomes[5] is StepOutcome.NOT_DONE
    assert lines_of(result.steps[5]) == ["no cheat was made to show the refusal with"]
    assert result.cheated is None
    assert outcomes[6] is StepOutcome.DONE  # the run was proved: step 7 still runs
    assert result.steps[6].lines == (result.run.proof.reason,)


def test_step5_step_3_not_done_and_no_value_the_rest_is_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Step 2 is done on the proven value; from step 3 on the notebook is taken to hold no
    value the referee reads for "no lives lost": step 3 not done skips the rest, as today."""
    after: list[bool] = []
    real = getattr(demonstration, "lives_place")  # noqa: B009 - not exported

    def gone(book: Notebook) -> Any:
        return None if after else real(book)

    def failed(*_a: Any, **_k: Any) -> Reach:
        after.append(True)
        return Reach(ReachOutcome.CHEAT_FAILED, FAILED_CHEAT)

    monkeypatch.setattr(demonstration, "lives_place", gone)
    monkeypatch.setattr(demonstration, "reach_further", failed)
    result = whole(STEP3.Scenes(hazard=64))
    outcomes = [s.outcome for s in result.steps]
    assert outcomes[:3] == [StepOutcome.DONE, StepOutcome.DONE, StepOutcome.NOT_DONE]
    assert outcomes[3:] == [StepOutcome.SKIPPED] * 4
    assert all(lines_of(s) == ["step 3 wasn't done"] for s in result.steps[3:])
    assert result.run is None


def test_step5_step_3_not_done_and_no_start_the_rest_is_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failed_and_no_start(*_a: Any, **_k: Any) -> Reach:
        return Reach(ReachOutcome.CHEAT_FAILED, FAILED_CHEAT)

    real = demonstration._reach

    def reach_then_lose_start(state: Any) -> bool:
        done = real(state)
        state.start = None
        return done

    monkeypatch.setattr(demonstration, "reach_further", failed_and_no_start)
    monkeypatch.setattr(demonstration, "_reach", reach_then_lose_start)
    result = whole(STEP3.Scenes(hazard=64))
    assert [s.outcome for s in result.steps[3:]] == [StepOutcome.SKIPPED] * 4


def test_step5_without_far_step_3_not_done_skips_the_rest_as_today(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        demonstration,
        "reach_further",
        lambda *_a, **_k: Reach(ReachOutcome.CHEAT_FAILED, FAILED_CHEAT),
    )
    result = whole(STEP3.Scenes(hazard=64), dataclasses.replace(SETTINGS, far=False))
    assert result.steps[2].outcome is StepOutcome.NOT_DONE
    assert [s.outcome for s in result.steps[3:]] == [StepOutcome.SKIPPED] * 4


# --- build plan step 6: step 5 -------------------------------------------------------------------


def at_step_5(book: Notebook, settings: DemoSettings | None = None, **game: Any) -> Any:
    """T-753d's state at step 5, with ``far`` settings."""
    state, course, start, told = STEP5.state_at_step_5(book, **game)
    state.settings = settings or DemoSettings(far_frames=SMALL)
    state.steps = [
        DemoStep(n, FAR_TITLES[n - 1], StepOutcome.DONE, ("as the test made it",))
        for n in (1, 2, 3, 4)
    ]
    return state, course, start, told


def no_old_attempts(monkeypatch: pytest.MonkeyPatch) -> Refused:
    return Refused(monkeypatch, (demonstration, "attempt"), (demonstration, "_clean_run"))


def test_step6_no_setback_value(monkeypatch: pytest.MonkeyPatch) -> None:
    refused = no_old_attempts(monkeypatch)
    searched = Refused(monkeypatch, (demonstration, "find_clean_line"))
    state, course, _, told = at_step_5(STEP5.notebook(setback=False))
    assert demonstration._challenge(state) is False
    step = state.steps[-1]
    assert step.number == 5
    assert step.outcome is StepOutcome.NOT_DONE
    assert step.lines == (
        "no value is known to go down when a life is lost, so a run with no life lost can't "
        "be built or judged",
    )
    assert step.lines == (NO_FAR_VALUE,)
    assert refused.asked == []
    assert searched.asked == []
    assert state.run is None
    assert course.log == []  # nothing played
    assert told.decided == [PLAY_CLEAN]


def test_step6_no_starting_point(monkeypatch: pytest.MonkeyPatch) -> None:
    refused = no_old_attempts(monkeypatch)
    state, course, _, _ = at_step_5(STEP5.notebook())
    state.start = None
    assert demonstration._challenge(state) is False
    assert state.steps[-1].lines == (NO_FAR_VALUE,)
    assert refused.asked == []
    assert course.log == []


def test_step6_no_line_found(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every step lowers the setback value (a wall before the first step's end)."""
    refused = no_old_attempts(monkeypatch)
    played = Refused(monkeypatch, (demonstration, "play_counted_run"))
    state, _, _, told = at_step_5(STEP5.notebook(), DemoSettings(far_frames=5_000), wall=50)
    assert demonstration._challenge(state) is False
    step = state.steps[-1]
    assert step.outcome is StepOutcome.NOT_DONE
    played_frames = int(step.lines[0].split(" in ")[1].split(" frames")[0].replace(",", ""))
    assert played_frames >= 5_000
    assert step.lines == (
        f"no line of play with no setback was found in {played_frames:,} frames tried",
    )
    assert refused.asked == []
    assert played.asked == []
    assert state.run is None
    assert told.now == [NOW_CLEAN_LINE]


def test_step6_found_played_and_proved(monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: PLR0915
    refused = no_old_attempts(monkeypatch)
    book = STEP5.notebook(level=False)  # no level's end is needed
    state, course, start, told = at_step_5(book)
    _, chosen = demonstration._sign_and_moves(state)
    asked: list[tuple[Any, ...]] = []

    def spy(*args: Any, **kwargs: Any) -> CleanLine:
        asked.append((args, kwargs))
        return find_clean_line(*args, **kwargs)

    runs: list[dict[str, Any]] = []
    real_run = getattr(demonstration, "play_counted_run")  # noqa: B009 - not exported

    def run_spy(*args: Any, **kwargs: Any) -> Any:
        runs.append({"challenge": args[3], "loads": course.state_loads, **kwargs})
        return real_run(*args, **kwargs)

    monkeypatch.setattr(demonstration, "find_clean_line", spy)
    monkeypatch.setattr(demonstration, "play_counted_run", run_spy)
    assert demonstration._challenge(state) is True
    ((args, kwargs),) = asked
    assert args[0] is course
    assert args[1] == chosen
    assert dict(args[2]) == {"named": "RAM 0x0000", "region": "RAM", "address": 0, "size": 1}
    assert args[3] is None  # no level value
    assert kwargs["start"] == start
    assert kwargs["budget"] == SMALL
    # T-756b: was assert set(kwargs) == {"start", "budget", "progress"}  # the default seed
    assert set(kwargs) == {"start", "budget", "ground", "progress"}  # the default seed
    assert kwargs["ground"] is True  # T-756b: the far line gains ground
    kwargs["progress"]("a line of 4,800 frames so far, 9,000 frames tried")
    assert told.now[-1] == (f"{NOW_CLEAN_LINE}: a line of 4,800 frames so far, 9,000 frames tried")
    again = STEP5.Course(rise=STEP5.RISE)
    again.connect()
    again.take_over()
    line = find_clean_line(
        again,
        chosen,
        {"region": "RAM", "address": 0, "size": 1},
        None,
        start=again.save_state(),
        budget=SMALL,
        ground=True,  # T-756b: as the runner asks (was without ground)
    )
    assert line.found
    run = state.run
    assert run is not None
    ((given,),) = [runs]
    assert given["challenge"] == CHALLENGE_FAR
    assert given["start"] == start
    assert given["max_frames"] == len(line.inputs)
    assert run.challenge == CHALLENGE_FAR
    assert run.start == start.id
    assert run.origin == USER_START
    assert run.looked_ahead == ()
    assert run.rewinds == ()
    assert run.inputs == line.inputs
    assert run.verdict.outcome is Outcome.PASSED
    assert run.proven
    frames = len(line.inputs)
    step = state.steps[-1]
    assert step.outcome is StepOutcome.DONE
    assert step.title == FAR_TITLES[4]
    assert step.lines == (
        far_line(line),
        f"passed: got as far as frame {frames}; every rule held on every frame",
        f"replay: {frames} inputs replayed from your starting point (save state c0) with no "
        "state loaded and nothing written; the referee gave the same verdict (passed)",
    )
    assert step.lines[0].startswith(
        "looked ahead with save states for a line of play with no setback: the longest is "
        f"{frames:,} frames ("
    )
    assert refused.asked == []
    assert told.decided == [PLAY_CLEAN]
    assert told.now[0] == NOW_CLEAN_LINE
    assert NOW_CHALLENGE in told.now
    assert len(course.write_log) == 0
    assert course.history.clean
    # steps 6 and 7 as today
    assert demonstration._verdicts(state)
    assert demonstration._replay(state)
    assert state.steps[5].lines[0] == (
        f"verdict: passed: got as far as frame {frames}; every rule held on every frame"
    )
    assert state.cheated is not None
    assert state.cheated.verdict.outcome is Outcome.FAILED
    assert state.steps[6].outcome is StepOutcome.DONE


def test_step6_a_run_played_but_not_proved_is_not_done(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(demonstration, "prove_counted_run", lambda *a, **_k: a[3])
    state, _, _, _ = at_step_5(STEP5.notebook(level=False))
    assert demonstration._challenge(state) is False
    step = state.steps[-1]
    assert step.outcome is StepOutcome.NOT_DONE
    assert state.run is not None
    assert state.run.passed
    assert not state.run.proven
    assert len(step.lines) == 2  # no replay line: never replayed


def test_step6_a_run_that_fails_is_not_done_and_not_replayed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_line(*_a: Any, **_k: Any) -> CleanLine:
        # a "line" that lowers the value: past the hazard at frame 300 with A never held
        return CleanLine(True, (("Right",),) * 400, 400, 0, 400, 0, 0)

    proved = Refused(monkeypatch, (demonstration, "prove_counted_run"))
    monkeypatch.setattr(demonstration, "find_clean_line", failing_line)
    state, _, _, _ = at_step_5(STEP5.notebook(level=False))
    assert demonstration._challenge(state) is False
    step = state.steps[-1]
    assert step.outcome is StepOutcome.NOT_DONE
    assert state.run is not None
    assert state.run.verdict.outcome is Outcome.FAILED
    assert len(step.lines) == 2
    assert step.lines[1].startswith("failed: ")
    assert proved.asked == []


@pytest.mark.parametrize(
    ("frames", "played", "backs", "words"),
    [
        (
            30_816,
            601_344,
            10,
            "the longest is 30,816 frames (8 min 33 s of play) after trying 601,344 frames "
            "(10 steps taken back)",
        ),
        (
            960,
            600_000,
            1,
            "the longest is 960 frames (0 min 16 s of play) after trying 600,000 frames "
            "(1 step taken back)",
        ),
        (
            3_659,
            7_000,
            0,
            "the longest is 3,659 frames (1 min 0 s of play) after trying 7,000 frames "
            "(0 steps taken back)",
        ),
    ],
)
def test_step6_the_lines_words(frames: int, played: int, backs: int, words: str) -> None:
    line = CleanLine(True, (("A",),) * frames, played, backs, frames, 0, 0)
    assert far_line(line) == (
        f"looked ahead with save states for a line of play with no setback: {words}"
    )
    assert no_far_line(CleanLine(False, (), played, backs, 0, 0, 0)) == (
        f"no line of play with no setback was found in {played:,} frames tried"
    )


# --- build plan step 7: step 6 with no cheat -----------------------------------------------------


def test_step7_step_6_with_no_cheat(monkeypatch: pytest.MonkeyPatch) -> None:
    replayed = Refused(monkeypatch, (demonstration, "replay_with_cheat"))
    state, _, _, told = at_step_5(STEP5.notebook(level=False))
    assert demonstration._challenge(state)
    state.cheat = None
    assert demonstration._verdicts(state) is False
    six = state.steps[-1]
    assert six.number == 6
    assert six.outcome is StepOutcome.NOT_DONE
    assert six.lines == ("no cheat was made to show the refusal with",)
    assert replayed.asked == []
    assert state.cheated is None
    assert demonstration.SHOW_REFUSAL not in told.decided


# --- a whole run ---------------------------------------------------------------------------------


def test_a_whole_run_with_far_does_all_seven_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    refused = Refused(
        monkeypatch,
        (demonstration, "attempt"),
        (demonstration, "practise"),
        (demonstration, "recheck_further"),
    )
    told: list[str] = []
    result = whole(STEP3.Scenes(hazard=64), now=told.append)
    assert result.complete, result.report()
    assert refused.asked == []
    run = result.run
    assert run is not None
    assert run.challenge == CHALLENGE_FAR
    assert run.proven
    assert result.cheated is not None
    assert result.cheated.verdict.outcome is Outcome.FAILED
    assert result.steps[4].lines[1].startswith("passed: got as far as frame ")
    assert result.steps[5].lines[1].startswith("the same inputs with no-setback on: failed: ")


# --- plan change 1: the line on the value the referee reads for "no lives lost" ------------------


def lives_named(book: Notebook) -> Notebook:
    """The book with RAM 0x0000 named as lives (the older route), no setback value proven."""
    details = {"named": "RAM 0x0000", "region": "RAM", "address": STEP5.VALUE, "size": 1}
    book.record(
        Finding(
            Role.LIVES.subject,
            "RAM 0x0000 is lives",
            Confidence.CONFIRMED,  # the referee judges "no lives lost" on lives only confirmed
            (
                Evidence(EvidenceKind.RECORDING, "it fell when a go ended", details=details),
                Evidence(EvidenceKind.EXPERIMENT, "set by a cheat, it held", trials=2),
            ),
        )
    )
    return book


def test_change1_no_setback_value_but_lives_named_the_line_is_built_on_lives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refused = no_old_attempts(monkeypatch)
    book = lives_named(STEP5.notebook(setback=False, level=False))
    assert setback_place(book) is None
    place = lives_place(book)
    assert place is not None
    state, course, _, _ = at_step_5(book)
    asked: list[tuple[Any, ...]] = []

    def spy(*args: Any, **kwargs: Any) -> CleanLine:
        asked.append(args)
        return find_clean_line(*args, **kwargs)

    monkeypatch.setattr(demonstration, "find_clean_line", spy)
    assert demonstration._challenge(state) is True, state.steps[-1].text()
    ((args,),) = [asked]
    assert dict(args[2]) == dict(place[1])  # the lives naming's place
    assert args[3] is None
    run = state.run
    assert run is not None
    assert run.challenge == CHALLENGE_FAR
    assert run.verdict.outcome is Outcome.PASSED
    assert run.proven
    assert state.steps[-1].outcome is StepOutcome.DONE
    assert refused.asked == []
    assert len(course.write_log) == 0


def test_change1_step_3_not_done_with_lives_named_steps_4_to_7_run() -> None:
    state, _, _, _ = at_step_5(lives_named(STEP5.notebook(setback=False, level=False)))
    go_on = getattr(demonstration, "_far_goes_on")  # noqa: B009 - not exported
    assert go_on(state, demonstration._reach) is True
    state.start = None
    assert go_on(state, demonstration._reach) is False  # no starting point
    state, _, _, _ = at_step_5(STEP5.notebook(setback=False, level=False))
    assert go_on(state, demonstration._reach) is False  # neither value
    state.settings = DemoSettings(far=False)
    state.notebook = lives_named(STEP5.notebook(level=False))
    assert go_on(state, demonstration._reach) is False  # without far, as today
    for other in (demonstration._connect, demonstration._map, demonstration._challenge):
        assert go_on(at_step_5(STEP5.notebook())[0], other) is False


def test_change1_the_words_with_neither_value() -> None:
    assert NO_FAR_VALUE == (
        "no value is known to go down when a life is lost, so a run with no life lost can't be "
        "built or judged"
    )


# --- plan change 2: step 7 after step 6 not done, when the run was proved ------------------------


def test_change2_step_7_runs_after_step_6_only_with_a_proved_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    go_on = getattr(demonstration, "_far_goes_on")  # noqa: B009 - not exported
    state, _, _, _ = at_step_5(STEP5.notebook(level=False))
    assert go_on(state, demonstration._verdicts) is False  # no run
    assert demonstration._challenge(state)
    assert state.run is not None
    assert state.run.proven
    assert go_on(state, demonstration._verdicts) is True
    state.settings = DemoSettings(far=False)
    assert go_on(state, demonstration._verdicts) is False  # without far, as today
    monkeypatch.setattr(demonstration, "prove_counted_run", lambda *a, **_k: a[3])
    state, _, _, _ = at_step_5(STEP5.notebook(level=False))
    assert demonstration._challenge(state) is False
    assert go_on(state, demonstration._verdicts) is False  # played, not proved


# --- plan change 3: one place for the titles and the challenge; the Lab tab's words --------------


def test_change3_run_plan() -> None:
    assert run_plan() == (FAR_TITLES, CHALLENGE_FAR)
    assert run_plan(None) == (FAR_TITLES, CHALLENGE_FAR)
    assert run_plan(DemoSettings()) == (FAR_TITLES, CHALLENGE_FAR)
    assert run_plan(DemoSettings(far=False)) == (TITLES, CHALLENGE)
    with pytest.raises(InvalidValueError):
        run_plan("far")  # type: ignore[arg-type]


def test_change3_the_session_views_labels_take_the_titles() -> None:
    assert step_label(2, FAR_TITLES) == "Step 3 of 7: Make an infinite-lives cheat and test it"
    assert step_label(4, FAR_TITLES) == f"Step 5 of 7: {FAR_TITLES[4]}"
    assert step_label(2) == f"Step 3 of 7: {TITLES[2]}"  # as before
    assert step_label(2, TITLES) == step_label(2)
    assert stopped_label(4, titles=FAR_TITLES) == f"Stopped in step 5 of 7: {FAR_TITLES[4]}."
    assert stopped_label(2, error=True, titles=FAR_TITLES) == (
        "An error stopped the lab in step 3 of 7: Make an infinite-lives cheat and test it."
    )
    assert stopped_label(2) == f"Stopped in step 3 of 7: {TITLES[2]}."  # as before
    assert stopped_label(7, titles=FAR_TITLES) == "Stopped after the last step."
    for bad in (TITLES[:6], (*TITLES[:6], 7), list(TITLES), "titles"):
        with pytest.raises(InvalidValueError, match="titles must be 7 lines of text"):
            step_label(1, bad)  # type: ignore[arg-type]
        with pytest.raises(InvalidValueError, match="titles must be 7 lines of text"):
            stopped_label(1, titles=bad)  # type: ignore[arg-type]


def test_change3_the_rules_lines_of_the_far_challenge() -> None:
    lines = rule_lines(CHALLENGE_FAR, None)
    assert [line.text for line in lines] == [
        "Get as far as you can",
        *(r.describe()[:1].upper() + r.describe()[1:] for r in CHALLENGE_FAR.rules),
    ]
    book = STEP5.notebook(level=False)
    judged = rule_lines(CHALLENGE_FAR, book)
    assert judged[0].met is True  # nothing to find for the finish
    assert judged[0].reason == "nothing to find: the run goes on for as long as it is played"
