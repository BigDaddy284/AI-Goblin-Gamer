"""T-751d: step 3 makes its cheat from the value step 2 proved goes down at a setback, tests it
by whether a go still ends, and plays on with it; with no proven value, or when it does not
work, the lives search runs as before.

Every game here is scripted in the tests (``Goes``, the hand-over helper's, brought to play by
the test standing in for the user, and a copy of it whose shown count is only a copy): nothing
in it is any real game's.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any

import pytest
from hand_over import COUNT, MOVES, SIGN, Goes, bring_to_play

from ai_goblin_gamer.adapters import StateHandle
from ai_goblin_gamer.cheats import (
    NO_SETBACK,
    SETBACK_TEST,
    Cheat,
    CheatEngine,
    CheatKind,
    CheatStatus,
    LivesSearch,
    LivesTest,
    SetbackTest,
)
from ai_goblin_gamer.player import demonstration, reaching
from ai_goblin_gamer.player.demonstration import DemoSettings, demonstrate
from ai_goblin_gamer.player.reaching import Reach, ReachOutcome, reach_further
from ai_goblin_gamer.understanding import (
    Evidence,
    EvidenceKind,
    Notebook,
    ProofVerdict,
    SetbackCandidate,
    SetbackProof,
    SetbackRound,
    SetbackSearch,
    find_setback,
)
from ai_goblin_gamer.understanding.roles import LIVES_TEST
from practice_adapter import PracticeAdapter

SETTINGS = DemoSettings(
    far=False,  # T-755b: today's steps, as this test pins them
    explore_frames=60,
    limit_frames=20,
    reach_frames=60,
    attempt_frames=60,
    tries=1,
    practise_frames=200,
    reach_most=60,
    setback_rounds=(6_000,),
    level_frames=4_000,  # T-753b: step 3's unbroken play, short here
)
CHEAT_LINE = (
    "cheat: no setback counts: keep RAM 0x0003 (what goes down at a setback) at 3, the highest "
    "value it fell from"
)


class Copy(Goes):
    """``Goes`` whose shown count is only a copy of the real one: holding it changes nothing."""

    def __init__(self, hazard: int = 0) -> None:
        super().__init__(hazard=hazard)
        self.real = self.ram[COUNT]

    def _tick(self) -> None:
        self.ram[COUNT] = self.real
        super()._tick()
        self.real = self.ram[COUNT]

    def _do_load_state(self, handle: StateHandle) -> None:
        super()._do_load_state(handle)
        self.real = self.ram[COUNT]


class Searches:
    """Every lives search step 3 runs."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.count = 0
        real = getattr(reaching, "search_lives")  # noqa: B009 - not exported

        def searched(*args: Any, **kwargs: Any) -> Any:
            self.count += 1
            return real(*args, **kwargs)

        monkeypatch.setattr(reaching, "search_lives", searched)


def handed(game: Goes) -> StateHandle:
    bring_to_play(game)  # the test stands in for the user
    return game.save_state()


def book_of(game: Goes) -> Notebook:
    search = find_setback(game, SIGN, MOVES, rounds=(6_000,), restart=True)
    assert search is not None
    book = Notebook(game.game_id())
    book.record(search.to_finding())
    return book


def unjudged_book(game: Goes) -> Notebook:
    """A confirmed finding whose test can't be judged: the first go's end at a frame no check
    is at, and more stretches before it than the play with the cheat loses control."""
    candidate = SetbackCandidate("RAM", COUNT, 6, 0, 0, 0, (0, 1, 2), 1, 3, 3, fell_from=3)
    proof = SetbackProof(ProofVerdict.PROVED, (0, 1), 12, 6, 0, 0, 6, 1_200)
    played = SetbackRound(
        3_000,
        0,
        3_000,
        40,
        9,
        0,
        False,
        (candidate,),
        (proof,),
        3,
        (401, 1_000, 10_000),
        (1_000,),
    )
    book = Notebook(game.game_id())
    book.record(SetbackSearch((played,)).to_finding())
    return book


def reached(game: Goes, book: Notebook, start: StateHandle | None, **kwargs: Any) -> Reach:
    return reach_further(
        game,
        CheatEngine(game),
        book,
        frames=60,
        chunk=60,
        start=start,
        level_frames=4_000,
        **kwargs,
    )  # T-753b: level_frames, the unbroken play's frames where it is played


def lives_tested(book: Notebook) -> bool:
    return any(f.subject.startswith(LIVES_TEST) for f in book)


# --- AC 8: reach_further ------------------------------------------------------------------------


def test_ac8_the_setback_cheat_works_and_is_played_on_with(monkeypatch: pytest.MonkeyPatch) -> None:
    searches = Searches(monkeypatch)
    game = Goes()
    start = handed(game)
    book = book_of(game)
    reach = reached(game, book, start, opposed=SIGN, moves=MOVES)
    assert reach.setback is not None
    assert reach.setback.status is CheatStatus.WORKS
    assert reach.cheat is reach.setback.cheat
    assert (reach.cheat.id, reach.cheat.status) == (NO_SETBACK, CheatStatus.WORKS)
    assert reach.lives == ()
    assert searches.count == 0
    assert not lives_tested(book)
    # no health hold, nor any cheat but the no-setback one, was written
    assert {w.source for w in game.write_log.records} == {f"cheat:{NO_SETBACK}"}
    assert reach.setback_line == f"the cheat's test: {reach.setback.reason}"
    assert reach.outcome is ReachOutcome.NO_LEVEL_END
    # T-753b: was `reach.frames == 60` (the network's scouting); now one unbroken play
    assert reach.frames == 4_000
    assert reach.level is not None
    assert reach.level.frames == 4_000
    assert reach.recordings == ()


@pytest.mark.parametrize("kind", ["failed", "untested"])
def test_ac8_a_setback_cheat_that_does_not_work_runs_the_lives_search(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    searches = Searches(monkeypatch)
    game: Goes = Copy() if kind == "failed" else Goes()
    start = handed(game)
    book = book_of(game) if kind == "failed" else unjudged_book(game)
    reach = reached(game, book, start, opposed=SIGN, moves=MOVES)
    assert searches.count == 1
    assert reach.setback is not None
    assert reach.setback.status.value == kind
    assert reach.outcome is ReachOutcome.NO_CHEAT  # no lives value is named here
    assert reach.cheat is None
    assert book.get(SETBACK_TEST) is not None
    assert reach.setback_line == f"the cheat's test: {reach.setback.reason}"


@pytest.mark.parametrize("missing", ["opposed", "moves", "start"])
def test_ac8_without_the_sign_the_moves_or_the_start_no_setback_test(
    monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    searches = Searches(monkeypatch)
    game = Goes()
    start = handed(game)
    book = book_of(game)
    given: dict[str, Any] = {"opposed": SIGN, "moves": MOVES}
    given.pop(missing, None)
    reach = reached(game, book, None if missing == "start" else start, **given)
    assert searches.count == 1
    assert reach.setback is None
    assert reach.setback_line is None
    assert book.get(SETBACK_TEST) is None
    assert reach.outcome is ReachOutcome.NO_CHEAT


def test_ac8_no_proven_value_is_todays_behaviour() -> None:
    """With no proven value the sign and moves change nothing: the same requests, the same
    reach, as without them."""
    runs = []
    for given in ({}, {"opposed": SIGN, "moves": MOVES}):
        game = Goes()
        start = handed(game)
        book = Notebook(game.game_id())
        reach = reached(game, book, start, **given)
        runs.append(
            (
                reach.outcome,
                reach.cheat,
                reach.lives,
                reach.setback,
                list(game.advances),
                list(game.loads),
                game.made,
                len(game.write_log),
                sorted(f.subject for f in book),
            )
        )
    assert runs[0] == runs[1]
    assert runs[0][3] is None


# --- AC 9: the demonstration --------------------------------------------------------------------


def step3(game: Goes, caplog: pytest.LogCaptureFixture) -> tuple[list[str], list[str]]:
    bring_to_play(game)
    with caplog.at_level(logging.INFO, logger=demonstration.LOG.name):
        result = demonstrate(game, settings=SETTINGS)
    lines = [line.strip() for line in result.steps[2].text().splitlines()[1:]]
    logged = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Step 3's")]
    return lines, logged


def test_ac9_the_setback_cheat_works(caplog: pytest.LogCaptureFixture) -> None:
    lines, logged = step3(Goes(hazard=64), caplog)
    reason = (
        "with RAM 0x0003 held at 3 the game gave control back by itself at frame 900, where "
        "without it the go ended, and no go ended in 6,000 frames (without it: 3)"
    )
    assert lines[1:] == [
        # T-753b: was "no level end seen in 60 frames, even with infinite lives" second; the
        # unbroken play with the cheat on says its own line last
        f"{CHEAT_LINE} (works)",
        f"the cheat's test: {reason}",
        "no level end seen in 4,000 frames of one unbroken play, even with the cheat on",
    ]
    assert lines[0].startswith("practised ")
    assert logged == [f"Step 3's cheat: {CHEAT_LINE.removeprefix('cheat: ')} (works): {reason}"]


def test_ac9_the_setback_cheat_fails(caplog: pytest.LogCaptureFixture) -> None:
    lines, logged = step3(Copy(hazard=64), caplog)
    reason = "with RAM 0x0003 held at 3 a go still ended (3 in 6,000 frames; without it 3)"
    assert lines[1:] == [
        "no infinite-lives cheat: lives isn't named",
        f"{CHEAT_LINE} (failed)",
        f"the cheat's test: {reason}",
    ]
    assert logged == [f"Step 3's cheat: {CHEAT_LINE.removeprefix('cheat: ')} (failed): {reason}"]


def test_ac9_the_setback_cheat_unjudged_then_the_lives_cheat(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """When it can't be judged the lives search runs: its cheat's lines come after the setback
    cheat's (the lives search here is made to find a cheat that works)."""

    def unjudged(_a: Any, _e: Any, _b: Any, cheat: Any, *_args: Any, **_k: Any) -> SetbackTest:
        return SetbackTest(cheat, CheatStatus.UNTESTED, "it lost control only 1 time(s)")

    lives_cheat = Cheat("infinite-lives", CheatKind.HOLD, "RAM", 4, b"\x01", "lives", "keep it")

    works = lives_cheat.with_result(True, [Evidence(EvidenceKind.EXPERIMENT, "held", trials=2)])
    tried = LivesTest(works, "RAM 0x0004", CheatStatus.WORKS, "it kept the game going")
    monkeypatch.setattr(reaching, "test_setback_hold", unjudged)
    monkeypatch.setattr(reaching, "search_lives", lambda *_a, **_k: LivesSearch((tried,)))
    lines, logged = step3(Goes(hazard=64), caplog)
    assert lines[1:] == [
        # T-753b: was "no level end seen in 60 frames, even with infinite lives" second; the
        # unbroken play with the cheat on says its own line last
        f"{CHEAT_LINE} (untested)",
        "the cheat's test: it lost control only 1 time(s)",
        "cheat: keep it (works)",
        "lives values tried for the infinite-lives cheat: RAM 0x0004 (kept the game going)",
        "no level end seen in 4,000 frames of one unbroken play, even with the cheat on",
    ]
    assert logged == [
        f"Step 3's cheat: {CHEAT_LINE.removeprefix('cheat: ')} (untested): it lost control "
        "only 1 time(s)"
    ]


def test_ac9_no_proven_value_is_todays_step_3(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The practice game (its lives named, no setback value proven in a short round): step 3's
    lines are exactly those of a run whose step 3 is not given the sign and the moves (today's
    reach_further), and no setback line or log line is added."""
    settings = dataclasses.replace(SETTINGS, setback_rounds=(1_000,))
    texts = []
    real = reaching.reach_further

    def without(*args: Any, **kwargs: Any) -> Any:
        kwargs.pop("opposed")
        kwargs.pop("moves")
        return real(*args, **kwargs)

    for today in (False, True):
        if today:
            monkeypatch.setattr(demonstration, "reach_further", without)
        game = PracticeAdapter(13)
        bring_to_play(game)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=demonstration.LOG.name):
            result = demonstrate(game, settings=settings)
        assert not [r for r in caplog.records if r.getMessage().startswith("Step 3's cheat")]
        texts.append(result.steps[2].text())
    # T-753b: was `texts[0] == texts[1]`. With the sign and the moves the lives cheat that works
    # is played on with in one unbroken play: today's line on the network's scouting is gone and
    # the unbroken play's line comes last; every other line is today's, and step 3 is not done
    # on both, as before.
    lines = [line.strip() for line in texts[0].splitlines()[1:]]
    before = [line.strip() for line in texts[1].splitlines()[1:]]
    assert texts[0].splitlines()[0] == texts[1].splitlines()[0]
    assert texts[0].splitlines()[0].endswith(": not done")
    assert before[1] == "no level end seen in 60 frames, even with infinite lives"
    assert lines == [
        *before[:1],
        *before[2:],
        "no level end seen in 4,000 frames of one unbroken play, even with the cheat on",
    ]
    assert lines[1].startswith("cheat: infinite lives: keep ")  # T-753b: was lines[2]
    assert lines[2].startswith("lives values tried for the infinite-lives cheat: ")  # was [3]
    assert not any(line.startswith("the cheat's test") for line in lines)


def test_ac9_the_sign_and_moves_are_step_2s(monkeypatch: pytest.MonkeyPatch) -> None:
    """Step 3's test plays with the very sign and moves the finder played with."""
    given: dict[str, list[Any]] = {"find": [], "reach": []}
    find = getattr(demonstration, "find_setback")  # noqa: B009 - not exported
    reach = getattr(demonstration, "reach_further")  # noqa: B009

    def found(adapter: Any, sign: Any, moves: Any, **kwargs: Any) -> Any:
        given["find"].append((tuple(sign), [tuple(m) for m in moves]))
        return find(adapter, sign, moves, **kwargs)

    def reaching_on(*args: Any, **kwargs: Any) -> Any:
        given["reach"].append((tuple(kwargs["opposed"]), [tuple(m) for m in kwargs["moves"]]))
        return reach(*args, **kwargs)

    monkeypatch.setattr(demonstration, "find_setback", found)
    monkeypatch.setattr(demonstration, "reach_further", reaching_on)
    game = Goes(hazard=64)
    bring_to_play(game)
    demonstrate(game, settings=SETTINGS)
    assert given["find"] == given["reach"]
    assert len(given["find"]) == 1
