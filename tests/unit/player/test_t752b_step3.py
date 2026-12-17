"""T-752b: step 3 of the demonstration tries each tied value's no-setback cheat in turn and says
each test it made; the log says each too.

Every game here is scripted in the tests (T-751d's ``Goes`` with its count shown at two bytes,
brought to play by the test standing in for the user): nothing in them is any real game's.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest
from hand_over import COUNT, Goes, bring_to_play

from ai_goblin_gamer.adapters import StateHandle
from ai_goblin_gamer.cheats import (
    NO_SETBACK,
    SETBACK_TEST,
    Cheat,
    CheatKind,
    CheatStatus,
    LivesSearch,
    LivesTest,
    SetbackTest,
)
from ai_goblin_gamer.player import demonstration, reaching
from ai_goblin_gamer.player.demonstration import DemoSettings, demonstrate
from ai_goblin_gamer.understanding import Evidence, EvidenceKind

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
OTHER = 7
FIRST = (
    "no setback counts: keep RAM 0x0003 (what goes down at a setback) at 3, the highest value it "
    "fell from"
)
SECOND = (
    "no setback counts: keep RAM 0x0007 (what goes down at a setback) at 3, the highest value it "
    "fell from"
)
FIRST_FAILED = "with RAM 0x0003 held at 3 a go still ended (3 in 6,000 frames; without it 3)"
SECOND_FAILED = "with RAM 0x0007 held at 3 a go still ended (3 in 6,000 frames; without it 3)"
SECOND_WORKS = (
    "with RAM 0x0007 held at 3 the game gave control back by itself at frame 900, where without "
    "it the go ended, and no go ended in 6,000 frames (without it: 3)"
)
FIRST_WORKS = (
    "with RAM 0x0003 held at 3 the game gave control back by itself at frame 900, where without "
    "it the go ended, and no go ended in 6,000 frames (without it: 3)"
)


class Both(Goes):
    """``Goes`` with its count shown at ``COUNT`` and ``OTHER``. ``copy_first``: ``COUNT`` is only
    a copy of ``OTHER`` (holding it changes nothing); else ``OTHER`` is a copy of ``COUNT``."""

    def __init__(self, *, copy_first: bool, hazard: int = 0) -> None:
        super().__init__(hazard=hazard)
        self.copy_first = copy_first
        self.ram[OTHER] = self.ram[COUNT]

    def _tick(self) -> None:
        if self.copy_first:
            self.ram[COUNT] = self.ram[OTHER]
        super()._tick()
        self.ram[OTHER] = self.ram[COUNT]


class Copies(Goes):
    """``Goes`` whose count is kept outside the memory and shown at ``COUNT`` and ``OTHER``."""

    def __init__(self, hazard: int = 0) -> None:
        super().__init__(hazard=hazard)
        self.real = self.ram[COUNT]
        self.ram[OTHER] = self.ram[COUNT]

    def _tick(self) -> None:
        self.ram[COUNT] = self.real
        super()._tick()
        self.real = self.ram[COUNT]
        self.ram[OTHER] = self.ram[COUNT]

    def _do_load_state(self, handle: StateHandle) -> None:
        super()._do_load_state(handle)
        self.real = self.ram[COUNT]


def step3(game: Goes, caplog: pytest.LogCaptureFixture) -> tuple[list[str], list[str], Any]:
    bring_to_play(game)
    with caplog.at_level(logging.INFO, logger=demonstration.LOG.name):
        result = demonstrate(game, settings=SETTINGS)
    lines = [line.strip() for line in result.steps[2].text().splitlines()[1:]]
    logged = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Step 3's")]
    return lines, logged, result


# --- AC 7 and AC 10: the copy fails, the count works ---------------------------------------------


def test_ac7_ac10_the_copy_then_the_count(caplog: pytest.LogCaptureFixture) -> None:
    lines, logged, result = step3(Both(copy_first=True, hazard=64), caplog)
    assert lines[0].startswith("practised ")
    assert lines[1:] == [
        # T-753b: was "no level end seen in 60 frames, even with infinite lives" second; the
        # unbroken play with the cheat on says its own line last
        f"cheat: {FIRST} (failed)",
        f"the cheat's test: {FIRST_FAILED}",
        f"cheat: {SECOND} (works)",
        f"the cheat's test: {SECOND_WORKS}",
        "no level end seen in 4,000 frames of one unbroken play, even with the cheat on",
    ]
    assert logged == [
        f"Step 3's cheat: {FIRST} (failed): {FIRST_FAILED}",
        f"Step 3's cheat: {SECOND} (works): {SECOND_WORKS}",
    ]
    book = result.notebook
    assert book.get(SETBACK_TEST).claim == FIRST_FAILED
    assert book.get(f"{SETBACK_TEST} (RAM 0x0007)").claim == SECOND_WORKS
    # the cheat played on with is the second
    assert result.cheat is not None
    assert (result.cheat.id, result.cheat.status) == ("no-setback-2", CheatStatus.WORKS)


def test_ac7_with_the_count_first_step_3_as_today(caplog: pytest.LogCaptureFixture) -> None:
    lines, logged, _ = step3(Both(copy_first=False, hazard=64), caplog)
    assert lines[1:] == [
        # T-753b: was "no level end seen in 60 frames, even with infinite lives" second; the
        # unbroken play with the cheat on says its own line last
        f"cheat: {FIRST} (works)",
        f"the cheat's test: {FIRST_WORKS}",
        "no level end seen in 4,000 frames of one unbroken play, even with the cheat on",
    ]
    assert logged == [f"Step 3's cheat: {FIRST} (works): {FIRST_WORKS}"]


# --- AC 8 and AC 10: every tied cheat fails ------------------------------------------------------


def test_ac8_ac10_both_fail_then_the_lives_search(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    searched: list[int] = []
    real = getattr(reaching, "search_lives")  # noqa: B009 - not exported

    def counted(*args: Any, **kwargs: Any) -> Any:
        searched.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(reaching, "search_lives", counted)
    lines, logged, _ = step3(Copies(hazard=64), caplog)
    assert lines[1:] == [
        "no infinite-lives cheat: lives isn't named",
        f"cheat: {FIRST} (failed)",
        f"the cheat's test: {FIRST_FAILED}",
        f"cheat: {SECOND} (failed)",
        f"the cheat's test: {SECOND_FAILED}",
    ]
    assert logged == [
        f"Step 3's cheat: {FIRST} (failed): {FIRST_FAILED}",
        f"Step 3's cheat: {SECOND} (failed): {SECOND_FAILED}",
    ]
    assert searched == [1]


def test_ac8_ac10_unjudged_and_failed_then_a_lives_cheat_that_works(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The lives search's lines come after every no-setback cheat's two lines (the lives search
    here is made to find a cheat that works)."""
    verdicts = iter(
        [
            (CheatStatus.UNTESTED, "it lost control only 1 time(s)"),
            (CheatStatus.FAILED, "a go still ended"),
        ]
    )

    def judged(_a: Any, _e: Any, _b: Any, cheat: Cheat, *_args: Any, **_k: Any) -> SetbackTest:
        status, reason = next(verdicts)
        if status is CheatStatus.FAILED:
            cheat = cheat.with_result(
                False, [Evidence(EvidenceKind.EXPERIMENT, reason, trials=2, supports=False)]
            )
        return SetbackTest(cheat, status, reason)

    lives_cheat = Cheat("infinite-lives", CheatKind.HOLD, "RAM", 4, b"\x01", "lives", "keep it")
    works = lives_cheat.with_result(True, [Evidence(EvidenceKind.EXPERIMENT, "held", trials=2)])
    tried = LivesTest(works, "RAM 0x0004", CheatStatus.WORKS, "it kept the game going")
    monkeypatch.setattr(reaching, "test_setback_hold", judged)
    monkeypatch.setattr(reaching, "search_lives", lambda *_a, **_k: LivesSearch((tried,)))
    lines, logged, _ = step3(Copies(hazard=64), caplog)
    assert lines[1:] == [
        # T-753b: was "no level end seen in 60 frames, even with infinite lives" second; the
        # unbroken play with the cheat on says its own line last
        f"cheat: {FIRST} (untested)",
        "the cheat's test: it lost control only 1 time(s)",
        f"cheat: {SECOND} (failed)",
        "the cheat's test: a go still ended",
        "cheat: keep it (works)",
        "lives values tried for the infinite-lives cheat: RAM 0x0004 (kept the game going)",
        "no level end seen in 4,000 frames of one unbroken play, even with the cheat on",
    ]
    assert logged == [
        f"Step 3's cheat: {FIRST} (untested): it lost control only 1 time(s)",
        f"Step 3's cheat: {SECOND} (failed): a go still ended",
    ]


def test_ac10_one_cheat_tested_its_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each test is handed the next cheat, in order, from the first."""
    ids: list[str] = []

    def judged(_a: Any, _e: Any, _b: Any, cheat: Cheat, *_args: Any, **_k: Any) -> SetbackTest:
        ids.append(cheat.id)
        return SetbackTest(cheat, CheatStatus.UNTESTED, "no")

    monkeypatch.setattr(reaching, "test_setback_hold", judged)
    game = Copies(hazard=64)
    bring_to_play(game)
    demonstrate(game, settings=SETTINGS)
    assert ids == [NO_SETBACK, "no-setback-2"]
