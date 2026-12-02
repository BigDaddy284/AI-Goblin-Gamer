"""Show mode's step label, session clock and rules checklist (T-612)."""

from __future__ import annotations

import math

import pytest

from ai_goblin_gamer.challenges import Challenge, Finish, Rule, RuleKind, needs
from ai_goblin_gamer.core import Frame, GameId, InvalidValueError
from ai_goblin_gamer.player.demonstration import (
    CHALLENGE,
    TITLES,
    Demonstration,
    DemoStep,
    StepOutcome,
)
from ai_goblin_gamer.ui.session_view import (
    NOT_LOOKED_YET,
    RuleLine,
    clock_text,
    rule_lines,
    step_label,
    stopped_label,
    summary,
)
from ai_goblin_gamer.understanding import Confidence, Evidence, EvidenceKind, Finding, Notebook

GAME = GameId("TEST", "crc32", "06120000")


def test_the_step_in_progress() -> None:
    assert step_label(0) == f"Step 1 of 7: {TITLES[0]}"
    assert step_label(1) == "Step 2 of 7: Map lives, health, position and progress"
    assert step_label(6) == f"Step 7 of 7: {TITLES[6]}"
    assert len(TITLES) == 7


def test_where_it_stopped() -> None:
    assert stopped_label(0) == f"Stopped in step 1 of 7: {TITLES[0]}."
    assert stopped_label(3) == f"Stopped in step 4 of 7: {TITLES[3]}."
    assert stopped_label(7) == "Stopped after the last step."
    assert stopped_label(2, error=True) == f"An error stopped the lab in step 3 of 7: {TITLES[2]}."


def steps(*outcomes: StepOutcome) -> Demonstration:
    made = tuple(DemoStep(n, TITLES[n - 1], o, ()) for n, o in enumerate(outcomes, start=1))
    return Demonstration(made, None, None, None, None)


def test_how_it_ended() -> None:
    assert summary(steps(*[StepOutcome.DONE] * 7)) == "Finished: all 7 steps done."
    stuck = steps(StepOutcome.DONE, StepOutcome.NOT_DONE, *[StepOutcome.SKIPPED] * 5)
    assert summary(stuck) == f"Finished: step 2 ({TITLES[1]}) wasn't done."
    assert summary(steps(StepOutcome.DONE)) == "Finished."  # every step said was done


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (0, "00:00"),
        (0.99, "00:00"),
        (59.9, "00:59"),
        (60, "01:00"),
        (187, "03:07"),
        (3599, "59:59"),
        (3600, "1:00:00"),
        (3723.5, "1:02:03"),
        (36_000, "10:00:00"),
    ],
)
def test_the_session_clock(seconds: float, text: str) -> None:
    assert clock_text(seconds) == text


def found(subject: str, claim: str, level: Confidence, details: dict[str, object]) -> Finding:
    count = 2 if level in (Confidence.CONFIRMED, Confidence.HIGH) else 1
    evidence = tuple(
        Evidence(EvidenceKind.EXPERIMENT, "tried", frames=(Frame(n),), trials=2, details=details)
        for n in range(count)
    )
    return Finding(subject, claim, level, evidence)


def test_the_rules_before_the_lab_has_looked() -> None:
    lines = rule_lines(CHALLENGE, None)
    assert [line.text for line in lines] == ["Finish a level", "No lives lost", "No cheats"]
    assert all(not line.met for line in lines)
    assert all(line.reason == NOT_LOOKED_YET for line in lines)


def test_ticks_come_from_the_referees_own_needs() -> None:
    book = Notebook(GAME)
    empty = rule_lines(CHALLENGE, book)
    assert [(line.text, line.met) for line in empty] == [
        ("Finish a level", False),
        ("No lives lost", False),
        ("No cheats", True),  # checked from the emulator itself
    ]
    lives = {"region": "RAM", "address": 0x11, "size": 1, "named": "RAM 0x0011", "role": "lives"}
    book.record(found("role: lives", "RAM 0x0011 is lives", Confidence.HIGH, lives))
    high = rule_lines(CHALLENGE, book)
    assert not high[1].met  # only high, not confirmed: the referee can't judge it yet
    assert "not confirmed" in high[1].reason
    book.record(found("role: lives", "RAM 0x0011 is lives", Confidence.CONFIRMED, lives))
    confirmed = rule_lines(CHALLENGE, book)
    assert confirmed[1].met
    for line, need in zip(confirmed, needs(CHALLENGE, book), strict=True):
        assert (line.text.lower(), line.met, line.reason) == (
            need.part.lower(),
            need.met,
            need.reason,
        )


def test_every_rule_of_any_challenge_is_listed() -> None:
    hard = Challenge(
        "no damage, quickly",
        Finish.GAME,
        (Rule(RuleKind.NO_DAMAGE), Rule(RuleKind.TIME_LIMIT, frames=600)),
    )
    lines = rule_lines(hard, Notebook(GAME))
    assert [line.text for line in lines] == [
        "Finish the game",
        "No damage",
        "Within 600 frames",
        "No cheats",  # always added
    ]
    assert [line.met for line in lines] == [False, False, True, True]
    assert rule_lines(hard, None)[0] == RuleLine("Finish the game", False, NOT_LOOKED_YET)


def test_invalid_input_is_refused() -> None:
    for bad in (-1, 7, 1.5, True, "2"):
        with pytest.raises(InvalidValueError):
            step_label(bad)  # type: ignore[arg-type]
    for bad in (-1, 8, True):
        with pytest.raises(InvalidValueError):
            stopped_label(bad)
    for bad in (-1, math.inf, math.nan, True, "1"):
        with pytest.raises(InvalidValueError):
            clock_text(bad)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        summary("done")  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        rule_lines("a challenge", None)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        rule_lines(CHALLENGE, "a notebook")  # type: ignore[arg-type]
