"""The challenge model: a finish condition plus rules, and what each needs."""

from __future__ import annotations

from typing import Any

import pytest

from ai_goblin_gamer.challenges import (
    NO_CHEATS,
    Challenge,
    Finish,
    Rule,
    RuleKind,
    challenge_from_record,
    challenge_to_record,
    needs,
    offer_finishes,
    offer_rules,
)
from ai_goblin_gamer.core import Frame, GameId, InvalidValueError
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

GAME = GameId("TEST", "crc32", "00000503")
ALWAYS = (
    RuleKind.NO_CHEATS,
    RuleKind.NO_REWINDS,
    RuleKind.TIME_LIMIT,
    RuleKind.FRESH_NOTEBOOK,
    RuleKind.NO_THINKING_AHEAD,  # T-510b: checked from the emulator itself
)


def seen(subject: str, claim: str, level: Confidence, *, imported: bool = False) -> Finding:
    evidence: tuple[Evidence, ...] = (
        Evidence(EvidenceKind.RECORDING, "seen", frames=(Frame(3),)),
        Evidence(EvidenceKind.RECORDING, "seen again", frames=(Frame(9),)),
    )
    if level is Confidence.CONFIRMED:
        evidence += (Evidence(EvidenceKind.EXPERIMENT, "set it", trials=2, with_cheats=True),)
    return Finding(subject, claim, level, evidence, imported=imported)


def test_no_cheats_is_always_there() -> None:
    challenge = Challenge("first level", Finish.LEVEL, (Rule(RuleKind.NO_DAMAGE),))
    assert challenge.rules == (Rule(RuleKind.NO_DAMAGE), NO_CHEATS)
    assert challenge.describe() == "finish a level; no damage, no cheats"
    given = Challenge("x", Finish.GAME, (NO_CHEATS,))
    assert given.rules == (NO_CHEATS,)
    assert Challenge("x", Finish.GAME).rules == (NO_CHEATS,)
    timed = Challenge("x", Finish.LEVEL, (Rule(RuleKind.TIME_LIMIT, 3600),))
    assert timed.describe() == "finish a level; within 3600 frames, no cheats"
    assert timed.rule(RuleKind.TIME_LIMIT) == Rule(RuleKind.TIME_LIMIT, 3600)
    assert timed.rule(RuleKind.NO_DAMAGE) is None


@pytest.mark.parametrize(
    "make",
    [
        lambda: Rule(RuleKind.TIME_LIMIT),
        lambda: Rule(RuleKind.TIME_LIMIT, 0),
        lambda: Rule(RuleKind.TIME_LIMIT, True),
        lambda: Rule(RuleKind.NO_DAMAGE, 10),
        lambda: Rule("no damage"),  # type: ignore[arg-type]
        lambda: Challenge("", Finish.LEVEL),
        lambda: Challenge("x", "finish a level"),  # type: ignore[arg-type]
        lambda: Challenge("x", Finish.LEVEL, [NO_CHEATS]),  # type: ignore[arg-type]
        lambda: Challenge("x", Finish.LEVEL, (Rule(RuleKind.NO_DAMAGE), Rule(RuleKind.NO_DAMAGE))),
    ],
)
def test_bad_challenges_refused(make: Any) -> None:
    with pytest.raises(InvalidValueError):
        make()


def test_an_empty_notebook_can_only_offer_what_the_emulator_checks() -> None:
    book = Notebook(GAME)
    assert offer_rules(book) == ALWAYS
    assert offer_finishes(book) == ()
    challenge = Challenge("c", Finish.LEVEL, (Rule(RuleKind.NO_DAMAGE),))
    finish, damage, cheats = needs(challenge, book)
    assert not finish.met
    assert finish.reason == "the lab hasn't seen a level end yet, so it can't tell when it happens"
    assert not damage.met
    assert damage.reason == "the lab hasn't found health yet"
    assert cheats.met
    assert cheats.reason == "checked from the emulator itself"


def test_needs_follow_what_the_lab_has_learned() -> None:
    book = Notebook(GAME)
    book.record(seen(END_OF_LEVEL, "a level ends when RAM 0x0010 goes up", Confidence.HIGH))
    book.record(seen(END_OF_GAME, "the game ends once RAM 0x0010 reaches 3", Confidence.MEDIUM))
    book.record(seen(Role.HEALTH.subject, "RAM 0x0001 is health", Confidence.HIGH))
    book.record(seen(Role.LIVES.subject, "RAM 0x0002 is lives", Confidence.CONFIRMED))
    assert offer_finishes(book) == (Finish.LEVEL, Finish.GAME)
    assert offer_rules(book) == (RuleKind.NO_LIVES_LOST, *ALWAYS)
    challenge = Challenge(
        "c", Finish.GAME, (Rule(RuleKind.NO_DAMAGE), Rule(RuleKind.NO_LIVES_LOST))
    )
    finish, damage, lives, _ = needs(challenge, book)
    assert finish.met
    assert finish.reason.startswith("the lab has seen the ending")
    assert not damage.met
    assert damage.reason == "health is only high, not confirmed (RAM 0x0001 is health)"
    assert lives.met
    assert lives.reason == "lives is confirmed: RAM 0x0002 is lives"


def test_imported_or_not_found_findings_do_not_count() -> None:
    book = Notebook(GAME)
    book.record(seen(END_OF_LEVEL, "a level ends", Confidence.HIGH, imported=True))
    book.record(
        Finding(
            Role.CONTINUES.subject,
            "not found: no value seen to be continues",
            Confidence.UNKNOWN,
            (Evidence(EvidenceKind.RECORDING, "looked", supports=False),),
        )
    )
    assert offer_finishes(book) == ()
    (_, continues, _) = needs(Challenge("c", Finish.LEVEL, (Rule(RuleKind.NO_CONTINUES),)), book)
    assert continues.reason == "the lab hasn't found continues yet"
    with pytest.raises(InvalidValueError):
        needs("challenge", book)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        needs(Challenge("c", Finish.LEVEL), "book")  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        offer_rules("book")  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        offer_finishes("book")  # type: ignore[arg-type]


def test_record_round_trip() -> None:
    challenge = Challenge(
        "no-hit run",
        Finish.GAME,
        (Rule(RuleKind.NO_DAMAGE), Rule(RuleKind.TIME_LIMIT, 54000), Rule(RuleKind.NO_REWINDS)),
    )
    record = challenge_to_record(challenge)
    assert challenge_from_record(record) == challenge
    for damaged in (
        {},
        {**record, "finish": "win"},
        {**record, "rules": [{"kind": "no blinking"}]},
        {**record, "rules": "no damage"},
        {**record, "name": ""},
    ):
        with pytest.raises(InvalidValueError):
            challenge_from_record(damaged)
