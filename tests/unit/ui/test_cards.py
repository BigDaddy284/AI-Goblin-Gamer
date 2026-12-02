"""Discovery and decision cards (T-613b)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from ai_goblin_gamer.core import Frame, GameId, InvalidValueError
from ai_goblin_gamer.ui.cards import Card, CardKind, CardMaker, discovers
from ai_goblin_gamer.ui.map_model import is_named
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    SETTING,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
)
from ai_goblin_gamer.understanding.controls import INPUT_COPY
from ai_goblin_gamer.understanding.countdowns import COUNTDOWN
from ai_goblin_gamer.understanding.finish import PROGRESS
from ai_goblin_gamer.understanding.positions import CONTROL

GAME = GameId("TEST", "crc32", "06130000")


def found(subject: str, claim: str, level: Confidence, **details: object) -> Finding:
    count = 2 if level in (Confidence.CONFIRMED, Confidence.HIGH) else 1
    evidence = tuple(
        Evidence(EvidenceKind.EXPERIMENT, "tried", frames=(Frame(n),), trials=2, details=details)
        for n in range(count)
    )
    return Finding(subject, claim, level, evidence)


def lives(level: Confidence = Confidence.CONFIRMED) -> Finding:
    place = {"region": "RAM", "address": 0x11, "size": 1, "named": "RAM 0x0011", "role": "lives"}
    return found(
        "role: lives", "RAM 0x0011 is lives: it goes down when health runs out", level, **place
    )


def test_what_makes_a_discovery() -> None:
    assert discovers(lives())
    assert discovers(lives(Confidence.HIGH))
    assert not discovers(lives(Confidence.MEDIUM))  # high or above only
    assert not discovers(lives(Confidence.GUESS))
    looked = Evidence(EvidenceKind.RECORDING, "looked; none fits", supports=False)
    missing = Finding("role: lives", "not found: no value seen", Confidence.UNKNOWN, (looked,))
    assert not discovers(missing)  # a not-found is no discovery
    assert discovers(found(SETTING + "RAM 0x0020", "changes the game", Confidence.HIGH))
    quiet_ones = (
        CONTROL + "Jump held",
        INPUT_COPY + "RAM 0x0050",
        PROGRESS + "RAM 0x0030",
        COUNTDOWN + "RAM 0x0040",
    )
    for quiet in quiet_ones:
        assert not discovers(found(quiet, "seen", Confidence.CONFIRMED))
    assert not discovers(found("RAM 0x0070", "a value", Confidence.CONFIRMED))


def test_each_thing_is_discovered_once_in_plain_words() -> None:
    book = Notebook(GAME)
    maker = CardMaker()
    guess = book.record(lives(Confidence.MEDIUM))
    assert maker.discovery(guess, book) is None
    sure = book.record(lives())
    card = maker.discovery(sure, book)
    assert card == Card(CardKind.DISCOVERY, 1, "Lives: it goes down when health runs out")
    assert card.title == "AI discovery #1: Lives: it goes down when health runs out"
    again = book.record(replace(lives(), claim="RAM 0x0011 is lives: it goes down"))
    assert maker.discovery(again, book) is None  # already discovered
    level = book.record(
        found(END_OF_LEVEL, "a level ends when RAM 0x0030 goes up", Confidence.HIGH)
    )
    second = maker.discovery(level, book)
    assert second is not None
    assert (second.number, second.text.split(":")[0]) == (2, "End of a level")


def test_decisions_and_discoveries_are_numbered_apart() -> None:
    book = Notebook(GAME)
    maker = CardMaker()
    first = maker.decision("cheat on purpose, only to scout")
    found_it = maker.discovery(book.record(lives()), book)
    second = maker.decision("turn every cheat off")
    assert (first.kind, first.number) == (CardKind.DECISION, 1)
    assert found_it is not None
    assert (found_it.kind, found_it.number) == (CardKind.DISCOVERY, 1)
    assert second.title == "AI decision #2: turn every cheat off"
    fresh = CardMaker()  # a new start counts from 1 again
    assert fresh.decision("again").number == 1


def test_invalid_input_is_refused() -> None:
    maker = CardMaker()
    book = Notebook(GAME)
    for bad in (
        lambda: Card("discovery", 1, "x"),  # type: ignore[arg-type]
        lambda: Card(CardKind.DECISION, 0, "x"),
        lambda: Card(CardKind.DECISION, True, "x"),
        lambda: Card(CardKind.DECISION, 1, " "),
        lambda: maker.decision(""),
        lambda: maker.decision(5),  # type: ignore[arg-type]
        lambda: maker.discovery("finding", book),  # type: ignore[arg-type]
        lambda: maker.discovery(lives(), "book"),  # type: ignore[arg-type]
        lambda: discovers("finding"),  # type: ignore[arg-type]
        lambda: is_named(5),  # type: ignore[arg-type]
    ):
        with pytest.raises(InvalidValueError):
            bad()
