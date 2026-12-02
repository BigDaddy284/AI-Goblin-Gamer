"""The game map (T-602): what the lab knows, grouped. Hand-made findings shaped like the lab's."""

from __future__ import annotations

import pytest

from ai_goblin_gamer.core import Frame, GameId, InvalidValueError
from ai_goblin_gamer.ui.map_model import GROUPS, MapGroup, game_map, is_named
from ai_goblin_gamer.ui.wording import VALUES, kind_of
from ai_goblin_gamer.understanding import (
    END_OF_GAME,
    END_OF_LEVEL,
    HITS,
    PLAY_START,
    SETTINGS,
    STAGES,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
)

GAME = GameId("TEST", "crc32", "06020000")


def found(
    subject: str,
    claim: str,
    details: dict[str, object] | None = None,
    *,
    level: Confidence = Confidence.MEDIUM,
    supports: bool = True,
    with_cheats: bool = False,
) -> Finding:
    count = 2 if level in (Confidence.CONFIRMED, Confidence.HIGH) else 1
    evidence = tuple(
        Evidence(
            EvidenceKind.EXPERIMENT,
            "tried",
            frames=(Frame(n),),
            trials=2,
            supports=supports,
            with_cheats=with_cheats,
            details=details or {},
        )
        for n in range(count)
    )
    return Finding(subject, claim, level if supports else Confidence.UNKNOWN, evidence)


def place(address: int, **extra: object) -> dict[str, object]:
    return {"region": "RAM", "address": address, "size": 1, "order": None, **extra}


def role(name: str, address: int) -> Finding:
    at = f"RAM 0x{address:04X}"
    details = place(address, named=at, role=name)
    return found(f"role: {name}", f"{at} is {name}", details, level=Confidence.CONFIRMED)


def value(address: int) -> Finding:
    return found(f"RAM 0x{address:04X}", "it switches between 0 and 1", place(address))


def full() -> Notebook:
    book = Notebook(GAME)
    for finding in (
        role("health", 0x30),
        role("lives", 0x31),
        found("role: continues", "not found: no value seen to be continues", supports=False),
        value(0x30),  # health's own value: on the map once, as health
        value(0x40),
        value(0x10),
        found("kinds of hit: RAM 0x0006", "health went down only while RAM 0x0006 was 1"),
        found(
            END_OF_LEVEL,
            "a level ends when RAM 0x0020 goes up",
            place(0x20, value_subject="RAM 0x0020"),
            level=Confidence.HIGH,
        ),
        found(END_OF_GAME, "not seen yet", supports=False),
        found("progress: RAM 0x0020", "goes up only when the scene changes"),
        found("stage: RAM 0x0020 at 10", "the stage at RAM 0x0020 10 ends on its own"),
        found("stage: RAM 0x0020 at 2", "the stage at RAM 0x0020 2 ends on its own"),
        found("reached with cheats: RAM 0x0020", "reached 3", with_cheats=True),
        found("button Jump held, from frame 100", "it changed 3 memory bytes"),
        found("button A tapped, from frame 100", "it changed 1 memory byte"),
        found("input copy: RAM 0x0050", "every button changes it"),
        found("setting: RAM 0x0004", "the opening screens set it"),
        found("steady countdown: RAM 0x0060", "it went down like a clock"),
        found("event: RAM 0x0040 goes up", "RAM 0x0040 goes up, seen 3 times"),
        found("relationship: RAM 0x0040 goes up when RAM 0x0010 is 0", "RAM 0x0040 goes up"),
    ):
        book.record(finding)
    return book


def by_name(groups: tuple[MapGroup, ...]) -> dict[str, list[tuple[str, str]]]:
    return {g.name: [(e.name, e.says) for e in g.entries] for g in groups}


def test_groups_in_the_designs_order_with_their_entries() -> None:
    groups = game_map(full())
    assert tuple(g.name for g in groups) == GROUPS
    shown = by_name(groups)
    assert shown["Player"] == [
        ("Health", "this value is health"),
        ("Lives", "this value is lives"),
        ("Continues", "not found: no value seen to be continues"),
    ]
    assert shown["Enemies"] == [
        ("What tells hits apart", "health went down only while this value was 1")
    ]
    assert shown["Items"] == []  # nothing the lab can find yet: said honestly
    assert shown["Progress"] == [
        ("End of a level", "a level ends when the level counter goes up"),
        ("End of the game", "not seen yet"),
        ("The level counter", "goes up only when the scene changes"),
        ("The stage at 2", "the stage at the level counter 2 ends on its own"),
        ("The stage at 10", "the stage at the level counter 10 ends on its own"),
        ("Reached with cheats: the level counter", "reached 3"),
    ]
    assert shown["Controls"] == [
        ("A tapped", "it changed 1 memory byte"),
        ("Jump held", "it changed 3 memory bytes"),
        ("The pad copy", "every button changes it"),
    ]
    assert shown["Game setup"] == [("Setting", "the opening screens set it")]
    assert shown["Other values"] == [
        ("Timer", "it went down like a clock"),
        ("Value 1", "it switches between 0 and 1"),
        ("Value 2", "it switches between 0 and 1"),
    ]


def test_confidence_marks_and_places() -> None:
    entries = {e.subject: e for g in game_map(full()) for e in g.entries}
    health = entries["role: health"]
    assert health.confidence is Confidence.CONFIRMED
    assert health.place == "RAM 0x0030"
    assert entries["role: continues"].confidence is Confidence.UNKNOWN
    assert entries["role: continues"].place is None
    assert entries[END_OF_LEVEL].place == "RAM 0x0020"
    assert entries["reached with cheats: RAM 0x0020"].marks == ("found with cheats",)
    assert entries["button Jump held, from frame 100"].place is None
    assert entries["RAM 0x0010"].place == "RAM 0x0010"


def test_every_value_once_and_no_events_or_links() -> None:
    entries = [e for g in game_map(full()) for e in g.entries]
    subjects = [e.subject for e in entries]
    assert len(subjects) == len(set(subjects))
    assert "RAM 0x0030" not in subjects  # shown as health
    assert {"RAM 0x0010", "RAM 0x0040"} <= set(subjects)
    assert not any(s.startswith(("event: ", "relationship: ")) for s in subjects)
    places = [e.place for e in entries if e.subject.startswith(("role: ", "RAM "))]
    assert len(places) == len(set(places))


def test_hits_looked_for_but_not_found_shows_under_enemies() -> None:
    book = Notebook(GAME)
    book.record(found("kinds of hit", "not found: no value tells the hits apart", supports=False))
    groups = by_name(game_map(book))
    assert groups["Enemies"] == [
        ("What tells hits apart", "not found: no value tells the hits apart")
    ]


def test_an_empty_notebook_has_every_group_empty() -> None:
    groups = game_map(Notebook(GAME))
    assert tuple(g.name for g in groups) == GROUPS
    assert all(g.entries == () for g in groups)


def test_no_address_in_names_or_words() -> None:
    for group in game_map(full()):
        for entry in group.entries:
            assert "0x" not in entry.name
            assert "0x" not in entry.says


def test_is_named_says_which_subjects_the_map_lists_by_name() -> None:
    """T-613b: every subject on the Map but a plain value is named; nothing else is."""
    other = Notebook(GAME)  # the ones shown only when the full book has none of a kind
    for subject in (HITS, STAGES, PLAY_START, SETTINGS):
        other.record(found(subject, "looked; none fits", supports=False))
    for book in (full(), other):
        # timers are listed by name among the other values; the rest there are plain
        plain = {f.subject for f in book if kind_of(f) == VALUES and "countdown" not in f.subject}
        shown = [e.subject for g in game_map(book) for e in g.entries]
        for subject in shown:
            assert is_named(subject) == (subject not in plain), subject
        for finding in book:
            if finding.subject not in shown:  # events and links are not on the Map
                assert not is_named(finding.subject), finding.subject
    assert set(game_map(other)[0].entries) == set()
    assert {e.subject for g in game_map(other) for e in g.entries} == {
        HITS,
        STAGES,
        PLAY_START,
        SETTINGS,
    }
    assert len([s for s in (f.subject for f in full()) if is_named(s)]) == 15


def test_invalid_input_refused() -> None:
    with pytest.raises(InvalidValueError):
        game_map("notebook")  # type: ignore[arg-type]
