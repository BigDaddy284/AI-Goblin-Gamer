"""Plain words for findings (T-601): names for places, rewriting, kinds, evidence lines.

Hand-made findings shaped like the lab's; no game facts.
"""

from __future__ import annotations

import pytest

from ai_goblin_gamer.core import Frame, GameId, InvalidValueError
from ai_goblin_gamer.ui.map_model import game_map
from ai_goblin_gamer.ui.wording import (
    OTHER,
    VALUES,
    Wording,
    badge,
    details_lines,
    kind_of,
    marks,
)
from ai_goblin_gamer.understanding import (
    BIG_CHANGE,
    END_OF_GAME,
    END_OF_LEVEL,
    Change,
    Confidence,
    EventKind,
    Evidence,
    EvidenceKind,
    Finding,
    Judgement,
    Notebook,
    Occurrence,
    RelationKind,
    Relationship,
    Verdict,
)
from ai_goblin_gamer.understanding.relationships import Support

GAME = GameId("TEST", "crc32", "06010000")


def place(region: str, address: int, size: int = 1, **extra: object) -> dict[str, object]:
    return {"region": region, "address": address, "size": size, "order": None, **extra}


def seen(
    subject: str,
    claim: str,
    details: dict[str, object] | None = None,
    *,
    level: Confidence = Confidence.MEDIUM,
    summary: str = "watched 900 frames",
    supports: bool = True,
    with_cheats: bool = False,
    imported: bool = False,
) -> Finding:
    count = {Confidence.CONFIRMED: 2, Confidence.HIGH: 2}.get(level, 1)
    evidence = tuple(
        Evidence(
            EvidenceKind.EXPERIMENT if level is Confidence.CONFIRMED else EvidenceKind.RECORDING,
            summary,
            frames=(Frame(10 + n),),
            trials=2 if level is Confidence.CONFIRMED else 0,
            supports=supports,
            with_cheats=with_cheats,
            details=details or {},
        )
        for n in range(count)
    )
    if not supports:
        level = Confidence.UNKNOWN
    return Finding(subject, claim, level, evidence, imported=imported)


def book(*findings: Finding) -> Notebook:
    notebook = Notebook(GAME)
    for finding in findings:
        notebook.record(finding)
    return notebook


def health() -> Finding:
    details = place("RAM", 0x1D7, named="RAM 0x01D7", role="health")
    return seen(
        "role: health",
        "RAM 0x01D7 is health: when it runs out, RAM 0x01C1 goes down",
        details,
        level=Confidence.CONFIRMED,
        summary="held RAM 0x01D7 at 0: RAM 0x01C1 went down every time",
    )


def lives() -> Finding:
    details = place("RAM", 0x1C1, named="RAM 0x01C1", role="lives")
    return seen(
        "role: lives",
        "RAM 0x01C1 is lives: it goes down when RAM 0x01D7 runs out",
        details,
        level=Confidence.CONFIRMED,
    )


def level_end() -> Finding:
    details = place("RAM", 0x14A, value_subject="RAM 0x014A", after=2)
    return seen(
        END_OF_LEVEL, "a level ends when RAM 0x014A goes up", details, level=Confidence.HIGH
    )


def candidate(address: int, claim: str = "it switches between 0 and 1") -> Finding:
    return seen(f"RAM 0x{address:04X}", claim, place("RAM", address, kind="bounded value"))


# --- names ------------------------------------------------------------------------------------


def test_named_values_go_by_their_names_and_the_rest_by_number_in_address_order() -> None:
    notebook = book(
        candidate(0x50),
        candidate(0x20),
        health(),
        lives(),
        level_end(),
        seen("relationship: RAM 0x0050 goes up when RAM 0x0030 is at 2", "RAM 0x0050 goes up"),
    )
    wording = Wording(notebook)
    assert wording.name("RAM 0x01D7") == "health"
    assert wording.name("RAM 0x01C1") == "lives"
    assert wording.name("RAM 0x014A") == "the level counter"
    assert wording.name("RAM 0x0020") == "value 1"
    assert wording.name("RAM 0x0030") == "value 2"  # only mentioned, still numbered
    assert wording.name("RAM 0x0050") == "value 3"
    assert wording.name("RAM 0x9999") == "RAM 0x9999"  # never mentioned: left as it is


def test_the_same_place_has_the_same_name_everywhere() -> None:
    notebook = book(candidate(0x50), candidate(0x20), health(), lives())
    first = Wording(notebook)
    again = Wording(book(lives(), health(), candidate(0x20), candidate(0x50)))
    assert first.names == again.names
    text = "RAM 0x0050 went up when RAM 0x01D7 ran out, then RAM 0x0050 fell"
    assert first.plain(text) == "value 2 went up when health ran out, then value 2 fell"


def test_other_names_the_lab_gave() -> None:
    notebook = book(
        seen("setting: RAM 0x0005", "it is set by the opening screens", place("RAM", 5)),
        seen("setting: RAM 0x0004", "it is set by the opening screens", place("RAM", 4)),
        seen("kinds of hit: RAM 0x0006", "health went down only while RAM 0x0006 was 1"),
        seen("input copy: RAM 0x0118", "every button changes it"),
        seen("steady countdown: RAM 0x0040", "it went down like a clock"),
        seen("steady countdown: RAM 0x0041", "nothing", supports=False),  # not found
    )
    wording = Wording(notebook)
    assert wording.name("RAM 0x0004") == "setting 1"
    assert wording.name("RAM 0x0005") == "setting 2"
    assert wording.name("RAM 0x0006") == "what tells hits apart"
    assert wording.name("RAM 0x0118") == "the pad copy"
    assert wording.name("RAM 0x0040") == "timer"  # only one: no number
    assert wording.name("RAM 0x0041") == "value 1"  # the lab didn't find it is a timer


def test_a_guess_doesnt_name_a_value() -> None:
    weak = seen("setting: RAM 0x0004", "maybe", place("RAM", 4), level=Confidence.GUESS)
    assert Wording(book(weak)).name("RAM 0x0004") == "value 1"


def test_ranges_and_regions_with_spaces() -> None:
    notebook = book(
        seen("RAM 0x0087-0x0088", "a number in 2 bytes", place("RAM", 0x87, 2)),
        seen("System Bus 0x0010", "it counts up", place("System Bus", 0x10)),
        seen("relationship: RAM 0x0087 goes up", "RAM 0x0087 goes up when System Bus 0x0010 is 0"),
    )
    wording = Wording(notebook)
    assert wording.name("RAM 0x0087") == "value 1"
    assert wording.name("RAM 0x0087-0x0088") == "value 2"
    assert wording.name("System Bus 0x0010") == "value 3"
    assert wording.plain("RAM 0x0087-0x0088 and System Bus 0x0010") == "value 2 and value 3"
    assert wording.plain("not a place: 0x10, ram 0x0010, XRAM 0x0087") == (
        "not a place: 0x10, ram 0x0010, XRAM 0x0087"
    )
    assert wording.span("RAM 0x0087-0x0088") == ("RAM", 0x87, 0x88)
    assert wording.span("System Bus 0x0010") == ("System Bus", 0x10, 0x10)
    for text in ("ram 0x0010", "RAM 0x10", "RAM 0x0010 and more", ""):
        assert wording.span(text) is None


# --- plain words ------------------------------------------------------------------------------


def test_no_address_on_the_surface() -> None:
    notebook = book(candidate(0x50), health(), lives(), level_end())
    wording = Wording(notebook)
    for finding in notebook:
        assert "0x" not in wording.claim(finding)
        for evidence in finding.evidence:
            assert "0x" not in wording.evidence_line(evidence, own=wording.own_place(finding))


def test_a_value_says_which_and_a_role_calls_its_own_value_this_value() -> None:
    notebook = book(candidate(0x50), health(), lives())
    wording = Wording(notebook)
    assert wording.claim(notebook.get("RAM 0x0050")) == "value 1: it switches between 0 and 1"  # type: ignore[arg-type]
    assert wording.claim(health()) == "this value is health: when it runs out, lives goes down"


def test_kinds_from_the_subject() -> None:
    cases = {
        "role: health": "What a value is",
        "button Jump held, from frame 100": "Controls",
        "input copy: RAM 0x0118": "Controls",
        "event: RAM 0x0050 goes up": "Events",
        "relationship: RAM 0x0050 goes up": "Links",
        END_OF_LEVEL: "Finish signals",
        END_OF_GAME: "Finish signals",
        "progress: RAM 0x014A": "Progress",
        "reached with cheats: RAM 0x014A": "Scouting",
        "setting: RAM 0x0004": "Settings",
        "settings": "Settings",
        "kinds of hit: RAM 0x0006": "Hits",
        "kinds of hit": "Hits",
        "stage: RAM 0x014A at 1": "Stages",
        "stages": "Stages",
        "how play starts": "Starting play",
        "measured: hold Jump on RAM 0x0050": "Measurements",
        "escapes: hold Jump": "Measurements",
        "escapes: nothing": "Measurements",
        "RAM 0x0050": VALUES,
        "RAM 0x0087-0x0088": VALUES,
        "something new": OTHER,
    }
    for subject, kind in cases.items():
        assert kind_of(seen(subject, "a claim")) == kind, subject


def test_badges_and_marks() -> None:
    assert [badge(c) for c in Confidence] == ["Confirmed", "High", "Medium", "Guess", "Not found"]
    assert marks(candidate(0x50)) == ()
    assert marks(seen("RAM 0x0050", "x", with_cheats=True)) == ("found with cheats",)
    assert marks(seen("RAM 0x0050", "x", imported=True)) == ("imported",)
    against = Evidence(EvidenceKind.EXPERIMENT, "it didn't happen again", trials=1, supports=False)
    assert marks(candidate(0x50).with_evidence(against)) == ("contradicted",)
    assert marks(seen("role: continues", "not found", supports=False)) == ()  # just not found


def test_evidence_lines() -> None:
    wording = Wording(book(health(), lives()))
    tried = Evidence(EvidenceKind.EXPERIMENT, "held RAM 0x01D7 at 0", trials=2, with_cheats=True)
    assert wording.evidence_line(tried) == (
        "Experiment (2 tries, with cheats on): held health at 0"
    )
    assert wording.evidence_line(tried, own="RAM 0x01D7") == (
        "Experiment (2 tries, with cheats on): held this value at 0"
    )
    once = Evidence(EvidenceKind.RECORDING, "it went up", frames=(Frame(3),), trials=1)
    assert wording.evidence_line(once) == "Recorded play (1 try, 1 frame): it went up"
    many = Evidence(EvidenceKind.MEMORY_CHANGE, "it changed", frames=(Frame(1), Frame(2)))
    assert wording.evidence_line(many) == "Memory change (2 frames): it changed"
    against = Evidence(EvidenceKind.SAVE_STATE, "it didn't", trials=1, state="s", supports=False)
    assert wording.evidence_line(against) == "Against it. Save state (1 try): it didn't"


def test_details_keep_the_raw_record() -> None:
    finding = health().judged(Judgement(Verdict.AGREE, "checked again"))
    evidence = Evidence(
        EvidenceKind.SAVE_STATE,
        "from the saved moment",
        frames=tuple(Frame(n) for n in range(10)),
        trials=1,
        state="state-7",
        supports=False,
    )
    found = finding.with_evidence(evidence)
    lines = details_lines(found)
    assert lines[:3] == (
        "subject: role: health",
        "claim: RAM 0x01D7 is health: when it runs out, RAM 0x01C1 goes down",
        f"confidence: {found.confidence.value}",
    )
    text = "\n".join(lines)
    assert "  named: RAM 0x01D7" in text
    assert "  region: RAM" in text
    assert "  with cheats: no" not in text
    assert "  frames: 0, 1, 2, 3, 4, 5, 6, 7 and 2 more" in text
    assert "  save state: state-7" in text
    assert "  supports: no" in text
    assert "judged: agree: checked again" in text
    assert "imported: yes" in "\n".join(details_lines(seen("RAM 0x0001", "x", imported=True)))
    nested = seen("RAM 0x0001", "x", {"effect": (("RAM 0x0002", "goes down"),), "m": {"a": 1}})
    assert "  effect: [[RAM 0x0002, goes down]]" in details_lines(nested)
    assert "  m: {a: 1}" in details_lines(nested)


# --- invalid input ----------------------------------------------------------------------------


def test_invalid_input_refused() -> None:
    wording = Wording(book())
    for call in (
        lambda: Wording("notebook"),  # type: ignore[arg-type]
        lambda: wording.name(5),  # type: ignore[arg-type]
        lambda: wording.span(5),  # type: ignore[arg-type]
        lambda: wording.plain(None),  # type: ignore[arg-type]
        lambda: wording.evidence_line("x"),  # type: ignore[arg-type]
        lambda: kind_of("x"),  # type: ignore[arg-type]
        lambda: badge("high"),  # type: ignore[arg-type]
        lambda: marks(None),  # type: ignore[arg-type]
        lambda: details_lines(1),  # type: ignore[arg-type]
    ):
        with pytest.raises(InvalidValueError):
            call()


def test_wording_never_changes_the_notebook() -> None:
    notebook = book(candidate(0x50), health(), lives(), level_end())
    before = [(f.subject, f.claim, f.confidence, f.evidence) for f in notebook]
    wording = Wording(notebook)
    for finding in notebook:
        wording.claim(finding)
        details_lines(finding)
    assert [(f.subject, f.claim, f.confidence, f.evidence) for f in notebook] == before


def test_numbers_follow_the_address_not_the_spelling() -> None:
    notebook = book(
        seen("RDRAM 0x10000", "it counts up", place("RDRAM", 0x10000)),
        seen("RDRAM 0x2000", "it counts up", place("RDRAM", 0x2000)),
    )
    wording = Wording(notebook)
    assert wording.name("RDRAM 0x2000") == "value 1"
    assert wording.name("RDRAM 0x10000") == "value 2"


def test_a_value_named_by_its_own_claim_is_this_value() -> None:
    wording = Wording(book(health(), lives()))
    assert wording.plain("RAM 0x01D7 is health, so RAM 0x01C1 is lives") == (
        "this value is health, so this value is lives"
    )
    assert wording.plain("RAM 0x01D7 is low") == "health is low"


def test_t4_a_big_change_has_no_place_and_reads_plainly() -> None:
    """T-711 T4 (AC 4): the interface's words for a big change and for a relationship with
    one: kinds Events and Links, no place, "many values" never taken for a place or named."""
    changes = tuple(Change(f"RAM 0x{n:04X}", Frame(40), 0, 1) for n in range(30))
    event = EventKind(BIG_CHANGE, (Occurrence(changes), Occurrence(changes))).to_finding()
    supports = tuple(Support((Frame(f),), f"seen at {f}", value=0) for f in (40, 90))
    link = Relationship(
        RelationKind.AT_LIMIT, BIG_CHANGE, None, "RAM 0x0001", "lowest", 0, supports
    ).to_finding()
    notebook = book(candidate(1), event, link)
    wording = Wording(notebook)
    assert kind_of(event) == "Events"
    assert kind_of(link) == "Links"
    assert wording.own_place(event) is None
    assert wording.own_place(link) is None
    assert wording.says(event) == "many values change at once, seen 2 times"
    assert wording.says(link) == (
        "many values change at once only when value 1 is at its lowest value (0), "
        "every time (2 times)"
    )
    assert wording.evidence_line(event.evidence[0]).endswith("30 values changed at once")
    assert all("many values" not in name for name in wording.names)
    assert details_lines(event)
    groups = game_map(notebook)
    assert all(e.subject not in (event.subject, link.subject) for g in groups for e in g.entries)
