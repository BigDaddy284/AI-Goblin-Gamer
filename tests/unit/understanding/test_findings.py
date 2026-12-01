from __future__ import annotations

import dataclasses
from typing import Any

import pytest

from ai_goblin_gamer.core import Frame, InvalidValueError
from ai_goblin_gamer.understanding import (
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Judgement,
    Verdict,
    allowed_confidence,
)

C = Confidence


def seen(
    summary: str = "changed when hit", *, supports: bool = True, cheats: bool = False
) -> Evidence:
    return Evidence(
        EvidenceKind.MEMORY_CHANGE,
        summary,
        frames=(Frame(10), Frame(11)),
        supports=supports,
        with_cheats=cheats,
    )


def tried(trials: int = 1, *, supports: bool = True, cheats: bool = False) -> Evidence:
    return Evidence(
        EvidenceKind.EXPERIMENT,
        "walked into it from a save state",
        trials=trials,
        state="s1",
        supports=supports,
        with_cheats=cheats,
        details={"region": "RAM", "address": 18, "before": [3], "after": [2]},
    )


def finding(confidence: Confidence, *evidence: Evidence) -> Finding:
    return Finding("the value at RAM 0x0012", "goes down by one when hit", confidence, evidence)


# --- confidence ---------------------------------------------------------------------------


def test_confidence_order() -> None:
    assert [c.rank for c in (C.UNKNOWN, C.GUESS, C.MEDIUM, C.HIGH, C.CONFIRMED)] == [0, 1, 2, 3, 4]
    assert C.CONFIRMED > C.HIGH > C.MEDIUM > C.GUESS > C.UNKNOWN
    assert C.GUESS <= C.GUESS
    assert C.GUESS >= C.UNKNOWN
    assert C.UNKNOWN < C.GUESS
    assert min(C.HIGH, C.GUESS) is C.GUESS
    assert C.HIGH.__lt__(3) is NotImplemented
    with pytest.raises(TypeError):
        _ = C.HIGH < 3


@pytest.mark.parametrize(
    ("evidence", "expected"),
    [
        ((seen(),), C.MEDIUM),
        ((seen(), seen("again")), C.HIGH),
        ((tried(1),), C.MEDIUM),
        ((tried(2),), C.CONFIRMED),
        ((tried(1), tried(1)), C.CONFIRMED),
        ((tried(5), seen(supports=False)), C.MEDIUM),
        ((seen(), seen(), tried(1, supports=False)), C.MEDIUM),
        ((seen(supports=False),), C.GUESS),
        ((tried(3, supports=False),), C.GUESS),
        ((tried(1), tried(1, supports=False)), C.MEDIUM),
    ],
)
def test_allowed_confidence(evidence: tuple[Evidence, ...], expected: Confidence) -> None:
    assert allowed_confidence(evidence) is expected


# --- findings -----------------------------------------------------------------------------


@pytest.mark.parametrize("level", list(C))
def test_no_evidence_no_finding(level: Confidence) -> None:
    with pytest.raises(InvalidValueError, match="evidence trail"):
        finding(level)


def test_confidence_cannot_exceed_evidence() -> None:
    with pytest.raises(InvalidValueError, match="at most medium"):
        finding(C.CONFIRMED, seen())
    with pytest.raises(InvalidValueError, match="at most high"):
        finding(C.CONFIRMED, seen(), seen())
    with pytest.raises(InvalidValueError, match="at most guess"):
        finding(C.MEDIUM, seen(supports=False))
    assert finding(C.CONFIRMED, tried(2)).confidence is C.CONFIRMED
    assert finding(C.GUESS, tried(2)).confidence is C.GUESS  # the lab may be more careful


def test_not_found_needs_its_search_as_evidence() -> None:
    search = Evidence(
        EvidenceKind.RECORDING, "searched 600 frames; no byte moved with the hits", supports=False
    )
    nothing = Finding("lives", "not found", C.UNKNOWN, (search,))
    assert nothing.confidence is C.UNKNOWN
    assert nothing.contradicted
    assert not nothing.found_with_cheats


@pytest.mark.parametrize(
    "change",
    [
        {"subject": ""},
        {"subject": "   "},
        {"claim": 3},
        {"confidence": "high"},
        {"evidence": [seen()]},
        {"evidence": ("seen",)},
        {"judgements": [Judgement(Verdict.AGREE)]},
        {"judgements": ("yes",)},
        {"imported": 1},
    ],
)
def test_finding_fields_validated(change: dict[str, Any]) -> None:
    base = finding(C.MEDIUM, seen())
    with pytest.raises(InvalidValueError):
        dataclasses.replace(base, **change)


def test_found_with_cheats_set_and_cleared() -> None:
    cheated = finding(C.MEDIUM, seen(cheats=True))
    assert cheated.found_with_cheats
    still = cheated.with_evidence(seen("again", cheats=True))
    assert still.found_with_cheats
    clean = cheated.with_evidence(seen("rechecked without cheats"))
    assert not clean.found_with_cheats
    contradiction_only_clean = cheated.with_evidence(seen("no", supports=False))
    assert contradiction_only_clean.found_with_cheats


def test_with_evidence_rules() -> None:
    start = finding(C.MEDIUM, tried(1))
    more = start.with_evidence(tried(1))
    assert more.confidence is C.MEDIUM  # never raised by itself
    assert len(more.evidence) == 2
    assert start.with_evidence(tried(1), confidence=C.CONFIRMED).confidence is C.CONFIRMED
    with pytest.raises(InvalidValueError):
        start.with_evidence(seen(), confidence=C.CONFIRMED)
    confirmed = finding(C.CONFIRMED, tried(3))
    doubted = confirmed.with_evidence(seen("went up instead", supports=False))
    assert doubted.confidence is C.MEDIUM
    assert doubted.contradicted
    assert confirmed.confidence is C.CONFIRMED  # the original is untouched
    assert start.with_evidence().evidence == start.evidence


def test_judgements_never_count_as_evidence() -> None:
    weak = finding(C.GUESS, seen(supports=False))
    agreed = weak.judged(Judgement(Verdict.AGREE, "looks right to me"))
    assert agreed.confidence is C.GUESS
    assert agreed.evidence == weak.evidence
    assert agreed.judgements == (Judgement(Verdict.AGREE, "looks right to me"),)
    with pytest.raises(InvalidValueError):
        agreed.with_evidence(confidence=C.MEDIUM)  # still only a contradiction
    corrected = agreed.judged(Judgement(Verdict.CORRECT, "it's the timer"))
    assert len(corrected.judgements) == 2
    kept = corrected.with_evidence(seen())
    assert kept.judgements == corrected.judgements
    rejected = kept.judged(Judgement(Verdict.REJECT))
    assert rejected.confidence is kept.confidence


@pytest.mark.parametrize(
    "make",
    [
        lambda: Judgement("agree"),  # type: ignore[arg-type]
        lambda: Judgement(Verdict.AGREE, None),  # type: ignore[arg-type]
        lambda: Judgement(Verdict.CORRECT),
        lambda: Judgement(Verdict.CORRECT, "  "),
    ],
)
def test_judgement_validated(make: Any) -> None:
    with pytest.raises(InvalidValueError):
        make()


def test_imported_flag_kept() -> None:
    imported = Finding("x", "y", C.MEDIUM, (seen(),), imported=True)
    assert imported.with_evidence(seen()).imported
    assert imported.judged(Judgement(Verdict.AGREE)).imported


# --- evidence -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "change",
    [
        {"kind": "experiment"},
        {"summary": ""},
        {"summary": None},
        {"frames": [Frame(1)]},
        {"frames": (1,)},
        {"trials": -1},
        {"trials": True},
        {"trials": 1.0},
        {"kind": EvidenceKind.EXPERIMENT, "trials": 0},
        {"kind": EvidenceKind.SAVE_STATE, "state": None},
        {"state": ""},
        {"state": 5},
        {"supports": 1},
        {"with_cheats": None},
        {"details": [1, 2]},
        {"details": {1: "x"}},
        {"details": {"x": object()}},
        {"details": {"x": float("nan")}},
        {"details": {"x": {"y": [float("inf")]}}},
        {"details": {"x": b"bytes"}},
    ],
)
def test_evidence_validated(change: dict[str, Any]) -> None:
    fields: dict[str, Any] = {
        "kind": EvidenceKind.MEMORY_CHANGE,
        "summary": "changed",
        "frames": (Frame(1),),
        "trials": 0,
        "state": None,
        "supports": True,
        "with_cheats": False,
        "details": {},
    }
    fields.update(change)
    with pytest.raises(InvalidValueError):
        Evidence(**fields)


def test_save_state_and_screen_evidence() -> None:
    state = Evidence(EvidenceKind.SAVE_STATE, "loaded before the jump", state="s4")
    screen = Evidence(EvidenceKind.SCREEN_CHANGE, "flash across the screen", frames=(Frame(3),))
    assert finding(C.HIGH, state, screen).confidence is C.HIGH


def test_details_are_copied_and_frozen() -> None:
    raw: dict[str, Any] = {"address": 18, "values": [1, 2.5, None, True], "nested": {"a": "b"}}
    evidence = Evidence(EvidenceKind.MEMORY_CHANGE, "x", details=raw)
    raw["address"] = 99
    raw["values"].append(3)
    assert evidence.details["address"] == 18
    assert evidence.details["values"] == (1, 2.5, None, True)
    assert evidence.details["nested"]["a"] == "b"
    with pytest.raises(TypeError):
        evidence.details["address"] = 1  # type: ignore[index]
    with pytest.raises(TypeError):
        evidence.details["nested"]["a"] = "c"


def test_immutable() -> None:
    e = seen()
    f = finding(C.MEDIUM, e)
    with pytest.raises(AttributeError):
        e.summary = "other"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        f.confidence = C.CONFIRMED  # type: ignore[misc]


def test_marked_with_cheats() -> None:
    original = finding(C.CONFIRMED, tried(2), seen())
    marked = original.marked_with_cheats()
    assert all(e.with_cheats for e in marked.evidence)
    assert marked.found_with_cheats
    assert marked.confidence is C.CONFIRMED
    assert (marked.subject, marked.claim, marked.judgements) == (
        original.subject,
        original.claim,
        original.judgements,
    )
    assert not original.found_with_cheats
    assert marked.evidence[0].details == original.evidence[0].details
