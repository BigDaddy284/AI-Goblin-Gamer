"""T-753a: "no lives lost" is judged by the value proven to go down at a setback.

Where step 2 proved the value that goes down at a setback (the lab's own confirmed ``SETBACK``
finding), the challenge's needs and the referee read "no lives lost" off that value, not off the
older lives naming; with no proven value, exactly as before. Every notebook and recording here
is made by hand in the test: health at RAM 1, the lives naming at RAM 2, continues at RAM 3,
the proven value at RAM 5 and progress at RAM 0x10. Nothing in it is any real game's.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import pytest

from ai_goblin_gamer.adapters import WriteRecord
from ai_goblin_gamer.challenges import (
    Challenge,
    Finish,
    Need,
    Outcome,
    Rule,
    RuleKind,
    RunRecord,
    Verdict,
    judge,
    lives_place,
    needs,
    offer_rules,
)
from ai_goblin_gamer.challenges import model as challenge_model
from ai_goblin_gamer.challenges import referee as challenge_referee
from ai_goblin_gamer.core import Frame, GameId, InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord, Recording
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    SETBACK,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    ProofVerdict,
    Role,
    SetbackCandidate,
    SetbackProof,
    SetbackRound,
    SetbackSearch,
    role_place,
)

GAME = GameId("TEST", "crc32", "00000753")
H, L, C, S, P = 1, 2, 3, 5, 0x10
ROLES = {Role.HEALTH: H, Role.LIVES: L, Role.CONTINUES: C}
PROVEN = "RAM 0x0005"
CLAIM = (
    "RAM 0x0005 goes down at a setback: in a long play of 3,000 frames it fell at 3 of the 6 "
    "times the game gave control back by itself and at 3 of the 3 times a go ended, and changed "
    "0 times while in control; avoiding the setback at 2 of them kept it the same"
)
NEW_REASON = f"what goes down at a setback is proven: {CLAIM}"


# --- notebooks ----------------------------------------------------------------------------------


def _place(address: int, **extra: object) -> dict[str, object]:
    return {"region": "RAM", "address": address, "size": 1, "order": None, **extra}


def _finding(subject: str, claim: str, level: Confidence, details: dict[str, object]) -> Finding:
    evidence = [
        Evidence(EvidenceKind.RECORDING, "seen", frames=(Frame(1),), details=details),
        Evidence(EvidenceKind.RECORDING, "seen again", frames=(Frame(2),), details=details),
    ]
    if level is Confidence.CONFIRMED:
        evidence.append(
            Evidence(EvidenceKind.EXPERIMENT, "set", trials=2, with_cheats=True, details=details)
        )
    return Finding(subject, claim, level, tuple(evidence))


def setback_finding(region: str = "RAM") -> Finding:
    """A confirmed ``SETBACK`` finding from a round made by hand (the value at RAM 5)."""
    candidate = SetbackCandidate(region, S, 6, 0, 0, 0, (0, 1, 2), 1, 3, 3, fell_from=3)
    proof = SetbackProof(ProofVerdict.PROVED, (0, 1), 12, 6, 0, 0, 6, 1_200)
    found = SetbackRound(
        3_000, 0, 3_000, 40, 9, 0, False, (candidate,), (proof,), 3, (400, 1_600, 2),
        (1_600, 3_200, 4_800),
    )  # fmt: skip
    return SetbackSearch((found,)).to_finding()


def unconfirmed(finding: Finding) -> Finding:
    return Finding(finding.subject, finding.claim, Confidence.MEDIUM, finding.evidence)


def imported(finding: Finding) -> Finding:
    return Finding(finding.subject, finding.claim, finding.confidence, finding.evidence, (), True)


def damaged(finding: Finding, **changed: Any) -> Finding:
    """The finding with every recorded play's details changed (a key given None is left out)."""
    evidence = []
    for item in finding.evidence:
        if item.kind is EvidenceKind.RECORDING:
            details = {k: v for k, v in item.details.items() if k not in changed}
            details.update({k: v for k, v in changed.items() if v is not None})
            evidence.append(dataclasses.replace(item, details=details))
        else:
            evidence.append(item)
    return dataclasses.replace(finding, evidence=tuple(evidence))


def notebook(
    setback: Finding | None = None,
    *,
    lives: Confidence | None = Confidence.CONFIRMED,
    level: bool = True,
) -> Notebook:
    """Health and continues confirmed, the lives naming at ``lives`` (None: not named), a level
    end, and ``setback`` when given."""
    book = Notebook(GAME)
    if level:
        details = _place(P, value_subject="RAM 0x0010", after=2)
        book.record(_finding(END_OF_LEVEL, "a level ends", Confidence.HIGH, details))
    for role, address in ROLES.items():
        confidence = lives if role is Role.LIVES else Confidence.CONFIRMED
        if confidence is None:
            continue
        subject = f"RAM 0x{address:04X}"
        details = _place(address, named=subject, role=role.value)
        book.record(_finding(role.subject, f"{subject} is {role.value}", confidence, details))
    if setback is not None:
        book.record(setback)
    return book


# --- runs ---------------------------------------------------------------------------------------


def run(
    changes: Callable[[int, bytearray], None] | None = None,
    *,
    frames: int = 100,
    finish_at: int | None = 80,
    regions: tuple[str, ...] = ("RAM",),
    **kwargs: object,
) -> RunRecord:
    recording = Recording(GAME, regions)
    for i in range(frames + 1):
        ram = bytearray(32)
        ram[H], ram[L], ram[C], ram[S], ram[P] = 5, 3, 2, 3, 1
        if finish_at is not None and i >= finish_at:
            ram[P] = 2
        if changes is not None:
            changes(i, ram)
        memory = {region: bytes(ram) for region in regions}
        recording._append(FrameRecord(Frame(1000 + i), frozenset(), memory))
    options: dict[str, object] = {"writes": (), "clean_start": True, **kwargs}
    return RunRecord(recording, **options)  # type: ignore[arg-type]


def falls(address: int, at: int, to: int = 2) -> Callable[[int, bytearray], None]:
    def change(i: int, ram: bytearray) -> None:
        if i >= at:
            ram[address] = to

    return change


def both(*changes: Callable[[int, bytearray], None]) -> Callable[[int, bytearray], None]:
    def change(i: int, ram: bytearray) -> None:
        for one in changes:
            one(i, ram)

    return change


NO_LIVES = Challenge("no lives lost", Finish.LEVEL, (Rule(RuleKind.NO_LIVES_LOST),))
ALL = Challenge(
    "everything",
    Finish.LEVEL,
    (Rule(RuleKind.NO_DAMAGE), Rule(RuleKind.NO_LIVES_LOST), Rule(RuleKind.NO_CONTINUES)),
)
PASSED = Verdict(
    Outcome.PASSED, "finish a level at frame 1080; every rule held on every frame", Frame(1080)
)


def lives_need(book: Notebook) -> Need:
    found = needs(NO_LIVES, book)
    assert [n.part for n in found] == ["finish a level", "no lives lost", "no cheats"]
    return found[1]


# --- AC 1: the proven value is read -------------------------------------------------------------


def test_ac1_the_claim_is_the_round_s() -> None:
    finding = setback_finding()
    assert finding.subject == SETBACK
    assert finding.confidence is Confidence.CONFIRMED
    assert finding.claim == CLAIM


def test_ac1_lives_place_is_the_proven_value() -> None:
    book = notebook(setback_finding())
    named = lives_place(book)
    assert named is not None
    subject, place, confidence = named
    assert subject == PROVEN
    assert (place["region"], place["address"], place["size"]) == ("RAM", S, 1)
    assert confidence is Confidence.CONFIRMED
    # the lives naming is still there, at another place
    lives = role_place(book, Role.LIVES)
    assert lives is not None
    assert lives[0] == "RAM 0x0002"


@pytest.mark.parametrize(
    "lives", [Confidence.CONFIRMED, Confidence.MEDIUM, None], ids=["confirmed", "medium", "none"]
)
def test_ac1_the_need_is_met_with_the_new_words(lives: Confidence | None) -> None:
    book = notebook(setback_finding(), lives=lives)
    assert lives_need(book) == Need("no lives lost", True, NEW_REASON)
    assert RuleKind.NO_LIVES_LOST in offer_rules(book)


def test_ac1_only_the_lives_naming_falls_the_rule_holds() -> None:
    book = notebook(setback_finding())
    assert judge(NO_LIVES, book, run(falls(L, 40))) == PASSED
    assert judge(NO_LIVES, book, run()) == PASSED


def test_ac1_the_proven_value_falls_the_rule_breaks_at_that_frame() -> None:
    book = notebook(setback_finding())
    verdict = judge(NO_LIVES, book, run(falls(S, 40)))
    assert verdict == Verdict(
        Outcome.FAILED,
        "at frame 1040: lives (RAM 0x0005) went down from 3 to 2",
        Frame(1040),
        "no lives lost",
    )


def test_ac1_both_fall_the_proven_value_s_frame_is_named() -> None:
    book = notebook(setback_finding())
    verdict = judge(NO_LIVES, book, run(both(falls(L, 20, 1), falls(S, 60, 0))))
    assert verdict == Verdict(
        Outcome.FAILED,
        "at frame 1060: lives (RAM 0x0005) went down from 3 to 0",
        Frame(1060),
        "no lives lost",
    )


def test_ac1_a_fall_after_the_finish_is_not_counted() -> None:
    book = notebook(setback_finding())
    assert judge(NO_LIVES, book, run(falls(S, 90))) == PASSED


def test_ac1_with_the_lives_naming_only_medium_the_proven_value_still_judges() -> None:
    book = notebook(setback_finding(), lives=Confidence.MEDIUM)
    assert judge(NO_LIVES, book, run(falls(L, 40))) == PASSED
    verdict = judge(NO_LIVES, book, run(falls(S, 40)))
    assert verdict.outcome is Outcome.FAILED
    assert verdict.reason == "at frame 1040: lives (RAM 0x0005) went down from 3 to 2"


# --- AC 2: no usable setback finding, today's needs and verdicts --------------------------------

NOT_USABLE = [
    unconfirmed(setback_finding()),
    imported(setback_finding()),
    damaged(setback_finding(), address="five"),
    damaged(setback_finding(), named=None),
    damaged(setback_finding(), region=None),
    damaged(setback_finding(), size=True),
    SetbackSearch((SetbackRound(3_000, 0, 3_000, 40, 0, 0, False, (), ()),)).to_finding(),
]
NOT_USABLE_IDS = [
    "unconfirmed",
    "imported",
    "address not a number",
    "no name",
    "no region",
    "size not a number",
    "not found",
]


def test_ac2_the_not_found_finding_is_not_confirmed() -> None:
    assert NOT_USABLE[-1].subject == SETBACK
    assert NOT_USABLE[-1].confidence is not Confidence.CONFIRMED


RUNS = {
    "clean": None,
    "lives naming falls": falls(L, 40),
    "proven value falls": falls(S, 40),
    "health falls": falls(H, 30),
    "continues change": falls(C, 50, 3),
    "both fall": both(falls(L, 45), falls(S, 35)),
}


@pytest.mark.parametrize("setback", NOT_USABLE, ids=NOT_USABLE_IDS)
@pytest.mark.parametrize(
    "lives",
    [Confidence.CONFIRMED, Confidence.MEDIUM, Confidence.GUESS, None],
    ids=["confirmed", "medium", "guess", "none"],
)
def test_ac2_today_s_needs_and_verdicts(setback: Finding, lives: Confidence | None) -> None:
    book = notebook(setback, lives=lives)
    today = notebook(lives=lives)
    assert book.get(SETBACK) is not None
    assert lives_place(book) == role_place(today, Role.LIVES)
    for challenge in (NO_LIVES, ALL):
        assert needs(challenge, book) == needs(challenge, today)
        for changes in RUNS.values():
            assert judge(challenge, book, run(changes)) == judge(challenge, today, run(changes))
    assert offer_rules(book) == offer_rules(today)


def test_ac2_today_s_words_shown() -> None:
    """The verdicts AC 2 compares against, pinned: the lives naming at RAM 2 judges."""
    today = notebook(unconfirmed(setback_finding()))
    assert lives_need(today) == Need(
        "no lives lost", True, "lives is confirmed: RAM 0x0002 is lives"
    )
    assert judge(NO_LIVES, today, run(falls(S, 40))) == PASSED
    assert judge(NO_LIVES, today, run(falls(L, 40))) == Verdict(
        Outcome.FAILED,
        "at frame 1040: lives (RAM 0x0002) went down from 3 to 2",
        Frame(1040),
        "no lives lost",
    )
    medium = notebook(imported(setback_finding()), lives=Confidence.MEDIUM)
    assert lives_need(medium) == Need(
        "no lives lost", False, "lives is only medium, not confirmed (RAM 0x0002 is lives)"
    )
    assert judge(NO_LIVES, medium, run(falls(S, 40))).outcome is Outcome.CANT_BE_JUDGED
    nothing = notebook(lives=None)
    assert lives_need(nothing) == Need("no lives lost", False, "the lab hasn't found lives yet")
    assert lives_place(nothing) is None


# --- AC 3: the proven value's memory not recorded -----------------------------------------------


def test_ac3_the_proven_value_s_memory_not_recorded_can_t_be_judged() -> None:
    book = notebook(setback_finding(region="WRAM"))
    assert lives_need(book) == Need(
        "no lives lost", True, NEW_REASON.replace("RAM 0x0005", "WRAM 0x0005")
    )
    for changes in (None, falls(S, 40), falls(L, 40)):
        verdict = judge(NO_LIVES, book, run(changes))
        assert verdict == Verdict(
            Outcome.CANT_BE_JUDGED,
            "lives's memory (WRAM) wasn't recorded",
            unmet=("lives's memory (WRAM) wasn't recorded",),
        )


def test_ac3_recorded_it_is_judged() -> None:
    book = notebook(setback_finding(region="WRAM"))
    verdict = judge(NO_LIVES, book, run(falls(S, 40), regions=("RAM", "WRAM")))
    assert verdict == Verdict(
        Outcome.FAILED,
        "at frame 1040: lives (WRAM 0x0005) went down from 3 to 2",
        Frame(1040),
        "no lives lost",
    )


def test_ac3_today_s_words_for_the_lives_naming() -> None:
    """The same words the lives naming gets today when its area isn't recorded."""
    today = Notebook(GAME)
    details = _place(P, value_subject="RAM 0x0010", after=2)
    today.record(_finding(END_OF_LEVEL, "a level ends", Confidence.HIGH, details))
    lives = {**_place(L, named="WRAM 0x0002", role="lives"), "region": "WRAM"}
    today.record(_finding(Role.LIVES.subject, "lives", Confidence.CONFIRMED, lives))
    verdict = judge(NO_LIVES, today, run())
    assert verdict.unmet == ("lives's memory (WRAM) wasn't recorded",)


# --- AC 4: no damage and no continues never ask lives_place -------------------------------------


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    real = challenge_model.lives_place

    def spy(book: Notebook) -> Any:
        calls.append("asked")
        return real(book)

    monkeypatch.setattr(challenge_model, "lives_place", spy)
    monkeypatch.setattr(challenge_referee, "lives_place", spy)
    return calls


@pytest.mark.parametrize(
    ("kind", "address", "to", "reason"),
    [
        (RuleKind.NO_DAMAGE, H, 4, "health (RAM 0x0001) went down from 5 to 4"),
        (RuleKind.NO_CONTINUES, C, 3, "continues (RAM 0x0003) changed from 2 to 3"),
    ],
)
def test_ac4_no_damage_and_no_continues_untouched(
    asked: list[str], kind: RuleKind, address: int, to: int, reason: str
) -> None:
    challenge = Challenge(kind.value, Finish.LEVEL, (Rule(kind),))
    book = notebook(setback_finding())
    today = notebook()
    assert needs(challenge, book) == needs(challenge, today)
    for changes in (None, falls(S, 30), falls(L, 30)):
        assert judge(challenge, book, run(changes)) == PASSED
    verdict = judge(challenge, book, run(falls(address, 30, to)))
    assert verdict == Verdict(Outcome.FAILED, f"at frame 1030: {reason}", Frame(1030), kind.value)
    assert verdict == judge(challenge, today, run(falls(address, 30, to)))
    assert asked == []


def test_ac4_no_damage_s_place_is_health_with_the_proven_value_at_health(
    asked: list[str],
) -> None:
    """The proven value at the health naming's own place changes nothing for no damage."""
    challenge = Challenge("no damage", Finish.LEVEL, (Rule(RuleKind.NO_DAMAGE),))
    book = notebook(setback_finding())
    verdict = judge(challenge, book, run(falls(H, 30)))
    assert verdict.reason == "at frame 1030: health (RAM 0x0001) went down from 5 to 2"
    assert asked == []


def test_ac4_the_spy_sees_no_lives_lost_ask(asked: list[str]) -> None:
    """The spy works: the referee asks ``lives_place`` for no lives lost."""
    book = notebook(setback_finding())
    verdict = judge(NO_LIVES, book, run(falls(S, 40)))
    assert verdict.outcome is Outcome.FAILED
    assert asked != []


def test_ac4_all_three_rules_together() -> None:
    book = notebook(setback_finding())
    assert judge(ALL, book, run(falls(L, 20))) == PASSED
    assert judge(ALL, book, run(both(falls(S, 50), falls(H, 30)))).reason == (
        "at frame 1030: health (RAM 0x0001) went down from 5 to 2"
    )
    assert judge(ALL, book, run(both(falls(S, 25), falls(H, 30)))).reason == (
        "at frame 1025: lives (RAM 0x0005) went down from 3 to 2"
    )
    found = needs(ALL, book)
    assert [n.reason for n in found[1:4]] == [
        "health is confirmed: RAM 0x0001 is health",
        NEW_REASON,
        "continues is confirmed: RAM 0x0003 is continues",
    ]


# --- invalid input -------------------------------------------------------------------------------


@pytest.mark.parametrize("value", [None, "notebook", 3, object()])
def test_lives_place_refuses_what_is_not_a_notebook(value: object) -> None:
    with pytest.raises(InvalidValueError):
        lives_place(value)  # type: ignore[arg-type]


# --- AC 5: a write or a cheat still can't pass ---------------------------------------------------


def test_ac5_a_write_still_fails_with_the_proven_value() -> None:
    """Not asked for by the plan (AC 5 is the existing tests); shown here with the new place."""
    book = notebook(setback_finding())
    write = WriteRecord(Frame(1010), "RAM", S, b"\x03", "cheat: no-setback")
    verdict = judge(NO_LIVES, book, run(writes=(write,)))
    assert verdict.outcome is Outcome.FAILED
    assert verdict.rule == "no cheats"
    unclean = judge(NO_LIVES, book, run(clean_start=False))
    assert unclean.outcome is Outcome.FAILED
    assert unclean.rule == "no cheats"
