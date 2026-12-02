"""The only-certain-hits rule (T-508b2): health may go down only during the allowed kinds.

Hand-made runs as in test_referee.py: health at RAM 1, the opponent's action at RAM 6 (hits
were seen at 1 and 2), progress at RAM 0x10.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from ai_goblin_gamer.adapters import WriteRecord
from ai_goblin_gamer.challenges import (
    Challenge,
    Finish,
    Outcome,
    Rule,
    RuleKind,
    RunRecord,
    challenge_from_record,
    challenge_to_record,
    hit_kind_values,
    judge,
    needs,
    offer_hit_kinds,
    offer_rules,
)
from ai_goblin_gamer.core import Frame, GameId, InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord, Recording
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    HIT_KIND,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    Role,
    find_hit_kinds,
)

GAME = GameId("TEST", "crc32", "0508b200")
H, A, P = 1, 6, 0x10
KINDS = f"{HIT_KIND}RAM 0x{A:04X}"


def place(address: int, **extra: object) -> dict[str, object]:
    return {"region": "RAM", "address": address, "size": 1, "order": None, **extra}


def two_sightings(
    subject: str,
    claim: str,
    level: Confidence,
    details: dict[str, object],
    *,
    with_cheats: bool = False,
) -> Finding:
    evidence = [
        Evidence(
            EvidenceKind.RECORDING,
            "seen",
            frames=(Frame(n),),
            details=details,
            with_cheats=with_cheats,
        )
        for n in (1, 2)
    ]
    if level is Confidence.CONFIRMED:
        evidence.append(
            Evidence(EvidenceKind.EXPERIMENT, "set", trials=2, with_cheats=True, details=details)
        )
    return Finding(subject, claim, level, tuple(evidence))


def health(level: Confidence = Confidence.CONFIRMED) -> Finding:
    details = place(H, named="RAM 0x0001", role="health")
    return two_sightings(Role.HEALTH.subject, "RAM 0x0001 is health", level, details)


def kinds(
    level: Confidence = Confidence.HIGH, *, with_cheats: bool = False, imported: bool = False
) -> Finding:
    details = place(A, kind="hit kind", values=(1, 2), counts=(5, 3), share=0.2, rank=1)
    finding = two_sightings(
        KINDS,
        "health went down only while RAM 0x0006 was 1 or 2",
        Confidence.HIGH,
        details,
        with_cheats=with_cheats,
    )
    evidence = finding.evidence if level is Confidence.HIGH else finding.evidence[:1]
    return Finding(finding.subject, finding.claim, level, evidence, imported=imported)


def notebook(*findings: Finding, level: bool = True) -> Notebook:
    book = Notebook(GAME)
    if level:
        details = place(P, value_subject="RAM 0x0010", after=2)
        book.record(two_sightings(END_OF_LEVEL, "a level ends", Confidence.HIGH, details))
    for finding in findings:
        book.record(finding)
    return book


def run(
    frames: int = 100,
    *,
    changes: Callable[[int, bytearray], None] | None = None,
    finish_at: int | None = 80,
    regions: tuple[str, ...] = ("RAM",),
    **kwargs: object,
) -> RunRecord:
    recording = Recording(GAME, regions)
    hp = 20
    for i in range(frames + 1):
        ram = bytearray(32)
        ram[P] = 2 if finish_at is not None and i >= finish_at else 1
        if changes is not None:
            changes(i, ram)
        if ram[H] == 0xFF:  # a hit on this frame
            hp -= 1
        ram[H] = hp
        memory = {r: bytes(ram) for r in regions}
        recording._append(FrameRecord(Frame(1000 + i), frozenset(), memory))
    options: dict[str, object] = {"writes": (), "clean_start": True, **kwargs}
    return RunRecord(recording, **options)  # type: ignore[arg-type]


def hits(*at: tuple[int, int]) -> Callable[[int, bytearray], None]:
    """For each (frame, action): the opponent is doing that action, and the next frame hurts."""

    def change(i: int, ram: bytearray) -> None:
        for frame, action in at:
            if i == frame:
                ram[A] = action
            if i == frame + 1:
                ram[H] = 0xFF

    return change


def only(*allowed: int, hits: str = KINDS) -> Challenge:
    rule = Rule(RuleKind.ONLY_HITS, hits=hits, allowed=allowed)
    return Challenge("only these", Finish.LEVEL, (rule,))


# --- the rule itself --------------------------------------------------------------------------


def test_the_rule_names_its_value_and_allowed_kinds() -> None:
    rule = Rule(RuleKind.ONLY_HITS, hits=KINDS, allowed=(2, 1))
    assert rule.allowed == (1, 2)  # kept in order
    assert rule.place == "RAM 0x0006"
    assert rule.describe() == "hits only while RAM 0x0006 is 1 or 2"
    assert only(1).describe() == "finish a level; hits only while RAM 0x0006 is 1, no cheats"


@pytest.mark.parametrize(
    "make",
    [
        lambda: Rule(RuleKind.ONLY_HITS),
        lambda: Rule(RuleKind.ONLY_HITS, hits=KINDS),
        lambda: Rule(RuleKind.ONLY_HITS, hits=KINDS, allowed=()),
        lambda: Rule(RuleKind.ONLY_HITS, hits=KINDS, allowed=(1, 1)),
        lambda: Rule(RuleKind.ONLY_HITS, hits=KINDS, allowed=(-1,)),
        lambda: Rule(RuleKind.ONLY_HITS, hits=KINDS, allowed=(True,)),
        lambda: Rule(RuleKind.ONLY_HITS, hits=KINDS, allowed=[1]),  # type: ignore[arg-type]
        lambda: Rule(RuleKind.ONLY_HITS, hits="RAM 0x0006", allowed=(1,)),
        lambda: Rule(RuleKind.ONLY_HITS, hits=HIT_KIND, allowed=(1,)),
        lambda: Rule(RuleKind.ONLY_HITS, allowed=(1,)),
        lambda: Rule(RuleKind.NO_DAMAGE, hits=KINDS),
        lambda: Rule(RuleKind.NO_DAMAGE, allowed=(1,)),
        lambda: Rule(RuleKind.SETTING, setting="setting: RAM 0x0004", value=1, allowed=(1,)),
        lambda: Challenge(
            "twice",
            Finish.LEVEL,
            (
                Rule(RuleKind.ONLY_HITS, hits=KINDS, allowed=(1,)),
                Rule(RuleKind.ONLY_HITS, hits=KINDS, allowed=(2,)),
            ),
        ),
    ],
)
def test_bad_rules_refused(make: Callable[[], object]) -> None:
    with pytest.raises(InvalidValueError):
        make()


def test_records_keep_the_kinds_and_allowed_values() -> None:
    challenge = Challenge(
        "hits",
        Finish.GAME,
        (Rule(RuleKind.ONLY_HITS, hits=KINDS, allowed=(2,)), Rule(RuleKind.NO_REWINDS)),
    )
    record = challenge_to_record(challenge)
    assert record["rules"][0] == {
        "kind": "only certain hits",
        "frames": None,
        "hits": KINDS,
        "allowed": [2],
    }
    assert "hits" not in record["rules"][1]
    assert challenge_from_record(record) == challenge
    for damaged in ({"kind": "only certain hits", "hits": KINDS}, {"kind": "only certain hits"}):
        with pytest.raises(InvalidValueError):
            challenge_from_record({**record, "rules": [damaged]})


# --- what the lab can offer -------------------------------------------------------------------


def test_kinds_are_offered_only_once_health_is_confirmed() -> None:
    assert offer_hit_kinds(notebook(kinds())) == ()
    assert offer_hit_kinds(notebook(health(Confidence.HIGH), kinds())) == ()
    book = notebook(health(), kinds())
    assert offer_hit_kinds(book) == ((KINDS, (1, 2)),)
    assert RuleKind.ONLY_HITS in offer_rules(book)
    assert RuleKind.ONLY_HITS not in offer_rules(notebook(health()))
    with pytest.raises(InvalidValueError):
        offer_hit_kinds("book")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "found",
    [kinds(Confidence.MEDIUM), kinds(imported=True), kinds(with_cheats=True)],
)
def test_kinds_the_lab_cant_vouch_for_are_not_offered(found: Finding) -> None:
    assert offer_hit_kinds(notebook(health(), found)) == ()


@pytest.mark.parametrize(
    ("book", "allowed", "reason"),
    [
        (notebook(kinds()), (1,), "the lab hasn't found health yet"),
        (notebook(health(Confidence.HIGH), kinds()), (1,), "health is only high"),
        (notebook(health()), (1,), "the lab hasn't found kinds of hit there"),
        (notebook(health(), kinds(imported=True)), (1,), "the lab hasn't found kinds of hit"),
        (notebook(health(), kinds(with_cheats=True)), (1,), "seen only with cheats on"),
        (notebook(health(), kinds(Confidence.MEDIUM)), (1,), "only medium, not high"),
        (notebook(health(), kinds()), (1, 3), "never saw a hit while RAM 0x0006 was 3"),
    ],
)
def test_what_the_lab_cant_vouch_for_cant_be_judged(
    book: Notebook, allowed: tuple[int, ...], reason: str
) -> None:
    _, rule, _ = needs(only(*allowed), book)
    assert not rule.met
    assert reason in rule.reason
    verdict = judge(only(*allowed), book, run(changes=hits((10, 1))))
    assert verdict.outcome is Outcome.CANT_BE_JUDGED
    assert any(reason in u for u in verdict.unmet)


# --- the referee ------------------------------------------------------------------------------


def test_hits_only_at_allowed_values_pass() -> None:
    book = notebook(health(), kinds())
    assert judge(only(1), book, run(changes=hits((10, 1), (40, 1)))).outcome is Outcome.PASSED
    both = run(changes=hits((10, 1), (40, 2)))
    assert judge(only(1, 2), book, both).outcome is Outcome.PASSED


def test_a_run_with_no_hits_passes() -> None:
    assert judge(only(2), notebook(health(), kinds()), run()).outcome is Outcome.PASSED


def test_the_first_hit_at_another_value_fails_at_that_frame() -> None:
    verdict = judge(only(1), notebook(health(), kinds()), run(changes=hits((10, 1), (40, 2))))
    assert verdict.outcome is Outcome.FAILED
    assert verdict.frame == Frame(1041)
    assert verdict.rule == "hits only while RAM 0x0006 is 1"
    assert verdict.reason == (
        "at frame 1041: health (RAM 0x0001) went down from 19 to 18 while RAM 0x0006 was 2, not 1"
    )


def test_a_hit_with_the_opponent_at_rest_fails() -> None:
    verdict = judge(only(1, 2), notebook(health(), kinds()), run(changes=hits((30, 0))))
    assert verdict.outcome is Outcome.FAILED
    assert "while RAM 0x0006 was 0, not 1 or 2" in verdict.reason


def test_a_disallowed_hit_after_the_finish_does_not_count() -> None:
    verdict = judge(only(1), notebook(health(), kinds()), run(changes=hits((90, 2))))
    assert verdict.outcome is Outcome.PASSED


def test_unrecorded_memory_cant_be_judged() -> None:
    verdict = judge(only(1), notebook(health(), kinds()), run(regions=("VRAM",)))
    assert verdict.outcome is Outcome.CANT_BE_JUDGED
    assert any("wasn't recorded" in u for u in verdict.unmet)


def test_a_write_still_fails_the_run() -> None:
    write = WriteRecord(Frame(1010), "RAM", H, b"\x14", "cheat: test")
    verdict = judge(only(1), notebook(), run(writes=(write,)))
    assert verdict.outcome is Outcome.FAILED
    assert verdict.rule == "no cheats"


def test_no_damage_and_only_certain_hits_are_each_checked() -> None:
    book = notebook(health(), kinds())
    challenge = Challenge(
        "both",
        Finish.LEVEL,
        (Rule(RuleKind.ONLY_HITS, hits=KINDS, allowed=(1,)), Rule(RuleKind.NO_DAMAGE)),
    )
    verdict = judge(challenge, book, run(changes=hits((10, 1))))
    assert verdict.outcome is Outcome.FAILED
    assert verdict.rule == "no damage"


# --- kinds the lab really found ---------------------------------------------------------------


def test_kinds_found_by_the_lab_can_be_allowed() -> None:
    book = notebook(health())
    plays = []
    for start in (5, 9):
        changes = hits(*((start + 12 * k, 1 + k % 2) for k in range(4)))
        plays.append(run(changes=changes, finish_at=None).recording)
    (found, *_) = find_hit_kinds(book, plays)
    book.record(found)
    assert offer_hit_kinds(book) == ((found.subject, (1, 2)),)
    assert hit_kind_values(found) == (1, 2)
    assert all(n.met for n in needs(only(2, hits=found.subject), book)[1:])
