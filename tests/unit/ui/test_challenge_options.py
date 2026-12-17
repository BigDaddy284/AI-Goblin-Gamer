"""What the Challenges form offers (T-604), from hand-made notebooks shaped like the lab's."""

from __future__ import annotations

import pytest

from ai_goblin_gamer.challenges import BUTTON, Challenge, Finish, Rule, RuleKind
from ai_goblin_gamer.core import Frame, GameId, InvalidValueError
from ai_goblin_gamer.ui.challenge_options import RULE_TEXT, ChallengeOptions, Part
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    STAGES,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
)

GAME = GameId("TEST", "crc32", "06040000")


def place(address: int, **extra: object) -> dict[str, object]:
    return {"region": "RAM", "address": address, "size": 1, "order": None, **extra}


def found(
    subject: str,
    claim: str,
    details: dict[str, object] | None = None,
    level: Confidence = Confidence.HIGH,
) -> Finding:
    evidence = [
        Evidence(EvidenceKind.RECORDING, "seen", frames=(Frame(n),), details=details or {})
        for n in (1, 2)
    ]
    if level is Confidence.CONFIRMED:
        evidence.append(
            Evidence(
                EvidenceKind.EXPERIMENT, "set", trials=2, with_cheats=True, details=details or {}
            )
        )
    return Finding(subject, claim, level, tuple(evidence))


def health(level: Confidence = Confidence.CONFIRMED) -> Finding:
    details = place(0x30, named="RAM 0x0030", role="health")
    return found("role: health", "RAM 0x0030 is health", details, level)


def level_end() -> Finding:
    return found(
        END_OF_LEVEL,
        "a level ends when RAM 0x0020 goes up",
        place(0x20, value_subject="RAM 0x0020", after=1),
    )


def setting() -> Finding:
    details = place(4, kind="setting", values=(0, 1, 2), value=1)
    return found("setting: RAM 0x0004", "the opening screens set it", details)


def hit_kinds() -> Finding:
    details = place(6, kind="hit kind", values=(1, 2), counts=(4, 3), share=0.2, rank=1)
    return found(
        "kinds of hit: RAM 0x0006", "health went down only while RAM 0x0006 was 1 or 2", details
    )


def measure() -> Finding:
    return found("RAM 0x0040", "it counts up", place(0x40, kind="counter"))


def button() -> Finding:
    return found(
        "button Jump held, from frame 100", "it changed 3 memory bytes", {"button": "Jump"}
    )


def book(*findings: Finding) -> Notebook:
    notebook = Notebook(GAME)
    for finding in findings:
        notebook.record(finding)
    return notebook


def test_with_nothing_known_only_what_the_emulator_checks_is_offered() -> None:
    options = ChallengeOptions(book())
    finishes = options.finishes()
    # T-755a: Finish.FAR added to the list of every finish (not offered in the tab yet).
    assert [f.offered for f in finishes.values()] == [False, False, False]
    assert finishes[Finish.LEVEL].reason == (
        "the lab hasn't seen a level end yet, so it can't tell when it happens"
    )
    rules = options.rules()
    assert RuleKind.NO_CHEATS not in rules  # always on: not a choice
    offered = {k for k, o in rules.items() if o.offered}
    assert offered == {
        RuleKind.NO_REWINDS,
        RuleKind.TIME_LIMIT,
        RuleKind.FRESH_NOTEBOOK,
        RuleKind.NO_THINKING_AHEAD,
    }
    assert rules[RuleKind.NO_DAMAGE].reason == "the lab hasn't found health yet"
    assert rules[RuleKind.SETTING].reason == "the lab hasn't found a setting it can vouch for yet"
    assert "tells the hits apart" in rules[RuleKind.ONLY_HITS].reason
    assert rules[RuleKind.WAY].reason == "the lab hasn't found a value it can measure yet"
    assert rules[RuleKind.FOR_REAL].reason == (
        "the lab hasn't looked for stages that end on their own"
    )
    assert all(o.reason == "" for o in rules.values() if o.offered)
    assert [o.label for o in rules.values()] == [RULE_TEXT[k] for k in rules]


def test_what_the_lab_found_opens_finishes_and_rules() -> None:
    looked = Evidence(
        EvidenceKind.EXPERIMENT, "looked", trials=2, supports=False,
        details={"kind": "stages", "values": (0, 1)},
    )  # fmt: skip
    stages = Finding(STAGES, "not found", Confidence.UNKNOWN, (looked,))
    options = ChallengeOptions(
        book(health(), level_end(), setting(), hit_kinds(), measure(), button(), stages)
    )
    assert options.finishes()[Finish.LEVEL].offered
    rules = options.rules()
    for kind in (
        RuleKind.NO_DAMAGE,
        RuleKind.SETTING,
        RuleKind.ONLY_HITS,
        RuleKind.WAY,
        RuleKind.FOR_REAL,
    ):
        assert rules[kind].offered, kind
    assert not rules[RuleKind.NO_LIVES_LOST].offered


def test_a_role_not_yet_confirmed_says_so_in_plain_words() -> None:
    reason = ChallengeOptions(book(health(Confidence.HIGH))).rules()[RuleKind.NO_DAMAGE].reason
    assert reason == "health is only high, not confirmed (this value is health)"
    assert "0x" not in reason


def test_the_choices_come_from_the_findings() -> None:
    options = ChallengeOptions(
        book(health(), level_end(), setting(), hit_kinds(), measure(), button())
    )
    (picked,) = options.settings()
    assert (picked.subject, picked.name, picked.values) == (
        "setting: RAM 0x0004",
        "setting",
        (0, 1, 2),
    )
    (kinds,) = options.hit_kinds()
    assert (kinds.subject, kinds.name, kinds.values) == (
        "kinds of hit: RAM 0x0006", "what tells hits apart", (1, 2),
    )  # fmt: skip
    names = {p.subject: p.name for p in options.measures()}
    assert names["RAM 0x0040"] == "value 1"
    assert names["RAM 0x0030"] == "health"
    assert [(p.subject, p.name) for p in options.buttons()] == [
        (f"{BUTTON}Jump", "Jump is pressed")
    ]


def test_a_challenge_in_plain_words_with_its_needs() -> None:
    options = ChallengeOptions(book(health(), level_end(), setting()))
    challenge = Challenge(
        "careful",
        Finish.LEVEL,
        (
            Rule(RuleKind.NO_DAMAGE),
            Rule(RuleKind.NO_LIVES_LOST),
            Rule(RuleKind.SETTING, setting="setting: RAM 0x0004", value=2),
        ),
    )
    parts = options.describe(challenge)
    assert parts[0] == Part(
        "Finish a level",
        True,
        "the lab has seen a level end: a level ends when the level counter goes up",
    )
    assert parts[1].text == "no damage"
    assert parts[1].met
    assert parts[2] == Part("no lives lost", False, "the lab hasn't found lives yet")
    assert parts[3].text == "with setting at 2"
    assert parts[4] == Part("no cheats", True, "checked from the emulator itself")
    assert all("0x" not in p.text and "0x" not in p.reason for p in parts)


def test_invalid_input_refused() -> None:
    with pytest.raises(InvalidValueError):
        ChallengeOptions("notebook")  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        ChallengeOptions(book()).describe("challenge")  # type: ignore[arg-type]
