"""The played-for-real rule (T-508d2): in a stage that ends on its own, no idling and no skips.

Hand-made runs as in test_only_hits.py: progress at RAM 0x10. The lab looked at the stages
at 1, 2 and 3; the stage at 2 ends on its own after 30 frames and START skips it; SELECT
skips the stage at 3, which doesn't end on its own (so it isn't a bonus stage).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import pytest

from ai_goblin_gamer.adapters import WriteRecord
from ai_goblin_gamer.challenges import (
    Challenge,
    Finish,
    Outcome,
    Rule,
    RuleKind,
    RunRecord,
    bonus_stages,
    challenge_from_record,
    challenge_to_record,
    judge,
    needs,
    offer_rules,
    stage_findings,
    stages_looked_at,
)
from ai_goblin_gamer.core import Button, Frame, GameId, InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord, Recording
from ai_goblin_gamer.understanding import (
    END_OF_GAME,
    END_OF_LEVEL,
    STAGE,
    STAGES,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
)

GAME = GameId("TEST", "crc32", "0508d200")
P = 0x10
A, START, SELECT = Button("A"), Button("START"), Button("SELECT")


def place(address: int, **extra: object) -> dict[str, object]:
    return {"region": "RAM", "address": address, "size": 1, "order": None, **extra}


def sightings(subject: str, claim: str, details: dict[str, object]) -> Finding:
    evidence = tuple(
        Evidence(EvidenceKind.RECORDING, "seen", frames=(Frame(n),), details=details)
        for n in (1, 2)
    )
    return Finding(subject, claim, Confidence.HIGH, evidence)


def stage(
    value: int,
    ends_after: int | None,
    skips: tuple[str, ...] = (),
    *,
    with_cheats: bool = False,
    imported: bool = False,
) -> Finding:
    details = place(P, kind="stage", value=value, ends_after=ends_after, skips=skips)
    evidence = Evidence(
        EvidenceKind.EXPERIMENT, "left alone, then each button tapped", trials=2,
        details=details, with_cheats=with_cheats,
    )  # fmt: skip
    level = Confidence.HIGH if ends_after is not None else Confidence.MEDIUM
    return Finding(
        f"{STAGE}RAM 0x0010 at {value}", "a stage", level, (evidence,), imported=imported
    )


def looked(
    values: tuple[int, ...] = (1, 2, 3),
    *,
    found: bool = True,
    with_cheats: bool = False,
    imported: bool = False,
) -> Finding:
    details = {"kind": "stages", "values": values}
    evidence = Evidence(
        EvidenceKind.EXPERIMENT, "looked at each stage", trials=2, supports=found,
        details=details, with_cheats=with_cheats,
    )  # fmt: skip
    if found:
        return Finding(
            STAGES, "some stages end alone", Confidence.HIGH, (evidence,), imported=imported
        )
    return Finding(STAGES, "not found", Confidence.UNKNOWN, (evidence,), imported=imported)


def notebook(*findings: Finding, level: bool = True) -> Notebook:
    book = Notebook(GAME)
    if level:
        details = place(P, value_subject="RAM 0x0010", after=2)
        book.record(sightings(END_OF_LEVEL, "a level ends", details))
    for finding in findings:
        book.record(finding)
    return book


def known() -> Notebook:
    """The usual lab: it looked at 1, 2 and 3; 2 is a bonus stage START skips."""
    return notebook(looked(), stage(2, 30, ("START",)), stage(3, None, ("SELECT",)))


def run(
    stages: Iterable[tuple[int, int]],
    pressed: Callable[[int], set[Button]] = lambda i: {A},
    *,
    frames: int = 100,
    regions: tuple[str, ...] = ("RAM",),
    **kwargs: object,
) -> RunRecord:
    """stages: (first frame, progress value) in order; pressed(i): the buttons on record i."""
    marks = sorted(stages)
    recording = Recording(GAME, regions)
    for i in range(frames + 1):
        ram = bytearray(32)
        ram[P] = [value for first, value in marks if first <= i][-1]
        inputs = frozenset() if i == 0 else frozenset(pressed(i))
        memory = {r: bytes(ram) for r in regions}
        recording._append(FrameRecord(Frame(1000 + i), inputs, memory))
    options: dict[str, object] = {"writes": (), "clean_start": True, **kwargs}
    return RunRecord(recording, **options)  # type: ignore[arg-type]


def idle(*spans: tuple[int, int]) -> Callable[[int], set[Button]]:
    """A held on every record except those in the (first, last) spans."""
    return lambda i: set() if any(a <= i <= b for a, b in spans) else {A}


def press(button: Button, at: int) -> Callable[[int], set[Button]]:
    return lambda i: {A, button} if i == at else {A}


def for_real(frames: int = 10, finish: Finish = Finish.LEVEL) -> Challenge:
    return Challenge("for real", finish, (Rule(RuleKind.FOR_REAL, frames),))


# A run set up at the start of the bonus stage; the level finish is the rise to 3 at 60.
BONUS = ((0, 2), (60, 3))


# --- the rule itself --------------------------------------------------------------------------


def test_the_rule_says_how_long_nothing_may_be_pressed() -> None:
    rule = Rule(RuleKind.FOR_REAL, 10)
    assert rule.describe() == (
        "bonus stages played for real (never 10 frames with nothing pressed, no skips)"
    )
    assert for_real().describe() == (
        "finish a level; bonus stages played for real "
        "(never 10 frames with nothing pressed, no skips), no cheats"
    )


@pytest.mark.parametrize(
    "make",
    [
        lambda: Rule(RuleKind.FOR_REAL),
        lambda: Rule(RuleKind.FOR_REAL, 0),
        lambda: Rule(RuleKind.FOR_REAL, -3),
        lambda: Rule(RuleKind.FOR_REAL, True),
        lambda: Rule(RuleKind.FOR_REAL, 1.5),  # type: ignore[arg-type]
        lambda: Rule(RuleKind.FOR_REAL, 10, value=1),
        lambda: Rule(RuleKind.FOR_REAL, 10, allowed=(1,)),
        lambda: Rule(RuleKind.NO_DAMAGE, 10),
        lambda: Challenge(
            "twice", Finish.LEVEL, (Rule(RuleKind.FOR_REAL, 10), Rule(RuleKind.FOR_REAL, 20))
        ),
    ],
)
def test_bad_rules_refused(make: Callable[[], object]) -> None:
    with pytest.raises(InvalidValueError):
        make()


def test_records_keep_the_frames() -> None:
    challenge = for_real(25, Finish.GAME)
    record = challenge_to_record(challenge)
    assert record["rules"][0] == {"kind": "bonus stages played for real", "frames": 25}
    assert challenge_from_record(record) == challenge
    with pytest.raises(InvalidValueError):
        challenge_from_record({**record, "rules": [{"kind": "bonus stages played for real"}]})


# --- what the lab knows -------------------------------------------------------------------------


def test_the_lab_reads_its_stages_back() -> None:
    book = known()
    seen, usable = stage_findings(book)
    assert seen is not None
    assert stages_looked_at(seen) == (1, 2, 3)
    assert len(usable) == 2
    assert set(bonus_stages(book)) == {2}  # the stage at 3 doesn't end on its own
    assert bonus_stages(book)[2][1] == ("START",)


@pytest.mark.parametrize(
    "found",
    [stage(2, 30, ("START",), imported=True), stage(2, 30, ("START",), with_cheats=True)],
)
def test_stages_the_lab_cant_vouch_for_are_not_bonus_stages(found: Finding) -> None:
    assert bonus_stages(notebook(looked(), found)) == {}


def test_it_is_offered_once_the_lab_has_looked() -> None:
    assert RuleKind.FOR_REAL in offer_rules(known())
    assert RuleKind.FOR_REAL in offer_rules(notebook(looked(found=False)))
    assert RuleKind.FOR_REAL not in offer_rules(notebook())
    assert RuleKind.FOR_REAL not in offer_rules(notebook(looked(imported=True)))
    assert RuleKind.FOR_REAL not in offer_rules(notebook(looked(with_cheats=True)))


@pytest.mark.parametrize(
    ("book", "reason"),
    [
        (notebook(stage(2, 30)), "the lab hasn't looked for stages that end on their own"),
        (notebook(looked(imported=True)), "the lab hasn't looked for stages"),
        (notebook(looked(with_cheats=True)), "only with cheats on"),
    ],
)
def test_what_the_lab_hasnt_looked_at_cant_be_judged(book: Notebook, reason: str) -> None:
    _, rule, _ = needs(for_real(), book)
    assert not rule.met
    assert reason in rule.reason
    verdict = judge(for_real(), book, run(BONUS))
    assert verdict.outcome is Outcome.CANT_BE_JUDGED
    assert any(reason in u for u in verdict.unmet)


def test_the_needs_say_which_stages_are_bonus_stages() -> None:
    _, rule, _ = needs(for_real(), known())
    assert rule.met
    assert rule.reason == "stages that end on their own: 2"
    _, none, _ = needs(for_real(), notebook(looked(found=False)))
    assert none.met
    assert "no stage it looked at ends on its own" in none.reason


# --- the referee ------------------------------------------------------------------------------


def test_playing_the_bonus_stage_passes() -> None:
    verdict = judge(for_real(), known(), run(BONUS, idle((5, 14), (30, 39))))
    assert verdict.outcome is Outcome.PASSED  # never more than 10 frames in a row


def test_idling_too_long_in_a_bonus_stage_fails_at_that_frame() -> None:
    verdict = judge(for_real(), known(), run(BONUS, idle((20, 30))))
    assert verdict.outcome is Outcome.FAILED
    assert verdict.frame == Frame(1030)
    assert verdict.rule == Rule(RuleKind.FOR_REAL, 10).describe()
    assert verdict.reason == ("at frame 1030: nothing was pressed for 11 frames in the stage at 2")


def test_pressing_a_skip_button_in_a_bonus_stage_fails() -> None:
    verdict = judge(for_real(), known(), run(BONUS, press(START, 12)))
    assert verdict.outcome is Outcome.FAILED
    assert verdict.frame == Frame(1012)
    assert verdict.reason == "at frame 1012: START was pressed in the stage at 2, which skips it"


def test_skips_and_idling_outside_bonus_stages_are_fine() -> None:
    normal = ((0, 3), (60, 4))
    book = notebook(looked((1, 2, 3, 4)), stage(2, 30, ("START",)), stage(3, None, ("SELECT",)))
    assert judge(for_real(), book, run(normal, idle((1, 50)))).outcome is Outcome.PASSED
    assert judge(for_real(), book, run(normal, press(START, 9))).outcome is Outcome.PASSED
    assert judge(for_real(), book, run(normal, press(SELECT, 9))).outcome is Outcome.PASSED


def test_idling_is_counted_afresh_in_each_bonus_stage() -> None:
    """Idle frames just before a bonus stage don't count towards it, nor do those after."""
    crossing = ((0, 1), (20, 2), (50, 3))
    game = for_real(10, Finish.GAME)
    book = known()
    details = place(P, value_subject="RAM 0x0010", value=3, check="ignores every button")
    book.record(sightings(END_OF_GAME, "the game ends", details))
    ending = Frame(1090)
    calm = run(crossing, idle((11, 30), (41, 80)), ending_frame=ending)
    assert judge(game, book, calm).outcome is Outcome.PASSED
    # The input on record 21 was the first pressed in the stage at 2.
    long = run(crossing, idle((21, 31)), ending_frame=ending)
    verdict = judge(game, book, long)
    assert verdict.outcome is Outcome.FAILED
    assert verdict.frame == Frame(1031)


def test_the_input_that_enters_a_bonus_stage_is_not_in_it() -> None:
    """START pressed on the record where the stage at 2 begins was pressed in the stage at 1."""
    crossing = ((0, 1), (20, 2), (50, 3))
    book = notebook(looked(), stage(2, 30, ("START",)))
    details = place(P, value_subject="RAM 0x0010", value=3, check="ignores every button")
    book.record(sightings(END_OF_GAME, "the game ends", details))
    game = for_real(10, Finish.GAME)
    entering = run(crossing, press(START, 20), ending_frame=Frame(1090))
    assert judge(game, book, entering).outcome is Outcome.PASSED
    inside = run(crossing, press(START, 21), ending_frame=Frame(1090))
    assert judge(game, book, inside).outcome is Outcome.FAILED


def test_after_the_finish_nothing_counts() -> None:
    late = run(((0, 2), (60, 3), (70, 2)), idle((75, 100)))
    assert judge(for_real(), known(), late).outcome is Outcome.PASSED
    skipped = run(((0, 2), (60, 3), (70, 2)), press(START, 80))
    assert judge(for_real(), known(), skipped).outcome is Outcome.PASSED


def test_a_stage_the_lab_hasnt_looked_at_cant_be_judged() -> None:
    book = notebook(looked((1, 3)), stage(3, None, ("SELECT",)))
    verdict = judge(for_real(), book, run(BONUS))
    assert verdict.outcome is Outcome.CANT_BE_JUDGED
    assert any("hasn't looked at the stage(s) at 2" in u for u in verdict.unmet)
    # The stage the finish lands on isn't played, so it needn't have been looked at.
    upper = notebook(looked((2,)), stage(2, 30, ("START",)))
    assert judge(for_real(), upper, run(BONUS)).outcome is Outcome.PASSED


def test_unrecorded_memory_cant_be_judged() -> None:
    verdict = judge(for_real(10, Finish.GAME), known(), run(BONUS, regions=("VRAM",)))
    assert verdict.outcome is Outcome.CANT_BE_JUDGED
    assert any("wasn't recorded" in u for u in verdict.unmet)


def test_no_level_end_known_cant_be_judged() -> None:
    book = notebook(looked(), stage(2, 30, ("START",)), level=False)
    details = place(P, value_subject="RAM 0x0010", value=3, check="ignores every button")
    book.record(sightings(END_OF_GAME, "the game ends", details))
    verdict = judge(for_real(10, Finish.GAME), book, run(BONUS, ending_frame=Frame(1090)))
    assert verdict.outcome is Outcome.CANT_BE_JUDGED
    assert any("stages can't be told" in u for u in verdict.unmet)


def test_a_write_still_fails_the_run() -> None:
    write = WriteRecord(Frame(1010), "RAM", P, b"\x03", "cheat: test")
    verdict = judge(for_real(), known(), run(BONUS, writes=(write,)))
    assert verdict.outcome is Outcome.FAILED
    assert verdict.rule == "no cheats"


def test_idling_does_not_carry_over_from_one_visit_to_the_next() -> None:
    """Back in the bonus stage after a normal one, the count of idle frames starts again."""
    again = ((0, 1), (10, 2), (30, 3), (35, 2), (70, 3))
    book = known()
    details = place(P, value_subject="RAM 0x0010", value=3, check="ignores every button")
    book.record(sightings(END_OF_GAME, "the game ends", details))
    game = for_real(10, Finish.GAME)
    split = run(again, idle((25, 30), (36, 41)), ending_frame=Frame(1090))
    assert judge(game, book, split).outcome is Outcome.PASSED
