"""The particular-way score (T-508c1): a value measured at chosen moments, reported.

Hand-made runs as in test_referee.py: the player at RAM 2, the opponent at RAM 3, a grab
counter at RAM 4 (each grab raises it), progress at RAM 0x10, all values the lab found.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from ai_goblin_gamer.adapters import WriteRecord
from ai_goblin_gamer.challenges import (
    BUTTON,
    Better,
    Challenge,
    CountedRun,
    Finish,
    Outcome,
    Rule,
    RuleKind,
    RunRecord,
    Score,
    Verdict,
    Way,
    challenge_from_record,
    challenge_to_record,
    judge,
    load_counted_runs,
    needs,
    offer_measures,
    offer_rules,
    save_counted_run,
)
from ai_goblin_gamer.core import Button, Frame, GameId, InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord, Recording
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    Role,
)

GAME = GameId("TEST", "crc32", "0508c100")
HP, PX, OX, GRABS, P = 1, 2, 3, 4, 0x10
GRAB = Button("Grab")


def seen(subject: str, claim: str, details: dict[str, object]) -> Finding:
    evidence = tuple(
        Evidence(EvidenceKind.RECORDING, "seen", frames=(Frame(n),), details=details)
        for n in (1, 2)
    )
    return Finding(subject, claim, Confidence.HIGH, evidence)


def place(address: int, **extra: object) -> dict[str, object]:
    return {"region": "RAM", "address": address, "size": 1, "order": None, **extra}


def value(address: int) -> Finding:
    return seen(f"RAM 0x{address:04X}", "a counter", place(address, kind="counter"))


def notebook(*addresses: int, level: bool = True) -> Notebook:
    book = Notebook(GAME)
    if level:
        book.record(seen(END_OF_LEVEL, "a level ends", place(P, after=2)))
    for address in addresses:
        book.record(value(address))
    return book


def name(address: int) -> str:
    return f"RAM 0x{address:04X}"


def run(
    frames: int = 100,
    *,
    changes: Callable[[int, bytearray], None] | None = None,
    presses: tuple[int, ...] = (),
    finish_at: int | None = 80,
    regions: tuple[str, ...] = ("RAM",),
    **kwargs: object,
) -> RunRecord:
    recording = Recording(GAME, regions)
    for i in range(frames + 1):
        ram = bytearray(32)
        ram[HP], ram[PX], ram[OX], ram[P] = 9, 10, 40, 1
        if finish_at is not None and i >= finish_at:
            ram[P] = 2
        if changes is not None:
            changes(i, ram)
        held = frozenset({GRAB}) if i in presses else frozenset()
        memory = {r: bytes(ram) for r in regions}
        recording._append(FrameRecord(Frame(1000 + i), held, memory))
    options: dict[str, object] = {"writes": (), "clean_start": True, **kwargs}
    return RunRecord(recording, **options)  # type: ignore[arg-type]


def grabs(*at: tuple[int, int]) -> Callable[[int, bytearray], None]:
    """For each (frame, player x): the player stands there, and grabs on the next frame."""

    def change(i: int, ram: bytearray) -> None:
        count = 0
        for frame, x in at:
            if i == frame:
                ram[PX] = x
            if i > frame:
                count += 1
        ram[GRABS] = count

    return change


FAR = Way(name(PX), name(GRABS), Better.HIGHER, apart_from=name(OX))


def scored(way: Way = FAR, *rules: Rule) -> Challenge:
    return Challenge("grab far", Finish.LEVEL, (Rule(RuleKind.WAY, way=way), *rules))


BOOK = (PX, OX, GRABS)


# --- the way itself ---------------------------------------------------------------------------


def test_a_way_describes_what_is_measured_and_when() -> None:
    assert FAR.describe() == (
        "the distance from RAM 0x0002 to RAM 0x0003 each time RAM 0x0004 goes up, "
        "as high as possible"
    )
    pressed = Way(name(PX), f"{BUTTON}Grab", Better.LOWER)
    assert pressed.describe() == "RAM 0x0002 each time Grab is pressed, as low as possible"
    assert pressed.button == "Grab"
    assert pressed.values == (name(PX),)
    assert FAR.values == (name(PX), name(OX), name(GRABS))
    assert scored().describe().startswith("finish a level; scored on the distance from")


@pytest.mark.parametrize(
    "make",
    [
        lambda: Way("", name(GRABS)),
        lambda: Way(name(PX), " "),
        lambda: Way(name(PX), BUTTON),
        lambda: Way(name(PX), name(GRABS), "higher"),  # type: ignore[arg-type]
        lambda: Way(name(PX), name(GRABS), apart_from=""),
        lambda: Way(name(PX), name(GRABS), apart_from=name(PX)),
        lambda: Rule(RuleKind.WAY),
        lambda: Rule(RuleKind.WAY, way="far"),  # type: ignore[arg-type]
        lambda: Rule(RuleKind.NO_DAMAGE, way=FAR),
        lambda: Challenge(
            "two", Finish.LEVEL, (Rule(RuleKind.WAY, way=FAR), Rule(RuleKind.WAY, way=FAR))
        ),
    ],
)
def test_bad_ways_refused(make: Callable[[], object]) -> None:
    with pytest.raises(InvalidValueError):
        make()


def test_challenge_records_keep_the_way() -> None:
    challenge = scored(Way(name(PX), f"{BUTTON}Grab", Better.LOWER), Rule(RuleKind.NO_REWINDS))
    record = challenge_to_record(challenge)
    assert record["rules"][0]["way"] == {
        "measure": name(PX),
        "when": "button: Grab",
        "better": "as low as possible",
        "apart_from": None,
    }
    assert challenge_from_record(record) == challenge
    for damaged in ({"measure": name(PX)}, {**record["rules"][0]["way"], "better": "far"}):
        with pytest.raises(InvalidValueError):
            challenge_from_record(
                {**record, "rules": [{"kind": "a particular way", "way": damaged}]}
            )


# --- what the lab can offer -------------------------------------------------------------------


def test_only_values_the_lab_found_can_be_measured() -> None:
    assert offer_measures(notebook()) == ()
    assert RuleKind.WAY not in offer_rules(notebook())
    book = notebook(*BOOK)
    assert offer_measures(book) == (name(PX), name(OX), name(GRABS))
    assert RuleKind.WAY in offer_rules(book)
    health = place(HP, named=name(HP), role="health")
    book.record(seen(Role.HEALTH.subject, "RAM 0x0001 is health", health))
    assert name(HP) in offer_measures(book)  # a named role is a value it found too
    _, way, _ = needs(scored(), book)
    assert way.met
    _, unknown, _ = needs(scored(), notebook(PX))
    assert not unknown.met
    assert "hasn't found RAM 0x0003, RAM 0x0004" in unknown.reason
    with pytest.raises(InvalidValueError):
        offer_measures("book")  # type: ignore[arg-type]


# --- the score --------------------------------------------------------------------------------


def test_each_moment_is_measured_with_the_best_and_the_average() -> None:
    verdict = judge(scored(), notebook(*BOOK), run(changes=grabs((10, 25), (30, 22), (50, 28))))
    assert verdict.outcome is Outcome.PASSED
    score = verdict.score
    assert score is not None
    assert score.moments == ((1011, 15), (1031, 18), (1051, 12))  # the distance, frame before
    assert score.best == 18
    assert score.average == 15.0
    assert score.describe().endswith("3 time(s), 15, 18, 12; best 18, average 15.0")


def test_lower_is_better_picks_the_smallest() -> None:
    way = Way(name(PX), name(GRABS), Better.LOWER)
    score = judge(scored(way), notebook(*BOOK), run(changes=grabs((10, 25), (30, 22)))).score
    assert score is not None
    assert [v for _, v in score.moments] == [25, 22]
    assert score.best == 22


def test_a_button_moment_counts_only_new_presses() -> None:
    way = Way(name(PX), f"{BUTTON}Grab", Better.HIGHER)
    held = (20, 21, 22, 50, 70, 71)  # three presses: at 20, 50 and 70
    score = judge(scored(way), notebook(*BOOK), run(presses=held)).score
    assert score is not None
    assert [f for f, _ in score.moments] == [1020, 1050, 1070]


def test_moments_after_the_finish_dont_count() -> None:
    changes = grabs((10, 25), (85, 30))
    score = judge(scored(), notebook(*BOOK), run(changes=changes)).score
    assert score is not None
    assert len(score.moments) == 1


def test_no_moments_is_a_score_of_nothing_measured() -> None:
    score = judge(scored(), notebook(*BOOK), run()).score
    assert score is not None
    assert score.moments == ()
    assert score.best is None
    assert score.average is None
    assert score.describe().endswith("nothing to measure (it never happened)")


# --- the score never changes the outcome ------------------------------------------------------


def test_a_failure_stays_a_failure_and_a_pass_a_pass() -> None:
    book = notebook(*BOOK)
    changes = grabs((10, 25))
    write = WriteRecord(Frame(1005), "RAM", HP, b"\x09", "cheat: test")
    failed = judge(scored(), book, run(changes=changes, writes=(write,)))
    assert failed.outcome is Outcome.FAILED
    assert failed.score is not None
    assert failed.score.moments == ((1011, 15),)
    assert judge(scored(), book, run(changes=changes)).outcome is Outcome.PASSED


def test_what_cant_be_measured_is_said_and_the_run_is_still_judged() -> None:
    unknown = judge(scored(), notebook(PX), run(changes=grabs((10, 25))))
    assert unknown.outcome is Outcome.PASSED  # the way is only reported
    assert unknown.score is not None
    assert unknown.score.note == "the lab hasn't found RAM 0x0003, RAM 0x0004"
    assert "not measured" in unknown.score.describe()
    elsewhere = judge(scored(), notebook(*BOOK), run(regions=("VRAM",)))
    assert elsewhere.score is not None
    assert elsewhere.score.note is not None
    assert elsewhere.outcome is Outcome.CANT_BE_JUDGED  # its finish wasn't recorded either
    assert all("particular way" not in u for u in elsewhere.unmet)


def test_without_a_way_there_is_no_score() -> None:
    plain = Challenge("plain", Finish.LEVEL)
    assert judge(plain, notebook(*BOOK), run()).score is None


# --- verdict records --------------------------------------------------------------------------


def test_verdict_records_keep_the_score(tmp_path: Path) -> None:
    score = Score("what was measured", True, ((1011, 15), (1031, 18)))
    verdict = Verdict(Outcome.PASSED, "passed", Frame(1080), score=score)
    counted = CountedRun(scored(), "power-on", 1000, ((), ("Grab",)), verdict)
    with GameStore(tmp_path, GAME) as store:
        key = save_counted_run(store, counted)
        loaded = load_counted_runs(store)[key]
    assert loaded.verdict == verdict
    with pytest.raises(InvalidValueError):
        Score("", True)
    with pytest.raises(InvalidValueError):
        Score("x", True, ((1, 2),), note="both")
    with pytest.raises(InvalidValueError):
        Score("x", True, ((1, "2"),))  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        Verdict(Outcome.PASSED, "passed", Frame(1), score="good")  # type: ignore[arg-type]
