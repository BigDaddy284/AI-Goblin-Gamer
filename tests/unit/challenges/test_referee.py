"""The referee, on hand-made runs: health at RAM 1, lives at RAM 2, continues at RAM 3 and
progress at RAM 0x10."""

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
    Verdict,
    judge,
)
from ai_goblin_gamer.core import Frame, GameId, InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord, Recording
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

GAME = GameId("TEST", "crc32", "00000504")
H, L, C, P = 1, 2, 3, 0x10
ADDRESS = {Role.HEALTH: H, Role.LIVES: L, Role.CONTINUES: C}


def place(address: int, **extra: object) -> dict[str, object]:
    return {"region": "RAM", "address": address, "size": 1, "order": None, **extra}


def finding(subject: str, claim: str, level: Confidence, details: dict[str, object]) -> Finding:
    evidence = [
        Evidence(EvidenceKind.RECORDING, "seen", frames=(Frame(1),), details=details),
        Evidence(EvidenceKind.RECORDING, "seen again", frames=(Frame(2),), details=details),
    ]
    if level is Confidence.CONFIRMED:
        evidence.append(
            Evidence(EvidenceKind.EXPERIMENT, "set", trials=2, with_cheats=True, details=details)
        )
    return Finding(subject, claim, level, tuple(evidence))


def notebook(roles: Confidence = Confidence.CONFIRMED, *, level: bool = True) -> Notebook:
    book = Notebook(GAME)
    if level:
        details = place(P, value_subject="RAM 0x0010", after=2)
        book.record(finding(END_OF_LEVEL, "a level ends", Confidence.HIGH, details))
    for role, address in ADDRESS.items():
        subject = f"RAM 0x{address:04X}"
        details = place(address, named=subject, role=role.value)
        book.record(finding(role.subject, f"{subject} is {role.value}", roles, details))
    return book


def run(
    frames: int = 100,
    *,
    changes: Callable[[int, bytearray], None] | None = None,
    finish_at: int | None = 80,
    **kwargs: object,
) -> RunRecord:
    recording = Recording(GAME, ("RAM",))
    number = 1000
    for i in range(frames + 1):
        ram = bytearray(32)
        ram[H], ram[L], ram[C], ram[P] = 5, 3, 2, 1
        if finish_at is not None and i >= finish_at:
            ram[P] = 2
        if changes is not None:
            changes(i, ram)
        recording._append(FrameRecord(Frame(number), frozenset(), {"RAM": bytes(ram)}))
        number += 1
    options: dict[str, object] = {"writes": (), "clean_start": True, **kwargs}
    return RunRecord(recording, **options)  # type: ignore[arg-type]


def rules(*kinds: RuleKind) -> tuple[Rule, ...]:
    return tuple(Rule(k) for k in kinds)


ALL = Challenge(
    "everything",
    Finish.LEVEL,
    rules(RuleKind.NO_DAMAGE, RuleKind.NO_LIVES_LOST, RuleKind.NO_CONTINUES, RuleKind.NO_REWINDS),
)


def test_a_clean_run_passes() -> None:
    verdict = judge(ALL, notebook(), run())
    assert verdict == Verdict(
        Outcome.PASSED,
        "finish a level at frame 1080; every rule held on every frame",
        Frame(1080),
    )


def hurt_at(frame: int, address: int = H, to: int = 4) -> Callable[[int, bytearray], None]:
    def change(i: int, ram: bytearray) -> None:
        if i >= frame:
            ram[address] = to

    return change


@pytest.mark.parametrize(
    ("address", "rule", "reason"),
    [
        (H, "no damage", "health (RAM 0x0001) went down from 5 to 4"),
        (L, "no lives lost", "lives (RAM 0x0002) went down from 3 to 4"),
        (C, "no continues", "continues (RAM 0x0003) changed from 2 to 4"),
    ],
)
def test_the_first_broken_frame_is_named(address: int, rule: str, reason: str) -> None:
    to = 4 if address != L else 2
    reason = reason.replace("to 4", f"to {to}")
    verdict = judge(ALL, notebook(), run(changes=hurt_at(30, address, to)))
    assert verdict.outcome is Outcome.FAILED
    assert verdict.frame == Frame(1030)
    assert verdict.rule == rule
    assert verdict.reason == f"at frame 1030: {reason}"


def test_health_going_up_is_fine_and_after_the_finish_nothing_counts() -> None:
    def change(i: int, ram: bytearray) -> None:
        if i >= 10:
            ram[H] = 9
        if i >= 90:
            ram[H] = 1  # after the finish at 80

    assert judge(ALL, notebook(), run(changes=change)).outcome is Outcome.PASSED


def test_any_write_fails_even_when_other_parts_cant_be_judged() -> None:
    write = WriteRecord(Frame(1040), "RAM", 1, b"\x05", "cheat:keep-health")
    book = notebook(Confidence.HIGH, level=False)
    verdict = judge(ALL, book, run(writes=(write,)))
    assert verdict.outcome is Outcome.FAILED
    assert verdict.rule == "no cheats"
    assert verdict.frame == Frame(1040)
    assert "by cheat:keep-health" in verdict.reason


def test_not_a_clean_start_fails_at_the_first_frame() -> None:
    verdict = judge(ALL, notebook(), run(clean_start=False, changes=hurt_at(5)))
    assert verdict.outcome is Outcome.FAILED
    assert verdict.rule == "no cheats"  # first among equals... and earliest
    assert verdict.frame == Frame(1000)
    assert "clean history" in verdict.reason


def test_a_rewind_fails() -> None:
    verdict = judge(ALL, notebook(), run(rewinds=(Frame(1050),)))
    assert verdict.outcome is Outcome.FAILED
    assert verdict.rule == "no rewinds"
    assert verdict.reason == "at frame 1050: the real timeline was taken back at frame 1050"
    plain = Challenge("no rewind rule", Finish.LEVEL)
    assert judge(plain, notebook(), run(rewinds=(Frame(1050),))).outcome is Outcome.PASSED


def test_time_limit() -> None:
    fast = Challenge("fast", Finish.LEVEL, (Rule(RuleKind.TIME_LIMIT, 80),))
    assert judge(fast, notebook(), run()).outcome is Outcome.PASSED
    faster = Challenge("faster", Finish.LEVEL, (Rule(RuleKind.TIME_LIMIT, 50),))
    verdict = judge(faster, notebook(), run())
    assert verdict.outcome is Outcome.FAILED
    assert verdict.rule == "within 50 frames"
    assert verdict.frame == Frame(1051)


def test_finish_not_reached() -> None:
    verdict = judge(ALL, notebook(), run(finish_at=None))
    assert verdict.outcome is Outcome.FAILED
    assert verdict.rule == "finish a level"
    assert verdict.frame == Frame(1100)
    assert verdict.reason == "at frame 1100: the finish wasn't reached"


def test_finish_the_game() -> None:
    book = notebook()
    details = place(P, value_subject="RAM 0x0010", value=2, check="ignores every button")
    book.record(finding(END_OF_GAME, "the game ends", Confidence.MEDIUM, details))
    game = Challenge("all of it", Finish.GAME, rules(RuleKind.NO_DAMAGE))
    seen = judge(game, book, run(ending_frame=Frame(1090)))
    assert seen.outcome is Outcome.PASSED
    assert seen.frame == Frame(1090)
    unseen = judge(game, book, run())
    assert unseen.outcome is Outcome.FAILED
    assert unseen.reason.endswith("the finish wasn't reached")
    never = judge(game, notebook(), run(ending_frame=Frame(1090)))
    assert never.outcome is Outcome.CANT_BE_JUDGED
    assert never.unmet[0].startswith("finish the game: the lab hasn't seen the ending")


def test_cant_be_judged_lists_every_reason() -> None:
    verdict = judge(ALL, notebook(Confidence.HIGH, level=False), run(changes=hurt_at(30)))
    assert verdict.outcome is Outcome.CANT_BE_JUDGED  # health going down isn't confirmed damage
    assert len(verdict.unmet) == 4
    assert verdict.unmet[0].startswith("finish a level: the lab hasn't seen a level end")
    assert verdict.unmet[1].startswith("no damage: health is only high")


def test_unrecorded_memory_cant_be_judged() -> None:
    recording = Recording(GAME, ("VRAM",))
    for i in range(10):
        recording._append(FrameRecord(Frame(i), frozenset(), {"VRAM": bytes(32)}))
    verdict = judge(ALL, notebook(), RunRecord(recording, (), True))
    assert verdict.outcome is Outcome.CANT_BE_JUDGED
    assert any("wasn't recorded" in u for u in verdict.unmet)


def test_no_thinking_ahead_rule() -> None:
    challenge = Challenge("no peeking", Finish.LEVEL, rules(RuleKind.NO_THINKING_AHEAD))
    looked = run(looked_ahead=(Frame(1030), Frame(1010)))
    verdict = judge(challenge, notebook(), looked)
    assert verdict == Verdict(
        Outcome.FAILED,
        "at frame 1010: the lab loaded a save state to imagine futures at frame 1010",
        Frame(1010),
        "no thinking ahead",
    )
    # Without the rule, thinking ahead is allowed (DESIGN.md §3.4b).
    assert judge(ALL, notebook(), looked).outcome is Outcome.PASSED
    # After the finish nothing counts.
    assert judge(challenge, notebook(), run(looked_ahead=(Frame(1090),))).outcome is (
        Outcome.PASSED
    )
    with pytest.raises(InvalidValueError):
        run(looked_ahead=[Frame(1010)])


def test_fresh_notebook_rule() -> None:
    fresh = Challenge("first time", Finish.LEVEL, rules(RuleKind.FRESH_NOTEBOOK))
    assert judge(fresh, notebook(), run(fresh_notebook=True)).outcome is Outcome.PASSED
    verdict = judge(fresh, notebook(), run())
    assert verdict.outcome is Outcome.FAILED
    assert verdict.rule == "first time seeing the game"


def test_bad_input_refused() -> None:
    with pytest.raises(InvalidValueError):
        judge("challenge", notebook(), run())  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        judge(ALL, "book", run())  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        judge(ALL, notebook(), "run")  # type: ignore[arg-type]
    good = run()
    for bad in (
        {"writes": ["w"]},
        {"clean_start": 1},
        {"fresh_notebook": "yes"},
        {"ending_frame": 5},
        {"rewinds": [Frame(3)]},
    ):
        with pytest.raises(InvalidValueError):
            RunRecord(good.recording, **{"writes": (), "clean_start": True, **bad})  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        RunRecord(Recording(GAME, ("RAM",)), (), True)
    with pytest.raises(InvalidValueError):
        Verdict(Outcome.FAILED, "x")
    with pytest.raises(InvalidValueError):
        Verdict(Outcome.PASSED, "x")
    with pytest.raises(InvalidValueError):
        Verdict(Outcome.CANT_BE_JUDGED, "x")
