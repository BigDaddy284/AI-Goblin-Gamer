"""The game setup rule (T-508a2): a setting at a chosen value from the start, never changing.

Hand-made runs as in test_referee.py: a setting at RAM 4 (seen at 0, 1 and 2), progress at
RAM 0x10. The run's setting starts at 1 unless a test changes it.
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
    judge,
    needs,
    offer_rules,
    offer_settings,
    setting_values,
)
from ai_goblin_gamer.core import Frame, GameId, InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord, Recording
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    SETTING,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    find_settings,
    reach_play,
)
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "0508a200")
S, P, OTHER = 4, 0x10, 5
SUBJECT = f"{SETTING}RAM 0x{S:04X}"
OTHER_SUBJECT = f"{SETTING}RAM 0x{OTHER:04X}"


def chose(address: int, value: int, *, with_cheats: bool = False) -> Evidence:
    details = {
        "kind": "setting",
        "region": "RAM",
        "address": address,
        "size": 1,
        "order": None,
        "screen": 0,
        "button": "Right",
        "taps": value,
        "value": value,
        "plain": 0,
        "values": (0, 1, 2),
    }
    return Evidence(
        EvidenceKind.EXPERIMENT,
        f"Right tapped {value}",
        trials=1,
        with_cheats=with_cheats,
        details=details,
    )


def unchosen(address: int, *, with_cheats: bool = False) -> Evidence:
    details = {"kind": "setting unchosen", "region": "RAM", "address": address, "value": 0}
    return Evidence(
        EvidenceKind.EXPERIMENT, "played twice", trials=2, with_cheats=with_cheats, details=details
    )


def setting(
    address: int = S,
    level: Confidence = Confidence.HIGH,
    *,
    imported: bool = False,
    with_cheats: bool = False,
) -> Finding:
    evidence = (
        (unchosen(address, with_cheats=with_cheats), chose(address, 1, with_cheats=with_cheats))
        if level >= Confidence.HIGH
        else (chose(address, 1),)
    )
    return Finding(
        f"{SETTING}RAM 0x{address:04X}",
        "set on the opening screens and then fixed in play",
        level,
        (*evidence, chose(address, 2, with_cheats=with_cheats)),
        imported=imported,
    )


def notebook(*findings: Finding, level: bool = True) -> Notebook:
    book = Notebook(GAME)
    if level:
        details = {"region": "RAM", "address": P, "size": 1, "order": None, "after": 2}
        seen = tuple(
            Evidence(EvidenceKind.RECORDING, "seen", frames=(Frame(n),), details=details)
            for n in (1, 2)
        )
        book.record(Finding(END_OF_LEVEL, "a level ends", Confidence.HIGH, seen))
    for finding in findings:
        book.record(finding)
    return book


def run(
    frames: int = 100,
    *,
    start: int = 1,
    changes: Callable[[int, bytearray], None] | None = None,
    finish_at: int | None = 80,
    regions: tuple[str, ...] = ("RAM",),
    **kwargs: object,
) -> RunRecord:
    recording = Recording(GAME, regions)
    for i in range(frames + 1):
        ram = bytearray(32)
        ram[S], ram[P] = start, 1
        if finish_at is not None and i >= finish_at:
            ram[P] = 2
        if changes is not None:
            changes(i, ram)
        memory = {r: bytes(ram) for r in regions}
        recording._append(FrameRecord(Frame(1000 + i), frozenset(), memory))
    options: dict[str, object] = {"writes": (), "clean_start": True, **kwargs}
    return RunRecord(recording, **options)  # type: ignore[arg-type]


def at(value: int, subject: str = SUBJECT) -> Challenge:
    return Challenge(
        "set up", Finish.LEVEL, (Rule(RuleKind.SETTING, setting=subject, value=value),)
    )


def set_at(frame: int, value: int) -> Callable[[int, bytearray], None]:
    def change(i: int, ram: bytearray) -> None:
        if i >= frame:
            ram[S] = value

    return change


# --- the rule itself ------------------------------------------------------------------------


def test_a_setup_rule_names_its_setting_and_value() -> None:
    rule = Rule(RuleKind.SETTING, setting=SUBJECT, value=2)
    assert rule.place == "RAM 0x0004"
    assert rule.describe() == "with RAM 0x0004 at 2"
    challenge = at(2)
    assert challenge.describe() == "finish a level; with RAM 0x0004 at 2, no cheats"
    assert challenge.rule(RuleKind.NO_CHEATS) is not None


def test_two_settings_can_be_set_up_but_not_one_twice() -> None:
    both = Challenge(
        "both",
        Finish.LEVEL,
        (
            Rule(RuleKind.SETTING, setting=SUBJECT, value=1),
            Rule(RuleKind.SETTING, setting=OTHER_SUBJECT, value=0),
        ),
    )
    assert len(both.rules) == 3
    with pytest.raises(InvalidValueError, match="only be given once"):
        Challenge(
            "twice",
            Finish.LEVEL,
            (
                Rule(RuleKind.SETTING, setting=SUBJECT, value=1),
                Rule(RuleKind.SETTING, setting=SUBJECT, value=2),
            ),
        )


@pytest.mark.parametrize(
    "make",
    [
        lambda: Rule(RuleKind.SETTING),
        lambda: Rule(RuleKind.SETTING, setting=SUBJECT),
        lambda: Rule(RuleKind.SETTING, value=1),
        lambda: Rule(RuleKind.SETTING, setting="RAM 0x0004", value=1),
        lambda: Rule(RuleKind.SETTING, setting=SETTING, value=1),
        lambda: Rule(RuleKind.SETTING, setting=SUBJECT, value=-1),
        lambda: Rule(RuleKind.SETTING, setting=SUBJECT, value=True),
        lambda: Rule(RuleKind.SETTING, setting=SUBJECT, value=1.0),  # type: ignore[arg-type]
        lambda: Rule(RuleKind.SETTING, 10, SUBJECT, 1),
        lambda: Rule(RuleKind.NO_DAMAGE, setting=SUBJECT),
        lambda: Rule(RuleKind.TIME_LIMIT, 60, value=1),
    ],
)
def test_bad_setup_rules_refused(make: Callable[[], Rule]) -> None:
    with pytest.raises(InvalidValueError):
        make()


def test_records_keep_the_setting_and_value() -> None:
    challenge = Challenge(
        "setup",
        Finish.GAME,
        (Rule(RuleKind.SETTING, setting=SUBJECT, value=2), Rule(RuleKind.TIME_LIMIT, 600)),
    )
    record = challenge_to_record(challenge)
    assert record["rules"][0] == {
        "kind": "game setup",
        "frames": None,
        "setting": SUBJECT,
        "value": 2,
    }
    assert "setting" not in record["rules"][1]
    assert challenge_from_record(record) == challenge
    damaged = {**record, "rules": [{"kind": "game setup", "setting": SUBJECT}]}
    with pytest.raises(InvalidValueError):
        challenge_from_record(damaged)


# --- what the lab can offer -----------------------------------------------------------------


def test_only_usable_settings_are_offered_with_their_values() -> None:
    assert offer_settings(notebook()) == ()
    assert RuleKind.SETTING not in offer_rules(notebook())
    book = notebook(
        setting(S),
        setting(OTHER, Confidence.MEDIUM),
        setting(6, imported=True),
        setting(7, with_cheats=True),
    )
    assert offer_settings(book) == ((SUBJECT, (0, 1, 2)),)
    assert RuleKind.SETTING in offer_rules(book)
    assert setting_values(setting(S)) == (0, 1, 2)
    with pytest.raises(InvalidValueError):
        offer_settings("book")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("book", "value", "reason"),
    [
        (notebook(), 1, "the lab hasn't found that setting"),
        (notebook(setting(imported=True)), 1, "the lab hasn't found that setting"),
        (notebook(setting(with_cheats=True)), 1, "found only with cheats on"),
        (notebook(setting(level=Confidence.MEDIUM)), 1, "only medium, not high"),
        (notebook(setting()), 3, "the lab never saw RAM 0x0004 at 3, only at 0, 1, 2"),
    ],
)
def test_a_setting_the_lab_cant_vouch_for_is_not_met(
    book: Notebook, value: int, reason: str
) -> None:
    _, setup, _ = needs(at(value), book)
    assert not setup.met
    assert reason in setup.reason
    verdict = judge(at(value), book, run(start=value))
    assert verdict.outcome is Outcome.CANT_BE_JUDGED
    assert any(reason in u for u in verdict.unmet)


def test_a_setting_the_lab_found_is_met() -> None:
    _, setup, _ = needs(at(2), notebook(setting()))
    assert setup.met
    assert setup.part == "with RAM 0x0004 at 2"


# --- the referee ------------------------------------------------------------------------------


@pytest.mark.parametrize("value", [0, 1, 2])
def test_a_run_at_the_chosen_value_that_keeps_it_passes(value: int) -> None:
    verdict = judge(at(value), notebook(setting()), run(start=value))
    assert verdict.outcome is Outcome.PASSED
    assert verdict.frame == Frame(1080)


def test_a_run_that_starts_at_another_value_fails_at_its_first_frame() -> None:
    verdict = judge(at(2), notebook(setting()), run(start=1))
    assert verdict.outcome is Outcome.FAILED
    assert verdict.frame == Frame(1000)
    assert verdict.rule == "with RAM 0x0004 at 2"
    assert verdict.reason == "at frame 1000: RAM 0x0004 was 1 at the start, not 2"


def test_a_change_before_the_finish_fails_at_that_frame() -> None:
    verdict = judge(at(1), notebook(setting()), run(changes=set_at(30, 2)))
    assert verdict.outcome is Outcome.FAILED
    assert verdict.frame == Frame(1030)
    assert verdict.reason == "at frame 1030: RAM 0x0004 changed from 1 to 2"


def test_a_change_after_the_finish_does_not_count() -> None:
    verdict = judge(at(1), notebook(setting()), run(changes=set_at(90, 0)))
    assert verdict.outcome is Outcome.PASSED


def test_with_no_finish_seen_a_change_cant_be_placed() -> None:
    verdict = judge(at(1), notebook(setting(), level=False), run(changes=set_at(30, 2)))
    assert verdict.outcome is Outcome.CANT_BE_JUDGED


def test_an_unrecorded_setting_cant_be_judged() -> None:
    verdict = judge(at(1), notebook(setting()), run(regions=("VRAM",)))
    assert verdict.outcome is Outcome.CANT_BE_JUDGED
    assert any("RAM 0x0004's memory (RAM) wasn't recorded" in u for u in verdict.unmet)


def test_a_write_fails_a_run_even_when_the_setting_cant_be_judged() -> None:
    write = WriteRecord(Frame(1010), "RAM", 4, b"\x02", "cheat: test")
    verdict = judge(at(1), notebook(), run(writes=(write,)))
    assert verdict.outcome is Outcome.FAILED
    assert verdict.rule == "no cheats"


def test_two_settings_are_each_checked() -> None:
    book = notebook(setting(S), setting(OTHER))
    both = Challenge(
        "both",
        Finish.LEVEL,
        (
            Rule(RuleKind.SETTING, setting=SUBJECT, value=1),
            Rule(RuleKind.SETTING, setting=OTHER_SUBJECT, value=2),
        ),
    )

    def other_at(value: int) -> Callable[[int, bytearray], None]:
        def change(i: int, ram: bytearray) -> None:
            ram[OTHER] = value

        return change

    assert judge(both, book, run(changes=other_at(2))).outcome is Outcome.PASSED
    failed = judge(both, book, run(changes=other_at(0)))
    assert failed.outcome is Outcome.FAILED
    assert failed.rule == "with RAM 0x0005 at 2"


# --- a setting the lab really found ---------------------------------------------------------


def test_a_setting_found_on_the_practice_game_can_be_set_up() -> None:
    adapter = PracticeAdapter(13)
    adapter.connect()
    adapter.power_on()
    book = Notebook(adapter.game_id())
    for finding in find_settings(adapter, reach_play(adapter)):
        book.record(finding)
    ((subject, values),) = offer_settings(book)
    assert len(values) == 3
    for value in values:
        assert all(n.met for n in needs(at(value, subject), book)[1:])
