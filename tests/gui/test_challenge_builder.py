"""Setting a challenge on the Challenges tab (T-604)."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import QApplication, QCheckBox, QGridLayout, QLabel

from ai_goblin_gamer.challenges import BUTTON, Better, Challenge, Finish, Rule, RuleKind, Way
from ai_goblin_gamer.core import Frame, GameId, InvalidValueError
from ai_goblin_gamer.ui.challenge_builder import NO_CHEATS_TEXT, NO_NOTEBOOK, ChallengeBuilder
from ai_goblin_gamer.ui.main_window import MainWindow
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
)

pytestmark = pytest.mark.gui

GAME = GameId("TEST", "crc32", "06040001")


def place(address: int, **extra: object) -> dict[str, object]:
    return {"region": "RAM", "address": address, "size": 1, "order": None, **extra}


def found(
    subject: str, claim: str, details: dict[str, object], level: Confidence = Confidence.HIGH
) -> Finding:
    evidence = [
        Evidence(EvidenceKind.RECORDING, "seen", frames=(Frame(n),), details=details)
        for n in (1, 2)
    ]
    if level is Confidence.CONFIRMED:
        evidence.append(
            Evidence(EvidenceKind.EXPERIMENT, "set", trials=2, with_cheats=True, details=details)
        )
    return Finding(subject, claim, level, tuple(evidence))


def notebook(*, level: bool = True) -> Notebook:
    book = Notebook(GAME)
    findings = [
        found(
            "role: health",
            "RAM 0x0030 is health",
            place(0x30, named="RAM 0x0030", role="health"),
            Confidence.CONFIRMED,
        ),
        found(
            "setting: RAM 0x0004",
            "set by the opening screens",
            place(4, kind="setting", values=(0, 1, 2), value=1),
        ),
        found(
            "kinds of hit: RAM 0x0006",
            "health went down only while RAM 0x0006 was 1 or 2",
            place(6, kind="hit kind", values=(1, 2), counts=(4, 3), share=0.2, rank=1),
        ),
        found("RAM 0x0040", "it counts up", place(0x40, kind="counter")),
        found("button Jump held, from frame 100", "it changed 3 bytes", {"button": "Jump"}),
    ]
    if level:
        findings.append(
            found(END_OF_LEVEL, "a level ends", place(0x20, value_subject="RAM 0x0020", after=1))
        )
    for finding in findings:
        book.record(finding)
    return book


@pytest.fixture
def builder(qapp: QApplication) -> ChallengeBuilder:
    shown = ChallengeBuilder()
    shown.show()
    return shown


def test_no_notebook_says_so(builder: ChallengeBuilder) -> None:
    assert builder.message.isVisible()
    assert builder.message.text() == NO_NOTEBOOK
    assert not builder.form.isVisible()
    assert builder.set_challenge() is None


def test_what_cant_be_checked_is_disabled_with_the_reason(builder: ChallengeBuilder) -> None:
    builder.show_notebook(notebook())
    assert not builder.message.isVisible()
    lives = builder.rule_boxes[RuleKind.NO_LIVES_LOST]
    assert not lives.isEnabled()
    assert lives.toolTip() == "the lab hasn't found lives yet"
    assert builder.reasons[RuleKind.NO_LIVES_LOST].isVisible()
    assert builder.reasons[RuleKind.NO_LIVES_LOST].text() == (
        "Not yet: the lab hasn't found lives yet"
    )
    assert builder.rule_boxes[RuleKind.NO_DAMAGE].isEnabled()
    assert not builder.reasons[RuleKind.NO_DAMAGE].isVisible()
    model = builder.finish.model()
    assert isinstance(model, QStandardItemModel)
    assert model.item(0).isEnabled()  # finish a level
    assert not model.item(1).isEnabled()  # finish the game: not seen yet
    assert "hasn't seen the ending" in model.item(1).toolTip()
    assert builder.finish.currentData() is Finish.LEVEL


LOCKED = (
    "Locked: No cheats: always part of every challenge. A run with a cheat on, or anything "
    "written to the game's memory, can never pass."
)


def position(grid: QGridLayout, index: int) -> tuple[int, int, int, int]:
    """Row, column, rows and columns of a grid's item (the stubs type them as one object)."""
    place = grid.getItemPosition(index)
    assert isinstance(place, tuple)
    row, column, rows, columns = (int(n) for n in place)
    return row, column, rows, columns


def test_no_cheats_is_always_on(builder: ChallengeBuilder) -> None:
    """T4 and T5 (AC 4, AC 5): a fixed rule shown as a label, and in every challenge built."""
    builder.show_notebook(notebook())
    assert builder.findChild(QCheckBox, "noCheats") is None  # no tick box to try to untick
    assert all(box.objectName() != "noCheats" for box in builder.findChildren(QCheckBox))
    label = builder.findChild(QLabel, "noCheats")
    assert label is builder.no_cheats
    assert label.text() == NO_CHEATS_TEXT == LOCKED
    assert label.wordWrap()
    assert label.isVisible()
    # Plain letters only, which every font draws: no padlock (CI's Windows fonts can't draw it,
    # and there Qt's font check says no to every character, so it can't be asked).
    assert label.text().isascii()
    # Where the check box was: under the last rule's rows, across both columns.
    form = builder.form.layout()
    assert form is not None
    item = form.itemAt(0)
    assert item is not None
    grid = item.layout()
    assert isinstance(grid, QGridLayout)
    index = grid.indexOf(label)
    assert index >= 0
    places = [position(grid, i) for i in range(grid.count())]
    row, column, rows, columns = places[index]
    assert (column, rows, columns) == (0, 1, 2)
    assert row == max(place[0] for i, place in enumerate(places) if i != index) + 1
    challenge = builder.set_challenge()
    assert challenge is not None
    assert challenge.rules == (Rule(RuleKind.NO_CHEATS),)
    # Every other rule off: the challenge, whole, as it was built before T-703.
    assert challenge == Challenge("My challenge", Finish.LEVEL, (Rule(RuleKind.NO_CHEATS),))
    assert challenge.name == "My challenge"
    assert challenge.finish is Finish.LEVEL


def _choose_damage_and_time(builder: ChallengeBuilder) -> None:
    builder.name.setText("careful")
    builder.rule_boxes[RuleKind.NO_DAMAGE].setChecked(True)
    builder.rule_boxes[RuleKind.TIME_LIMIT].setChecked(True)
    builder.time_limit.setValue(900)


def _choose_setting(builder: ChallengeBuilder) -> None:
    builder.rule_boxes[RuleKind.SETTING].setChecked(True)
    builder.setting_value.setCurrentIndex(2)


def _choose_hits(builder: ChallengeBuilder) -> None:
    builder.rule_boxes[RuleKind.ONLY_HITS].setChecked(True)
    item = builder.hit_values.item(1)
    assert item is not None
    item.setCheckState(Qt.CheckState.Checked)


def _choose_way(builder: ChallengeBuilder) -> None:
    builder.rule_boxes[RuleKind.WAY].setChecked(True)
    builder.measure.setCurrentIndex(builder.measure.findData("RAM 0x0030"))
    builder.moment.setCurrentIndex(builder.moment.findData(f"{BUTTON}Jump"))
    builder.better.setCurrentIndex(builder.better.findData(Better.LOWER))
    builder.apart_from.setCurrentIndex(builder.apart_from.findData("RAM 0x0040"))


def _choose_damage(builder: ChallengeBuilder) -> None:
    builder.rule_boxes[RuleKind.NO_DAMAGE].setChecked(True)


NO_CHEATS = Rule(RuleKind.NO_CHEATS)


@pytest.mark.parametrize(
    ("choose", "expected"),
    [
        (lambda _: None, Challenge("My challenge", Finish.LEVEL, (NO_CHEATS,))),
        (
            _choose_damage_and_time,
            Challenge(
                "careful",
                Finish.LEVEL,
                (Rule(RuleKind.NO_DAMAGE), Rule(RuleKind.TIME_LIMIT, 900), NO_CHEATS),
            ),
        ),
        (
            _choose_setting,
            Challenge(
                "My challenge",
                Finish.LEVEL,
                (Rule(RuleKind.SETTING, setting="setting: RAM 0x0004", value=2), NO_CHEATS),
            ),
        ),
        (
            _choose_hits,
            Challenge(
                "My challenge",
                Finish.LEVEL,
                (
                    Rule(RuleKind.ONLY_HITS, hits="kinds of hit: RAM 0x0006", allowed=(2,)),
                    NO_CHEATS,
                ),
            ),
        ),
        (
            _choose_way,
            Challenge(
                "My challenge",
                Finish.LEVEL,
                (
                    Rule(
                        RuleKind.WAY,
                        way=Way("RAM 0x0030", f"{BUTTON}Jump", Better.LOWER, "RAM 0x0040"),
                    ),
                    NO_CHEATS,
                ),
            ),
        ),
        (
            _choose_damage,
            Challenge("My challenge", Finish.LEVEL, (Rule(RuleKind.NO_DAMAGE), NO_CHEATS)),
        ),
    ],
    ids=["nothing else", "damage and time", "setting", "only hits", "way", "no damage"],
)
def test_every_challenge_built_carries_no_cheats(
    builder: ChallengeBuilder, choose: Callable[[ChallengeBuilder], None], expected: Challenge
) -> None:
    """T5 (AC 5): each set of choices of the tests here: NO_CHEATS in, the challenge as before."""
    builder.show_notebook(notebook())
    choose(builder)
    built = builder.build()
    assert NO_CHEATS in built.rules
    assert [r.kind for r in built.rules].count(RuleKind.NO_CHEATS) == 1
    assert built == expected
    assert built.rules == expected.rules  # the same rules, in the same order
    told = builder.set_challenge()
    assert told == expected


def test_simple_rules_and_frames(builder: ChallengeBuilder) -> None:
    builder.show_notebook(notebook())
    builder.name.setText("careful")
    builder.rule_boxes[RuleKind.NO_DAMAGE].setChecked(True)
    builder.rule_boxes[RuleKind.TIME_LIMIT].setChecked(True)
    builder.time_limit.setValue(900)
    assert builder.build() == Challenge(
        "careful", Finish.LEVEL, (Rule(RuleKind.NO_DAMAGE), Rule(RuleKind.TIME_LIMIT, 900))
    )


def test_a_rules_own_choices_are_used_only_when_it_is_chosen(builder: ChallengeBuilder) -> None:
    builder.show_notebook(notebook())
    holder = builder.choices[RuleKind.TIME_LIMIT]
    assert not holder.isEnabled()
    builder.rule_boxes[RuleKind.TIME_LIMIT].setChecked(True)
    assert holder.isEnabled()


def test_game_setup_from_the_settings_found(builder: ChallengeBuilder) -> None:
    builder.show_notebook(notebook())
    assert builder.setting.currentText() == "setting"
    assert [builder.setting_value.itemText(i) for i in range(builder.setting_value.count())] == [
        "0",
        "1",
        "2",
    ]
    builder.rule_boxes[RuleKind.SETTING].setChecked(True)
    builder.setting_value.setCurrentIndex(2)
    rule = builder.build().rule(RuleKind.SETTING)
    assert rule == Rule(RuleKind.SETTING, setting="setting: RAM 0x0004", value=2)


def test_only_certain_hits_needs_an_allowed_value(builder: ChallengeBuilder) -> None:
    told: list[Challenge] = []
    builder.on_set = told.append
    builder.show_notebook(notebook())
    builder.rule_boxes[RuleKind.ONLY_HITS].setChecked(True)
    assert builder.hit_values.count() == 2
    assert builder.set_challenge() is None  # nothing allowed: the model refuses
    assert builder.problem.text().startswith("Can't set this challenge:")
    assert told == []
    assert builder.challenge is None
    item = builder.hit_values.item(1)
    assert item is not None
    item.setCheckState(Qt.CheckState.Checked)
    challenge = builder.set_challenge()
    assert challenge is not None
    assert challenge.rule(RuleKind.ONLY_HITS) == Rule(
        RuleKind.ONLY_HITS, hits="kinds of hit: RAM 0x0006", allowed=(2,)
    )
    assert told == [challenge]


def test_a_particular_way(builder: ChallengeBuilder) -> None:
    builder.show_notebook(notebook())
    builder.rule_boxes[RuleKind.WAY].setChecked(True)
    moments = [builder.moment.itemData(i) for i in range(builder.moment.count())]
    assert f"{BUTTON}Jump" in moments
    builder.measure.setCurrentIndex(builder.measure.findData("RAM 0x0030"))
    builder.moment.setCurrentIndex(builder.moment.findData(f"{BUTTON}Jump"))
    builder.better.setCurrentIndex(builder.better.findData(Better.LOWER))
    builder.apart_from.setCurrentIndex(builder.apart_from.findData("RAM 0x0040"))
    rule = builder.build().rule(RuleKind.WAY)
    assert rule == Rule(
        RuleKind.WAY, way=Way("RAM 0x0030", f"{BUTTON}Jump", Better.LOWER, "RAM 0x0040")
    )
    builder.apart_from.setCurrentIndex(builder.apart_from.findData("RAM 0x0030"))
    assert builder.set_challenge() is None  # a distance from a value to itself
    assert "two different values" in builder.problem.text()


def test_the_summary_shows_each_part_and_its_need(builder: ChallengeBuilder) -> None:
    builder.show_notebook(notebook())
    builder.rule_boxes[RuleKind.NO_DAMAGE].setChecked(True)
    builder.set_challenge()
    lines = builder.summary_lines()
    assert lines[0].startswith("Finish a level  ✓ the lab has seen a level end")
    assert lines[1] == "no damage  ✓ health is confirmed: this value is health"
    assert lines[2] == "no cheats  ✓ checked from the emulator itself"
    assert all("0x" not in line for line in lines)


def test_without_a_finish_nothing_is_set(builder: ChallengeBuilder) -> None:
    builder.show_notebook(notebook(level=False))
    assert builder.finish.currentIndex() == -1
    assert builder.set_challenge() is None
    assert "can't tell when any finish happens" in builder.problem.text()


def test_a_new_notebook_refreshes_the_choices(builder: ChallengeBuilder) -> None:
    builder.show_notebook(notebook())
    builder.rule_boxes[RuleKind.NO_DAMAGE].setChecked(True)
    builder.set_challenge()
    builder.show_notebook(Notebook(GAME))
    assert not builder.rule_boxes[RuleKind.NO_DAMAGE].isChecked()
    assert not builder.rule_boxes[RuleKind.NO_DAMAGE].isEnabled()
    assert builder.setting.count() == 0
    assert builder.summary_lines() == ()
    assert builder.challenge is None
    builder.show_notebook(None)
    assert builder.message.isVisible()


def test_the_notebook_is_not_changed(builder: ChallengeBuilder) -> None:
    book = notebook()
    before = [(f.subject, f.claim, f.confidence, f.evidence) for f in book]
    builder.show_notebook(book)
    builder.rule_boxes[RuleKind.NO_DAMAGE].setChecked(True)
    builder.set_challenge()
    assert [(f.subject, f.claim, f.confidence, f.evidence) for f in book] == before


def test_invalid_input_refused(builder: ChallengeBuilder) -> None:
    with pytest.raises(InvalidValueError):
        builder.show_notebook("notebook")  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        ChallengeBuilder(on_set="tell me")  # type: ignore[arg-type]


def test_the_window_offers_challenges_from_its_notebook(window: MainWindow) -> None:
    index = window.tab_names().index("Challenges")
    tab = window.tabs.widget(index)
    assert tab is not None
    assert window.challenge_builder.parent() is tab  # beside the attempt view (T-605b)
    window.show_notebook(notebook())
    assert window.challenge_builder.rule_boxes[RuleKind.NO_DAMAGE].isEnabled()
