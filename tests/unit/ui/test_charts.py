"""Show mode's charts of measurements (T-614b): built only from the notebook's evidence."""

from __future__ import annotations

from typing import Any

import pytest
from scroller_game import (
    GAME,
    RIGHT,
    START,
    Scroller,
    connected,
    finding,
    lab_notebook,
    place,
)

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.ui.charts import ESCAPE_TITLE, Bar, Chart, charts, damage_chart, escape_chart
from ai_goblin_gamer.understanding import (
    ESCAPES,
    MEASURED,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    Role,
    measure_escapes,
)
from ai_goblin_gamer.understanding.escapes import ESCAPE
from ai_goblin_gamer.understanding.measuring import MEASURE


def role(name: Role, address: int) -> Finding:
    details = place(address, named=f"RAM 0x{address:04X}", role=name.value)
    claim = f"RAM 0x{address:04X} is {name.value}"
    return finding(name.subject, claim, Confidence.CONFIRMED, details)


def escapes(action: str, outs: list[bool]) -> Finding:
    evidence = tuple(
        Evidence(
            EvidenceKind.EXPERIMENT,
            "played twice",
            trials=2,
            state=f"s{n}",
            details={"check": ESCAPE, "action": action, "escaped": out},
        )
        for n, out in enumerate(outs)
    )
    return Finding(ESCAPES + action, f"{action} got out", Confidence.CONFIRMED, evidence)


def measured(action: str, value: str, ends: list[tuple[int, int]]) -> Finding:
    evidence = tuple(
        Evidence(
            EvidenceKind.EXPERIMENT,
            "played twice",
            trials=2,
            state=f"s{n}",
            details={
                "check": MEASURE,
                "action": action,
                "value_subject": value,
                "before": before,
                "after": after,
            },
        )
        for n, (before, after) in enumerate(ends)
    )
    return Finding(f"{MEASURED}{action} on {value}", "measured", Confidence.CONFIRMED, evidence)


def experiment(details: dict[str, object]) -> Evidence:
    return Evidence(EvidenceKind.EXPERIMENT, "played twice", trials=2, details=details)


def book_with(*findings: Finding) -> Notebook:
    book = Notebook(GAME)
    for each in findings:
        book.record(each)
    return book


def test_how_often_each_move_gets_out_of_a_hit() -> None:
    book = book_with(
        escapes("nothing", [False, False, False, False]),
        escapes("hold Jump", [True, True, False, True]),
        escapes("hold Left", [True]),
    )
    chart = escape_chart(book)
    assert chart is not None
    assert (chart.title, chart.top) == (ESCAPE_TITLE, 100)
    assert [(b.label, b.value, b.text) for b in chart.bars] == [
        ("hold Jump", 75, "3 of 4 (75%)"),
        ("hold Left", 100, "1 of 1 (100%)"),
        ("nothing", 0, "0 of 4 (0%)"),
    ]
    assert [chart.share(b) for b in chart.bars] == [0.75, 1.0, 0.0]


def test_how_much_of_the_hit_value_each_move_loses() -> None:
    health = role(Role.HEALTH, 0x10)
    book = book_with(
        health,
        role(Role.LIVES, 0x11),
        measured("hold Right", "RAM 0x0010", [(3, 2), (2, 0)]),
        measured("nothing", "RAM 0x0010", [(3, 3), (2, 2)]),
        measured("hold Down", "RAM 0x0010", [(2, 3), (1, 2)]),  # it healed
        measured("hold Right", "RAM 0x0011", [(3, 0)]),  # lives: not the hit value here
        measured("hold A", "RAM 0x0020", [(9, 0)]),  # another value altogether
    )
    chart = damage_chart(book)
    assert chart is not None
    assert chart.title == "Health each move loses on average"
    assert [(b.label, b.value, b.text) for b in chart.bars] == [
        ("hold Down", 0, "1 gained"),
        ("hold Right", 1.5, "1.5 lost"),
        ("nothing", 0, "0 lost"),
    ]
    assert chart.top == 1.5  # the biggest loss fills the chart
    lives_only = book_with(role(Role.LIVES, 0x11), measured("hold Right", "RAM 0x0011", [(3, 1)]))
    chart = damage_chart(lives_only)
    assert chart is not None
    assert chart.title == "Lives each move loses on average"
    assert [(b.label, b.value) for b in chart.bars] == [("hold Right", 2)]
    no_loss = damage_chart(book_with(health, measured("nothing", "RAM 0x0010", [(3, 3)])))
    assert no_loss is not None
    assert (no_loss.top, no_loss.bars[0].value) == (1, 0)  # nothing lost: an empty bar


def test_nothing_measured_no_charts() -> None:
    assert charts(Notebook(GAME)) == ()
    assert (
        damage_chart(book_with(measured("nothing", "RAM 0x0010", [(3, 3)]))) is None
    )  # no hit value
    assert damage_chart(book_with(role(Role.HEALTH, 0x10))) is None
    odd = escapes("hold Up", [True])
    mixed = Finding(
        ESCAPES + "hold Up",
        "x",
        Confidence.HIGH,
        (
            *odd.evidence,
            Evidence(
                EvidenceKind.EXPERIMENT,
                "other",
                trials=2,
                details={"check": "other", "action": "x"},
            ),
        ),
    )
    unsaid = Finding(
        ESCAPES + "hold B",
        "x",
        Confidence.HIGH,
        (
            Evidence(
                EvidenceKind.EXPERIMENT,
                "x",
                trials=2,
                details={"check": ESCAPE, "action": "hold B"},
            ),
        ),
    )
    assert escape_chart(book_with(mixed, unsaid)) is None  # evidence that isn't all an escape count
    both = book_with(
        role(Role.HEALTH, 0x10),
        escapes("nothing", [True]),
        measured("nothing", "RAM 0x0010", [(2, 1)]),
    )
    assert [c.title for c in charts(both)] == [ESCAPE_TITLE, "Health each move loses on average"]


def test_only_whole_measurements_of_their_own_kind_are_charted() -> None:
    health = role(Role.HEALTH, 0x10)
    out = {"check": ESCAPE, "action": "hold Up", "escaped": True}
    against = Evidence(
        EvidenceKind.EXPERIMENT,
        "once it didn't",
        trials=2,
        supports=False,
        details={"check": "other", "action": "something else"},
    )
    kept = Finding(ESCAPES + "hold Up", "x", Confidence.MEDIUM, (experiment(out), against))
    wrong_check = Finding(
        ESCAPES + "hold B", "x", Confidence.MEDIUM, (experiment({**out, "check": MEASURE}),)
    )
    two_actions = Finding(
        ESCAPES + "hold C",
        "x",
        Confidence.MEDIUM,
        (experiment(out), experiment({**out, "action": "hold D"})),
    )
    not_escapes = Finding("hold E", "x", Confidence.MEDIUM, (experiment({**out, "action": "E"}),))
    chart = escape_chart(book_with(kept, wrong_check, two_actions, not_escapes))
    assert chart is not None
    assert [b.label for b in chart.bars] == ["hold Up"]  # evidence against doesn't count
    loss = {"check": MEASURE, "action": "hold Up", "value_subject": "RAM 0x0010"}
    measured_ok = measured("hold Up", "RAM 0x0010", [(3, 2)])
    no_after = Finding(
        f"{MEASURED}hold F on RAM 0x0010",
        "x",
        Confidence.MEDIUM,
        (experiment({**loss, "before": 3}),),
    )
    not_measured = Finding(
        "hold G", "x", Confidence.MEDIUM, (experiment({**loss, "before": 3, "after": 0}),)
    )
    chart = damage_chart(book_with(health, measured_ok, no_after, not_measured))
    assert chart is not None
    assert [b.label for b in chart.bars] == ["hold Up"]


def test_charts_agree_with_a_real_measurement() -> None:
    game = Scroller()
    game.connect()
    game.power_on()
    game.set_buttons([START])
    game.advance_frames(1)
    game.set_buttons([])
    start = game.save_state()
    book = lab_notebook(connected())
    result = measure_escapes(game, book, start, [[[RIGHT]] * 120], lead=5)
    made = charts(book)
    assert [c.title for c in made] == [ESCAPE_TITLE, "Health each move loses on average"]
    escaping, losing = made
    assert {b.label for b in escaping.bars} == {
        f.subject.removeprefix(ESCAPES) for f in result.findings
    }
    for bar in escaping.bars:
        kept = book.get(ESCAPES + bar.label)
        assert kept is not None
        outs = [e.details["escaped"] for e in kept.evidence]
        assert bar.value == 100 * sum(outs) / len(outs)
    assert result.test is not None
    for bar in losing.bars:
        moments = result.test.result(bar.label).moments
        assert bar.value == max(sum(-m.change for m in moments) / len(moments), 0)


ANY: Any = "not the right kind"


@pytest.mark.parametrize(
    "make",
    [
        lambda: Bar("", 1, "x"),
        lambda: Bar("a", 1, " "),
        lambda: Bar("a", -1, "x"),
        lambda: Bar("a", True, "x"),
        lambda: Bar("a", ANY, "x"),
        lambda: Chart("", (Bar("a", 1, "x"),), 1),
        lambda: Chart("t", (), 1),
        lambda: Chart("t", ANY, 1),
        lambda: Chart("t", (ANY,), 1),
        lambda: Chart("t", (Bar("a", 1, "x"),), 0),
        lambda: Chart("t", (Bar("a", 2, "x"),), 1),
        lambda: Chart("t", (Bar("a", 1, "x"),), 1).share(Bar("b", 1, "x")),
        lambda: escape_chart(ANY),
        lambda: damage_chart(ANY),
        lambda: charts(ANY),
    ],
)
def test_invalid_input_is_refused(make: object) -> None:
    with pytest.raises(InvalidValueError):
        make()  # type: ignore[operator]
