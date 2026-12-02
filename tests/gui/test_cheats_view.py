"""The Cheats tab (T-603): each cheat with its test result and a switch through the engine.

Cheats are made by make_cheat from hand-made findings; the engine is a real CheatEngine on
the practice adapter, which the lab sees only through the adapter: the cheats write where
they say, nothing about the practice game is read.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import pytest
from PySide6.QtWidgets import QAbstractButton, QApplication, QCheckBox, QPushButton

from ai_goblin_gamer.cheats import Cheat, CheatEngine, CheatKind, make_cheat
from ai_goblin_gamer.core import Frame, InvalidValueError
from ai_goblin_gamer.ui.cheats_view import CONNECTED, NO_CHEATS, NOT_CONNECTED, CheatsView
from ai_goblin_gamer.ui.main_window import MainWindow
from ai_goblin_gamer.understanding import (
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
)
from practice_adapter import PracticeAdapter

pytestmark = pytest.mark.gui


def finding(subject: str, claim: str, details: dict[str, object] | None = None) -> Finding:
    evidence = tuple(
        Evidence(
            EvidenceKind.EXPERIMENT, "tried", trials=2, frames=(Frame(n),), details=details or {}
        )
        for n in (1, 2)
    )
    return Finding(subject, claim, Confidence.CONFIRMED, evidence)


LIVES = finding(
    "role: lives",
    "RAM 0x0021 is lives",
    {"region": "RAM", "address": 0x21, "size": 1, "named": "RAM 0x0021", "role": "lives"},
)
VALUE = finding("RAM 0x0022", "it switches between 0 and 1")


def tried(works: bool) -> tuple[Evidence, ...]:
    return (Evidence(EvidenceKind.EXPERIMENT, "held it and played on", trials=2, supports=works),)


def cheats() -> tuple[Cheat, ...]:
    hold = make_cheat(
        LIVES,
        id="keep-lives",
        kind=CheatKind.HOLD,
        region="RAM",
        address=0x21,
        data=b"\x03",
        description="keep RAM 0x0021 at 3",
    ).with_result(True, tried(True))
    lock = make_cheat(
        VALUE,
        id="lock-switch",
        kind=CheatKind.LOCK,
        region="RAM",
        address=0x22,
        data=b"\x01",
        description="lock RAM 0x0022 at 1",
    )
    once = make_cheat(
        VALUE,
        id="set-switch",
        kind=CheatKind.SET_ONCE,
        region="RAM",
        address=0x22,
        data=b"\x00",
        description="set RAM 0x0022 to 0",
    )
    failed = make_cheat(
        VALUE,
        id="bad-switch",
        kind=CheatKind.HOLD,
        region="RAM",
        address=0x22,
        data=b"\x07",
        description="hold RAM 0x0022 at 7",
    ).with_result(False, tried(False))
    return hold, lock, once, failed


def notebook(game: PracticeAdapter) -> Notebook:
    book = Notebook(game.game_id())
    book.record(LIVES)
    book.record(VALUE)
    return book


@pytest.fixture
def game() -> Iterator[PracticeAdapter]:
    adapter = PracticeAdapter()
    adapter.connect()
    adapter.power_on()
    yield adapter
    adapter.disconnect()


@pytest.fixture
def view(qapp: QApplication) -> CheatsView:
    shown = CheatsView()
    shown.show()
    return shown


def switch(view: CheatsView, cheat_id: str) -> QCheckBox:
    widget = view.switches[cheat_id]
    assert isinstance(widget, QCheckBox)
    return widget


def writes(game: PracticeAdapter, cheat_id: str) -> int:
    return sum(1 for w in game.write_log.records if w.source == f"cheat:{cheat_id}")


# --- listing ----------------------------------------------------------------------------------


def test_no_cheats_says_so(view: CheatsView) -> None:
    assert view.message.isVisible()
    assert view.message.text() == NO_CHEATS
    assert not view.table.isVisible()
    assert view.status.text() == NOT_CONNECTED


def test_each_cheat_in_plain_words_with_its_test(view: CheatsView, game: PracticeAdapter) -> None:
    view.show_cheats(cheats(), notebook(game))
    assert not view.message.isVisible()
    assert view.rows() == (
        ("keep lives at 3", "lives", "held every frame", "Works"),
        ("lock value 1 at 1", "value 1", "locked every frame", "Not tested yet"),
        ("set value 1 to 0", "value 1", "set once", "Not tested yet"),
        ("hold value 1 at 7", "value 1", "held every frame", "Failed its test"),
    )
    view.show_cheats(cheats())  # without the notebook the raw words stay
    assert view.rows()[0] == ("keep RAM 0x0021 at 3", "lives", "held every frame", "Works")


def test_without_an_engine_nothing_can_be_switched(view: CheatsView) -> None:
    view.show_cheats(cheats())
    assert all(not s.isEnabled() for s in view.switches.values())
    assert view.switches["keep-lives"].toolTip() == NOT_CONNECTED


# --- switching --------------------------------------------------------------------------------


def test_switching_on_and_off_goes_through_the_engine(
    view: CheatsView, game: PracticeAdapter
) -> None:
    engine = CheatEngine(game)
    view.show_cheats(cheats())
    view.attach_engine(engine)
    assert view.status.text() == CONNECTED
    keep = switch(view, "keep-lives")
    assert keep.isEnabled()
    keep.setChecked(True)
    assert [c.id for c in engine.active] == ["keep-lives"]
    assert writes(game, "keep-lives") == 1  # written when switched on
    game.advance_frames(3)
    assert writes(game, "keep-lives") == 4  # and before every frame
    assert all(w.source.startswith("cheat:") for w in game.write_log.records)
    keep.setChecked(False)
    assert engine.active == ()
    game.advance_frames(3)
    assert writes(game, "keep-lives") == 4


def test_a_failed_cheat_cant_be_switched_on(view: CheatsView, game: PracticeAdapter) -> None:
    view.show_cheats(cheats())
    view.attach_engine(CheatEngine(game))
    bad = switch(view, "bad-switch")
    assert not bad.isEnabled()
    assert "failed its test" in bad.toolTip()
    bad.setChecked(True)  # even if forced, the engine refuses and the switch goes back
    assert not bad.isChecked()
    assert writes(game, "bad-switch") == 0
    assert view.status.text().startswith("Couldn't switch bad-switch")


def test_a_set_once_cheat_is_set_once(view: CheatsView, game: PracticeAdapter) -> None:
    engine = CheatEngine(game)
    view.show_cheats(cheats(), notebook(game))
    view.attach_engine(engine)
    button = view.switches["set-switch"]
    assert isinstance(button, QPushButton)
    assert button.text() == "Set once"
    button.click()
    assert writes(game, "set-switch") == 1
    assert engine.active == ()  # nothing stays on
    game.advance_frames(3)
    assert writes(game, "set-switch") == 1
    assert view.status.text() == "set value 1 to 0: set once."


def test_switches_follow_the_engine(view: CheatsView, game: PracticeAdapter) -> None:
    engine = CheatEngine(game)
    listed = cheats()
    view.show_cheats(listed)
    view.attach_engine(engine)
    engine.switch_on(listed[0])  # the lab switches a cheat on
    assert switch(view, "keep-lives").isChecked()
    engine.switch_on(listed[1])  # a second one: no off-to-on change, so the view is told
    view.sync()
    assert switch(view, "lock-switch").isChecked()
    engine.all_off()  # before a counted run
    assert not switch(view, "keep-lives").isChecked()
    assert not switch(view, "lock-switch").isChecked()


def test_an_engine_no_longer_attached_changes_nothing(
    view: CheatsView, game: PracticeAdapter
) -> None:
    old = CheatEngine(game)
    listed = cheats()
    view.show_cheats(listed)
    view.attach_engine(old)
    view.attach_engine(None)
    old.switch_on(listed[0])
    assert not switch(view, "keep-lives").isChecked()
    assert not switch(view, "keep-lives").isEnabled()
    old.all_off()


# --- details and input ------------------------------------------------------------------------


def test_details_show_the_raw_record(view: CheatsView) -> None:
    view.show_cheats(cheats())
    view.table.setCurrentCell(0, 0)
    assert not view.details.isVisible()
    view.show_details.setChecked(True)
    assert view.details.isVisible()
    text = view.details.toPlainText()
    assert "id: keep-lives" in text
    assert "writes: 03 at RAM 0x0021" in text
    assert "made from: role: lives" in text
    assert "test 1 (for, 2 trials): held it and played on" in text
    view.table.setCurrentCell(3, 0)
    assert "test 1 (against, 2 trials)" in view.details.toPlainText()
    view.show_details.setChecked(False)
    assert not view.details.isVisible()


def test_invalid_input_refused(view: CheatsView) -> None:
    calls: tuple[Callable[[], None], ...] = (
        lambda: view.show_cheats(["cheat"]),  # type: ignore[list-item]
        lambda: view.show_cheats(cheats() + cheats()[:1]),
        lambda: view.show_cheats(cheats(), "notebook"),  # type: ignore[arg-type]
        lambda: view.attach_engine("engine"),  # type: ignore[arg-type]
    )
    for call in calls:
        with pytest.raises(InvalidValueError):
            call()


def test_the_only_buttons(view: CheatsView, game: PracticeAdapter) -> None:
    view.show_cheats(cheats())
    view.attach_engine(CheatEngine(game))
    texts = sorted(
        b.text()
        for b in view.findChildren(QAbstractButton)
        if b.metaObject().className() != "QTableCornerButton"
    )
    assert texts == ["On", "On", "On", "Set once", "Show details"]


# --- the window -------------------------------------------------------------------------------


def test_the_banner_follows_the_engine(window: MainWindow, game: PracticeAdapter) -> None:
    engine = CheatEngine(game)
    listed = cheats()
    window.show_cheats(listed, notebook(game))
    assert window.tabs.widget(window.tab_names().index("Cheats")) is window.cheats_view
    window.attach_engine(engine)
    assert not window.cheats_banner.isVisible()
    switch(window.cheats_view, "keep-lives").setChecked(True)
    assert window.cheats_banner.isVisible()
    engine.all_off()
    assert not window.cheats_banner.isVisible()
    engine.switch_on(listed[0])
    assert window.cheats_banner.isVisible()
    window.attach_engine(None)  # disconnected: nothing of the old engine shows
    assert not window.cheats_banner.isVisible()
    engine.all_off()
    engine.switch_on(listed[0])
    assert not window.cheats_banner.isVisible()
    engine.all_off()


def test_attaching_an_engine_with_a_cheat_on_shows_the_banner(
    window: MainWindow, game: PracticeAdapter
) -> None:
    engine = CheatEngine(game)
    engine.switch_on(cheats()[0])
    window.attach_engine(engine)
    assert window.cheats_banner.isVisible()
    engine.all_off()
    with pytest.raises(InvalidValueError):
        window.attach_engine(object())  # type: ignore[arg-type]
