"""What the lab learns is kept as it goes, and when the link is lost (T-628f)."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import pytest
from hand_over import bring_to_play
from PySide6.QtWidgets import QApplication
from qt_wait import WAIT_S, wait_until
from scroller_game import GAME, HEALTH, Scroller, finding, place

from ai_goblin_gamer.adapters import ScreenImage
from ai_goblin_gamer.challenges import load_counted_runs
from ai_goblin_gamer.cheats import Cheat, CheatKind, load_cheats, save_cheats
from ai_goblin_gamer.core import AdapterError, GameId, InvalidValueError, StorageError
from ai_goblin_gamer.player.demonstration import (
    TITLES,
    Demonstration,
    DemoSettings,
    DemoStep,
    StepOutcome,
)
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.ui import lab_view
from ai_goblin_gamer.ui.lab_view import STOPPED_TEXT, LabView
from ai_goblin_gamer.ui.main_window import KEPT_THOUGH_LOST, MainWindow
from ai_goblin_gamer.understanding import (
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
)
from practice_adapter import PracticeAdapter

pytestmark = pytest.mark.gui

LONG = 240.0  # a whole demonstration on the practice game takes some seconds
SHORT = DemoSettings(
    explore_frames=60,
    limit_frames=20,
    reach_frames=60,
    attempt_frames=60,
    tries=1,
    practise_frames=200,  # T-734: the network's practice, kept short here
    reach_most=60,  # T-734 (T-733): one stretch with infinite lives, as before
)
OTHER = GameId("TEST", "crc32", "00000512")


def known(notebook: Notebook | None) -> dict[str, Finding]:
    return {} if notebook is None else {f.subject: f for f in notebook}


def in_file(folder: Path, game: GameId) -> dict[str, Finding]:
    """The game's findings as its file holds them now, read through a connection of its own."""
    with GameStore(folder, game) as second:
        return known(Notebook.load(second))


def cheats_in_file(folder: Path, game: GameId) -> tuple[Cheat, ...]:
    with GameStore(folder, game) as second:
        return load_cheats(second)


@pytest.fixture
def windows() -> Iterator[list[MainWindow]]:
    made: list[MainWindow] = []
    yield made
    for window in made:
        window.close()


class Taken:
    """Every finding the window was handed while the lab worked, in order (in batches, T-712)."""

    def __init__(self, window: MainWindow) -> None:
        self.findings: list[Finding] = []
        self.batches: list[tuple[Finding, ...]] = []
        view = window.lab_view
        passed_on = view.on_findings
        assert passed_on is not None

        def note(found: tuple[Finding, ...], game: GameId) -> None:
            self.batches.append(found)
            self.findings.extend(found)
            passed_on(found, game)

        view.on_findings = note

    def latest(self) -> dict[str, Finding]:
        return {f.subject: f for f in self.findings}


# --- on the practice game ---------------------------------------------------------------------


class Held(PracticeAdapter):
    """The practice game, which can be held at its next frame while the test looks."""

    def __init__(self, seed: int = 13) -> None:
        super().__init__(seed)
        self.hold = threading.Event()  # set it: the next frame waits for ``go``
        self.held_up = threading.Event()
        self.go = threading.Event()

    def _do_advance_frames(self, count: int) -> None:
        if self.hold.is_set():
            self.hold.clear()
            self.held_up.set()
            assert self.go.wait(WAIT_S)
        super()._do_advance_frames(count)


def held_once_it_has_learned_something(
    qapp: QApplication, windows: list[MainWindow], folder: Path | None
) -> tuple[MainWindow, Held, Taken]:
    game = Held()
    window = MainWindow(adapter_factory=lambda: game, store_folder=folder)
    windows.append(window)
    window.show()
    window.game_view.connect_emulator()
    view = window.lab_view
    view.settings = SHORT
    taken = Taken(window)
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    wait_until(qapp, lambda: bool(taken.findings), LONG)
    game.hold.set()
    wait_until(qapp, game.held_up.is_set, LONG)
    qapp.processEvents()  # everything the lab said before it was held has been heard
    assert view.busy
    return window, game, taken


def test_a_finding_is_in_the_games_file_while_the_lab_still_works(
    qapp: QApplication, windows: list[MainWindow], tmp_path: Path
) -> None:
    window, game, taken = held_once_it_has_learned_something(qapp, windows, tmp_path)
    store = window.store
    assert store is not None
    assert taken.findings
    assert in_file(tmp_path, store.game) == taken.latest()
    assert window.lab_view.busy  # still at work: nothing waited for its end
    game.go.set()
    window.lab_view.stop()
    wait_until(qapp, lambda: not window.lab_view.busy, LONG)


def test_a_lab_stopped_part_way_keeps_and_shows_what_it_had_learned(
    qapp: QApplication, windows: list[MainWindow], tmp_path: Path
) -> None:
    window, game, taken = held_once_it_has_learned_something(qapp, windows, tmp_path)
    view = window.lab_view
    view.stop()
    game.go.set()
    wait_until(qapp, lambda: not view.busy, LONG)
    assert view.status_label.text() == STOPPED_TEXT
    assert view.result is None
    store = window.store
    assert store is not None
    learned = taken.latest()
    assert learned
    assert in_file(tmp_path, store.game) == learned
    assert known(window.notebook) == learned
    assert len(window.notebook_view.rows()) == len(learned)  # on the Notebook tab
    assert load_cheats(store) == ()  # no cheat and no run: those come with a result
    assert load_counted_runs(store) == {}
    assert game.frame_hooks == ()  # and nothing is left on or held
    assert game._held == ()
    assert game.frame_watcher is None


def test_the_link_lost_part_way_keeps_what_the_lab_had_learned(
    qapp: QApplication, windows: list[MainWindow], tmp_path: Path
) -> None:
    """The user's run of 0.1.0rc4: the Notebook page showed findings, the file had none."""
    window, game, taken = held_once_it_has_learned_something(qapp, windows, tmp_path)
    store = window.store
    assert store is not None
    game_id = store.game
    view = window.lab_view
    game.crash()  # EmuHawk is gone: every request fails from here
    game.go.set()
    wait_until(qapp, lambda: not view.busy, LONG)
    result = view.result
    assert result is not None  # the lab's work ended with a result: a step not done
    assert any(step.outcome is StepOutcome.NOT_DONE for step in result.steps)
    assert window.game_view.adapter is None  # the window saw the link go
    assert window.store is None  # and closed the game's file, before the result came
    learned = taken.latest()
    assert learned
    assert known(result.notebook) == learned
    assert in_file(tmp_path, game_id) == learned  # kept all the same
    assert known(window.notebook) == learned  # and shown, as the user saw
    assert window.statusBar().currentMessage() == KEPT_THOUGH_LOST


# --- with a scripted demonstration in place of the lab's --------------------------------------


class Losing(Scroller):
    """A game whose link can go: its screen can't be read once ``lost``."""

    def __init__(self) -> None:
        super().__init__()
        self.lost = False

    def _do_screen(self) -> ScreenImage:
        if self.lost:
            raise AdapterError("the link to the emulator was lost: it was closed")
        return super()._do_screen()


class Script:
    """Stands in for the lab's demonstration: makes a notebook, records ``findings`` in it,
    then ends as told ("finished", "failed" or "stopped")."""

    def __init__(
        self,
        findings: Sequence[Finding],
        ending: str = "finished",
        *,
        game: GameId = GAME,
        cheat: Cheat | None = None,
        at_end: Callable[[], object] | None = None,
        then: tuple[GameId, Sequence[Finding]] | None = None,
    ) -> None:
        self.findings, self.ending, self.game, self.cheat = tuple(findings), ending, game, cheat
        self.at_end = at_end
        self.then = then  # another notebook the lab goes on to, and what it records in it
        self.stop: Callable[[], object] | None = None  # the window's Stop, for "stopped"
        self.known: list[Notebook | None] = []  # what it was handed, each time it was started
        self.stores: list[object] = []  # T-734: the store it was handed, each time

    def __call__(
        self,
        adapter: Scroller,
        *,
        settings: object,
        say: Callable[[str], object],
        look: Callable[[Notebook], object],
        decide: Callable[[str], object],
        known: Notebook | None = None,
        now: Callable[[str], object] | None = None,
        store: object = None,  # T-734: the window passes the game's store
    ) -> Demonstration:
        self.known.append(known)
        self.stores.append(store)
        book = Notebook(self.game)
        look(book)  # as the lab does once step 1 is done
        for found in self.findings:
            book.record(found)
        if self.then is not None:
            book = Notebook(self.then[0])
            look(book)
            for found in self.then[1]:
                book.record(found)
        if self.at_end is not None:
            self.at_end()
        if self.ending == "failed":
            raise ValueError("it broke")
        if self.ending == "stopped":
            assert self.stop is not None
            self.stop()
            adapter.advance_frames(1)  # the stop is noticed at the next frame
        step = DemoStep(1, TITLES[0], StepOutcome.DONE, ())
        return Demonstration((step,), book, None, None, self.cheat)


def scripted(
    monkeypatch: pytest.MonkeyPatch,
    windows: list[MainWindow],
    folder: Path | None,
    script: Script,
    game: Scroller | None = None,
) -> MainWindow:
    played = Scroller() if game is None else game
    monkeypatch.setattr(lab_view, "demonstrate", script)
    window = MainWindow(adapter_factory=lambda: played, store_folder=folder)
    windows.append(window)
    window.game_view.connect_emulator()
    script.stop = window.lab_view.worker.stop
    return window


def run(qapp: QApplication, window: MainWindow) -> None:
    bring_to_play(window.lab_view.adapter)  # T-751b: the test stands in for the user
    assert window.lab_view.start()
    wait_until(qapp, lambda: not window.lab_view.busy)
    qapp.processEvents()


def said(window: MainWindow) -> list[str]:
    """Every message the status bar shows from now on."""
    messages: list[str] = []
    window.statusBar().messageChanged.connect(messages.append)
    return messages


A = finding("a", "a goes down", Confidence.HIGH, place(HEALTH))
B = finding("b", "b goes up", Confidence.MEDIUM, {})
OLD = finding("old", "known since last time", Confidence.HIGH, {})


def cheat(name: str) -> Cheat:
    return Cheat(name, CheatKind.HOLD, "RAM", HEALTH, bytes([3]), "a", f"hold a ({name})")


def kept_before(folder: Path, *findings: Finding, cheats: Sequence[Cheat] = ()) -> None:
    """What an earlier session left in the game's file."""
    with GameStore(folder, GAME) as store:
        book = Notebook(GAME)
        for found in findings:
            book.record(found)
        book.save(store)
        save_cheats(store, cheats)


def test_a_lab_that_fails_keeps_and_shows_what_it_had_learned(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    windows: list[MainWindow],
    tmp_path: Path,
) -> None:
    kept_before(tmp_path, OLD)
    window = scripted(monkeypatch, windows, tmp_path, Script([A, B], "failed"))
    run(qapp, window)
    assert window.lab_view.status_label.text() == "The lab couldn't go on: ValueError: it broke"
    assert window.lab_view.result is None
    everything = {"a": A, "b": B, "old": OLD}
    assert in_file(tmp_path, GAME) == everything
    assert known(window.notebook) == everything
    assert len(window.notebook_view.rows()) == 3


def test_the_link_lost_as_the_lab_ends_still_keeps_its_findings_and_its_cheat(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    windows: list[MainWindow],
    tmp_path: Path,
) -> None:
    kept_before(tmp_path, OLD, cheats=[cheat("older")])
    game = Losing()

    def lose() -> None:
        game.lost = True

    script = Script([A, B], cheat=cheat("newer"), at_end=lose)
    window = scripted(monkeypatch, windows, tmp_path, script, game)
    assert window.cheats == (cheat("older"),)
    run(qapp, window)
    assert window.lab_view.result is not None
    assert window.game_view.adapter is None  # the window saw the link go
    assert window.store is None  # and closed the game's file before the result came
    # Nothing kept before is dropped; what this run learned and made is there too.
    assert in_file(tmp_path, GAME) == {"a": A, "b": B, "old": OLD}
    assert cheats_in_file(tmp_path, GAME) == (cheat("newer"), cheat("older"))
    assert known(window.notebook) == {"a": A, "b": B, "old": OLD}
    assert window.statusBar().currentMessage() == KEPT_THOUGH_LOST
    assert KEPT_THOUGH_LOST == (
        "The link to the emulator was lost; what the lab learned is kept for this game."
    )


def test_an_imported_finding_the_lab_sees_for_itself_keeps_both_trails_once(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    windows: list[MainWindow],
    tmp_path: Path,
) -> None:
    theirs = (Evidence(EvidenceKind.MEMORY_CHANGE, "someone else saw a change"),)
    imported = Finding("a", A.claim, Confidence.MEDIUM, theirs, imported=True)
    kept_before(tmp_path, imported)
    window = scripted(monkeypatch, windows, tmp_path, Script([A]))
    run(qapp, window)
    merged = Finding("a", A.claim, A.confidence, theirs + A.evidence, imported=False)
    assert known(window.notebook) == {"a": merged}  # still so once the result has come
    assert in_file(tmp_path, GAME) == {"a": merged}


def test_a_file_that_cant_be_written_is_said_and_the_lab_goes_on(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    windows: list[MainWindow],
    tmp_path: Path,
) -> None:
    window = scripted(monkeypatch, windows, tmp_path, Script([A, B]))
    store = window.store
    assert store is not None

    def full(*_: object) -> None:
        raise StorageError("can't write to the file: the disk is full")

    monkeypatch.setattr(store, "put", full)
    messages = said(window)
    run(qapp, window)
    problem = "What the lab learned couldn't be kept: can't write to the file: the disk is full"
    assert messages == [problem]  # said, never hidden (the bar tells of a change of words)
    assert window.lab_view.result is not None  # the lab went on to its end
    assert known(window.notebook) == {"a": A, "b": B}  # and the window shows what it learned


def test_without_a_folder_a_stopped_lab_still_shows_what_it_learned(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch, windows: list[MainWindow]
) -> None:
    window = scripted(monkeypatch, windows, None, Script([A, B], "stopped"))
    assert window.store is None
    run(qapp, window)
    assert window.lab_view.status_label.text() == STOPPED_TEXT
    assert known(window.notebook) == {"a": A, "b": B}
    assert window.store is None


def test_a_finished_run_leaves_the_file_holding_just_what_the_window_shows(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    windows: list[MainWindow],
    tmp_path: Path,
) -> None:
    kept_before(tmp_path, OLD, A)
    newer = finding("a", "a goes down by one", Confidence.CONFIRMED, place(HEALTH))
    window = scripted(monkeypatch, windows, tmp_path, Script([newer, B], cheat=cheat("newer")))
    before = window.notebook
    assert known(before) == {"a": A, "old": OLD}
    run(qapp, window)
    everything = {"a": newer, "b": B, "old": OLD}  # the newer finding stands, the rest stays
    assert window.notebook is before  # the same notebook, brought up to date
    assert known(window.notebook) == everything
    assert in_file(tmp_path, GAME) == everything
    assert cheats_in_file(tmp_path, GAME) == (cheat("newer"),)
    assert window.store is not None  # still open: the link is there


def test_a_later_finding_about_the_same_thing_replaces_the_earlier_in_the_file(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    windows: list[MainWindow],
    tmp_path: Path,
) -> None:
    surer = finding("a", "a goes down", Confidence.CONFIRMED, place(HEALTH))
    window = scripted(monkeypatch, windows, tmp_path, Script([A, B, surer], "failed"))
    run(qapp, window)
    assert in_file(tmp_path, GAME) == {"a": surer, "b": B}
    assert known(window.notebook) == {"a": surer, "b": B}


def test_findings_about_another_game_never_go_into_this_games_file(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    windows: list[MainWindow],
    tmp_path: Path,
) -> None:
    """The game was changed in the emulator after connecting: its findings aren't this file's."""
    kept_before(tmp_path, OLD)
    window = scripted(monkeypatch, windows, tmp_path, Script([A], "failed", game=OTHER))
    before = window.notebook
    messages = said(window)
    run(qapp, window)
    assert in_file(tmp_path, GAME) == {"old": OLD}
    assert known(before) == {"old": OLD}  # nor into the notebook the window held for it
    assert not (tmp_path / f"{OTHER.key}.sqlite").exists()
    assert messages == [  # and the user is told that it isn't being kept
        "What the lab learned couldn't be kept: that store belongs to another game"
    ]


def test_each_start_works_on_the_notebook_the_window_holds_then(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    windows: list[MainWindow],
    tmp_path: Path,
) -> None:
    window = scripted(monkeypatch, windows, tmp_path, Script([A]))
    run(qapp, window)
    first = window.notebook
    assert known(first) == {"a": A}
    window.game_view.disconnect_emulator()
    assert window.notebook is None
    window.game_view.connect_emulator()  # what was kept is read again: another notebook
    again = window.notebook
    assert again is not None
    assert again is not first
    monkeypatch.setattr(lab_view, "demonstrate", Script([B], "failed"))
    run(qapp, window)
    assert window.notebook is again  # the one the window holds now, brought up to date
    assert known(again) == {"a": A, "b": B}
    assert known(first) == {"a": A}  # the one from before the reconnection is left alone
    assert in_file(tmp_path, GAME) == {"a": A, "b": B}


def test_a_lab_that_goes_on_to_another_game_keeps_each_games_findings_apart(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    windows: list[MainWindow],
    tmp_path: Path,
) -> None:
    script = Script([A], "failed", then=(OTHER, [B]))
    window = scripted(monkeypatch, windows, tmp_path, script)
    run(qapp, window)
    assert in_file(tmp_path, GAME) == {"a": A}  # b is about the other game
    shown = window.notebook
    assert shown is not None
    assert shown.game == OTHER  # what the lab was looking at when it ended
    assert known(shown) == {"b": B}


def test_a_file_that_couldnt_be_opened_isnt_taken_for_a_lost_link(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    windows: list[MainWindow],
    tmp_path: Path,
) -> None:
    in_the_way = tmp_path / "notebooks"
    in_the_way.write_text("not a folder", "utf-8")
    window = scripted(monkeypatch, windows, in_the_way, Script([A, B]))
    assert window.store is None
    assert window.statusBar().currentMessage().startswith("What the lab knows can't be kept: ")
    messages = said(window)
    run(qapp, window)
    assert window.game_view.adapter is not None  # still connected: no link was lost
    assert known(window.notebook) == {"a": A, "b": B}
    assert messages == []  # said once, on connecting; nothing claimed since
    assert in_the_way.read_text("utf-8") == "not a folder"


def test_closing_the_window_while_the_lab_works_keeps_what_it_had_just_recorded(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    windows: list[MainWindow],
    tmp_path: Path,
) -> None:
    recorded = threading.Event()
    script = Script([A, B], at_end=recorded.set)

    def until_stopped(adapter: Scroller, **parts: object) -> Demonstration:
        try:
            return script(adapter, **parts)  # type: ignore[arg-type]
        finally:
            while True:  # goes on playing until Stop is noticed, as the lab does
                adapter.advance_frames(1)

    window = scripted(monkeypatch, windows, tmp_path, script)
    monkeypatch.setattr(lab_view, "demonstrate", until_stopped)
    bring_to_play(window.lab_view.adapter)  # T-751b: the test stands in for the user
    assert window.lab_view.start()
    assert recorded.wait(WAIT_S)  # recorded on the lab's thread; the window hasn't heard yet
    assert in_file(tmp_path, GAME) == {}
    window.close()
    assert window.store is None
    assert in_file(tmp_path, GAME) == {"a": A, "b": B}


def test_a_lab_that_fails_as_the_link_goes_still_shows_and_keeps_what_it_learned(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    windows: list[MainWindow],
    tmp_path: Path,
) -> None:
    game = Losing()

    def lose() -> None:
        game.lost = True

    window = scripted(monkeypatch, windows, tmp_path, Script([A, B], "failed", at_end=lose), game)
    run(qapp, window)
    assert window.lab_view.result is None
    assert window.game_view.adapter is None  # the window saw the link go
    assert window.store is None
    assert in_file(tmp_path, GAME) == {"a": A, "b": B}  # written as each was recorded
    assert known(window.notebook) == {"a": A, "b": B}  # and on the tabs, link or no link
    assert len(window.notebook_view.rows()) == 2


def test_findings_that_couldnt_be_written_as_they_came_are_written_with_the_result(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    windows: list[MainWindow],
    tmp_path: Path,
) -> None:
    """The file refuses each finding as it comes, then the link goes: the result still gets
    everything into the file, which is opened afresh for it."""
    kept_before(tmp_path, OLD)
    game = Losing()

    def lose() -> None:
        game.lost = True

    window = scripted(monkeypatch, windows, tmp_path, Script([A, B], at_end=lose), game)
    store = window.store
    assert store is not None

    def busy(*_: object) -> None:
        raise StorageError("can't write to the file: it is in use")

    monkeypatch.setattr(store, "put", busy)
    run(qapp, window)
    assert window.store is None
    assert in_file(tmp_path, GAME) == {"a": A, "b": B, "old": OLD}
    assert window.statusBar().currentMessage() == KEPT_THOUGH_LOST


def test_a_finished_run_puts_right_a_file_that_couldnt_be_read(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    windows: list[MainWindow],
    tmp_path: Path,
) -> None:
    """The window holds everything known for the game then, and the file is made to hold just
    that: a damaged record doesn't outlive the run."""
    with GameStore(tmp_path, GAME) as store:
        store.put("finding", "broken", {"subject": "broken"})
    window = scripted(monkeypatch, windows, tmp_path, Script([A]))
    assert window.statusBar().currentMessage().startswith("What was kept for this game can't")
    assert window.notebook is None
    with pytest.raises(StorageError, match="damaged"):
        in_file(tmp_path, GAME)
    run(qapp, window)
    assert known(window.notebook) == {"a": A}
    assert in_file(tmp_path, GAME) == {"a": A}  # readable again


def test_a_result_about_another_game_is_shown_and_said_not_to_be_kept(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    windows: list[MainWindow],
    tmp_path: Path,
) -> None:
    """The game was changed in the emulator, and the lab recorded nothing about the new one."""
    kept_before(tmp_path, OLD)
    window = scripted(monkeypatch, windows, tmp_path, Script([], game=OTHER))
    messages = said(window)
    run(qapp, window)
    shown = window.notebook
    assert shown is not None
    assert shown.game == OTHER  # the result's notebook, not the one held for the other game
    assert len(shown) == 0
    assert messages == ["What the lab learned couldn't be kept: that store belongs to another game"]
    assert in_file(tmp_path, GAME) == {"old": OLD}


def test_the_lab_view_passes_on_findings_only_and_only_when_asked(qapp: QApplication) -> None:
    alone = LabView()  # nobody to tell: a batch is let go
    alone._on_findings((A,), GAME)
    heard: list[tuple[tuple[Finding, ...], GameId]] = []
    view = LabView(on_findings=lambda found, game: heard.append((found, game)))
    view._on_findings((A, B), GAME)
    view._on_findings(("a finding",), GAME)  # anything else that reaches it is not passed on
    view._on_findings((A, "a finding"), GAME)  # nor a batch with anything else in it
    view._on_findings(A, GAME)  # nor a finding on its own: findings come in batches
    view._on_findings((), GAME)  # nor an empty batch
    view._on_findings((B,), "a game")
    view._on_findings((B,), OTHER)
    assert heard == [((A, B), GAME), ((B,), OTHER)]


# --- T-628e: starting again picks up from what was kept ---------------------------------------


def test_the_lab_is_handed_a_copy_of_what_the_window_holds_for_the_game(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    windows: list[MainWindow],
    tmp_path: Path,
) -> None:
    kept_before(tmp_path, OLD, A)
    script = Script([B])
    window = scripted(monkeypatch, windows, tmp_path, script)
    run(qapp, window)
    (handed,) = script.known
    assert handed is not None
    assert handed.game == GAME
    assert known(handed) == {"a": A, "old": OLD}  # as it stood at Start: b came afterwards
    assert handed is not window.notebook  # its own copy: the window's changes as the lab works
    assert known(window.notebook) == {"a": A, "b": B, "old": OLD}
    run(qapp, window)  # and each start is handed what the window holds then
    assert known(script.known[1]) == {"a": A, "b": B, "old": OLD}


def test_t734_f2_the_lab_is_handed_the_games_own_store_for_its_network(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    windows: list[MainWindow],
    tmp_path: Path,
) -> None:
    """T-734 F2: each start is handed the window's store for the game, where the network is
    kept; a view with no window, or a store of another game, hands none."""
    script = Script([A])
    window = scripted(monkeypatch, windows, tmp_path, script)
    run(qapp, window)
    assert window.store is not None
    assert script.stores == [window.store]
    run(qapp, window)
    assert script.stores == [window.store, window.store]
    alone = LabView()
    assert alone.store is None
    game = Scroller()
    game.connect()
    alone.set_ready(game)
    bring_to_play(alone.adapter)  # T-751b: the test stands in for the user
    assert alone.start()
    wait_until(qapp, lambda: not alone.busy)
    assert script.stores[-1] is None
    with GameStore(tmp_path / "other", OTHER) as other:
        elsewhere = LabView(store=lambda: other)
        elsewhere.set_ready(game)
        bring_to_play(elsewhere.adapter)  # T-751b: the test stands in for the user
        assert elsewhere.start()
        wait_until(qapp, lambda: not elsewhere.busy)
        assert script.stores[-1] is None  # not this game's: not handed
    with pytest.raises(InvalidValueError, match="store must be a function"):
        LabView(store=window.store)  # type: ignore[arg-type]


def test_with_nothing_kept_the_lab_is_handed_nothing(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    windows: list[MainWindow],
    tmp_path: Path,
) -> None:
    script = Script([A])
    window = scripted(monkeypatch, windows, tmp_path, script)
    run(qapp, window)
    assert script.known == [None]
    alone = LabView()  # a view on its own, with no window to ask
    assert alone.kept is None
    game = Scroller()
    game.connect()
    alone.set_ready(game)
    bring_to_play(alone.adapter)  # T-751b: the test stands in for the user
    assert alone.start()
    wait_until(qapp, lambda: not alone.busy)
    assert alone.result is not None
    assert script.known == [None, None]


def practice_window(windows: list[MainWindow], folder: Path) -> MainWindow:
    game = PracticeAdapter(13)
    window = MainWindow(adapter_factory=lambda: game, store_folder=folder)
    windows.append(window)
    window.show()
    window.game_view.connect_emulator()
    window.lab_view.settings = SHORT
    return window


def started(qapp: QApplication, window: MainWindow) -> tuple[str, int]:
    """Start the lab and let it finish: what it said of step 2, and the frames it played."""
    view = window.lab_view
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    wait_until(qapp, lambda: not view.busy, LONG)
    return view.step_texts()[1], view.frames


# T-751b: test_a_second_start_follows_the_way_into_play_kept_from_the_first is taken out.
# The demonstration no longer follows a way into play kept from before: every start begins
# where the user handed the game over (the hand-over, 10 December 2026), so there is no way
# kept from one start to follow at the next.


# --- T-712: a batch of findings is kept in one transaction ------------------------------------


def frozen(window: MainWindow) -> None:
    """The lab's clock stands still: what a job records goes to the window in one batch, at
    its end (or in batches of ``BATCH``)."""
    window.lab_view.worker.clock = lambda: 0.0


def test_t10_a_batch_is_written_to_the_games_file_in_one_transaction(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    windows: list[MainWindow],
    tmp_path: Path,
) -> None:
    kept_before(tmp_path, OLD)
    window = scripted(monkeypatch, windows, tmp_path, Script([A, B], "failed"))
    frozen(window)
    taken = Taken(window)
    store = window.store
    assert store is not None
    opened: list[int] = []
    real = store.transaction

    @contextlib.contextmanager
    def counting() -> Iterator[None]:
        opened.append(1)
        with real():
            yield

    monkeypatch.setattr(store, "transaction", counting)
    run(qapp, window)
    assert taken.batches == [(A, B)]  # one batch
    assert opened == [1]  # written in one transaction (a failed job: no result to keep)
    assert in_file(tmp_path, GAME) == {"a": A, "b": B, "old": OLD}
    assert known(window.notebook) == {"a": A, "b": B, "old": OLD}


def test_t3_a_batch_the_file_refuses_part_way_keeps_none_of_it_and_is_said_once(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    windows: list[MainWindow],
    tmp_path: Path,
) -> None:
    """T3 (AC 3): the second write of the batch fails: the first, written before it, isn't
    kept either, the window still shows all three, and the bar says so once for the batch."""
    kept_before(tmp_path, OLD)
    c = finding("c", "c goes up", Confidence.HIGH, {})
    window = scripted(monkeypatch, windows, tmp_path, Script([A, B, c], "failed"))
    frozen(window)
    store = window.store
    assert store is not None
    real_put = store.put
    tried: list[str] = []

    def failing(kind: str, key: str, record: dict[str, object]) -> None:
        tried.append(key)
        if len(tried) == 2:
            raise StorageError("can't write to the file: the disk is full")
        real_put(kind, key, record)

    monkeypatch.setattr(store, "put", failing)
    messages = said(window)
    run(qapp, window)
    assert tried == ["a", "b"]  # a was written, then b failed
    assert in_file(tmp_path, GAME) == {"old": OLD}  # and none of the batch is kept
    assert messages == [
        "What the lab learned couldn't be kept: can't write to the file: the disk is full"
    ]
    assert known(window.notebook) == {"a": A, "b": B, "c": c, "old": OLD}


def view_state(window: MainWindow) -> tuple[object, ...]:
    """What the Notebook, Map and Challenges views show."""
    builder = window.challenge_builder
    finishes = tuple(
        (builder.finish.itemText(i), builder.finish.model().index(i, 0).flags())
        for i in range(builder.finish.count())
    )
    return (
        window.notebook_view.rows(),
        window.map_view.groups(),
        finishes,
        builder.challenge,
        builder.form.isVisible(),
    )


@pytest.mark.parametrize("before", [False, True])
def test_at_a_jobs_end_the_views_are_rebuilt_once_and_show_what_they_showed_before(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    windows: list[MainWindow],
    tmp_path: Path,
    before: bool,
) -> None:
    """T-712's second plan change: a finished job's findings all came as it worked, so its
    result changes nothing: the notebook is shown once at its end, not twice. Shown again by
    hand, the views are the same."""
    if before:
        kept_before(tmp_path, OLD)
    window = scripted(monkeypatch, windows, tmp_path, Script([A, B], cheat=cheat("newer")))
    window.show()
    shown: list[Notebook | None] = []
    real = window.show_notebook

    def counting(notebook: Notebook | None) -> None:
        shown.append(notebook)
        real(notebook)

    monkeypatch.setattr(window, "show_notebook", counting)
    run(qapp, window)
    assert window.lab_view.result is not None  # finished, with a result
    assert shown == [window.notebook]  # once
    expected = {"a": A, "b": B, "old": OLD} if before else {"a": A, "b": B}
    assert known(window.notebook) == expected
    assert in_file(tmp_path, GAME) == expected
    assert window.cheats == (cheat("newer"),)
    state = view_state(window)
    assert len(state[0]) == len(expected)  # type: ignore[arg-type]
    real(window.notebook)  # shown again: nothing changes
    assert view_state(window) == state


def test_a_result_with_something_new_is_still_shown(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    windows: list[MainWindow],
    tmp_path: Path,
) -> None:
    """When the result holds what didn't come as the job worked (here a finding recorded in
    the result's notebook with nobody watching), the views are rebuilt for it."""
    late = finding("late", "seen at the end", Confidence.HIGH, {})

    def demonstrate(
        _adapter: Scroller, *, look: Callable[[Notebook], object], **_parts: object
    ) -> Demonstration:
        book = Notebook(GAME)
        look(book)
        book.record(A)
        book.watch(None)  # nobody hears what is recorded from here on
        book.record(late)
        return Demonstration((DemoStep(1, TITLES[0], StepOutcome.DONE, ()),), book, None, None)

    window = scripted(monkeypatch, windows, tmp_path, Script([]))
    monkeypatch.setattr(lab_view, "demonstrate", demonstrate)
    shown: list[Notebook | None] = []
    real = window.show_notebook

    def counting(notebook: Notebook | None) -> None:
        shown.append(notebook)
        real(notebook)

    monkeypatch.setattr(window, "show_notebook", counting)
    run(qapp, window)
    assert len(shown) == 2  # as the job ended, and again for what its result added
    assert known(window.notebook) == {"a": A, "late": late}
    assert len(window.notebook_view.rows()) == 2
