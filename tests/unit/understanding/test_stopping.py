"""T-731 Part B: buttons that stop the game (AC 9, AC 10).

The scripted emulator here holds no fact of any game; it is made up for these tests. Bytes 1 to
8 count up every frame (byte k by k). Right moves byte 0 up by one a frame, Left down (not
below 0). While Freeze is held nothing changes at all. Pressing Menu (held now, not held the
frame before; byte 11 remembers the frame before) opens a box (byte 9 set to 1) that stays until
Menu is pressed again; while it is open nothing changes but a cursor (byte 10), which goes up
every frame. ``quiet``: bytes 1 to 8 and the cursor never change, so doing nothing changes no
byte.
"""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace

import pytest
from hand_over import bring_to_play
from scroller_game import connected as scroller
from scroller_game import lab_notebook

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.challenges import Challenge, Finish, Rule, RuleKind
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
)
from ai_goblin_gamer.observation.recording import FrameRecord
from ai_goblin_gamer.player import demonstration
from ai_goblin_gamer.player.demonstration import NOW_CONTROLS, NOW_TOGETHER, DemoSettings
from ai_goblin_gamer.player.exploring import explore_inputs, explorer_for
from ai_goblin_gamer.player.player import PlayerAI, PlayerSettings, moves
from ai_goblin_gamer.understanding import (
    STOP_BUTTONS,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Goal,
    Notebook,
    PlayRule,
    RuleBook,
    Watched,
    find_stop_buttons,
    learn_controls,
    stop_buttons,
    stopping,
)
from ai_goblin_gamer.understanding import escapes as escapes_module

GAME = GameId("TEST", "crc32", "0000731b")
LEFT, RIGHT, FREEZE, MENU = Button("Left"), Button("Right"), Button("Freeze"), Button("Menu")
X, BOX, CURSOR, MENU_BEFORE = 0, 9, 10, 11


class Boxed(EmulatorAdapter):
    def __init__(self, *, quiet: bool = False) -> None:
        super().__init__()
        self.ram = bytearray(16)
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0
        self.quiet = quiet

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            frozenset(Capability), (MemoryRegion("RAM", 16, True),), (LEFT, RIGHT, FREEZE, MENU)
        )

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self.frame += 1
            self._tick()

    def _tick(self) -> None:
        ram, held = self.ram, self.held
        if FREEZE in held:
            return
        pressed = MENU in held and not ram[MENU_BEFORE]
        ram[MENU_BEFORE] = int(MENU in held)
        if pressed:
            ram[BOX] ^= 1
        if ram[BOX]:
            if not self.quiet:
                ram[CURSOR] = (ram[CURSOR] + 1) % 256
            return
        if RIGHT in held:
            ram[X] = min(ram[X] + 1, 255)
        elif LEFT in held and ram[X]:
            ram[X] -= 1
        if not self.quiet:
            for k in range(1, 9):
                ram[k] = (ram[k] + k) % 256

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return bytes(self.ram[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.ram[address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes(3))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        self.made += 1
        handle = StateHandle(f"s{self.made}")
        self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]

    def _do_power_on(self) -> None:
        self.ram[:] = bytes(16)
        self.frame = 0


def connected(**kwargs: bool) -> Boxed:
    game = Boxed(**kwargs)
    game.connect()
    game.advance_frames(5)
    return game


SMALL_DEMO = DemoSettings(
    explore_frames=60,
    limit_frames=20,
    reach_frames=60,
    attempt_frames=60,
    tries=1,
    practise_frames=200,  # T-734: the network's practice, kept short here
    reach_most=60,  # T-734 (T-733): one stretch with infinite lives, as before
)
FOUND_CLAIM = (
    "Freeze stops the game (0 bytes changing against 8 with nothing held); "
    "Menu stops the game (1 bytes changing against 8 with nothing held)"
)


# --- AC 9: found by experiment ------------------------------------------------------------------


def test_ac9_a_freeze_and_a_box_are_found_and_a_move_is_not() -> None:
    game = connected()
    frame, ram, states = game.current_frame(), bytes(game.ram), set(game.states)
    found = find_stop_buttons(game, ["RAM"])
    # doing nothing: bytes 1 to 8 change over the last 10 frames of the hold and of the trial
    assert found.nothing == (8, 8)
    assert dict(found.counts) == {
        "Left": ((8, 8), (8, 8)),  # byte 0 is at 0: Left changes nothing more
        "Right": ((9, 8), (9, 8)),  # byte 0 too while held; after it, as nothing
        "Freeze": ((0, 8), (0, 8)),  # nothing at all while held
        "Menu": ((1, 1), (1, 1)),  # the box stays open: only the cursor, held and after
    }
    assert found.stops == ("Freeze", "Menu")
    assert (found.hold, found.after, found.last, found.regions) == (20, 40, 10, ("RAM",))
    assert found.claim() == FOUND_CLAIM
    # put back, nothing written, no state left behind
    assert (game.current_frame(), bytes(game.ram), set(game.states)) == (frame, ram, states)
    assert len(game.write_log) == 0
    finding = found.to_finding()
    assert finding.subject == STOP_BUTTONS == "buttons that stop the game"
    assert finding.claim == FOUND_CLAIM
    assert finding.confidence is Confidence.CONFIRMED
    (evidence,) = finding.evidence
    assert evidence.kind is EvidenceKind.EXPERIMENT
    assert evidence.trials == 2
    assert evidence.summary == (
        "from one moment, nothing and each button held 20 frames then nothing for 40, 2 times "
        "each; bytes of RAM changing over the last 10 frames of the hold and of the whole "
        "trial: nothing 8 and 8; Left 8 and 8; Right 9 and 8; Freeze 0 and 8; Menu 1 and 1"
    )
    assert evidence.details["stops"] == ("Freeze", "Menu")
    assert evidence.details["nothing"] == (8, 8)
    book = Notebook(GAME)
    book.record(finding)
    assert stop_buttons(book) == frozenset({"Freeze", "Menu"})


def test_ac9_where_doing_nothing_changes_nothing_none_is_found() -> None:
    game = connected(quiet=True)
    found = find_stop_buttons(game, ["RAM"])
    assert found.nothing == (0, 0)
    assert dict(found.counts) == {
        "Left": ((0, 0), (0, 0)),
        "Right": ((1, 0), (1, 0)),
        "Freeze": ((0, 0), (0, 0)),
        "Menu": ((0, 0), (0, 0)),
    }
    assert found.stops == ()
    assert found.claim() == "no button stops the game"
    book = Notebook(GAME)
    book.record(found.to_finding())
    assert stop_buttons(book) == frozenset()


def test_ac9_both_trials_must_agree(monkeypatch: pytest.MonkeyPatch) -> None:
    """A button that stopped the game in one trial only is not found to stop it."""
    real = stopping._counts
    calls: list[int] = []

    def second_differs(*args: object) -> tuple[int, int]:
        counts = real(*args)  # type: ignore[arg-type]
        calls.append(1)
        # trials come in pairs, nothing first: calls 1-2 nothing, 3-4 Left, 5-6 Right,
        # 7-8 Freeze; Freeze's second trial is made to look like nothing's
        return (8, 8) if len(calls) == 8 else counts

    monkeypatch.setattr(stopping, "_counts", second_differs)
    found = find_stop_buttons(connected(), ["RAM"])
    assert found.counts["Freeze"] == ((0, 8), (8, 8))
    assert found.stops == ("Menu",)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"regions": []},
        {"regions": [3]},
        {"hold": 0},
        {"after": True},
        {"last": 2.5},
        {"last": 21},
        {"last": 15, "after": 12},
    ],
)
def test_ac9_bad_arguments_refused(kwargs: dict[str, object]) -> None:
    game = connected()
    regions = kwargs.pop("regions", ["RAM"])
    with pytest.raises(InvalidValueError):
        find_stop_buttons(game, regions, **kwargs)  # type: ignore[arg-type]


def finding_naming(stops: Sequence[str], **changes: object) -> Finding:
    evidence = Evidence(
        EvidenceKind.EXPERIMENT, "held each", trials=2, details={"stops": tuple(stops)}
    )
    level = changes.get("confidence", Confidence.CONFIRMED)
    assert isinstance(level, Confidence)
    found = Finding(STOP_BUTTONS, "some stop", level, (evidence,))
    if changes.get("imported"):
        found = Finding(found.subject, found.claim, found.confidence, found.evidence, imported=True)
    return found


def test_ac9_stop_buttons_reads_only_the_labs_own_confirmed_finding() -> None:
    assert stop_buttons(Notebook(GAME)) == frozenset()  # not looked: none
    for finding, named in (
        (finding_naming(["Menu"]), {"Menu"}),
        (finding_naming(["Menu"], imported=True), set()),
        (finding_naming(["Menu"], confidence=Confidence.HIGH), set()),
    ):
        book = Notebook(GAME)
        book.record(finding)
        assert stop_buttons(book) == named
    with pytest.raises(InvalidValueError):
        stop_buttons("notebook")  # type: ignore[arg-type]


# --- AC 10: left out of everything the lab plays -------------------------------------------------


def stopping_book(*stops: str) -> Notebook:
    book = Notebook(GAME)
    book.record(finding_naming(stops))
    return book


def held_in(options: Sequence[object]) -> set[str]:
    return {b.name for o in options for step in o.steps for b in step}  # type: ignore[attr-defined]


def test_ac10_moves_leave_out_stop_buttons_and_without_any_are_as_before() -> None:
    buttons = (LEFT, RIGHT, FREEZE, MENU)
    before = moves(buttons, 8)
    assert moves(buttons, 8, leave_out=()) == before
    left = moves(buttons, 8, leave_out={"Freeze", "Menu"})
    assert [o.name for o in left] == ["nothing", "hold Left", "hold Right", "hold Left+Right"]
    assert held_in(left) == {"Left", "Right"}
    assert [o for o in before if not held_in([o]) & {"Freeze", "Menu"}] == list(left)
    with pytest.raises(InvalidValueError):
        moves(buttons, 8, leave_out=[FREEZE])  # type: ignore[list-item]


def test_ac10_the_player_never_holds_a_stop_button() -> None:
    game = connected()
    challenge = Challenge("c", Finish.LEVEL, (Rule(RuleKind.NO_DAMAGE),))
    plain = PlayerAI(game, Notebook(GAME), challenge)
    assert plain.options == moves(game.capabilities.buttons, PlayerSettings().move_frames)
    assert plain.left_out == frozenset()
    none_stop = Notebook(GAME)
    none_stop.record(find_stop_buttons(connected(quiet=True), ["RAM"]).to_finding())
    assert PlayerAI(game, none_stop, challenge).options == plain.options
    player = PlayerAI(game, stopping_book("Freeze", "Menu"), challenge)
    assert player.left_out == frozenset({"Freeze", "Menu"})
    assert held_in(player.options) == {"Left", "Right"}
    assert player.options == moves(
        game.capabilities.buttons, PlayerSettings().move_frames, leave_out={"Freeze", "Menu"}
    )


def learned(game: Boxed, *stops: str) -> Notebook:
    """The lab's own control findings on the game (what it explores toward), and the stop
    buttons' finding naming ``stops`` when any is given."""
    book = stopping_book(*stops) if stops else Notebook(GAME)
    for effect in learn_controls(game, frames=20):
        book.record(effect.to_finding())
    return book


def test_ac10_exploring_holds_no_stop_button() -> None:
    game = connected()
    with_finding = explore_inputs(game, learned(game, "Freeze", "Menu"), 300)
    assert {b.name for step in with_finding for b in step} <= {"Left", "Right"}
    assert held_in(explorer_for(game, stopping_book("Menu")).options) == {
        "Left",
        "Right",
        "Freeze",
    }
    # the control: without the finding the same exploring does hold one
    without = explore_inputs(game, learned(game), 300)
    assert {b.name for step in without for b in step} & {"Freeze", "Menu"}


def test_ac10_escapes_dont_try_stop_buttons(monkeypatch: pytest.MonkeyPatch) -> None:
    tried: list[list[str]] = []

    def lab_test(
        adapter: object,
        notebook: object,
        watched: object,
        moments: object,
        actions: dict[str, object],
        **_: object,
    ) -> object:
        tried.append(list(actions))
        return SimpleNamespace(results=())  # no moment measured: nothing recorded

    game = scroller()
    start = game.save_state()
    monkeypatch.setattr(escapes_module, "danger_moments", lambda *a, **k: [start])
    monkeypatch.setattr(escapes_module, "run_lab_test", lab_test)
    monkeypatch.setattr(escapes_module, "Escapes", lambda *a, **k: a)
    for stops, expected in (
        ((), ["nothing", "hold Left", "hold Right", "hold Jump", "hold Start"]),
        (("Start",), ["nothing", "hold Left", "hold Right", "hold Jump"]),
        (("Jump", "Start"), ["nothing", "hold Left", "hold Right"]),
    ):
        book = lab_notebook(game)
        if stops:
            book.record(finding_naming(stops))
        escapes_module.measure_escapes(game, book, start, [[[]]])
        assert tried[-1] == expected


def test_stop_buttons_is_a_frozen_record() -> None:
    found = stopping.StopButtons(("RAM",), 20, 40, 10, (8, 8), {"A": ((0, 8), (0, 8))}, ("A",))
    assert found.stopped_by("A") == (0, 8)
    assert found.claim() == "A stops the game (0 bytes changing against 8 with nothing held)"


class EnoughError(Exception):
    """Step 2 has been said."""


def test_ac10_step_2_finds_them_says_so_and_its_plays_never_hold_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    played: list[list[list[Button]]] = []
    real = explore_inputs

    def exploring(*args: object, **kwargs: object) -> list[list[Button]]:
        steps = real(*args, **kwargs)  # type: ignore[arg-type]
        played.append(steps)
        return steps

    monkeypatch.setattr(demonstration, "explore_inputs", exploring)
    said: list[str] = []

    def look(_book: Notebook) -> None:
        if len(said) == 2:
            raise EnoughError

    game = Boxed()
    game.connect()
    texts: list[str] = []
    bring_to_play(game)  # T-751b: the test stands in for the user
    with pytest.raises(EnoughError):
        demonstration.demonstrate(
            game, settings=SMALL_DEMO, say=said.append, look=look, now=texts.append
        )
    lines = said[1].splitlines()
    assert lines[4] == f"   buttons that stop the game: {FOUND_CLAIM}"
    assert len(played) == 2  # step 2's two steered plays
    assert all(b.name in {"Left", "Right"} for play in played for step in play for b in step)
    assert texts.index(NOW_CONTROLS) < texts.index(NOW_TOGETHER)


# --- check round 1: the trial-end count, and play rules' moves ---------------------------------

LATCH, LATCH_BEFORE = Button("Latch"), 12


class Latched(Boxed):
    """Boxed with one more button, Latch: holding it does nothing, but letting it go (held the
    frame before, not now; byte 12 remembers the frame before) opens the same box, which stays
    open until Menu is pressed or Latch let go again. So only the count over the trial's last
    frames, after the hold, can show it stops the game."""

    def _do_connect(self) -> Capabilities:
        caps = super()._do_connect()
        return Capabilities(caps.supported, caps.regions, (*caps.buttons, LATCH))

    def _tick(self) -> None:
        ram = self.ram
        if FREEZE not in self.held:
            released = LATCH not in self.held and ram[LATCH_BEFORE]
            ram[LATCH_BEFORE] = int(LATCH in self.held)
            if released:
                ram[BOX] ^= 1
        super()._tick()


def test_check1_a_button_found_only_by_the_trial_end_count() -> None:
    game = Latched()
    game.connect()
    game.advance_frames(5)
    found = find_stop_buttons(game, ["RAM"])
    assert found.nothing == (8, 8)
    # held: the game runs as with nothing held (8); let go: only the cursor moves (1)
    assert found.counts["Latch"] == ((8, 1), (8, 1))
    assert dict(found.counts) == {
        "Left": ((8, 8), (8, 8)),
        "Right": ((9, 8), (9, 8)),
        "Freeze": ((0, 8), (0, 8)),
        "Menu": ((1, 1), (1, 1)),
        "Latch": ((8, 1), (8, 1)),
    }
    assert found.stops == ("Freeze", "Menu", "Latch")
    assert found.stopped_by("Latch") == (1, 8)  # the whole trial's count, not the hold's
    assert found.stopped_by("Freeze") == (0, 8)  # the hold's, where the hold shows it
    assert found.claim() == (
        "Freeze stops the game (0 bytes changing against 8 with nothing held); "
        "Menu stops the game (1 bytes changing against 8 with nothing held); "
        "Latch stops the game (1 bytes changing against 8 with nothing held)"
    )


def test_check1_a_play_rules_move_that_holds_a_stop_button_is_left_out() -> None:
    game = connected()
    watched = Watched("RAM 0x0001", "RAM", 1)
    actions = {"open": (("Menu",),) * 3, "walk": (("Right",),) * 3}
    rules = RuleBook(GAME)
    rules.add(PlayRule("rule-1", watched, Goal.KEEP, "open", ("walk",), actions, ("x",)), "test")
    rules.add(PlayRule("rule-2", watched, Goal.KEEP, "walk", ("open",), actions, ("x",)), "test")
    record = FrameRecord(Frame(5), frozenset(), {"RAM": bytes(game.ram)})
    challenge = Challenge("c", Finish.LEVEL, (Rule(RuleKind.NO_DAMAGE),))
    without = PlayerAI(game, Notebook(GAME), challenge, book=rules)
    assert [o.name for o in without._rule_moves(record)] == ["rule-1: open", "rule-2: walk"]
    named = PlayerAI(game, stopping_book("Menu"), challenge, book=rules)
    (kept,) = named._rule_moves(record)
    assert kept.name == "rule-2: walk"
    assert held_in([kept]) == {"Right"}
