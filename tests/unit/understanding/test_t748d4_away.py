"""T-748d4: the buttons whose tap takes control away, found with the lab's own ``control`` and
left out of every move, as the buttons found to stop the game are.

Every game here is scripted in the test (AC 1 to 7); nothing in it is any real game's. The game
is in play from frame 0: Right moves byte 0 up one a frame and Left down; bytes 1 to 4 count up
by themselves (byte k by k), so the game goes on by itself. Its buttons are chosen per test:

- Pause: a toggle. Newly pressed after frame ``ignore`` (30), it pauses the game (nothing
  changes); newly pressed again, play goes on. Before frame 30 the game ignores it.
- Blink: let go, it stops the game for 18 frames (back within 20).
- Later: let go, play goes on for 25 frames, then the game stops for 50 (away only later).
- Freeze: while held nothing changes (a stop button for the old test).
- A: does nothing.

``frozen``: (from, until) absolute frames where the game stops by itself, whatever is held.
"""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.challenges import Challenge, Finish, Rule, RuleKind
from ai_goblin_gamer.core import (
    AdapterError,
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
)
from ai_goblin_gamer.player import demonstration
from ai_goblin_gamer.player.demonstration import AWAY_NOT_TESTED, NOW_AWAY
from ai_goblin_gamer.player.exploring import explorer_for
from ai_goblin_gamer.player.learning import GameEnvironment
from ai_goblin_gamer.player.player import PlayerAI, PlayerSettings, moves
from ai_goblin_gamer.understanding import (
    AWAY_BUTTONS,
    STOP_BUTTONS,
    TAP_FRAMES,
    TAP_LEADS,
    AwayButtons,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    find_away_buttons,
    find_stop_buttons,
    stop_buttons,
    stopping,
)
from ai_goblin_gamer.understanding.playing import control as real_control

# T-752a: these tests are T-748d4's rule alone, so each asks for it with ``moments=0`` (T-752a's
# AC 7: with it, the record, the claim and the finding are T-748d4's, and nothing more is played);
# the test at moments is T-752a's own file's. The only change to this file.

GAME = GameId("TEST", "crc32", "0748d401")
SIGN = (("RAM", 0, "Right", "Left"),)
X, PAUSED, PAUSE_BEFORE, BLINK, BLINK_BEFORE, DELAY, LATER_FROZEN, LATER_BEFORE = (
    0,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
)
NEVER = (10**9, 10**9)


class Tapped(EmulatorAdapter):
    def __init__(
        self,
        buttons: Sequence[str] = ("Left", "Right", "Pause", "A"),
        *,
        ignore: int = 30,
        frozen: tuple[int, int] = NEVER,
        fail_at: int | None = None,
    ) -> None:
        super().__init__()
        self.names = tuple(buttons)
        self.ram = bytearray(16)
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0
        self.ignore = ignore
        self.frozen = frozen
        self.fail_at = fail_at
        self.advances = 0
        self.events: list[tuple[Any, ...]] = []
        self.logging = True

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            frozenset(Capability),
            (MemoryRegion("RAM", 16, True),),
            tuple(Button(n) for n in self.names),
        )

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        self.advances += 1
        if self.fail_at is not None and self.advances == self.fail_at:
            raise AdapterError("the emulator went away")
        for _ in range(count):
            self.frame += 1
            self._tick()

    def _edge(self, name: str, before: int) -> tuple[bool, bool]:
        """(newly pressed, let go) for the button, remembering it in byte ``before``."""
        now = Button(name) in self.held
        was = bool(self.ram[before])
        self.ram[before] = int(now)
        return now and not was, was and not now

    def _taps(self) -> None:
        """What the pad's taps start: a pause, a blink, a later stop."""
        ram = self.ram
        pressed, _ = self._edge("Pause", PAUSE_BEFORE)
        if pressed and self.frame > self.ignore:
            ram[PAUSED] ^= 1
        _, let_go = self._edge("Blink", BLINK_BEFORE)
        if let_go:
            ram[BLINK] = 18
        _, let_go = self._edge("Later", LATER_BEFORE)
        if let_go:
            ram[DELAY] = 25
        if ram[DELAY]:
            ram[DELAY] -= 1
            if not ram[DELAY]:
                ram[LATER_FROZEN] = 50

    def _tick(self) -> None:
        ram = self.ram
        if Button("Freeze") in self.held:
            return
        if self.frozen[0] <= self.frame < self.frozen[1]:
            return
        self._taps()
        if ram[PAUSED]:
            return
        if ram[BLINK]:
            ram[BLINK] -= 1
            return
        if ram[LATER_FROZEN]:
            ram[LATER_FROZEN] -= 1
            return
        if Button("Right") in self.held:
            ram[X] = (ram[X] + 1) % 256
        elif Button("Left") in self.held:
            ram[X] = (ram[X] - 1) % 256
        for k in range(1, 5):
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
        if self.logging:
            self.events.append(("set", tuple(sorted(b.name for b in pressed)), self.frame))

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


def connected(*buttons: str, **kwargs: Any) -> Tapped:
    game = Tapped(buttons or ("Left", "Right", "Pause", "A"), **kwargs)
    game.connect()
    return game


def snapshot(game: Tapped) -> tuple[int, bytes, set[str], frozenset[Button]]:
    return game.frame, bytes(game.ram), set(game.states), game.held


# --- AC 1: a pause the game ignores at first --------------------------------------------------


def test_ac1_a_pause_ignored_at_first_is_found_at_both_leads_and_the_old_test_misses_it() -> None:
    game = connected("Left", "Right", "Pause", "A")
    # the button is a toggle: a second tap lets play go on
    game.set_buttons((Button("Pause"),))
    game.advance_frames(40)  # newly pressed at frame 1: ignored (before frame 30)
    assert not game.ram[PAUSED]
    game.set_buttons(())
    game.advance_frames(1)
    game.set_buttons((Button("Pause"),))
    game.advance_frames(1)
    assert game.ram[PAUSED]
    game.set_buttons(())
    game.advance_frames(1)
    game.set_buttons((Button("Pause"),))
    game.advance_frames(1)
    assert not game.ram[PAUSED]

    game = connected("Left", "Right", "Pause", "A")
    found = find_away_buttons(game, SIGN, moments=0)
    assert found is not None
    assert found.leads == (60, 200)
    assert found.tap == 8
    assert found.alive_least == 1  # a quarter of the 4 counting bytes, rounded up
    assert dict(found.taps) == {
        "Left": (False, False),
        "Right": (False, False),
        "Pause": (True, True),
        "A": (False, False),
    }
    assert found.away == ("Pause",)
    assert found.claim() == "Pause takes control away (right after a tap, at 2 of 2 moments)"

    # the old test from the same moment: the game ignores Pause in its first 30 frames
    old = find_stop_buttons(connected("Left", "Right", "Pause", "A"), ["RAM"])
    assert old.stops == ()

    book = Notebook(GAME)
    book.record(old.to_finding())
    assert stop_buttons(book) == frozenset()
    finding = book.record(found.to_finding())
    assert stop_buttons(book) == frozenset({"Pause"})
    assert finding.subject == AWAY_BUTTONS == "buttons that take control away"
    assert finding.confidence is Confidence.CONFIRMED
    (evidence,) = finding.evidence
    assert evidence.kind is EvidenceKind.EXPERIMENT
    assert evidence.summary == (
        "from the start of play, at each lead of frames of nothing after which doing nothing "
        "for 8 frames more keeps control, each button held 8 frames and let go, control asked "
        "at once (least alive 1); usable leads: 60, 200; Left in control, in control; "
        "Right in control, in control; Pause away, away; A in control, in control"
    )
    assert evidence.details["leads"] == (60, 200)
    assert evidence.details["tap"] == 8
    assert evidence.details["alive_least"] == 1
    assert dict(evidence.details["taps"]) == dict(found.taps)
    assert evidence.details["away"] == ("Pause",)
    assert (TAP_LEADS, TAP_FRAMES) == ((60, 200), 8)


def test_ac1_no_button_found() -> None:
    found = find_away_buttons(connected("Left", "Right", "A"), SIGN, moments=0)
    assert found is not None
    assert found.away == ()
    assert found.claim() == "no button takes control away"
    book = Notebook(GAME)
    book.record(found.to_finding())
    assert stop_buttons(book) == frozenset()


# --- AC 2: at once, not later -------------------------------------------------------------------


def test_ac2_away_for_a_moment_is_found_away_only_later_is_not() -> None:
    game = connected("Left", "Right", "Blink", "Later")
    found = find_away_buttons(game, SIGN, moments=0)
    assert found is not None
    assert dict(found.taps) == {
        "Left": (False, False),
        "Right": (False, False),
        "Blink": (True, True),
        "Later": (False, False),
    }
    assert found.away == ("Blink",)
    # Later does take control away, 25 frames after the tap: shown by asking then
    probe = connected("Left", "Right", "Blink", "Later")
    probe.set_buttons((Button("Later"),))
    probe.advance_frames(8)
    probe.set_buttons(())
    probe.advance_frames(26)
    later = real_control(probe, SIGN, alive_least=1)
    assert later is not None
    assert not later.held
    # and Blink's is back within 20 frames
    probe = connected("Left", "Right", "Blink", "Later")
    probe.set_buttons((Button("Blink"),))
    probe.advance_frames(8)
    probe.set_buttons(())
    probe.advance_frames(19)
    back = real_control(probe, SIGN, alive_least=1)
    assert back is not None
    assert back.held


def test_ac2_away_at_one_usable_lead_of_two_is_not_found() -> None:
    game = connected("Left", "Right", "Pause", "A", ignore=100)  # ignored at 60, not at 200
    found = find_away_buttons(game, SIGN, moments=0)
    assert found is not None
    assert found.leads == (60, 200)
    assert found.taps["Pause"] == (False, True)
    assert found.away == ()
    assert found.claim() == "no button takes control away"


# --- AC 3: leads at which doing nothing loses control -------------------------------------------


def test_ac3_an_unusable_lead_is_not_used() -> None:
    game = connected("Left", "Right", "Pause", "A", frozen=(150, 400))
    found = find_away_buttons(game, SIGN, moments=0)
    assert found is not None
    assert found.leads == (60,)
    assert dict(found.taps) == {
        "Left": (False,),
        "Right": (False,),
        "Pause": (True,),
        "A": (False,),
    }
    assert found.away == ("Pause",)
    assert found.claim() == "Pause takes control away (right after a tap, at 1 of 1 moments)"
    # judged at 60 alone: no tap at 200 was played
    taps_at = {frame for kind, names, frame in game.events if kind == "set" and names == ("Pause",)}
    assert taps_at == {60}


def test_ac3_no_usable_lead_finds_nothing_and_says_not_tested() -> None:
    game = connected("Left", "Right", "Pause", "A", frozen=(50, 10**9))
    found = find_away_buttons(game, SIGN, moments=0)
    assert found is not None
    assert found.leads == ()
    assert dict(found.taps) == {"Left": (), "Right": (), "Pause": (), "A": ()}
    assert found.away == ()
    assert found.claim() == "not tested: doing nothing loses control at every moment tried"
    assert not any(kind == "set" and names == ("Pause",) for kind, names, _ in game.events)
    book = Notebook(GAME)
    book.record(stop_finding("Freeze"))
    finding = book.record(found.to_finding())
    assert finding.claim == "not tested: doing nothing loses control at every moment tried"
    assert stop_buttons(book) == frozenset({"Freeze"})


# --- AC 4: the taps -----------------------------------------------------------------------------


def test_ac4_each_tap_is_exactly_lead_then_tap_and_control_asked_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    game = connected("Left", "Pause", "A", "Right", ignore=0)
    asked: list[tuple[Any, ...]] = []

    def spy(adapter: Tapped, opposed: Any, **kwargs: Any) -> Any:
        asked.append((adapter.frame, adapter.held, kwargs))
        adapter.events.append(("control", adapter.frame, kwargs.get("alive_least")))
        adapter.logging = False
        try:
            return real_control(adapter, opposed, **kwargs)
        finally:
            adapter.logging = True

    monkeypatch.setattr(stopping, "control", spy)
    found = find_away_buttons(game, SIGN, leads=(10, 45), tap=3, moments=0)
    assert found is not None
    assert found.leads == (10, 45)
    assert list(found.taps) == ["Left", "Pause", "A", "Right"]  # the emulator's order
    assert found.away == ("Pause",)
    least = found.alive_least
    assert asked[0] == (0, frozenset(), {})  # the first: nothing given
    assert all(held == frozenset() for _, held, _ in asked)
    assert all(kwargs == {"alive_least": least} for _, _, kwargs in asked[1:])
    expected: list[tuple[Any, ...]] = [("control", 0, None)]
    for lead in (10, 45):  # usable: nothing for lead + tap
        expected += [("set", (), 0), ("control", lead + 3, least)]
    for name in ("Left", "Pause", "A", "Right"):
        for lead in (10, 45):
            expected += [
                ("set", (), 0),
                ("set", (name,), lead),
                ("set", (), lead + 3),
                ("control", lead + 3, least),
            ]
    expected += [("set", (), 0)]  # put back: no button held
    assert game.events == expected


def test_ac4_a_lead_of_0_taps_at_once() -> None:
    game = connected("Left", "Right", "A")
    found = find_away_buttons(game, SIGN, leads=(0,), tap=1, moments=0)
    assert found is not None
    assert found.leads == (0,)
    sets = [e for e in game.events if e[0] == "set" and e[1] == ("A",)]
    assert sets == [("set", ("A",), 0)]


def test_ac4_none_from_control_counts_as_away(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def spy(adapter: Tapped, opposed: Any, **kwargs: Any) -> Any:
        calls.append(1)
        seen = real_control(adapter, opposed, **kwargs)
        return seen if len(calls) <= 3 else None  # the first and the two leads answered

    monkeypatch.setattr(stopping, "control", spy)
    found = find_away_buttons(connected("Left", "Right", "A"), SIGN, moments=0)
    assert found is not None
    assert found.leads == (60, 200)
    assert found.away == ("Left", "Right", "A")


# --- AC 5: no usable sign; bad arguments ----------------------------------------------------------


def test_ac5_no_usable_sign_plays_nothing() -> None:
    for sign in ((), (("WORK", 0, "Right", "Left"),)):  # none, or in an area not offered
        game = connected()
        before = snapshot(game)
        assert find_away_buttons(game, sign, moments=0) is None
        assert snapshot(game) == before
        assert game.advances == 0
        assert game.made == 0
        assert game.events == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"leads": ()},
        {"leads": []},
        {"leads": "60"},
        {"leads": 60},
        {"leads": None},
        {"leads": (-1,)},
        {"leads": (60, True)},
        {"leads": (1.5,)},
        {"tap": 0},
        {"tap": -1},
        {"tap": True},
        {"tap": 1.0},
    ],
)
def test_ac5_bad_leads_and_tap_are_refused_before_anything_is_played(
    kwargs: dict[str, Any],
) -> None:
    game = connected()
    before = snapshot(game)
    with pytest.raises(InvalidValueError):
        find_away_buttons(game, SIGN, **kwargs, moments=0)
    assert snapshot(game) == before
    assert game.advances == 0
    assert game.events == []


class Run(SimpleNamespace):
    """What ``_find_away_buttons`` reads of the demonstration's run."""


def test_ac5_step_2_line_no_sign_and_found(monkeypatch: pytest.MonkeyPatch) -> None:
    told: list[str] = []
    book = Notebook(GAME)
    state = Run(adapter=connected(), notebook=book, now=told.append)
    # no "how play starts" finding: no sign
    assert demonstration._find_away_buttons(state) == AWAY_NOT_TESTED  # type: ignore[arg-type]
    assert AWAY_NOT_TESTED == "buttons that take control away: not tested (no sign of play)"
    assert book.get(AWAY_BUTTONS) is None
    assert told == [NOW_AWAY]
    assert NOW_AWAY == "step 2 of 7: finding the buttons that take control away"
    monkeypatch.setattr(demonstration, "play_sign", lambda _book: SIGN)
    line = demonstration._find_away_buttons(state)  # type: ignore[arg-type]
    assert line == (
        "buttons that take control away: "
        "Pause takes control away (right after a tap, at 2 of 2 moments)"
    )
    finding = book.get(AWAY_BUTTONS)
    assert finding is not None
    assert finding.claim == "Pause takes control away (right after a tap, at 2 of 2 moments)"


# --- AC 6: the game put back --------------------------------------------------------------------


def test_ac6_the_game_is_put_back_and_nothing_is_written() -> None:
    game = connected("Left", "Right", "Pause", "Blink", frozen=(150, 400))
    game.advance_frames(3)
    game.set_buttons((Button("Right"),))
    game.advance_frames(2)
    game.set_buttons(())
    before = snapshot(game)
    found = find_away_buttons(game, SIGN, moments=0)
    assert found is not None
    assert found.away == ("Pause", "Blink")
    assert snapshot(game) == before
    assert game.states == {}
    assert len(game.write_log) == 0


def total_advances() -> int:
    game = connected("Left", "Right", "Pause", "A")
    find_away_buttons(game, SIGN, moments=0)
    return game.advances


@pytest.mark.parametrize("point", ["first control", "a lead", "a tap", "the last control"])
def test_ac6_on_an_error_the_game_is_put_back_and_the_error_raised(point: str) -> None:
    total = total_advances()
    # advance 1 is the test's own; the first control plays three holds of 20 frames, one frame
    # an advance (2 to 61); each lead: one advance, then control's 60 (62 to 183); then each tap:
    # the lead, the tap, control's 60
    at = {"first control": 2, "a lead": 62, "a tap": 185, "the last control": total}[point]
    assert at <= total
    game = connected("Left", "Right", "Pause", "A", fail_at=at)
    game.advance_frames(1)  # advance 1
    before = snapshot(game)
    with pytest.raises(AdapterError):
        find_away_buttons(game, SIGN, moments=0)
    assert game.advances == at
    assert snapshot(game) == before
    assert game.states == {}
    assert len(game.write_log) == 0


# --- AC 7: stop_buttons gives both; nothing the lab plays holds either ----------------------------


def stop_finding(*stops: str) -> Finding:
    evidence = Evidence(EvidenceKind.EXPERIMENT, "held each", trials=2, details={"stops": stops})
    return Finding(STOP_BUTTONS, "some stop", Confidence.CONFIRMED, (evidence,))


def away_finding(
    away: object, *, confidence: Confidence = Confidence.CONFIRMED, imported: bool = False
) -> Finding:
    evidence = Evidence(EvidenceKind.EXPERIMENT, "tapped each", trials=2, details={"away": away})
    return Finding(AWAY_BUTTONS, "some away", confidence, (evidence,), imported=imported)


def both_book() -> Notebook:
    book = Notebook(GAME)
    book.record(stop_finding("Freeze"))
    book.record(away_finding(("Pause",)))
    return book


def test_ac7_stop_buttons_is_the_union() -> None:
    assert stop_buttons(both_book()) == frozenset({"Freeze", "Pause"})
    only_away = Notebook(GAME)
    only_away.record(away_finding(("Pause",)))
    assert stop_buttons(only_away) == frozenset({"Pause"})


@pytest.mark.parametrize(
    "finding",
    [
        away_finding(("Pause",), imported=True),
        away_finding(("Pause",), confidence=Confidence.HIGH),
        away_finding("Pause"),
        away_finding((1,)),
        away_finding(None),
    ],
    ids=["imported", "not confirmed", "a text", "not names", "none"],
)
def test_ac7_an_imported_unconfirmed_or_damaged_away_finding_adds_nothing(
    finding: Finding,
) -> None:
    book = Notebook(GAME)
    book.record(stop_finding("Freeze"))
    book.record(finding)
    assert stop_buttons(book) == frozenset({"Freeze"})


def test_ac7_a_contradicting_evidence_adds_nothing() -> None:
    evidence = Evidence(
        EvidenceKind.EXPERIMENT, "x", trials=2, supports=False, details={"away": ("Pause",)}
    )
    support = Evidence(EvidenceKind.EXPERIMENT, "y", trials=2, details={})
    book = Notebook(GAME)
    book.record(Finding(AWAY_BUTTONS, "a", Confidence.MEDIUM, (evidence, support)))
    assert stop_buttons(book) == frozenset()


GAME_BUTTONS = ("Left", "Right", "Freeze", "Pause", "A")


def held_in(options: Sequence[Any]) -> set[str]:
    return {b.name for o in options for step in o.steps for b in step}


def test_ac7_the_player_holds_neither() -> None:
    game = connected(*GAME_BUTTONS)
    challenge = Challenge("c", Finish.LEVEL, (Rule(RuleKind.NO_DAMAGE),))
    plain = PlayerAI(game, Notebook(GAME), challenge)
    assert held_in(plain.options) == set(GAME_BUTTONS)  # without the findings: every button
    player = PlayerAI(game, both_book(), challenge)
    assert player.left_out == frozenset({"Freeze", "Pause"})
    assert held_in(player.options) == {"Left", "Right", "A"}
    assert player.options == moves(
        game.capabilities.buttons, PlayerSettings().move_frames, leave_out={"Freeze", "Pause"}
    )


def test_ac7_practice_holds_neither() -> None:
    game = connected(*GAME_BUTTONS)
    plain = GameEnvironment(game, Notebook(GAME), start=game.save_state(), action_frames=2)
    assert held_in(plain.options) == set(GAME_BUTTONS)
    env = GameEnvironment(game, both_book(), start=game.save_state(), action_frames=2)
    assert held_in(env.options) == {"Left", "Right", "A"}


def test_ac7_exploring_holds_neither() -> None:
    game = connected(*GAME_BUTTONS)
    assert held_in(explorer_for(game, Notebook(GAME)).options) == set(GAME_BUTTONS)
    assert held_in(explorer_for(game, both_book()).options) == {"Left", "Right", "A"}


def test_away_buttons_is_a_frozen_record() -> None:
    found = AwayButtons((60,), 8, 1, {"A": (True,)}, ("A",))
    with pytest.raises(AttributeError):
        found.away = ()  # type: ignore[misc]
    assert found.claim() == "A takes control away (right after a tap, at 1 of 1 moments)"
    two = AwayButtons((60, 200), 8, 1, {"A": (True, True), "B": (True, True)}, ("A", "B"))
    assert two.claim() == (
        "A takes control away (right after a tap, at 2 of 2 moments); "
        "B takes control away (right after a tap, at 2 of 2 moments)"
    )
