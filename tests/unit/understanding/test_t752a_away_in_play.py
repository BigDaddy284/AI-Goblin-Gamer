"""T-752a: a button after whose tap control does not come back by itself is found at moments
reached by play, not only at the two leads after the start of play (T-748d4's rule stays).

Every game here is scripted in the test; nothing in it is any real game's. The game is in play
from frame 0: Right moves byte 0 up one a frame and Left down; bytes 1 to 4 count up by
themselves (byte k by k), so the game goes on by itself. Its buttons are chosen per test:

- Pause: a toggle. Newly pressed, it pauses the game (nothing changes) until newly pressed
  again; the game ignores it when newly pressed in one of the ``ignore`` stretches of frames.
- Blink: let go, it stops the game for ``blink`` frames (the pad taken and given back); the
  game ignores it in the ``ignore`` stretches too.
- A: does nothing.

``frozen``: stretches of absolute frames where the game stops by itself, whatever is held (a
go that ends by itself there). ``fail_at``: the advance (counted from 1) at which the emulator
goes away; ``fail_save`` and ``fail_release``: the same for the save and the release of a state.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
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
from ai_goblin_gamer.player.demonstration import NOW_AWAY
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.understanding import (
    AWAY_BUTTONS,
    AWAY_CHECK,
    AWAY_LATE,
    AWAY_MOMENTS,
    AWAY_MOVE,
    AWAY_RESTARTS,
    AWAY_STEP,
    AWAY_TRIES,
    AWAY_WAIT,
    AwayButtons,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    find_away_buttons,
    stop_buttons,
    stopping,
)
from ai_goblin_gamer.understanding.playing import control as real_control

GAME = GameId("TEST", "crc32", "0752a001")
SIGN = (("RAM", 0, "Right", "Left"),)
X, PAUSED, PAUSE_BEFORE, BLINK, BLINK_BEFORE = 0, 8, 9, 10, 11
Window = tuple[int, int]


class Played(EmulatorAdapter):
    def __init__(
        self,
        buttons: Sequence[str] = ("Left", "Right", "Pause", "A"),
        *,
        ignore: Sequence[Window] = (),
        frozen: Sequence[Window] = (),
        blink: int = 250,
        fail_at: int | None = None,
        fail_save: int | None = None,
        fail_release: int | None = None,
    ) -> None:
        super().__init__()
        self.names = tuple(buttons)
        self.ram = bytearray(16)
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0
        self.ignore = tuple(ignore)
        self.frozen = tuple(frozen)
        self.blink = blink
        self.fail_at, self.fail_save, self.fail_release = fail_at, fail_save, fail_release
        self.advances = self.saves = self.releases = 0
        self.events: list[tuple[Any, ...]] = []
        self.logging = True
        self.calls: list[tuple[Any, ...]] = []  # every advance, save and release, numbered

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

    def _log(self, *event: Any) -> None:
        if self.logging:
            self.events.append(event)

    def _do_advance_frames(self, count: int) -> None:
        self.advances += 1
        self.calls.append(("advance", count, self.frame, self.advances))
        if self.fail_at is not None and self.advances == self.fail_at:
            raise AdapterError("the emulator went away")
        self._log("advance", count, self.frame)
        for _ in range(count):
            self.frame += 1
            self._tick()

    @staticmethod
    def _within(frame: int, windows: Sequence[Window]) -> bool:
        return any(a <= frame < b for a, b in windows)

    def _edge(self, name: str, before: int) -> tuple[bool, bool]:
        """(newly pressed, let go) for the button, remembering it in byte ``before``."""
        now = Button(name) in self.held
        was = bool(self.ram[before])
        self.ram[before] = int(now)
        return now and not was, was and not now

    def _tick(self) -> None:
        ram = self.ram
        if self._within(self.frame, self.frozen):
            return
        heard = not self._within(self.frame, self.ignore)
        pressed, _ = self._edge("Pause", PAUSE_BEFORE)
        if pressed and heard:
            ram[PAUSED] ^= 1
        _, let_go = self._edge("Blink", BLINK_BEFORE)
        if let_go and heard:
            ram[BLINK] = 1
            ram[12:14] = self.blink.to_bytes(2, "little")
        if ram[PAUSED]:
            return
        if ram[BLINK]:
            left = int.from_bytes(ram[12:14], "little") - 1
            ram[12:14] = left.to_bytes(2, "little")
            ram[BLINK] = int(left > 0)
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
        self._log("set", tuple(sorted(b.name for b in pressed)), self.frame)

    def _do_save_state(self) -> StateHandle:
        self.saves += 1
        self.calls.append(("save", self.made + 1, self.frame, self.saves))
        if self.fail_save is not None and self.saves == self.fail_save:
            raise AdapterError("the emulator went away")
        self.made += 1
        handle = StateHandle(f"s{self.made}")
        self.states[handle.id] = (bytes(self.ram), self.frame)
        self._log("save", handle.id, self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram
        self._log("load", handle.id, self.frame)

    def _do_release_state(self, handle: StateHandle) -> None:
        self.releases += 1
        self.calls.append(("release", handle.id, self.frame, self.releases))
        if self.fail_release is not None and self.releases == self.fail_release:
            raise AdapterError("the emulator went away")
        del self.states[handle.id]
        self._log("release", handle.id, self.frame)

    def _do_power_on(self) -> None:
        self.ram[:] = bytes(16)
        self.frame = 0


def connected(*buttons: str, **kwargs: Any) -> Played:
    game = Played(buttons or ("Left", "Right", "Pause", "A"), **kwargs)
    game.connect()
    return game


def snapshot(game: Played) -> tuple[int, bytes, set[str], frozenset[Button]]:
    return game.frame, bytes(game.ram), set(game.states), game.held


def spied(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every ask of control is put in the game's events (the frame and the least alive), and
    the holds it plays itself are not."""

    def spy(adapter: Played, opposed: Any, **kwargs: Any) -> Any:
        adapter.events.append(("control", adapter.frame, kwargs.get("alive_least")))
        adapter.logging = False
        try:
            return real_control(adapter, opposed, **kwargs)
        finally:
            adapter.logging = True

    monkeypatch.setattr(stopping, "control", spy)


def stays(found: AwayButtons, button: str) -> int:
    return sum(
        j and m == "stays away" for j, m in zip(found.judged, found.marks[button], strict=True)
    )


ENDS = "{} ends play (after a tap control did not come back within 900 frames, at {} of {} moments)"


def test_the_constants_are_the_plans() -> None:
    assert (AWAY_MOMENTS, AWAY_STEP, AWAY_MOVE, AWAY_TRIES, AWAY_RESTARTS) == (10, 100, 8, 5, 4)
    assert (AWAY_CHECK, AWAY_WAIT, AWAY_LATE) == (100, 900, 300)


# --- AC 1: the user's case: a pause ignored at the first lead -------------------------------------


def users_case() -> Played:
    """Pause ignored over the frames of the first lead's tap (60 to 68), heard everywhere else."""
    return connected("Left", "Right", "Pause", "A", ignore=[(0, 100)])


def test_ac1_the_old_rule_alone_misses_the_pause_the_new_finds_it() -> None:
    old = find_away_buttons(users_case(), SIGN, moments=0)
    assert old is not None
    assert old.leads == (60, 200)
    assert old.taps["Pause"] == (False, True)  # the game ignored it at the first lead
    assert old.away == ()
    assert old.claim() == "no button takes control away"

    found = find_away_buttons(users_case(), SIGN)
    assert found is not None
    assert found.taps == old.taps  # the old rule's part is the same
    assert found.moments[:2] == ("lead 60", "lead 200")
    assert all(name.startswith("play ") for name in found.moments[2:])
    assert len(found.moments) == 2 + AWAY_MOMENTS
    assert all(found.judged)
    assert found.marks["Pause"][:2] == ("in control", "stays away")
    for name in ("Left", "Right", "A"):
        assert set(found.marks[name]) == {"in control"}
    k = stays(found, "Pause")
    assert k >= 2
    assert 2 * k > len(found.judged)
    assert found.ends == ("Pause",)
    assert found.away == ("Pause",)
    assert found.claim() == ENDS.format("Pause", k, len(found.judged))
    assert (k, len(found.judged)) == (8, 12)
    assert found.claim() == (
        "Pause ends play (after a tap control did not come back within 900 frames, "
        "at 8 of 12 moments)"
    )

    book = Notebook(GAME)
    finding = book.record(found.to_finding())
    assert finding.subject == AWAY_BUTTONS
    assert finding.confidence is Confidence.CONFIRMED
    assert finding.claim == found.claim()
    assert stop_buttons(book) == frozenset({"Pause"})
    (evidence,) = finding.evidence
    assert evidence.details["away"] == ("Pause",)
    assert evidence.details["ends"] == ("Pause",)


class Run:
    """What ``_find_away_buttons`` reads of the demonstration's run."""

    def __init__(self, adapter: Played, notebook: Notebook, told: list[str]) -> None:
        self.adapter, self.notebook, self.now = adapter, notebook, told.append


def test_ac1_step_2_finds_it_and_says_the_moment_it_is_at(monkeypatch: pytest.MonkeyPatch) -> None:
    told: list[str] = []
    book = Notebook(GAME)
    monkeypatch.setattr(demonstration, "play_sign", lambda _book: SIGN)
    line = demonstration._find_away_buttons(Run(users_case(), book, told))  # type: ignore[arg-type]
    assert line == (
        "buttons that take control away: Pause ends play (after a tap control did not come back "
        "within 900 frames, at 8 of 12 moments)"
    )
    assert told == [NOW_AWAY] + [f"{NOW_AWAY}: moment {k} of 12" for k in range(1, 13)]
    assert told[1] == "step 2 of 7: finding the buttons that take control away: moment 1 of 12"
    assert stop_buttons(book) == frozenset({"Pause"})


def test_ac1_progress_is_told_before_each_moments_taps(monkeypatch: pytest.MonkeyPatch) -> None:
    game = users_case()
    spied(monkeypatch)
    told: list[str] = []

    def progress(text: str) -> None:
        told.append(text)
        game.events.append(("progress", text, game.frame))

    found = find_away_buttons(game, SIGN, progress=progress)
    assert found is not None
    assert told == [f"moment {k} of 12" for k in range(1, 13)]
    # before each: the moment's state is loaded next and nothing held its tap
    for at, event in enumerate(game.events):
        if event[0] == "progress":
            assert game.events[at + 1][0] == "load"
            assert game.events[at + 2][:2] == ("set", ())
            assert game.events[at + 3][:2] == ("advance", 8)


# --- AC 2: away and back ------------------------------------------------------------------------


def test_ac2_a_button_that_gives_control_back_at_one_lead_is_not_found() -> None:
    game = connected("Left", "Right", "Blink", "A", ignore=[(0, 100)], blink=250)
    found = find_away_buttons(game, SIGN)
    assert found is not None
    assert found.taps["Blink"] == (False, True)
    assert found.marks["Blink"][0] == "in control"
    assert set(found.marks["Blink"][1:]) == {"back"}
    assert len(found.marks["Blink"]) >= 3
    assert all(found.judged)
    assert found.ends == ()
    assert found.away == ()
    assert found.claim() == "no button takes control away"


def test_ac2_the_same_button_away_at_both_leads_is_the_old_rules_as_today() -> None:
    game = connected("Left", "Right", "Blink", "A", blink=250)
    found = find_away_buttons(game, SIGN)
    assert found is not None
    assert found.taps["Blink"] == (True, True)
    assert set(found.marks["Blink"]) == {"back"}
    assert found.ends == ()
    assert found.away == ("Blink",)
    assert found.claim() == "Blink takes control away (right after a tap, at 2 of 2 moments)"
    today = find_away_buttons(connected("Left", "Right", "Blink", "A", blink=250), SIGN, moments=0)
    assert today is not None
    assert found.claim() == today.claim()


# --- AC 3: the rule's counts --------------------------------------------------------------------


def test_ac3_stays_away_at_exactly_half_of_the_judged_moments_is_not_found() -> None:
    # heard at the leads 10, 20 and 30, ignored from frame 35: at the leads 40 and the play
    game = connected(ignore=[(35, 10**9)])
    found = find_away_buttons(game, SIGN, leads=(10, 20, 30, 40), moments=2)
    assert found is not None
    assert found.moments == ("lead 10", "lead 20", "lead 30", "lead 40", "play 1", "play 2")
    assert found.judged == (True,) * 6
    assert found.marks["Pause"] == ("stays away",) * 3 + ("in control",) * 3
    assert found.taps["Pause"] == (True, True, True, False)  # not the old rule's either
    assert found.ends == ()
    assert found.away == ()


def test_ac3_at_one_more_than_half_it_is_found() -> None:
    game = connected(ignore=[(35, 10**9)])
    found = find_away_buttons(game, SIGN, leads=(10, 20, 30, 40), moments=1)
    assert found is not None
    assert found.moments == ("lead 10", "lead 20", "lead 30", "lead 40", "play 1")
    assert found.judged == (True,) * 5
    assert found.marks["Pause"] == ("stays away",) * 3 + ("in control",) * 2
    assert found.ends == ("Pause",)
    assert found.away == ("Pause",)  # by the new rule alone: in control at the lead 40
    assert found.claim() == ENDS.format("Pause", 3, 5)
    # 4 of 6 too
    game = connected(ignore=[(45, 10**9)])
    found = find_away_buttons(game, SIGN, leads=(10, 20, 30, 40), moments=2)
    assert found is not None
    assert found.marks["Pause"] == ("stays away",) * 4 + ("in control",) * 2
    assert found.ends == ("Pause",)
    # found by both rules: the old rule's words
    assert found.claim() == "Pause takes control away (right after a tap, at 4 of 4 moments)"


def test_ac3_at_one_judged_moment_only_it_is_not_found() -> None:
    # heard at the lead 10 and from frame 50; the go stops by itself from 300 to 1000, so only
    # a moment whose last check is past 1000 is judged
    game = connected(ignore=[(15, 50)], frozen=[(300, 1000)])
    found = find_away_buttons(game, SIGN, leads=(10, 20), moments=1)
    assert found is not None
    assert found.moments == ("lead 10", "lead 20", "play 1")
    assert found.judged == (False, False, True)
    assert found.marks["Pause"] == ("stays away", "in control", "stays away")
    assert found.taps["Pause"] == (True, False)
    assert stays(found, "Pause") == 1
    assert found.ends == ()
    assert found.away == ()


# --- AC 4: moments not usable, moments not judged -----------------------------------------------


def test_ac4_a_moment_where_doing_nothing_loses_control_within_the_tap_is_not_usable() -> None:
    # play reaches frame 96 in control; from 107 to 300 the game stops by itself, so from 96
    # nothing held for 8 frames is not in control
    game = connected("Left", "Right", "A", frozen=[(107, 300)])
    found = find_away_buttons(game, SIGN)
    assert found is not None
    assert found.leads == (60,)  # 200's lead + tap falls in the stop too
    assert found.moments == ("lead 60",)
    assert found.judged == (True,)
    assert {b: len(m) for b, m in found.marks.items()} == {"Left": 1, "Right": 1, "A": 1}
    # the play moments were made (each at 96, the step on from it lost control) and tested
    saved_at_96 = [c for c in game.calls if c[0] == "save" and c[2] == 96]
    assert saved_at_96


def test_ac4_a_moment_with_no_control_late_is_not_judged_and_does_not_count() -> None:
    # the go ends by itself at frame 400: the lead 60 is judged, every later moment not;
    # Pause is ignored at the lead 60
    game = connected(ignore=[(0, 100)], frozen=[(400, 10**9)])
    found = find_away_buttons(game, SIGN)
    assert found is not None
    assert found.moments[:2] == ("lead 60", "lead 200")
    assert found.judged[0] is True
    assert not any(found.judged[1:])
    assert len(found.moments) >= 3
    assert found.marks["Pause"][0] == "in control"
    assert found.marks["Pause"].count("stays away") >= 2  # away at the moments not judged
    assert stays(found, "Pause") == 0
    assert found.ends == ()
    assert found.away == ()
    assert found.claim() == "no button takes control away"


# --- AC 5: the moments reached by play ------------------------------------------------------------


def chain_steps(game: Played) -> list[tuple[int, list[str | None]]]:
    """Each play step of the chain: the frame it was loaded at and its moves (None: nothing),
    read from the events (the step's load, then its moves, then nothing held and control)."""
    events = game.events
    steps = []
    for at, event in enumerate(events):
        if event[0] != "load":
            continue
        moves: list[str | None] = []
        k = at + 1
        while (
            k + 1 < len(events)
            and events[k][0] == "set"
            and events[k + 1][:2] == ("advance", AWAY_MOVE)
        ):
            moves.append(events[k][1][0] if events[k][1] else None)
            k += 2
        if len(moves) == AWAY_STEP // AWAY_MOVE:
            assert events[k][:2] == ("set", ())
            assert events[k + 1][0] == "control"
            steps.append((event[2], moves))
    return steps


def drawn(buttons: Sequence[str], seed: int, steps: int) -> list[list[str | None]]:
    rng = random.Random(seed)
    options: list[str | None] = [None, *buttons]
    return [[rng.choice(options) for _ in range(AWAY_STEP // AWAY_MOVE)] for _ in range(steps)]


def test_ac5_each_step_is_its_moves_drawn_from_the_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    # Pause is drawn too: here the game ignores it, so no step loses control
    game = connected(ignore=[(0, 10**9)])
    spied(monkeypatch)
    found = find_away_buttons(game, SIGN, moments=3, seed=5)
    assert found is not None
    assert found.moments == ("lead 60", "lead 200", "play 1", "play 2", "play 3")
    steps = chain_steps(game)
    assert [frame for frame, _ in steps] == [0, 96, 192]  # from the start, then each moment
    assert [moves for _, moves in steps] == drawn(("Left", "Right", "Pause", "A"), 5, 3)
    assert all(m is None or isinstance(m, str) for _, ms in steps for m in ms)
    # held AWAY_MOVE frames each, then nothing
    other = connected(ignore=[(0, 10**9)])
    spied(monkeypatch)
    find_away_buttons(other, SIGN, moments=3, seed=6)
    assert [moves for _, moves in chain_steps(other)] == drawn(
        ("Left", "Right", "Pause", "A"), 6, 3
    )
    assert [m for _, m in chain_steps(other)] != [m for _, m in steps]  # another seed


def test_ac5_a_step_that_loses_control_is_tried_again_then_the_chain_starts_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # from 150 to 250 the game stops by itself: the step from 96 to 192 always loses control
    game = connected("Left", "Right", "A", frozen=[(150, 250)])
    spied(monkeypatch)
    found = find_away_buttons(game, SIGN)
    assert found is not None
    steps = chain_steps(game)
    # play 1 at 96, then the step from it tried AWAY_TRIES times; a restart; ... 4 restarts
    expected = ([0] + [96] * AWAY_TRIES) * AWAY_RESTARTS
    assert [frame for frame, _ in steps] == expected
    assert [m for _, m in steps] == drawn(("Left", "Right", "A"), 0, len(expected))
    assert found.moments == ("lead 60", "play 1", "play 2", "play 3", "play 4")


def test_ac5_it_ends_at_the_restarts_with_no_play_moment(monkeypatch: pytest.MonkeyPatch) -> None:
    game = connected("Left", "Right", "A", frozen=[(90, 10**9)])
    spied(monkeypatch)
    found = find_away_buttons(game, SIGN)
    assert found is not None
    steps = chain_steps(game)
    assert [frame for frame, _ in steps] == [0] * (AWAY_TRIES * AWAY_RESTARTS)
    assert found.moments == ("lead 60",)
    assert found.judged == (False,)


def test_ac5_it_ends_at_moments(monkeypatch: pytest.MonkeyPatch) -> None:
    game = connected("Left", "Right", "A")
    spied(monkeypatch)
    found = find_away_buttons(game, SIGN, moments=4)
    assert found is not None
    assert [frame for frame, _ in chain_steps(game)] == [0, 96, 192, 288]
    assert found.moments == ("lead 60", "lead 200", "play 1", "play 2", "play 3", "play 4")


# --- AC 6: the taps and the waits -----------------------------------------------------------------


def moment_events(game: Played, k: int) -> list[tuple[Any, ...]]:
    """The events of the k-th moment's test (from its progress to the next)."""
    marks = [i for i, e in enumerate(game.events) if e[0] == "progress"]
    end = marks[k] if k < len(marks) else len(game.events)
    return game.events[marks[k - 1] + 1 : end]


def played_at_moments(monkeypatch: pytest.MonkeyPatch, game: Played, **kwargs: Any) -> AwayButtons:
    spied(monkeypatch)
    found = find_away_buttons(
        game,
        SIGN,
        progress=lambda text: game.events.append(("progress", text, game.frame)),
        **kwargs,
    )
    assert found is not None
    return found


def test_ac6_each_tap_and_each_wait_exactly(monkeypatch: pytest.MonkeyPatch) -> None:
    game = connected("Left", "Right", "Blink", "Pause", blink=250)
    found = played_at_moments(monkeypatch, game, leads=(60,), tap=5, moments=1)
    least = found.alive_least
    assert found.moments[0] == "lead 60"
    assert {b: m[0] for b, m in found.marks.items()} == {
        "Left": "in control",
        "Right": "in control",
        "Blink": "back",
        "Pause": "stays away",
    }
    events = moment_events(game, 1)
    state = events[0][1]
    assert events[0] == ("load", state, 60)
    expected: list[tuple[Any, ...]] = [
        ("load", state, 60),
        ("set", (), 60),
        ("advance", 5, 60),
        ("control", 65, least),  # usable
        # judged: nothing on, asked only from AWAY_LATE on, no further once in hand
        ("advance", 100, 65),
        ("advance", 100, 165),
        ("advance", 100, 265),
        ("control", 365, least),
    ]
    # Left and Right: in control at once
    for name in ("Left", "Right"):
        expected += [("load", state, 60), ("set", (name,), 60), ("advance", 5, 60)]
        expected += [("set", (), 65), ("control", 65, least)]
    # Blink: away for 250 frames from its let go at 65: back at the third check
    expected += [("load", state, 60), ("set", ("Blink",), 60), ("advance", 5, 60)]
    expected += [("set", (), 65), ("control", 65, least)]
    for at in (65, 165, 265):
        expected += [("advance", 100, at), ("control", at + 100, least)]
    # Pause: away at once and at every check to AWAY_WAIT
    expected += [("load", state, 60), ("set", ("Pause",), 60), ("advance", 5, 60)]
    expected += [("set", (), 65), ("control", 65, least)]
    for at in range(65, 65 + AWAY_WAIT, AWAY_CHECK):
        expected += [("advance", 100, at), ("control", at + 100, least)]
    expected += [("release", state, 65 + AWAY_WAIT)]
    assert events[: len(expected)] == expected
    # the last moment: then the game put back at the start, the start let go, no button held
    start = next(e[1] for e in game.events if e[0] == "save")
    assert events[len(expected) :] == [("load", start, 0), ("release", start, 0), ("set", (), 0)]


def test_ac6_a_moment_not_judged_asks_from_late_to_the_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    game = connected("Left", "Right", "A", frozen=[(200, 10**9)])
    found = played_at_moments(monkeypatch, game, leads=(60,), tap=5, moments=1)
    assert found.judged[0] is False
    asked = [e[1] for e in moment_events(game, 1) if e[0] == "control"]
    # the usable ask, then the judged asks at 300 to 900 frames on, then each button's at once
    assert asked[:8] == [65, 365, 465, 565, 665, 765, 865, 965]
    assert asked[8:] == [65, 65, 65]


# --- AC 7: moments=0 is T-748d4's ---------------------------------------------------------------


def test_ac7_moments_0_is_the_old_record_claim_and_finding_and_plays_nothing_more(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    game = connected(ignore=[(0, 30)])
    spied(monkeypatch)
    found = find_away_buttons(game, SIGN, moments=0)
    assert found is not None
    today = AwayButtons(found.leads, found.tap, found.alive_least, found.taps, found.away)
    assert found == today
    assert (found.moments, dict(found.marks), found.judged, found.ends, found.asked) == (
        (),
        {},
        (),
        (),
        0,
    )
    assert found.claim() == "Pause takes control away (right after a tap, at 2 of 2 moments)"
    (evidence,) = found.to_finding().evidence
    assert set(evidence.details) == {"leads", "tap", "alive_least", "taps", "away"}
    assert evidence.summary == (
        "from the start of play, at each lead of frames of nothing after which doing nothing "
        "for 8 frames more keeps control, each button held 8 frames and let go, control asked "
        "at once (least alive 1); usable leads: 60, 200; Left in control, in control; "
        "Right in control, in control; Pause away, away; A in control, in control"
    )
    assert evidence.trials == 1 + 2 + 4 * 2
    # nothing more played: one state of its own (the start), the leads' and the taps' asks only
    assert [e[0] for e in game.events if e[0] in ("save", "release")] == ["save", "release"]
    asks = [e for e in game.events if e[0] == "control"]
    assert len(asks) == 1 + 2 + 4 * 2
    assert {e[1] for e in game.events if e[0] == "advance"} == {68, 208, 60, 200, 8}


def test_ac7_a_record_built_as_today_gives_todays_finding() -> None:
    record = AwayButtons((60, 200), 8, 1, {"A": (True, True)}, ("A",))
    assert record.claim() == "A takes control away (right after a tap, at 2 of 2 moments)"
    finding = record.to_finding()
    (evidence,) = finding.evidence
    assert set(evidence.details) == {"leads", "tap", "alive_least", "taps", "away"}
    assert evidence.trials == 1 + 2 + 2
    assert "Then at the moments" not in evidence.summary
    assert AwayButtons((), 8, 1, {"A": ()}, ()).claim() == (
        "not tested: doing nothing loses control at every moment tried"
    )


# --- AC 8: the game put back --------------------------------------------------------------------


def test_ac8_the_game_is_put_back_and_nothing_is_written() -> None:
    game = users_case()
    game.advance_frames(3)
    game.set_buttons((Button("Right"),))
    game.advance_frames(2)
    game.set_buttons(())
    before = snapshot(game)
    found = find_away_buttons(game, SIGN)
    assert found is not None
    assert found.ends == ("Pause",)
    assert snapshot(game) == before
    assert game.states == {}
    assert len(game.write_log) == 0
    made = {c[1] for c in game.calls if c[0] == "save"}
    released = {c[1] for c in game.calls if c[0] == "release"}
    assert {f"s{n}" for n in made} == released  # every state let go


def failure_points() -> dict[str, tuple[str, int]]:
    """Where a clean run of the user's case asks the emulator, numbered: (kind, number)."""
    game = users_case()
    find_away_buttons(game, SIGN, tap=5)
    calls = game.calls
    advances = [c for c in calls if c[0] == "advance"]
    first_progress_save = [c for c in calls if c[0] == "save" and c[2] == 60]  # the lead's state
    lead_state = f"s{first_progress_save[0][1]}"
    play_saves = [c for c in calls if c[0] == "save" and c[2] == 96]  # control's, then the moment
    return {
        "first control": ("advance", 1),
        "a lead": ("advance", next(c[3] for c in advances if c[1] == 65)),
        "a play step": ("advance", next(c[3] for c in advances if c[1] == AWAY_MOVE)),
        "a judged wait": ("advance", next(c[3] for c in advances if c[1] == AWAY_CHECK)),
        "a tap's wait": ("advance", [c[3] for c in advances if c[1] == AWAY_CHECK][-1]),
        "the last advance": ("advance", advances[-1][3]),
        "a moment's save": ("save", play_saves[1][3]),
        "a moment's release": (
            "release",
            next(c[3] for c in calls if c[0] == "release" and c[1] == lead_state),
        ),
    }


@pytest.mark.parametrize(
    "point",
    [
        "first control",
        "a lead",
        "a play step",
        "a judged wait",
        "a tap's wait",
        "the last advance",
        "a moment's save",
        "a moment's release",
    ],
)
def test_ac8_on_an_error_the_game_is_put_back_and_the_error_raised(point: str) -> None:
    kind, number = failure_points()[point]
    fail = {"advance": "fail_at", "save": "fail_save", "release": "fail_release"}[kind]
    game = connected("Left", "Right", "Pause", "A", ignore=[(0, 100)], **{fail: number})
    before = snapshot(game)
    with pytest.raises(AdapterError):
        find_away_buttons(game, SIGN, tap=5)
    assert {"advance": game.advances, "save": game.saves, "release": game.releases}[kind] >= number
    assert game.frame == before[0]
    assert bytes(game.ram) == before[1]
    assert game.held == before[3]
    assert game._state_histories == {}  # the lab holds no state
    if kind == "release":  # the one the emulator failed to let go of: the adapter forgot it
        assert len(game.states) == 1
    else:
        assert game.states == {}
    assert len(game.write_log) == 0


# --- AC 9: bad arguments; no usable sign ----------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"moments": -1},
        {"moments": True},
        {"moments": 1.5},
        {"moments": "3"},
        {"moments": None},
        {"seed": True},
        {"seed": 1.5},
        {"seed": "0"},
        {"seed": None},
        {"progress": 3},
        {"progress": "moment"},
    ],
)
def test_ac9_bad_moments_seed_and_progress_are_refused_before_anything_is_played(
    kwargs: dict[str, Any],
) -> None:
    game = connected()
    before = snapshot(game)
    with pytest.raises(InvalidValueError):
        find_away_buttons(game, SIGN, **kwargs)
    assert snapshot(game) == before
    assert game.advances == 0
    assert game.events == []


def test_ac9_good_arguments_are_taken() -> None:
    for kwargs in ({"moments": 0}, {"moments": 1, "seed": -7}, {"progress": None}):
        assert find_away_buttons(connected("Left", "Right", "A"), SIGN, **kwargs) is not None


def test_ac9_no_usable_sign_plays_nothing() -> None:
    for sign in ((), (("WORK", 0, "Right", "Left"),)):
        game = connected()
        before = snapshot(game)
        told: list[str] = []
        assert find_away_buttons(game, sign, progress=told.append) is None
        assert snapshot(game) == before
        assert game.advances == 0
        assert game.made == 0
        assert game.events == []
        assert told == []


# --- AC 10: the finding kept ----------------------------------------------------------------------


def test_ac10_the_finding_saved_and_read_back_keeps_the_new_details(tmp_path: Path) -> None:
    found = find_away_buttons(users_case(), SIGN)
    assert found is not None
    book = Notebook(GAME)
    book.record(found.to_finding())
    with GameStore(tmp_path / "notebooks", GAME) as store:
        book.save(store)
    with GameStore(tmp_path / "notebooks", GAME) as store:
        again = Notebook.load(store)
    finding = again.get(AWAY_BUTTONS)
    assert finding is not None
    assert finding == book.get(AWAY_BUTTONS)
    (evidence,) = finding.evidence
    assert evidence.details["moments"] == found.moments
    assert dict(evidence.details["marks"]) == dict(found.marks)
    assert evidence.details["judged"] == found.judged
    assert evidence.details["ends"] == ("Pause",)
    assert evidence.details["away"] == ("Pause",)
    assert evidence.trials == 1 + 2 + 4 * 2 + found.asked
    assert stop_buttons(again) == frozenset({"Pause"})


def test_ac10_an_old_notebooks_finding_still_reads(tmp_path: Path) -> None:
    old = Evidence(
        EvidenceKind.EXPERIMENT,
        "from the start of play, ...",
        trials=11,
        details={
            "leads": (60, 200),
            "tap": 8,
            "alive_least": 1,
            "taps": {"Pause": (True, True)},
            "away": ("Pause",),
        },
    )
    book = Notebook(GAME)
    book.record(Finding(AWAY_BUTTONS, "Pause takes control away", Confidence.CONFIRMED, (old,)))
    with GameStore(tmp_path / "notebooks", GAME) as store:
        book.save(store)
    with GameStore(tmp_path / "notebooks", GAME) as store:
        again = Notebook.load(store)
    assert stop_buttons(again) == frozenset({"Pause"})
    finding = again.get(AWAY_BUTTONS)
    assert finding is not None
    assert "moments" not in finding.evidence[0].details


# --- the record ---------------------------------------------------------------------------------


def test_the_claim_joins_both_rules_in_the_emulators_order() -> None:
    record = AwayButtons(
        (60, 200),
        8,
        1,
        {"A": (False, True), "B": (True, True), "C": (False, False)},
        ("A", "B"),
        ("lead 60", "lead 200", "play 1"),
        {
            "A": ("in control", "stays away", "stays away"),
            "B": ("back", "back", "back"),
            "C": ("in control", "back", "in control"),
        },
        (True, True, True),
        ("A",),
        40,
    )
    assert record.claim() == (
        "A ends play (after a tap control did not come back within 900 frames, at 2 of 3 "
        "moments); B takes control away (right after a tap, at 2 of 2 moments)"
    )
    (evidence,) = record.to_finding().evidence
    assert evidence.trials == 1 + 2 + 6 + 40
    assert evidence.summary.endswith(
        "usable leads: 60, 200; A in control, away; B away, away; C in control, in control. "
        "Then at the moments at which doing nothing for 8 frames keeps control, each lead's and "
        "ones reached by play (lead 60, lead 200, play 1; judged, doing nothing having control "
        "again from 300 frames on: lead 60, lead 200, play 1), each button held 8 frames and let "
        "go, control asked at once and, when away, every 100 frames to 900: A in control, stays "
        "away, stays away; B back, back, back; C in control, back, in control; ending play "
        "(stays away at 2 or more judged moments and more than half): A"
    )
    assert dict(evidence.details["marks"]) == dict(record.marks)
    assert evidence.details["away"] == ("A", "B")
    with pytest.raises(AttributeError):
        record.ends = ()  # type: ignore[misc]


def test_tested_at_play_moments_alone_is_not_not_tested() -> None:
    record = AwayButtons(
        (), 8, 1, {"A": ()}, (), ("play 1",), {"A": ("in control",)}, (True,), (), 3
    )
    assert record.claim() == "no button takes control away"


# --- check round 1 (C6, C21, C22, C25) ----------------------------------------------------------


def judged_and_not() -> AwayButtons:
    """3 judged moments (the leads 10, 20, 30) and 2 not (the play moments: the go ends by
    itself at frame 400); Pause heard at the leads 10 and 20 and at the play moments, ignored at
    the lead 30 (so the old rule doesn't find it)."""
    game = connected(ignore=[(25, 40)], frozen=[(400, 10**9)])
    found = find_away_buttons(game, SIGN, leads=(10, 20, 30), moments=2)
    assert found is not None
    return found


def test_c6_the_rule_counts_against_the_judged_moments_alone() -> None:
    found = judged_and_not()
    assert found.moments == ("lead 10", "lead 20", "lead 30", "play 1", "play 2")
    assert found.judged == (True, True, True, False, False)
    assert found.marks["Pause"] == ("stays away", "stays away", "in control") + ("stays away",) * 2
    assert found.taps["Pause"] == (True, True, False)  # not the old rule's
    # 2 of the 3 judged: more than half of them (though not more than half of the 5 usable)
    assert stays(found, "Pause") == 2
    assert found.ends == ("Pause",)
    assert found.away == ("Pause",)


def test_c21_c22_the_claim_counts_the_judged_moments_alone() -> None:
    found = judged_and_not()
    assert found.claim() == (
        "Pause ends play (after a tap control did not come back within 900 frames, "
        "at 2 of 3 moments)"
    )


def test_c25_none_from_control_at_the_moments_counts_as_not_in_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []
    old_part = 1 + 2 + 4 * 2  # the first ask, the two leads, each button at each lead

    def spy(adapter: Played, opposed: Any, **kwargs: Any) -> Any:
        calls.append(1)
        seen = real_control(adapter, opposed, **kwargs)
        return seen if len(calls) <= old_part else None  # every ask at the moments: None

    monkeypatch.setattr(stopping, "control", spy)
    game = connected("Left", "Right", "Pause", "A")
    found = find_away_buttons(game, SIGN)
    assert found is not None
    assert found.leads == (60, 200)
    assert found.away == ("Pause",)  # the old rule's, from the asks answered
    # no play step was in control (each tried AWAY_TRIES times, AWAY_RESTARTS times over), and
    # no moment usable: nothing held for the tap is not in control
    assert found.moments == ()
    assert found.ends == ()
    assert found.asked == AWAY_TRIES * AWAY_RESTARTS + 2  # the play steps, the two leads' asks
    assert len(calls) == old_part + found.asked


class Tracked(Played):
    """Remembers whether A was held since the lab last loaded a state."""

    a_since_load = False

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.a_since_load = self.a_since_load or Button("A") in pressed
        super()._do_set_buttons(pressed)

    def _do_load_state(self, handle: StateHandle) -> None:
        self.a_since_load = False
        super()._do_load_state(handle)


def test_c25_none_at_a_buttons_asks_is_stays_away(monkeypatch: pytest.MonkeyPatch) -> None:
    # control answers None at every ask after A's tap from a moment: A "stays away" there
    def spy(adapter: Tracked, opposed: Any, **kwargs: Any) -> Any:
        after_a = adapter.a_since_load
        seen = real_control(adapter, opposed, **kwargs)
        adapter.a_since_load = after_a  # control's own holds and loads don't count
        return None if after_a else seen

    monkeypatch.setattr(stopping, "control", spy)
    game = Tracked(("Left", "Right", "A"))
    game.connect()
    found = find_away_buttons(game, SIGN, leads=(60,), moments=0)
    assert found is not None
    assert found.away == ("A",)  # the old rule: None after A's tap counts as away (as today)
    game = Tracked(("Left", "Right", "A"))
    game.connect()
    found = find_away_buttons(game, SIGN, leads=(60,), moments=1)
    assert found is not None
    assert found.moments[0] == "lead 60"
    assert found.marks["A"][0] == "stays away"
    assert found.marks["Left"][0] == "in control"
