"""T-748b2 (with its plan change 1): ``control`` asks that the game also goes on by itself.
``moves`` stays T-748b's rule (the gap between two opposed buttons' holds); the game is in
control only if it also goes on by itself ("alive", the bytes that change while nothing is held
from the same moment) at ``alive_least`` or more, a quarter of alive at the start of play
(``alive_least_of``). ``back_into_play`` and practice hand that least on.

Every game here is scripted in the test (AC 1 to 7); nothing in it is any real game's.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import Any

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.cheats import CheatEngine, infinite_lives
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
from ai_goblin_gamer.player import learning as learning_module
from ai_goblin_gamer.player.learning import (
    LIVES_PENALTY,
    LOST_CHECKS,
    PLAY_CHECK,
    GameEnvironment,
    practise,
)
from ai_goblin_gamer.understanding import (
    ALIVE_SHARE,
    BACK_CHECK,
    BACK_PATIENCE,
    Confidence,
    Control,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    PlayStart,
    Role,
    WayBack,
    alive_least_of,
    back_into_play,
    control,
    playing,
)
from ai_goblin_gamer.understanding.controls import Press
from ai_goblin_gamer.understanding.playing import PLAY_FRAMES
from ai_goblin_gamer.understanding.starting import MIN_MOVES, StartPress

GAME = GameId("TEST", "crc32", "0748b201")
BUTTONS = tuple(Button(n) for n in ("Left", "Right", "Up", "Down", "Start"))
LEFT, RIGHT, UP, DOWN, START = BUTTONS
SIZE = 16
LIVES = 15  # a lives value that never falls
SIGN = (("RAM", 0, "Right", "Left"),)

# A rule says a byte's next value from (its value, the buttons held, the buttons newly pressed,
# frames since the buttons were last set, the game itself); anything without a rule stays still.
Rule = Callable[[int, frozenset[Button], frozenset[Button], int, "Scripted"], int]


def wall(value: int, held: frozenset[Button], *_: object) -> int:
    """Against a wall: Right can't move it; one down a frame under Left."""
    return value - (LEFT in held)


def steer(value: int, held: frozenset[Button], *_: object) -> int:
    """One up a frame under Right, one down under Left: nothing leaves it."""
    return value + (RIGHT in held) - (LEFT in held)


def raise_only(value: int, held: frozenset[Button], *_: object) -> int:
    """One up a frame under Right; Left leaves it as nothing does."""
    return value + (RIGHT in held)


def lower_only(value: int, held: frozenset[Button], *_: object) -> int:
    """One down a frame under Left; Right leaves it as nothing does."""
    return value - (LEFT in held)


def floor(value: int, held: frozenset[Button], *_: object) -> int:
    """A moving floor: the game moves it up one a frame by itself; Right pushes it one further,
    Left holds it back one."""
    return value + 1 + (RIGHT in held) - (LEFT in held)


def drift(value: int, *_: object) -> int:
    """The game moves it the same under every hold."""
    return value + 1


def press(value: int, _held: frozenset[Button], new: frozenset[Button], *_: object) -> int:
    """A choice: one up when Right is newly pressed, one down when Left is."""
    return value + (RIGHT in new) - (LEFT in new)


def every(period: int) -> Rule:
    """A slow repeat: steered one at the first frame of a hold and every ``period`` after."""

    def rule(value: int, held: frozenset[Button], _new: object, since: int, *_: object) -> int:
        return value + ((RIGHT in held) - (LEFT in held) if since % period == 1 else 0)

    return rule


def pad(_value: int, held: frozenset[Button], *_: object) -> int:
    """The pad's own state: 1 while Right is held, 255 (one below 0) while Left is, else 0."""
    return 1 if RIGHT in held else 255 if LEFT in held else 0


def toggle(value: int, *_: object) -> int:
    """By itself, 0 and 1 in turn."""
    return 1 - value


def once(value: int, _held: object, _new: object, _since: int, game: Scripted) -> int:
    """By itself, 7 at the game's fifth frame from where it was put, then back."""
    return 7 if game.since_load == 5 else 0


class Scripted(EmulatorAdapter):
    """RAM of 16 bytes and WORK of 8. Each frame each byte with a rule (``rules``, keyed by
    (area, address)) takes the rule's value modulo 256. ``events`` lists every set of the
    buttons (as their names), frame advanced, area read, state saved, loaded and let go, in
    order. ``fail_after``: advancing a frame fails after that many frames from now."""

    def __init__(self, rules: Mapping[tuple[str, int], Rule] | None = None) -> None:
        super().__init__()
        self.areas = {"RAM": bytearray(SIZE), "WORK": bytearray(8)}
        self.areas["RAM"][0] = 100
        self.areas["RAM"][LIVES] = 3
        self.rules: dict[tuple[str, int], Rule] = dict(rules or {})
        self.frame = 0
        self.since_load = 0
        self.held: frozenset[Button] = frozenset()
        self.was: frozenset[Button] = frozenset()
        self.since = 0
        self.states: dict[str, tuple[bytes, bytes, int]] = {}
        self.made = 0
        self.events: list[tuple[str, ...]] = []
        self.fail_after: int | None = None

    def _do_connect(self) -> Capabilities:
        regions = (MemoryRegion("RAM", SIZE, True), MemoryRegion("WORK", 8, True))
        return Capabilities(frozenset(Capability), regions, BUTTONS)

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            if self.fail_after is not None:
                if self.fail_after == 0:
                    raise RuntimeError("the game stopped answering")
                self.fail_after -= 1
            self.frame += 1
            self.since += 1
            self.since_load += 1
            new = self.held - self.was
            for (area, address), rule in self.rules.items():
                data = self.areas[area]
                data[address] = rule(data[address], self.held, new, self.since, self) % 256
            self.was = self.held
            self.events.append(("advance",))

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        self.events.append(("read", region))
        return bytes(self.areas[region][address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.areas[region][address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes(3))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed
        self.since = 0
        self.events.append(("set", *sorted(b.name for b in pressed)))

    def _do_save_state(self) -> StateHandle:
        self.made += 1
        handle = StateHandle(f"s{self.made}")
        self.states[handle.id] = (bytes(self.areas["RAM"]), bytes(self.areas["WORK"]), self.frame)
        self.events.append(("save",))
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, work, self.frame = self.states[handle.id]
        self.areas["RAM"][:] = ram
        self.areas["WORK"][:] = work
        self.was = frozenset()
        self.since_load = 0
        self.events.append(("load",))

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]
        self.events.append(("release",))


def connected(rules: Mapping[tuple[str, int], Rule] | None = None) -> Scripted:
    game = Scripted(rules)
    game.connect()
    return game


def ram(**rules: Rule) -> dict[tuple[str, int], Rule]:
    """Rules for RAM bytes named b0, b1 and so on."""
    return {("RAM", int(name[1:])): rule for name, rule in rules.items()}


def moment(game: Scripted) -> tuple[bytes, bytes, int, frozenset[Button], int]:
    return (
        bytes(game.areas["RAM"]),
        bytes(game.areas["WORK"]),
        game.frame,
        game.held,
        len(game.states),
    )


# --- AC 1: moves, T-748b's rule (the gap between the two holds of a pair) ------------------------


def test_ac1_a_wall_is_held() -> None:
    """Plan change 1's test: the raising button can't move the byte (a wall) while the lowering
    one moves it every frame: held."""
    game = connected(ram(b0=wall))
    found = control(game, SIGN)
    assert found == Control(PLAY_FRAMES, PLAY_FRAMES, 0)
    assert found.held


@pytest.mark.parametrize(
    ("rule", "moves"),
    [
        (steer, PLAY_FRAMES),  # one button up a step a frame, the other down
        (raise_only, PLAY_FRAMES),  # only Right moves it (T-748b's rule counts it)
        (lower_only, PLAY_FRAMES),  # only Left moves it
        (floor, PLAY_FRAMES),  # the game moves it; the buttons push it further and back
        (drift, 0),  # the game moves it the same under every hold
        (press, 1),  # once per press: at most 1
        (every(7), 3),  # three moves in 20 frames (frames 1, 8 and 15)
        (every(6), 4),  # four (frames 1, 7, 13 and 19)
        (pad, 1),  # a fixed difference from the first frame
    ],
)
def test_ac1_moves_are_the_gap_between_the_two_holds(rule: Rule, moves: int) -> None:
    game = connected(ram(b0=rule))
    game.advance_frames(30)
    before = moment(game)
    found = control(game, SIGN)
    assert found is not None
    assert found.moves == moves
    assert found.held is (moves >= MIN_MOVES)
    assert moment(game) == before
    assert len(game.write_log) == 0


def test_ac1_the_moving_floor_is_held_and_alive() -> None:
    game = connected(ram(b0=floor))
    found = control(game, SIGN)
    assert found == Control(PLAY_FRAMES, PLAY_FRAMES, 1)
    assert found.held


def test_ac1_three_moves_not_held_four_held() -> None:
    assert not control(connected(ram(b0=every(7))), SIGN).held  # type: ignore[union-attr]
    assert control(connected(ram(b0=every(6))), SIGN).held  # type: ignore[union-attr]


def test_ac1_a_byte_not_in_the_sign_in_one_of_its_areas_is_counted() -> None:
    game = connected(ram(b9=steer))  # RAM 9: not in the sign; RAM 0 stays still
    assert control(game, SIGN) == Control(PLAY_FRAMES, PLAY_FRAMES, 0)
    # A byte of an area the sign has no place in is not read
    game = connected({("WORK", 2): steer})
    assert control(game, SIGN) == Control(0, PLAY_FRAMES, 0)
    assert {e[1] for e in game.events if e[0] == "read"} == {"RAM"}


def test_ac1_a_wrap_255_to_0_under_one_hold_and_under_nothing_is_counted_through() -> None:
    """A moving floor from 250: under nothing it goes 251 ... 255, 0, 1 ...; under Right 252,
    254, 0, 2 ...; under Left it stays."""
    game = connected(ram(b0=floor))
    game.areas["RAM"][0] = 250
    assert control(game, SIGN) == Control(PLAY_FRAMES, PLAY_FRAMES, 1)
    # one hold wraps 255 to 0, nothing doesn't
    game = connected(ram(b0=steer))
    game.areas["RAM"][0] = 254
    assert control(game, SIGN) == Control(PLAY_FRAMES, PLAY_FRAMES, 0)


def test_ac1_a_pair_named_either_way_round_is_asked_the_same() -> None:
    game = connected(ram(b0=steer))
    assert control(game, (("RAM", 0, "Left", "Right"),)) == Control(PLAY_FRAMES, PLAY_FRAMES, 0)
    # a pair that doesn't push it (Up and Down hold nothing here)
    assert control(game, (("RAM", 0, "Up", "Down"),)) == Control(0, PLAY_FRAMES, 0)


# --- AC 2: alive ----------------------------------------------------------------------------------


def test_ac2_alive_counts_the_bytes_that_change_while_nothing_is_held() -> None:
    # (plan change 1's mutation: alive counted over the buttons' holds would count RAM 4 and 5)
    rules = {
        **ram(b1=drift, b2=toggle, b3=once, b4=steer, b5=raise_only),
        ("WORK", 0): drift,  # an area the sign has no place in: not read
    }
    game = connected(rules)
    found = control(game, SIGN)
    assert found is not None
    # RAM 1 changes each frame, RAM 2 changes and comes back (once), RAM 3 once and back (once);
    # RAM 4 and 5 change only under a button; RAM 0 and the rest never change
    assert found.alive == 3
    # with the sign in WORK too, its drifting byte counts
    found = control(game, (*SIGN, ("WORK", 7, "Right", "Left")))
    assert found is not None
    assert found.alive == 4


def test_ac2_a_screen_that_steers_but_isnt_alive() -> None:
    game = connected(ram(b0=steer, b1=drift, b2=drift))  # alive 2
    assert control(game, SIGN) == Control(PLAY_FRAMES, PLAY_FRAMES, 2)
    assert control(game, SIGN, alive_least=0).held  # type: ignore[union-attr]
    assert control(game, SIGN, alive_least=2).held  # type: ignore[union-attr]
    found = control(game, SIGN, alive_least=3)
    assert found == Control(PLAY_FRAMES, PLAY_FRAMES, 2, 3)
    assert not found.held
    # nothing else changing at all
    game = connected(ram(b0=steer))
    assert control(game, SIGN).held  # type: ignore[union-attr]
    assert not control(game, SIGN, alive_least=1).held  # type: ignore[union-attr]


@pytest.mark.parametrize("least", [-1, True, 1.5, "2", None])
def test_ac2_alive_least_is_checked(least: object) -> None:
    game = connected(ram(b0=steer))
    with pytest.raises(InvalidValueError):
        control(game, SIGN, alive_least=least)  # type: ignore[arg-type]
    assert game.made == 0
    assert game.events == []


# --- AC 3: alive_least_of and Control's checks ------------------------------------------------


@pytest.mark.parametrize(
    ("alive", "least"),
    [(0, 0), (1, 1), (2, 1), (3, 1), (4, 1), (5, 2), (8, 2), (9, 3), (90, 23), (160, 40)],
)
def test_ac3_the_least_is_a_quarter_of_alive_rounded_up(alive: int, least: int) -> None:
    assert ALIVE_SHARE == (1, 4)
    assert alive_least_of(Control(PLAY_FRAMES, PLAY_FRAMES, alive)) == least
    assert alive_least_of(Control(0, PLAY_FRAMES, alive, 7)) == least  # its own least aside


@pytest.mark.parametrize("bad", [None, 90, (20, 20, 90), "Control"])
def test_ac3_alive_least_of_takes_only_a_control(bad: object) -> None:
    with pytest.raises(InvalidValueError):
        alive_least_of(bad)  # type: ignore[arg-type]


def test_ac3_controls_checks() -> None:
    assert Control(20, 20, 5).alive_least == 0
    assert Control(20, 20, 5, 5).held
    assert not Control(20, 20, 4, 5).held
    assert not Control(3, 20, 100, 0).held  # alive alone isn't control
    assert Control(4, 20, 0, 0).held
    for bad in (
        (20, 20, -1),
        (20, 20, True),
        (20, 20, 1.0),
        (20, 20, "1"),
        (20, 20, 1, -1),
        (20, 20, 1, True),
        (20, 20, 1, 0.5),
        (20, 20, 1, None),
    ):
        with pytest.raises(InvalidValueError):
            Control(*bad)


# --- AC 4: the holds, the reads, the game put back ------------------------------------------------


def test_ac4_nothing_is_held_once_first_then_each_button_once() -> None:
    game = connected(ram(b0=steer, b1=drift))
    game.advance_frames(3)
    game.events.clear()
    found = control(game, (*SIGN, ("RAM", 4, "Up", "Down"), ("WORK", 1, "Left", "Right")))
    assert found == Control(PLAY_FRAMES, PLAY_FRAMES, 1)
    sets = [e[1:] for e in game.events if e[0] == "set"]
    # nothing, then each button once in the order the places name them, then let go
    assert sets == [(), ("Right",), ("Left",), ("Up",), ("Down",), ()]
    # each hold: its set, then a frame and one read of each area at a time, then the game put
    # back (a load), the save state made once before and let go once after
    hold = [("advance",), ("read", "RAM"), ("read", "WORK")] * PLAY_FRAMES
    expected: list[tuple[str, ...]] = [("save",)]
    for name in ((), ("Right",), ("Left",), ("Up",), ("Down",)):
        expected += [("set", *name), *hold, ("load",)]
    expected += [("set",), ("release",)]
    assert game.events == expected


@pytest.mark.parametrize("frames", [1, 3, PLAY_FRAMES, 40])
def test_ac4_each_hold_lasts_the_frames_asked(frames: int) -> None:
    game = connected(ram(b0=steer))
    found = control(game, SIGN, frames=frames)
    assert found == Control(frames, frames, 0)
    assert game.events.count(("advance",)) == 3 * frames


@pytest.mark.parametrize("fail", [0, 5, PLAY_FRAMES - 1, PLAY_FRAMES + 3, 2 * PLAY_FRAMES + 7])
def test_ac4_a_hold_that_fails_puts_the_game_back_and_raises(fail: int) -> None:
    """The hold of nothing failing (fails 0 to 19) and the buttons' holds failing."""
    game = connected(ram(b0=steer, b1=drift))
    game.advance_frames(10)
    before = moment(game)
    game.fail_after = fail
    with pytest.raises(AdapterError):
        control(game, SIGN, alive_least=1)
    game.fail_after = None
    assert moment(game) == before
    assert game.held == frozenset()
    assert game.states == {}
    assert len(game.write_log) == 0


def test_ac4_after_a_call_the_game_is_where_it_was() -> None:
    game = connected(ram(b0=floor, b1=toggle, b2=press))
    game.advance_frames(17)
    game.set_buttons((UP,))
    before_frame, before_ram = game.frame, bytes(game.areas["RAM"])
    found = control(game, SIGN, alive_least=1)
    assert found is not None
    assert (game.frame, bytes(game.areas["RAM"])) == (before_frame, before_ram)
    assert game.held == frozenset()
    assert game.states == {}
    assert len(game.write_log) == 0


# --- AC 5: back_into_play hands the least on ---------------------------------------------------

PHASE, PLACE, CLOCK = 10, 0, 11  # a phase byte, the steered place, a clock of play
SCROLL, PLAY = 0, 1


def scroll_then_play() -> dict[tuple[str, int], Rule]:
    """A screen where Right and Left scroll a picture (``PLACE``) and nothing else changes;
    Start newly pressed there leads to play, where they steer ``PLACE`` and ``CLOCK`` counts
    every frame by itself."""

    def phase(value: int, _held: object, new: frozenset[Button], *_: object) -> int:
        return PLAY if value == PLAY or START in new else SCROLL

    def clock(value: int, _held: object, _new: object, _since: int, game: Scripted) -> int:
        return value + 1 if game.areas["RAM"][PHASE] == PLAY else value

    return {("RAM", PHASE): phase, ("RAM", PLACE): steer, ("RAM", CLOCK): clock}


def found_start(game: Scripted) -> Callable[..., PlayStart]:
    """A stand-in for the way-in search that presses Start once, as the real one would."""

    def search(adapter: EmulatorAdapter, **_options: Any) -> PlayStart:
        adapter.set_buttons((START,))
        adapter.advance_frames(1)
        adapter.set_buttons(())
        adapter.advance_frames(30)
        return PlayStart(
            Frame(0), (), (StartPress(START, Press.TAP, ("Start",)),), Frame(31), 20, 20
        )

    return search


def test_ac5_back_into_play_on_a_screen_that_steers_but_isnt_alive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    game = connected(scroll_then_play())
    asked: list[int] = []
    real = control

    def spy(adapter: EmulatorAdapter, sign: object, **options: int) -> Control | None:
        asked.append(options["alive_least"])
        return real(adapter, sign, **options)  # type: ignore[arg-type]

    monkeypatch.setattr(playing, "control", spy)
    monkeypatch.setattr(playing, "reach_play", found_start(game))
    # with the least at 0 it is in control at once, as T-748c
    assert back_into_play(game, SIGN) == WayBack(True, 0, None)
    assert asked == [0]
    assert game.areas["RAM"][PHASE] == SCROLL
    # with a least above 0 it doesn't say "in control now": it waits, then runs the search
    asked.clear()
    got = back_into_play(game, SIGN, alive_least=1)
    assert got is not None
    assert got.back
    assert got.waited == BACK_PATIENCE
    assert got.way is not None
    assert game.areas["RAM"][PHASE] == PLAY
    assert asked == [1] * (2 + BACK_PATIENCE // BACK_CHECK)  # every look with the least
    assert game.held == frozenset()
    assert len(game.write_log) == 0


@pytest.mark.parametrize("least", [-1, True, 0.5, "1"])
def test_ac5_back_into_play_checks_the_least(least: object) -> None:
    game = connected(scroll_then_play())
    with pytest.raises(InvalidValueError):
        back_into_play(game, SIGN, alive_least=least)  # type: ignore[arg-type]
    assert game.events == []


# --- AC 6: practice --------------------------------------------------------------------------


def notebook(sign: tuple[tuple[str, int, str, str], ...] = SIGN) -> Notebook:
    """Lives named (it never falls here) and the sign of play."""
    book = Notebook(GAME)
    place = {"region": "RAM", "address": LIVES, "size": 1, "order": None}
    seen = tuple(
        Evidence(
            EvidenceKind.RECORDING,
            "seen",
            frames=(Frame(k),),
            details={**place, "kind": "bounded value", "min": 1, "max": 3},
        )
        for k in (1, 2)
    )
    book.record(Finding(f"RAM 0x{LIVES:04X}", "from 1 to 3", Confidence.HIGH, seen))
    named = Evidence(
        EvidenceKind.EXPERIMENT,
        "set",
        trials=2,
        details={**place, "named": f"RAM 0x{LIVES:04X}", "role": "lives"},
    )
    book.record(Finding(Role.LIVES.subject, "it is lives", Confidence.CONFIRMED, (named,)))
    way = PlayStart(
        Frame(0),
        (),
        (StartPress(RIGHT, Press.TAP, ("Left", "Right")),),
        Frame(40),
        20,
        20,
        opposed=sign,
    )
    book.record(way.to_finding())
    return book


ALIVE_AT_START = 8  # RAM 1 to 8 move by themselves at the start: the least is 2


def goes_quiet(after: int | None) -> dict[tuple[str, int], Rule]:
    """Right and Left steer RAM 0 always; RAM 1 to 8 move by themselves until the attempt's
    frame ``after`` (frames since the game was put back at the start; None: always)."""

    def busy(value: int, _held: object, _new: object, _since: int, game: Scripted) -> int:
        return value + 1 if after is None or game.frame <= after else value

    return {**ram(b0=steer), **{("RAM", k): busy for k in range(1, 1 + ALIVE_AT_START)}}


def attempt(env: GameEnvironment) -> list[tuple[int, float, bool]]:
    env.reset()
    steps: list[tuple[int, float, bool]] = []
    while not steps or not steps[-1][2]:
        _, reward, done = env.step(0)
        steps.append((len(steps) * env.action_frames + env.action_frames, reward, done))
    return steps


def test_ac6_the_least_is_worked_out_once_at_the_first_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    game = connected(goes_quiet(None))
    asked: list[int | None] = []
    real = control

    def spy(adapter: EmulatorAdapter, sign: object, **options: int) -> Control | None:
        asked.append(options.get("alive_least"))
        return real(adapter, sign, **options)  # type: ignore[arg-type]

    monkeypatch.setattr(learning_module, "control", spy)
    env = GameEnvironment(game, notebook(), start=game.save_state(), episode_frames=1200)
    for _ in range(3):
        assert attempt(env)[-1] == (1200, 0.0, True)
    # once without a least (the first start), then every check with the least it gave
    per_attempt = 1200 // PLAY_CHECK
    assert asked == [None] + [ALIVE_AT_START // 4] * (3 * per_attempt)
    assert env.ended_games == 0


def test_ac6_a_screen_that_steers_but_isnt_alive_ends_the_attempt_at_the_fourth_check() -> None:
    assert LOST_CHECKS == 4
    # alive until frame 500 of each attempt, then steering only
    game = connected(goes_quiet(500))
    env = GameEnvironment(game, notebook(), start=game.save_state(), episode_frames=3000)
    steps = attempt(env)
    # in control at the check at 300; away at 600, 900, 1200 and 1500: ended there
    assert steps[-1] == (1500, LIVES_PENALTY, True)
    assert [r for _, r, _ in steps].count(LIVES_PENALTY) == 1
    assert env.ended_games == 1
    # the same game, nothing alive at the start: the least is 0, and it runs its whole length
    game = connected(goes_quiet(0))
    env = GameEnvironment(game, notebook(), start=game.save_state(), episode_frames=3000)
    steps = attempt(env)
    assert steps[-1] == (3000, 0.0, True)
    assert env.ended_games == 0


def test_ac6_the_cheat_is_off_before_the_first_look_as_before_each_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    game = connected(goes_quiet(500))
    book = notebook()
    engine = CheatEngine(game)
    cheat = infinite_lives(book)
    assert cheat is not None
    on: list[tuple[bool, int | None]] = []
    real = control

    def spy(adapter: EmulatorAdapter, sign: object, **options: int) -> Control | None:
        on.append((engine.any_on, options.get("alive_least")))
        return real(adapter, sign, **options)  # type: ignore[arg-type]

    monkeypatch.setattr(learning_module, "control", spy)
    env = GameEnvironment(
        game, book, start=game.save_state(), cheat=cheat, engine=engine, episode_frames=3000
    )
    # the sign is seen only from the second attempt on: the first look comes after the cheat
    # was on through a whole attempt
    sign, env.sign = env.sign, ()
    assert attempt(env)[-1] == (3000, 0.0, True)
    assert on == []
    env.sign = sign
    steps = attempt(env)
    assert steps[-1] == (1500, LIVES_PENALTY, True)
    assert on == [(False, None)] + [(False, 2)] * 5
    assert not engine.any_on


# --- AC 7: the log and the module texts ------------------------------------------------------


def test_ac7_practice_says_the_least_at_the_first_start(caplog: pytest.LogCaptureFixture) -> None:
    game = connected(goes_quiet(None))
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer.player.learning")
    practise(
        game,
        CheatEngine(game),
        notebook(),
        start=game.save_state(),
        frames=1800,
        episode_frames=600,
    )
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Practice: ")]
    # Updated on purpose by T-748d6: the first line is new (what practice's penalty goes by, at
    # the first start); the two after it are as they were.
    assert lines == [
        "Practice: no proven setback value; lives and health as named: lives RAM 0x000F, health "
        "not named",
        "Practice: at the start 8 byte(s) change while nothing is held; in control needs 2 or more",
        "Practice: 0 of 3 attempt(s) ended because the game was no longer in play "
        "(control away at 4 checks in a row)",
    ]


def test_ac7_no_least_line_without_a_sign(caplog: pytest.LogCaptureFixture) -> None:
    game = connected(goes_quiet(None))
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer.player.learning")
    practise(
        game,
        CheatEngine(game),
        notebook(sign=(("BUS", 0, "Right", "Left"),)),  # an area the emulator doesn't offer
        start=game.save_state(),
        frames=600,
        episode_frames=600,
    )
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Practice: at")]
    assert lines == []


def test_ac7_the_module_texts_say_the_rule() -> None:
    text = " ".join((playing.__doc__ or "").split())
    assert "the gap between the two holds, as T-748b" in text
    assert "A character that can go only one way (against a wall) is still steered" in text
    assert '"Alive" is how many bytes of those areas change while nothing is held' in text
    assert "a quarter of alive at the start of play" in text
    assert "Every ``control`` it asks is handed the same ``alive_least``" in text
    text = " ".join((learning_module.__doc__ or "").split())
    assert "two opposed buttons of the sign, each held, push some byte" in text
    assert "change while nothing is held from the same moment (alive)" in text
    assert "at least a quarter (``ALIVE_SHARE``) of what they were at the start of play" in text
    assert "worked out once, at the first start of the practice" in text
    assert "scrolls a picture while nothing goes on by itself, is not in control" in text
    text = " ".join((control.__doc__ or "").split())
    assert "First nothing is held for ``frames`` frames" in text
    assert "(the hold of nothing is used for this only)" in text
    assert "``alive``: the bytes of those areas" in text
    assert BACK_CHECK == 300
