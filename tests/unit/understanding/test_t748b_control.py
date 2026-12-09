"""T-748b: "in control", whether the pad steers something steadily at a moment (plan change 1:
AC 1 to 3), and practice counting the game as lost only when control stays away at
``LOST_CHECKS`` checks in a row (AC 4, 5). Every game here is scripted in the test, or is the
practice game reached through its adapter; nothing in it is any real game's."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping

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
    Confidence,
    Control,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    PlayStart,
    Role,
    control,
    in_play,
)
from ai_goblin_gamer.understanding.controls import Press
from ai_goblin_gamer.understanding.playing import PLAY_FRAMES, usable_sign
from ai_goblin_gamer.understanding.starting import MIN_MOVES, StartPress, reach_play
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "0748b001")
LEFT, RIGHT, UP, DOWN = Button("Left"), Button("Right"), Button("Up"), Button("Down")
SIZE = 16
LIVES = 15  # a lives value that never falls
PLACES = 5  # RAM 0 to 4: the sign's places
ELSEWHERE = 8  # a byte of RAM that is not in the sign
SIGN = tuple(("RAM", k, "Right", "Left") for k in range(PLACES))

# How a byte behaves at a frame (anything not named stays still):
STEER = "steer"  # raised one a frame by its raising button, lowered one by its lowering one
RAISE = "raise"  # raised one a frame by its raising button; its lowering one does nothing
PRESS = "press"  # moved once per press: one up when Right is newly pressed, one down for Left
SLOW3 = "slow3"  # a slow repeat: moved each way at the 1st, 8th and 15th frame of a hold
SLOW4 = "slow4"  # at the 1st, 7th, 13th and 19th frame of a hold
DRIFT = "drift"  # up one a frame by itself, whatever is held
PAD = "pad"  # the pad's own state: 1 while Right is held, 2 while Left is, else 0
Script = Callable[[int], Mapping[int, str]]
PERIOD = {SLOW3: 7, SLOW4: 6}


def sign_bytes(how: str) -> Script:
    """The sign's five places all behave as ``how``, at every frame."""
    return lambda _frame: dict.fromkeys(range(PLACES), how)


class Steer(EmulatorAdapter):
    """RAM of 16 bytes (the sign's places, RAM 0 to 4, from 100) and WORK of 8. At each frame
    ``script(frame)`` says how each RAM byte behaves (see the kinds above); with ``mixed`` RAM 3
    and 4 are steered by Up and Down instead of Right and Left, and WORK 0 by Right and Left
    too. An area BUS (not offered: left out) for a sign elsewhere. ``fail_after``: advancing a
    frame fails after that many frames from now."""

    def __init__(self, script: Script | None = None, *, mixed: bool = False) -> None:
        super().__init__()
        self.ram = bytearray(SIZE)
        self.ram[0:PLACES] = bytes([100] * PLACES)
        self.ram[ELSEWHERE] = 100
        self.ram[LIVES] = 3
        self.work = bytearray(8)
        self.frame = 0
        self.script: Script = script or sign_bytes(STEER)
        self.mixed = mixed
        self.held: frozenset[Button] = frozenset()
        self.was: frozenset[Button] = frozenset()  # held at the frame before
        self.hold_frames = 0  # frames since the buttons were last set
        self.states: dict[str, tuple[bytes, bytes, int]] = {}
        self.made = 0
        self.holds: list[tuple[str, ...]] = []  # every non-empty set of buttons set, in order
        self.reads: list[str] = []  # every area read, in order
        self.fail_after: int | None = None

    def _do_connect(self) -> Capabilities:
        regions = (MemoryRegion("RAM", SIZE, True), MemoryRegion("WORK", 8, True))
        return Capabilities(frozenset(Capability), regions, (LEFT, RIGHT, UP, DOWN))

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _buttons(self, place: int) -> tuple[Button, Button]:
        return (UP, DOWN) if self.mixed and place in (3, 4) else (RIGHT, LEFT)

    def _change(  # noqa: PLR0911 - one return for each kind of byte
        self, how: str, value: int, up: Button, down: Button
    ) -> int:
        way = (up in self.held) - (down in self.held)
        if how == STEER:
            return value + way
        if how == RAISE:
            return value + (up in self.held)
        if how == PRESS:
            return value + (up in self.held - self.was) - (down in self.held - self.was)
        if how in PERIOD:
            return value + (way if self.hold_frames % PERIOD[how] == 1 else 0)
        if how == DRIFT:
            return value + 1
        if how == PAD:
            return 1 if up in self.held else 2 if down in self.held else 0
        return value

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            if self.fail_after is not None:
                if self.fail_after == 0:
                    raise RuntimeError("the game stopped answering")
                self.fail_after -= 1
            self.frame += 1
            self.hold_frames += 1
            for place, how in self.script(self.frame).items():
                up, down = self._buttons(place)
                self.ram[place] = self._change(how, self.ram[place], up, down) % 256
            if self.mixed:
                self.work[0] = self._change(STEER, self.work[0], RIGHT, LEFT) % 256
            self.was = self.held

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        self.reads.append(region)
        data = self.ram if region == "RAM" else self.work
        return bytes(data[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.ram[address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes(3))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed
        self.hold_frames = 0
        if pressed:
            self.holds.append(tuple(sorted(b.name for b in pressed)))

    def _do_save_state(self) -> StateHandle:
        self.made += 1
        handle = StateHandle(f"s{self.made}")
        self.states[handle.id] = (bytes(self.ram), bytes(self.work), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, work, self.frame = self.states[handle.id]
        self.ram[:] = ram
        self.work[:] = work
        self.was = frozenset()

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]


def connected(script: Script | None = None, *, mixed: bool = False) -> Steer:
    game = Steer(script, mixed=mixed)
    game.connect()
    return game


def moment(game: Steer) -> tuple[bytes, bytes, int, frozenset[Button], int]:
    return bytes(game.ram), bytes(game.work), game.frame, game.held, len(game.states)


# --- AC 1: whether the pad steers something steadily ------------------------------------------


# Updated on purpose by T-748b2: ``Control`` has ``alive`` (the bytes that change while nothing
# is held), given here as 0; the checks are T-748b's. The old lines read ``Control(20, 20)``,
# ``Control(4, 20)`` and so on, and ``Control(*bad)``.
def test_ac1_controls_checks() -> None:
    assert MIN_MOVES == 4
    assert Control(20, 20, 0).held
    assert Control(4, 20, 0).held
    assert not Control(3, 20, 0).held
    assert not Control(0, 20, 0).held
    assert Control(2, 2, 0).held  # fewer frames than MIN_MOVES: every frame
    assert not Control(1, 2, 0).held
    assert Control(1, 1, 0).held
    assert not Control(0, 1, 0).held
    for bad in ((-1, 20), (21, 20), (0, 0), (1, 0), (True, 20), (1, True), (1.0, 20), ("1", 20)):
        with pytest.raises(InvalidValueError):
            Control(*(*bad, 0))


# Updated on purpose by T-748b2 (a byte counts only when one button pushes it up and the other
# down, each against holding nothing; ``Control`` has ``alive``). Two rows changed; the old ones:
#         (RAISE, PLAY_FRAMES, True),  # only the raising button moves it, every frame
#         (PAD, 1, False),  # the pad's own state: a fixed difference from the first frame
# and the old line ``assert found == Control(moves, PLAY_FRAMES)``. The pad's state here is 1
# under Right and 2 under Left: both raise it against nothing, neither lowers it. A pad byte one
# button raises and the other lowers is T-748b2's own test (moves 1).
@pytest.mark.parametrize(
    ("how", "moves", "held"),
    [
        (STEER, PLAY_FRAMES, True),  # both opposed buttons move it, one step a frame each way
        (RAISE, 0, False),  # only the raising button moves it: Left leaves it as nothing does
        (PRESS, 1, False),  # a choice: once per press
        (SLOW3, 3, False),  # a slow repeat, three times in 20 frames
        (SLOW4, 4, True),  # and four times
        (DRIFT, 0, False),  # the game playing itself: the same under both holds
        (PAD, 0, False),  # the pad's own state, 1 and 2: both buttons raise it
        (None, 0, False),  # nothing moves
    ],
)
def test_ac1_how_steadily_a_pair_pushes_a_byte_apart(
    how: str | None, moves: int, held: bool
) -> None:
    game = connected(sign_bytes(how) if how else (lambda _f: {}))
    game.advance_frames(30)
    before = moment(game)
    found = control(game, SIGN)
    alive = PLACES if how == DRIFT else 0  # the five drifting places change with nothing held
    assert found == Control(moves, PLAY_FRAMES, alive)
    assert found.held is held
    assert moment(game) == before  # the same frame and memory, no button held, state let go
    assert game.held == frozenset()
    assert len(game.write_log) == 0


def test_ac1_a_byte_not_in_the_sign_steered_steadily_is_control() -> None:
    """Another scene: none of the sign's own bytes answers, but a byte of its area that the sign
    doesn't name is pushed apart by the pair every frame."""
    game = connected(lambda _f: {ELSEWHERE: STEER})
    assert [in_play(game, (place,)) for place in SIGN] == [False] * PLACES
    found = control(game, SIGN)
    # T-748b2: was ``Control(PLAY_FRAMES, PLAY_FRAMES)`` (``Control`` has ``alive``)
    assert found == Control(PLAY_FRAMES, PLAY_FRAMES, 0)
    assert found.held


# Updated on purpose by T-748b2: a byte only one button moves counts no more, so the first case
# is a byte both buttons move, wrapping under Right. The old first case:
#     game = connected(lambda _f: {0: RAISE})
#     game.ram[0] = 250  # under Right: 251 ... 255, 0, 1 ...; under Left it stays
#     assert control(game, SIGN[:1]) == Control(PLAY_FRAMES, PLAY_FRAMES)
# and the second's line read ``== Control(PLAY_FRAMES, PLAY_FRAMES)``.
def test_ac1_a_byte_that_wraps_255_to_0_is_counted_through_the_wrap() -> None:
    game = connected(lambda _f: {0: STEER})
    game.ram[0] = 250  # under Right: 251 ... 255, 0, 1 ...; under Left 249, 248 ...
    assert control(game, SIGN[:1]) == Control(PLAY_FRAMES, PLAY_FRAMES, 0)
    game = connected(lambda _f: {0: STEER})
    game.ram[0] = 255  # under Right 0, 1, 2 ...; under Left 254, 253 ...
    assert control(game, SIGN[:1]) == Control(PLAY_FRAMES, PLAY_FRAMES, 0)


def test_ac1_an_empty_sign_or_one_wholly_in_areas_left_out_is_none() -> None:
    game = connected()
    before = moment(game)
    assert control(game, ()) is None
    assert control(game, (("BUS", 0, "Right", "Left"), ("BUS", 1, "Right", "Left"))) is None
    assert moment(game) == before
    assert game.made == 0  # nothing saved, nothing played
    assert game.reads == []
    # Places in an area left out are left aside; the others are asked.
    # T-748b2: was ``== Control(20, 20)`` (``Control`` has ``alive``)
    assert control(game, (("BUS", 0, "Right", "Left"), *SIGN)) == Control(20, 20, 0)
    assert set(game.reads) == {"RAM"}


def test_ac1_a_hold_that_fails_part_way_puts_the_game_back_and_raises() -> None:
    game = connected()
    game.advance_frames(10)
    before = moment(game)
    game.fail_after = PLAY_FRAMES + 5  # the second hold fails part-way
    with pytest.raises(AdapterError):
        control(game, SIGN)
    game.fail_after = None
    assert moment(game) == before
    assert game.held == frozenset()
    assert game.states == {}  # the save state let go
    assert len(game.write_log) == 0


# --- AC 2: each button held once, each area read once a frame; frames checked ------------------


# Updated on purpose by T-748b2: a hold of nothing comes first (its frames read too; ``holds``
# lists only the sets of buttons held, so it doesn't show there), and ``Control`` has ``alive``.
# The old lines: ``== Control(PLAY_FRAMES, PLAY_FRAMES)`` (twice), ``game.reads == ["RAM"] * (2 *
# PLAY_FRAMES)`` and ``game.reads == ["RAM", "WORK"] * (4 * PLAY_FRAMES)``.
def test_ac2_each_button_held_once_and_each_area_read_once_a_frame() -> None:
    game = connected()
    assert control(game, SIGN) == Control(PLAY_FRAMES, PLAY_FRAMES, 0)
    assert game.holds == [("Right",), ("Left",)]  # five places, two holds
    assert game.reads == ["RAM"] * (3 * PLAY_FRAMES)
    # Places in two areas naming four buttons, some sharing them: each button held once, in
    # the order the places first name them (raising before lowering); each area read once a
    # frame of each hold.
    game = connected(sign_bytes(STEER), mixed=True)
    sign = (
        ("RAM", 0, "Right", "Left"),
        ("WORK", 0, "Right", "Left"),
        ("RAM", 3, "Up", "Down"),
        ("RAM", 1, "Left", "Right"),  # the same pair the other way round
        ("RAM", 4, "Up", "Down"),
        ("WORK", 1, "Down", "Up"),
    )
    assert control(game, sign) == Control(PLAY_FRAMES, PLAY_FRAMES, 0)
    assert game.holds == [("Right",), ("Left",), ("Up",), ("Down",)]
    assert game.reads == ["RAM", "WORK"] * (5 * PLAY_FRAMES)


def test_ac2_each_pair_is_asked_whichever_raises() -> None:
    """Only Up and Down push RAM 3 apart; the pair is named with Down raising."""
    game = connected(lambda _f: {3: STEER}, mixed=True)
    # T-748b2: were ``Control(0, PLAY_FRAMES)`` and ``Control(PLAY_FRAMES, PLAY_FRAMES)``
    assert control(game, (("RAM", 0, "Right", "Left"),)) == Control(0, PLAY_FRAMES, 0)
    assert control(game, (("RAM", 3, "Down", "Up"),)) == Control(PLAY_FRAMES, PLAY_FRAMES, 0)


@pytest.mark.parametrize("frames", [1, 3, PLAY_FRAMES, 40])
def test_ac2_each_hold_lasts_the_frames_asked(frames: int) -> None:
    game = connected()
    advanced: list[int] = []
    real = game._do_advance_frames

    def counting(count: int) -> None:
        advanced.append(count)
        real(count)

    game._do_advance_frames = counting  # type: ignore[method-assign]
    # T-748b2: were ``== Control(frames, frames)`` and ``== 2 * frames`` (a hold of nothing first)
    assert control(game, SIGN, frames=frames) == Control(frames, frames, 0)
    assert sum(advanced) == 3 * frames


@pytest.mark.parametrize("frames", [0, -1, True, 1.5, "20", None])
def test_ac2_frames_is_checked(frames: object) -> None:
    game = connected()
    with pytest.raises(InvalidValueError):
        control(game, SIGN, frames=frames)  # type: ignore[arg-type]
    assert game.made == 0


# --- AC 3: the practice game, in control at the lab's own way in -------------------------------


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5, 6, 7, 13, 99])
def test_ac3_the_practice_game_is_in_control_at_the_way_in(seed: int) -> None:
    adapter = PracticeAdapter(seed)
    adapter.connect()
    adapter.power_on()
    way = reach_play(adapter)
    assert way.shows_play
    sign = usable_sign(adapter, way.opposed)
    found = control(adapter, sign)
    assert found is not None
    assert found.held
    assert in_play(adapter, sign) is True
    assert len(adapter.write_log) == 0


# --- AC 4: practice, lost only when control stays away ------------------------------------------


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


def away_at(checks: set[int], how: str | None = None) -> Script:
    """In control except around the given checks (as attempt frames: the game starts each
    attempt at frame 0), where the sign's places behave as ``how`` (None: they stay still)."""

    def script(frame: int) -> Mapping[int, str]:
        for check in checks:
            if check - 50 < frame <= check + 50:
                return sign_bytes(how)(frame) if how else {}
        return sign_bytes(STEER)(frame)

    return script


def attempt(env: GameEnvironment) -> list[tuple[int, float, bool]]:
    """One attempt from the start, nothing held: (frame of the attempt, reward, done) after each
    step, until it ends."""
    env.reset()
    steps: list[tuple[int, float, bool]] = []
    while not steps or not steps[-1][2]:
        _, reward, done = env.step(0)
        steps.append((len(steps) * env.action_frames + env.action_frames, reward, done))
    return steps


def checks(k: int) -> set[int]:
    return {PLAY_CHECK * n for n in range(1, k + 1)}


@pytest.mark.parametrize("away", [1, 2, 3])
def test_ac4_control_away_at_fewer_than_four_checks_and_back_the_attempt_goes_on(
    away: int,
) -> None:
    assert LOST_CHECKS == 4
    game = connected(away_at({PLAY_CHECK * (n + 2) for n in range(away)}))
    env = GameEnvironment(game, notebook(), start=game.save_state(), episode_frames=3000)
    steps = attempt(env)
    assert steps[-1][0] == 3000  # ran its whole length
    assert all(reward == 0.0 for _, reward, _ in steps)
    assert env.ended_games == 0
    assert len(game.write_log) == 0


def test_ac4_the_count_goes_back_to_0_when_control_comes_back() -> None:
    """Away at three checks, back at one, away at three again: never four in a row."""
    game = connected(away_at({600, 900, 1200, 1800, 2100, 2400}))
    env = GameEnvironment(game, notebook(), start=game.save_state(), episode_frames=3000)
    steps = attempt(env)
    assert steps[-1] == (3000, 0.0, True)
    assert env.ended_games == 0
    # Away at the check between them too: seven in a row, ended at the fourth (1500).
    game.script = away_at({600, 900, 1200, 1500, 1800, 2100, 2400})
    steps = attempt(env)
    assert steps[-1] == (1500, LIVES_PENALTY, True)
    assert env.ended_games == 1


@pytest.mark.parametrize("how", [None, PRESS, SLOW3])
def test_ac4_control_away_at_four_checks_in_a_row_ends_the_attempt_at_the_fourth(
    how: str | None,
) -> None:
    game = connected(away_at({600, 900, 1200, 1500}, how))
    env = GameEnvironment(game, notebook(), start=game.save_state())
    steps = attempt(env)
    assert steps[-1] == (1500, LIVES_PENALTY, True)
    assert [r for _, r, _ in steps].count(LIVES_PENALTY) == 1  # the penalty once
    assert all(reward == 0.0 and not done for _, reward, done in steps[:-1])
    assert env.ended_games == 1
    assert env.attempts == [LIVES_PENALTY]


def test_ac4_a_screen_where_a_byte_moves_once_per_press_ends_at_the_fourth_check() -> None:
    """Plan change 1's AC 4 case: a byte moves once per press and nothing moves steadily."""
    game = connected(sign_bytes(PRESS))
    # in_play says True there: main's rule (the first check where nothing answers) never
    # ends it.
    assert in_play(game, SIGN) is True
    assert control(game, SIGN) == Control(1, PLAY_FRAMES, 0)  # T-748b2: was Control(1, PLAY_FRAMES)
    env = GameEnvironment(game, notebook(), start=game.save_state())
    steps = attempt(env)
    assert steps[-1] == (LOST_CHECKS * PLAY_CHECK, LIVES_PENALTY, True)
    assert env.ended_games == 1
    assert in_play(game, SIGN) is True


def test_ac4_the_count_starts_again_at_each_attempt() -> None:
    game = connected(away_at({900, 1200}))
    env = GameEnvironment(game, notebook(), start=game.save_state(), episode_frames=1200)
    first = attempt(env)  # away at its last two checks: ends by its length
    assert first[-1] == (1200, 0.0, True)
    game.script = away_at({300, 600})  # away at the next attempt's first two checks
    second = attempt(env)
    assert second[-1] == (1200, 0.0, True)
    assert env.ended_games == 0
    assert env.attempts == [0.0, 0.0]


def test_ac4_with_a_cheat_on_it_is_switched_off_before_each_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    game = connected(lambda _f: {})  # control away at every check
    book = notebook()
    engine = CheatEngine(game)
    cheat = infinite_lives(book)
    assert cheat is not None
    on_at_check: list[bool] = []
    real = control

    # Updated on purpose by T-748b2: ``control`` gets the least alive as a keyword, and is asked
    # once more at the first start (the cheat off there too). The old lines were
    # ``def spy(adapter: EmulatorAdapter, sign: object) -> Control | None:``,
    # ``return real(adapter, sign)`` and ``assert on_at_check == [False] * LOST_CHECKS``.
    def spy(adapter: EmulatorAdapter, sign: object, **options: int) -> Control | None:
        on_at_check.append(engine.any_on)
        return real(adapter, sign, **options)  # type: ignore[arg-type]

    monkeypatch.setattr(learning_module, "control", spy)
    env = GameEnvironment(
        game, book, start=game.save_state(), cheat=cheat, engine=engine, episode_frames=3000
    )
    steps = attempt(env)
    assert steps[-1] == (LOST_CHECKS * PLAY_CHECK, LIVES_PENALTY, True)
    assert on_at_check == [False] * (1 + LOST_CHECKS)
    assert not engine.any_on
    assert env.ended_games == 1


# --- AC 5: the log line ----------------------------------------------------------------------


def test_ac5_practice_says_how_many_attempts_ended_out_of_play(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Away from the attempt's 600th frame for good: every attempt that gets to 1500 ends there.
    game = connected(lambda f: sign_bytes(STEER)(f) if f <= 550 else {})
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer.player.learning")
    practice = practise(
        game,
        CheatEngine(game),
        notebook(),
        start=game.save_state(),
        frames=7500,
        episode_frames=3000,
    )
    assert len(practice.attempts) == 5
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Practice: ")]
    # T-748b2: the first line is new (the least alive, worked out at the first start)
    assert lines == [
        "Practice: at the start 0 byte(s) change while nothing is held; in control needs 0 or more",
        "Practice: 5 of 5 attempt(s) ended because the game was no longer in play "
        "(control away at 4 checks in a row)",
    ]


def test_ac5_the_log_line_counts_only_the_attempts_that_ended_out_of_play(
    caplog: pytest.LogCaptureFixture,
) -> None:
    game = connected()  # always in control: attempts end by their length
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer.player.learning")
    practice = practise(
        game,
        CheatEngine(game),
        notebook(),
        start=game.save_state(),
        frames=3000,
        episode_frames=1000,
    )
    assert len(practice.attempts) == 3
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Practice: ")]
    # T-748b2: the first line is new (the least alive, worked out at the first start)
    assert lines == [
        "Practice: at the start 0 byte(s) change while nothing is held; in control needs 0 or more",
        "Practice: 0 of 3 attempt(s) ended because the game was no longer in play "
        "(control away at 4 checks in a row)",
    ]
