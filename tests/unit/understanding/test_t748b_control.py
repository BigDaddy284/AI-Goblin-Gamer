"""T-748b: "in control", how much of the sign of play answers (AC 1 to 3), and practice counting
the game as lost only when control stays away at ``LOST_CHECKS`` checks in a row (AC 4, 5).
Every game here is scripted in the test; nothing in it is any real game's."""

from __future__ import annotations

import logging
from collections.abc import Callable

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
    CONTROL_SHARE,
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
from ai_goblin_gamer.understanding.playing import PLAY_FRAMES
from ai_goblin_gamer.understanding.starting import StartPress

GAME = GameId("TEST", "crc32", "0748b001")
LEFT, RIGHT, UP, DOWN = Button("Left"), Button("Right"), Button("Up"), Button("Down")
LIVES = 15  # a lives value that never falls
PLACES = 5  # RAM 0 to 4: the sign's places
SIGN = tuple(("RAM", k, "Right", "Left") for k in range(PLACES))

# How a place behaves at a frame: steered by its buttons, still, moved by the game itself (up
# one a frame, or up and down by turns)
STEER, STILL, DRIFT, SWAY = "steer", "still", "drift", "sway"
Script = Callable[[int], tuple[str, ...]]


def steering(count: int) -> Script:
    """The first ``count`` places steer, the rest stay still, at every frame."""
    return lambda _frame: (STEER,) * count + (STILL,) * (PLACES - count)


class Steer(EmulatorAdapter):
    """Five places RAM 0 to 4 (from 100). At each frame ``script(frame)`` says how each behaves:
    STEER, raised by its raising button (Right, or Up for RAM 3 and 4 when ``mixed``) and lowered
    by its lowering one (Left, or Down); STILL, nothing moves it; DRIFT, it goes up one a frame
    by itself, whatever is held; SWAY, it goes up two frames and down two frames by itself,
    whatever is held. An area BUS (not offered: left out) for a sign elsewhere.
    ``fail_after``: advancing a frame fails after that many frames from now."""

    def __init__(self, script: Script | None = None, *, mixed: bool = False) -> None:
        super().__init__()
        self.ram = bytearray(16)
        self.ram[0:PLACES] = bytes([100] * PLACES)
        self.ram[LIVES] = 3
        self.frame = 0
        self.script: Script = script or steering(PLACES)
        self.mixed = mixed
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0
        self.holds: list[tuple[str, ...]] = []  # every non-empty set of buttons set, in order
        self.fail_after: int | None = None

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            frozenset(Capability), (MemoryRegion("RAM", 16, True),), (LEFT, RIGHT, UP, DOWN)
        )

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _buttons(self, place: int) -> tuple[Button, Button]:
        return (UP, DOWN) if self.mixed and place >= 3 else (RIGHT, LEFT)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            if self.fail_after is not None:
                if self.fail_after == 0:
                    raise RuntimeError("the game stopped answering")
                self.fail_after -= 1
            self.frame += 1
            for place, how in enumerate(self.script(self.frame)):
                up, down = self._buttons(place)
                if how == STEER:
                    step = (up in self.held) - (down in self.held)
                elif how == DRIFT:
                    step = 1
                elif how == SWAY:
                    step = 1 if self.frame // 2 % 2 else -1
                else:
                    step = 0
                self.ram[place] = (self.ram[place] + step) % 256

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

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
        if pressed:
            self.holds.append(tuple(sorted(b.name for b in pressed)))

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


def connected(script: Script | None = None, *, mixed: bool = False) -> Steer:
    game = Steer(script, mixed=mixed)
    game.connect()
    return game


def moment(game: Steer) -> tuple[bytes, int, frozenset[Button], int]:
    return bytes(game.ram), game.frame, game.held, len(game.states)


# --- AC 1: how much of the sign answers --------------------------------------------------------


def test_ac1_control_is_a_whole_number_of_answering_places_of_at_least_one() -> None:
    assert CONTROL_SHARE == (4, 5)
    assert Control(5, 5).held
    assert Control(4, 5).held
    assert not Control(3, 5).held
    assert not Control(0, 5).held
    assert Control(1, 1).held
    assert not Control(0, 1).held
    assert Control(8, 10).held
    assert not Control(7, 10).held
    for bad in ((-1, 5), (6, 5), (0, 0), (1, 0), (True, 5), (1, True), (1.0, 5), ("1", 5)):
        with pytest.raises(InvalidValueError):
            Control(*bad)


@pytest.mark.parametrize(
    ("count", "held"), [(5, True), (4, True), (3, False), (2, False), (1, False), (0, False)]
)
def test_ac1_control_counts_the_places_that_answer(count: int, held: bool) -> None:
    game = connected(steering(count))
    game.advance_frames(30)
    before = moment(game)
    found = control(game, SIGN)
    assert found == Control(count, PLACES)
    assert found.held is held
    assert moment(game) == before  # the same frame and memory, no button held, state let go
    assert game.held == frozenset()
    assert len(game.write_log) == 0


def test_ac1_an_empty_sign_or_one_wholly_in_areas_left_out_is_none() -> None:
    game = connected()
    before = moment(game)
    assert control(game, ()) is None
    assert control(game, (("BUS", 0, "Right", "Left"), ("BUS", 1, "Right", "Left"))) is None
    assert moment(game) == before
    assert game.made == 0  # nothing saved, nothing played
    # Places in an area left out are not counted among the sign's places.
    mixed = (("BUS", 0, "Right", "Left"), *SIGN)
    assert control(game, mixed) == Control(PLACES, PLACES)


@pytest.mark.parametrize(("count", "held"), [(2, True), (1, False), (0, False)])
def test_ac1_a_sign_of_two_places_is_held_only_with_both(count: int, held: bool) -> None:
    game = connected(lambda _f: (STEER,) * count + (STILL,) * (PLACES - count))
    found = control(game, SIGN[:2])
    assert found == Control(min(count, 2), 2)
    assert found.held is held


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


# --- AC 2: each button held once; frames checked -----------------------------------------------


def test_ac2_each_different_button_is_held_once_however_many_places_name_it() -> None:
    game = connected()
    assert control(game, SIGN) == Control(PLACES, PLACES)
    assert game.holds == [("Right",), ("Left",)]  # five places, two holds
    # A sign whose places name four buttons, some places sharing one: each held once, in the
    # order the places first need them.
    game = connected(mixed=True)
    sign = (
        ("RAM", 0, "Right", "Left"),
        ("RAM", 1, "Right", "Left"),
        ("RAM", 2, "Right", "Left"),
        ("RAM", 3, "Up", "Down"),
        ("RAM", 4, "Up", "Down"),
        # Right raises RAM 1 above where Down, which does nothing to it, leaves it: it answers.
        ("RAM", 1, "Right", "Down"),
    )
    assert control(game, sign) == Control(6, 6)
    assert game.holds == [("Right",), ("Left",), ("Up",), ("Down",)]


@pytest.mark.parametrize("frames", [1, 3, PLAY_FRAMES])
def test_ac2_each_hold_lasts_the_frames_asked(frames: int) -> None:
    game = connected()
    advanced: list[int] = []
    real = game._do_advance_frames

    def counting(count: int) -> None:
        advanced.append(count)
        real(count)

    game._do_advance_frames = counting  # type: ignore[method-assign]
    assert control(game, SIGN, frames=frames) == Control(PLACES, PLACES)
    assert sum(advanced) == 2 * frames


@pytest.mark.parametrize("frames", [0, -1, True, 1.5, "20", None])
def test_ac2_frames_is_checked(frames: object) -> None:
    game = connected()
    with pytest.raises(InvalidValueError):
        control(game, SIGN, frames=frames)  # type: ignore[arg-type]
    assert game.made == 0


# --- AC 3: control and in_play agree -----------------------------------------------------------


def changing(frame: int) -> tuple[str, ...]:
    """A game whose places change behaviour as it goes: at each stretch a different mix of
    steered, still and self-moving places."""
    stretch = frame // 100
    return (
        (STEER, STEER, STEER, STEER, STEER),
        (STEER, DRIFT, STILL, STEER, SWAY),  # two places move by themselves under both holds
        (STILL, STILL, STILL, STILL, STILL),
        (DRIFT, SWAY, DRIFT, SWAY, DRIFT),
        (STEER, STILL, STILL, STILL, STILL),
        (STEER, STEER, STEER, STEER, STILL),
    )[stretch % 6]


def test_ac3_control_agrees_with_in_play_place_by_place() -> None:
    game = connected(changing)
    counts = []
    for at in range(50, 600, 100):
        game.advance_frames(at - game.frame)
        found = control(game, SIGN)
        assert found is not None
        alone = [in_play(game, (place,)) for place in SIGN]
        assert found.answering == alone.count(True)
        assert (found.answering > 0) is in_play(game, SIGN)
        counts.append(found.answering)
    assert counts == [5, 2, 0, 0, 1, 4]


@pytest.mark.parametrize("how", [DRIFT, SWAY])
def test_ac3_a_place_the_game_moves_by_itself_does_not_answer(how: str) -> None:
    """Under both holds the game moves it the same way: no frame has it higher under the raising
    hold. (Swaying, it moves up and down under each hold, as a steered place would.)"""
    game = connected(lambda _f: (how,) * PLACES)
    game.advance_frames(7)
    assert control(game, SIGN) == Control(0, PLACES)
    assert in_play(game, SIGN) is False
    # Beside steered places: only those answer.
    game = connected(lambda _f: (STEER, how, STEER, how, STEER))
    assert control(game, SIGN) == Control(3, PLACES)


def test_ac3_a_place_that_wraps_around_255_to_0_answers() -> None:
    game = connected(steering(PLACES))
    game.ram[0] = 255
    game.ram[1] = 0
    found = control(game, SIGN)
    assert found == Control(PLACES, PLACES)
    assert [in_play(game, (place,)) for place in SIGN[:2]] == [True, True]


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


def away_at(checks: set[int], answering: int = 0) -> Script:
    """In control except around the given checks (as attempt frames: the game starts each
    attempt at frame 0), where only ``answering`` places steer."""

    def script(frame: int) -> tuple[str, ...]:
        for check in checks:
            if check - 50 < frame <= check + 50:
                return steering(answering)(frame)
        return steering(PLACES)(frame)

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


@pytest.mark.parametrize("answering", [0, 3])
def test_ac4_control_away_at_four_checks_in_a_row_ends_the_attempt_at_the_fourth(
    answering: int,
) -> None:
    game = connected(away_at({600, 900, 1200, 1500}, answering))
    env = GameEnvironment(game, notebook(), start=game.save_state())
    steps = attempt(env)
    assert steps[-1] == (1500, LIVES_PENALTY, True)
    assert [r for _, r, _ in steps].count(LIVES_PENALTY) == 1  # the penalty once
    assert all(reward == 0.0 and not done for _, reward, done in steps[:-1])
    assert env.ended_games == 1
    assert env.attempts == [LIVES_PENALTY]


def test_ac4_a_screen_where_three_of_five_answer_for_good_ends_at_the_fourth_check() -> None:
    game = connected(steering(3))
    # in_play says True there: main's rule (the first check where nothing answers) never
    # ends it.
    assert in_play(game, SIGN) is True
    assert control(game, SIGN) == Control(3, PLACES)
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
    game = connected(steering(0))  # control away at every check
    book = notebook()
    engine = CheatEngine(game)
    cheat = infinite_lives(book)
    assert cheat is not None
    on_at_check: list[bool] = []
    real = control

    def spy(adapter: EmulatorAdapter, sign: object) -> Control | None:
        on_at_check.append(engine.any_on)
        return real(adapter, sign)  # type: ignore[arg-type]

    monkeypatch.setattr(learning_module, "control", spy)
    env = GameEnvironment(
        game, book, start=game.save_state(), cheat=cheat, engine=engine, episode_frames=3000
    )
    steps = attempt(env)
    assert steps[-1] == (LOST_CHECKS * PLAY_CHECK, LIVES_PENALTY, True)
    assert on_at_check == [False] * LOST_CHECKS
    assert not engine.any_on
    assert env.ended_games == 1


# --- AC 5: the log line ----------------------------------------------------------------------


def test_ac5_practice_says_how_many_attempts_ended_out_of_play(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Away from the attempt's 600th frame for good: every attempt that gets to 1500 ends there.
    game = connected(lambda f: steering(PLACES if f <= 550 else 0)(f))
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
    assert lines == [
        "Practice: 5 of 5 attempt(s) ended because the game was no longer in play "
        "(control away at 4 checks in a row)"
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
    assert lines == [
        "Practice: 0 of 3 attempt(s) ended because the game was no longer in play "
        "(control away at 4 checks in a row)"
    ]
