"""T-763: one copy of the game being practised on: moves in, a small grey picture and a reward
out. The game here is made up for the test (a line to walk along), and so is its value map."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
)
from ai_goblin_gamer.player.practice_env import Attempt, PracticeEnv, moves_for, shrink
from ai_goblin_gamer.understanding.value_maps import DoneRule, ValueMap, ValueSpec

X, SCORE, LIVES, LEVEL, OVER = 0x10, 0x12, 0x20, 0x21, 0x22
PAD = ("P1 Up", "P1 Down", "P1 Left", "P1 Right", "P1 Start", "P1 Select", "P1 B", "P1 A")
MAP = ValueMap(
    values={
        "xscrollLo": ValueSpec(X, "|u1"),
        "score": ValueSpec(SCORE, "<u2"),
        "lives": ValueSpec(LIVES, "|u1"),
        "level": ValueSpec(LEVEL, "|u1"),
        "over": ValueSpec(OVER, "|u1"),
    },
    reward={"xscrollLo": 1.0},
    done={"over": DoneRule("equal", 1)},
)


class Line(EmulatorAdapter):
    """Right walks 2 a frame along a one-byte line that wraps; A scores 10 a frame; the
    frame Down goes down costs a life; the frame Up goes down is a level further."""

    def __init__(self, pad: tuple[str, ...] = PAD) -> None:
        super().__init__()
        self.pad = pad
        self.ram = bytearray(64)
        self.ram[LIVES] = 3
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.before: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.wrote = False

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            frozenset(Capability),
            (MemoryRegion("Other", 8, False), MemoryRegion("RAM", 64, True)),
            tuple(Button(name) for name in self.pad),
        )

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GameId("TEST", "crc32", "763a0001")

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self.frame += 1
            names = {b.name.split()[-1] for b in self.held}
            was = {b.name.split()[-1] for b in self.before}
            if "Right" in names:
                self.ram[X] = (self.ram[X] + 2) % 256
            if "Left" in names:
                self.ram[X] = (self.ram[X] - 2) % 256
            if "A" in names:
                score = int.from_bytes(self.ram[SCORE : SCORE + 2], "little") + 10
                self.ram[SCORE : SCORE + 2] = score.to_bytes(2, "little")
            if "Down" in names and "Down" not in was:
                self.ram[LIVES] -= 1
            if "Up" in names and "Up" not in was:
                self.ram[LEVEL] += 1
            self.before = self.held

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        assert region == "RAM"
        return bytes(self.ram[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.wrote = True

    def _do_screen(self) -> ScreenImage:
        row = bytes([self.ram[X]] * 3) * 16
        return ScreenImage(16, 12, row * 12)

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        handle = StateHandle(f"s{len(self.states)}")
        self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram
        self.before = self.held = frozenset()

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]

    def _do_power_on(self) -> None:
        self.ram[:] = bytes(64)

    def _do_save_state_file(self, path: Path) -> None:
        path.write_bytes(bytes(self.ram) + self.frame.to_bytes(4, "little"))

    def _do_load_state_file(self, path: Path) -> None:
        data = path.read_bytes()
        self.ram[:] = data[:64]
        self.frame = int.from_bytes(data[64:], "little")
        self.before = self.held = frozenset()


def env_at(x: int = 0, the_map: ValueMap = MAP, **settings: int) -> tuple[PracticeEnv, Line]:
    game = Line()
    game.connect()
    game.take_over()
    game.ram[X] = x
    env = PracticeEnv(game, the_map, game.save_state(), **settings)
    env.reset()
    return env, game


def move(env: PracticeEnv, *names: str) -> int:
    wanted = frozenset(f"P1 {name}" for name in names)
    return next(i for i, m in enumerate(env.moves) if {b.name for b in m} == wanted)


def test_the_moves_are_nothing_the_directions_the_two_action_buttons_and_pairs() -> None:
    moves = moves_for(tuple(Button(name) for name in PAD))
    names = [" ".join(sorted(b.name.split()[-1] for b in m)) for m in moves]
    assert names == [
        "",
        "Up",
        "Down",
        "Left",
        "Right",
        "A",
        "B",
        "A Up",
        "A Down",
        "A Left",
        "A Right",
        "B Up",
        "B Down",
        "B Left",
        "B Right",
        "A B Left",
        "A B Right",
    ]


def test_a_pad_with_other_action_buttons_uses_its_first_two_and_never_start_or_select() -> None:
    pad = ("Up", "Down", "Left", "Right", "Start", "Select", "Reset", "Power", "X", "Y", "Z")
    moves = moves_for(tuple(Button(name) for name in pad))
    used = {b.name for m in moves for b in m}
    assert used == {"Up", "Down", "Left", "Right", "X", "Y"}
    assert len(moves) == 17


def test_a_pad_with_no_direction_still_has_moves() -> None:
    moves = moves_for((Button("Fire"), Button("Start")))
    assert [sorted(b.name for b in m) for m in moves] == [[], ["Fire"]]


def test_the_first_picture_is_four_small_grey_frames() -> None:
    game = Line()
    game.connect()
    game.take_over()
    game.ram[X] = 77
    env = PracticeEnv(game, MAP, game.save_state())
    picture = env.reset()
    assert picture.shape == (4, 84, 84)
    assert picture.dtype == np.uint8
    assert (picture == 77).all()


def test_the_picture_keeps_the_last_four_frames_newest_last() -> None:
    env, _ = env_at(0)
    for _ in range(3):
        picture, *_ = env.step(move(env, "Right"))
    assert [int(frame[0, 0]) for frame in picture] == [0, 8, 16, 24]


def test_getting_further_is_rewarded_an_eighth_a_step_of_the_line() -> None:
    env, _ = env_at(0)
    _, reward, done, attempt = env.step(move(env, "Right"))
    assert (reward, done, attempt) == (1.0, False, None)


def test_going_back_costs_the_same() -> None:
    env, _ = env_at(100)
    assert env.step(move(env, "Left"))[1] == -1.0


def test_a_one_byte_line_that_wraps_is_still_further() -> None:
    env, game = env_at(250)
    assert env.step(move(env, "Right"))[1] == 1.0
    assert game.ram[X] == 2


def test_a_jump_of_more_than_64_counts_for_nothing() -> None:
    env, game = env_at(0)
    game.ram[X] = 100  # the game itself moved the value: a new screen, not ground gained
    assert env.step(move(env))[1] == 0.0


def test_score_is_rewarded_by_its_size_up_to_one() -> None:
    env, _ = env_at(0)
    assert env.step(move(env, "A"))[1] == pytest.approx(0.2 * math.log1p(40))
    env, game = env_at(0)
    game.ram[SCORE + 1] = 40  # a big award between two looks
    assert env.step(move(env))[1] == 1.0


def test_a_level_further_is_five() -> None:
    env, _ = env_at(0)
    assert env.step(move(env, "Up"))[1] == 5.0


def test_a_level_value_that_jumps_is_not_a_level() -> None:
    env, game = env_at(0)
    game.ram[LEVEL] = 9
    assert env.step(move(env))[1] == 0.0


def test_a_life_lost_is_minus_three_and_ends_the_attempt_back_at_the_start() -> None:
    env, game = env_at(40, seed=5)
    env.step(move(env, "Right"))
    env.step(move(env, "Up"))
    picture, reward, done, attempt = env.step(move(env, "Down"))
    assert reward == -3.0
    assert done is True
    assert attempt == Attempt(progress=8.0, score=0.0, steps=3, levels=1, lost_life=True)
    assert game.ram[X] == 40
    assert game.ram[LIVES] == 3
    assert (picture == 40).all()


def test_an_attempt_ends_after_idle_steps_with_nothing_gained() -> None:
    env, _ = env_at(0, idle_steps=5)
    env.step(move(env, "Right"))
    results = [env.step(move(env)) for _ in range(5)]
    assert [done for _, _, done, _ in results] == [False] * 4 + [True]
    assert results[-1][3] == Attempt(progress=8.0, score=0.0, steps=6, levels=0, lost_life=False)


def test_an_attempt_ends_at_max_steps() -> None:
    env, _ = env_at(0, max_steps=3)
    results = [env.step(move(env, "Right")) for _ in range(3)]
    assert [done for _, _, done, _ in results] == [False, False, True]
    assert results[-1][3] == Attempt(progress=24.0, score=0.0, steps=3, levels=0, lost_life=False)


def test_the_maps_own_end_rule_ends_the_attempt() -> None:
    env, game = env_at(0)
    game.ram[OVER] = 1
    _, reward, done, attempt = env.step(move(env))
    assert (reward, done) == (0.0, True)
    assert attempt is not None
    assert attempt.lost_life is False


def test_an_end_rule_already_true_at_the_start_is_left_out() -> None:
    game = Line()
    game.connect()
    game.take_over()
    game.ram[OVER] = 1
    env = PracticeEnv(game, MAP, game.save_state())
    env.reset()
    assert env.step(move(env, "Right"))[2] is False


@pytest.mark.parametrize(
    ("op", "reference", "value", "ends"),
    [
        ("zero", None, 0, True),
        ("zero", None, 2, False),
        ("nonzero", None, 2, True),
        ("equal", 2, 2, True),
        ("equal", 2, 3, False),
        ("positive", None, 1, True),
        ("negative", None, 1, False),
        ("some-new-op", None, 1, False),
    ],
)
def test_each_kind_of_end_rule(op: str, reference: int | None, value: int, ends: bool) -> None:
    the_map = ValueMap({"flag": ValueSpec(OVER, "|u1")}, {}, {"flag": DoneRule(op, reference)})
    start = 0 if ends and value else 1 if ends else 0  # the rule is not true at the start
    game = Line()
    game.connect()
    game.take_over()
    game.ram[OVER] = start
    env = PracticeEnv(game, the_map, game.save_state())
    env.reset()
    game.ram[OVER] = value
    assert env.step(0)[2] is ends


def test_an_attempt_begins_with_one_to_eight_idle_steps_the_same_for_a_seed() -> None:
    counts = []
    for seed in (1, 2, 3, 4, 5, 6, 1):
        _env, game = env_at(0, seed=seed)
        counts.append(game.frame // 4)
    assert all(1 <= count <= 8 for count in counts)
    assert len(set(counts)) > 1
    assert counts[0] == counts[-1]


def test_practice_never_writes_memory() -> None:
    env, game = env_at(0, max_steps=7)
    for step in range(40):
        env.step(step % len(env.moves))
    assert game.history.writes == ()
    assert game.wrote is False


def test_a_starting_point_kept_as_a_file_is_loaded_for_each_attempt(tmp_path: Path) -> None:
    game = Line()
    game.connect()
    game.take_over()
    game.ram[X] = 60
    start = tmp_path / "start.state"
    game.save_state_file(start)
    env = PracticeEnv(game, MAP, start, max_steps=2)
    env.reset()
    env.step(move(env, "Right"))
    picture, _, done, _ = env.step(move(env, "Right"))
    assert done is True
    assert game.ram[X] == 60
    assert (picture == 60).all()


def test_a_map_with_only_score_and_lives_works() -> None:
    the_map = ValueMap({"score": ValueSpec(SCORE, "<u2"), "lives": ValueSpec(LIVES, "|u1")}, {}, {})
    env, _ = env_at(0, the_map)
    assert env.step(move(env, "Right"))[1] == 0.0
    assert env.step(move(env, "A"))[1] > 0.7
    _, reward, done, attempt = env.step(move(env, "Down"))
    assert (reward, done) == (-3.0, True)
    assert attempt == Attempt(progress=0.0, score=40.0, steps=3, levels=0, lost_life=True)


@pytest.mark.parametrize(
    "settings",
    [{"hold": 0}, {"hold": 61}, {"max_steps": 0}, {"idle_steps": 0}, {"hold": True}, {"seed": -1}],
)
def test_settings_that_make_no_sense_are_refused(settings: dict[str, int]) -> None:
    game = Line()
    game.connect()
    game.take_over()
    with pytest.raises(InvalidValueError):
        PracticeEnv(game, MAP, game.save_state(), **settings)


def test_what_is_not_a_map_or_a_start_or_a_move_is_refused() -> None:
    game = Line()
    game.connect()
    game.take_over()
    start = game.save_state()
    with pytest.raises(InvalidValueError, match="value map"):
        PracticeEnv(game, None, start)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError, match="start"):
        PracticeEnv(game, MAP, "start")  # type: ignore[arg-type]
    env = PracticeEnv(game, MAP, start)
    with pytest.raises(InvalidValueError, match="reset"):
        env.step(0)
    env.reset()
    for bad in (-1, len(env.moves), 1.0, True, "0"):
        with pytest.raises(InvalidValueError, match="move"):
            env.step(bad)  # type: ignore[arg-type]


def test_shrinking_a_picture_averages_it_down_to_grey() -> None:
    half = (bytes([255] * 3) * 84 + bytes(3) * 84) * 168  # left half white, right half black
    small = shrink(ScreenImage(168, 168, half))
    assert small.shape == (84, 84)
    assert small.dtype == np.uint8
    assert (small[:, :42] == 255).all()
    assert (small[:, 42:] == 0).all()


def test_shrinking_weighs_red_green_and_blue_as_the_eye_does() -> None:
    for colour, grey in (((255, 0, 0), 76), ((0, 255, 0), 150), ((0, 0, 255), 29)):
        assert (shrink(ScreenImage(256, 240, bytes(colour) * (256 * 240))) == grey).all()


def test_shrinking_a_size_that_does_not_divide_keeps_the_mean() -> None:
    rows = b"".join(bytes([y] * 3) * 256 for y in range(240))
    small = shrink(ScreenImage(256, 240, rows))
    assert abs(float(small.mean()) - 119.5) < 1.0
    assert (np.diff(small[:, 0].astype(int)) >= 0).all()


def test_a_picture_smaller_than_84_is_stretched() -> None:
    small = shrink(ScreenImage(2, 1, bytes([10] * 3 + [200] * 3)))
    assert (small[:, :42] == 10).all()
    assert (small[:, 42:] == 200).all()
