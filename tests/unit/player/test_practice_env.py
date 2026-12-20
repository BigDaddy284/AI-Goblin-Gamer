"""T-763: one copy of the game being practised on: moves in, a small grey picture and a reward
out. The game here is made up for the test (a line to walk along), and so is its value map."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from line_game import LEVEL, LIVES, MAP, OVER, PAD, SCORE, Line, X

from ai_goblin_gamer.adapters import ScreenImage
from ai_goblin_gamer.core import Button, InvalidValueError
from ai_goblin_gamer.player.practice_env import Attempt, PracticeEnv, moves_for, shrink
from ai_goblin_gamer.understanding.value_maps import DoneRule, ValueMap, ValueSpec


def env_at(x: int = 0, the_map: ValueMap = MAP, **settings: Any) -> tuple[PracticeEnv, Line]:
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


def test_the_first_picture_is_four_small_colour_frames() -> None:
    # was: four grey frames, (4, 84, 84). T-784: the user's video showed the lab jumping
    # where there was no ground; in grey the tops of platforms were the sky's own shade.
    game = Line()
    game.connect()
    game.take_over()
    game.ram[X] = 77
    env = PracticeEnv(game, MAP, game.save_state())
    picture = env.reset()
    assert picture.shape == (12, 84, 84)  # four frames, each red, green and blue
    assert picture.dtype == np.uint8
    assert (picture == 77).all()


def test_the_picture_keeps_the_last_four_frames_newest_last() -> None:
    env, _ = env_at(0)
    for _ in range(3):
        picture, *_ = env.step(move(env, "Right"))
    # was: one grey frame each; T-784: each frame is three layers, red, green and blue.
    assert [int(layer[0, 0]) for layer in picture] == [0] * 3 + [8] * 3 + [16] * 3 + [24] * 3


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
def test_settings_that_make_no_sense_are_refused(settings: dict[str, Any]) -> None:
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


def test_shrinking_a_picture_averages_it_down() -> None:
    # was: "...down_to_grey", shape (84, 84); T-784 keeps the colours, (3, 84, 84).
    half = (bytes([255] * 3) * 84 + bytes(3) * 84) * 168  # left half white, right half black
    small = shrink(ScreenImage(168, 168, half))
    assert small.shape == (3, 84, 84)
    assert small.dtype == np.uint8
    assert (small[:, :, :42] == 255).all()
    assert (small[:, :, 42:] == 0).all()


def test_shrinking_keeps_red_green_and_blue_apart() -> None:
    # was: test_shrinking_weighs_red_green_and_blue_as_the_eye_does (one grey from all three).
    for colour in ((255, 0, 0), (0, 255, 0), (0, 0, 255), (146, 142, 253)):
        small = shrink(ScreenImage(256, 240, bytes(colour) * (256 * 240)))
        for layer, amount in enumerate(colour):
            assert (small[layer] == amount).all()


def test_two_colours_grey_would_make_the_same_are_told_apart() -> None:
    # T-784: a red and a green that the old grey made 76 both.
    red, green = ((255, 0, 0), (0, 130, 0))
    seen = [shrink(ScreenImage(4, 4, bytes(colour) * 16)) for colour in (red, green)]
    assert not (seen[0] == seen[1]).all()


def test_shrinking_a_size_that_does_not_divide_keeps_the_mean() -> None:
    rows = b"".join(bytes([y] * 3) * 256 for y in range(240))
    small = shrink(ScreenImage(256, 240, rows))
    assert abs(float(small.mean()) - 119.5) < 1.0
    assert (np.diff(small[0, :, 0].astype(int)) >= 0).all()


def test_a_picture_smaller_than_84_is_stretched() -> None:
    small = shrink(ScreenImage(2, 1, bytes([10] * 3 + [200] * 3)))
    assert (small[:, :, :42] == 10).all()
    assert (small[:, :, 42:] == 200).all()


def test_the_latest_screen_and_the_ground_gained_so_far_can_be_asked() -> None:
    env, _ = env_at(0)
    assert env.progress == 0.0
    env.step(move(env, "Right"))
    env.step(move(env, "Right"))
    assert env.progress == 16.0
    assert env.screen is not None
    assert (env.screen.width, env.screen.height, env.screen.pixels[0]) == (16, 12, 16)


def test_before_the_first_attempt_there_is_no_screen() -> None:
    game = Line()
    game.connect()
    game.take_over()
    assert PracticeEnv(game, MAP, game.save_state()).screen is None


def test_how_many_idle_steps_began_the_attempt_can_be_asked() -> None:
    env, game = env_at(0, seed=3)
    assert env.idle_begun == game.frame // 4


def test_a_map_value_outside_main_memory_is_left_out(tmp_path: Path) -> None:
    """Found by the review (T-768): a value the memory doesn't hold must not stop the practice."""
    from dataclasses import replace  # noqa: PLC0415

    far = ValueSpec(5000, "|u1")
    odd = replace(
        MAP,
        values={**MAP.values, "xscroll": far, "score2": far, "level2": far, "gone": far},
        done={**MAP.done, "gone": DoneRule("equal", 1)},
    )
    game = Line()
    game.connect()
    game.take_over()
    start = tmp_path / "start.state"
    game.save_state_file(start)
    env = PracticeEnv(game, odd, start, seed=1)
    env.reset()
    right = next(i for i, move in enumerate(env.moves) if {b.name for b in move} == {"P1 Right"})
    _, reward, ended, _ = env.step(right)
    assert reward == 1.0  # 8 along the line, as with the map without the odd values
    assert not ended


# --- T-775: trouble spots (the user, 20 December 2026: "let it pick spots near where it keeps
# dying"; only tries from the starting point prove anything) -----------------------------------

from ai_goblin_gamer.player.practice_env import (  # noqa: E402
    SPOT_EVERY,
    SPOT_KEEP,
    SPOTS_MOST,
)


def walk_then_die(env: PracticeEnv, walks: int) -> Attempt:
    """Walk right ``walks`` moves, then lose a life; the attempt that ended."""
    for _ in range(walks):
        assert env.step(move(env, "Right"))[2] is False
    _picture, _reward, done, attempt = env.step(move(env, "Down"))
    assert done
    assert attempt is not None
    return attempt


def test_a_try_that_dies_leaves_a_trouble_spot_a_little_before_the_death() -> None:
    env, game = env_at(0, seed=3, idle_steps=10_000)
    assert env.spots == 0
    walk_then_die(env, 5 * SPOT_EVERY + 1)
    assert env.spots == 1
    # every try either starts at the starting point (x 0 after its idle steps) or at the
    # spot: the oldest kept moment, SPOT_KEEP moments back from the death
    seen = set()
    for _ in range(40):
        seen.add(game.ram[X])
        walk_then_die(env, 0)
    spot_x = (2 * (5 * SPOT_EVERY - (SPOT_KEEP - 1) * SPOT_EVERY) * 4) % 256
    assert seen == {0, spot_x}


def test_about_half_the_tries_start_at_the_starting_point_once_there_are_spots() -> None:
    env, game = env_at(0, seed=11, idle_steps=10_000)
    walk_then_die(env, 2 * SPOT_EVERY)
    starts = []
    for _ in range(200):
        starts.append(game.ram[X] == 0)
        walk_then_die(env, 0)
    assert 70 <= sum(starts) <= 130


def test_a_try_from_a_spot_is_marked_as_not_from_the_start() -> None:
    env, game = env_at(0, seed=4, idle_steps=10_000)
    first = walk_then_die(env, SPOT_EVERY + 1)
    assert first.from_start is True
    marks = []
    for _ in range(30):
        at_start = game.ram[X] == 0
        marks.append((at_start, walk_then_die(env, 0).from_start))
    assert {m for m in marks} == {(True, True), (False, False)}


def test_a_short_life_leaves_no_spot() -> None:
    env, _game = env_at(0, seed=1, idle_steps=10_000)
    walk_then_die(env, SPOT_EVERY - 1)
    assert env.spots == 0


def test_a_try_that_ends_without_a_death_leaves_no_spot() -> None:
    env, _game = env_at(0, seed=1, max_steps=3 * SPOT_EVERY)
    for _ in range(3 * SPOT_EVERY):
        env.step(move(env, "Right"))
    assert env.spots == 0


def test_at_most_spots_most_are_kept_and_the_rest_are_let_go() -> None:
    env, game = env_at(0, seed=2, idle_steps=10_000)
    for _ in range(SPOTS_MOST + 10):
        walk_then_die(env, SPOT_EVERY + 1)
        game.ram[LIVES] = 3  # the made-up game never runs out
    assert env.spots == SPOTS_MOST
    # the starting point, the spots, and at most SPOT_KEEP moments of the try under way
    assert len(game.states) <= 1 + SPOTS_MOST + SPOT_KEEP


def test_without_a_lives_value_there_are_no_spots_and_nothing_is_kept() -> None:
    values = {k: v for k, v in MAP.values.items() if k != "lives"}
    no_lives = ValueMap(values=values, reward=MAP.reward, done=MAP.done)
    env, game = env_at(0, no_lives, seed=1, max_steps=3 * SPOT_EVERY)
    for _ in range(3 * SPOT_EVERY):
        env.step(move(env, "Right"))
    assert env.spots == 0
    assert len(game.states) == 1


def test_spots_can_be_turned_off() -> None:
    game = Line()
    game.connect()
    game.take_over()
    env = PracticeEnv(game, MAP, game.save_state(), spots=False, idle_steps=10_000)
    env.reset()
    walk_then_die(env, 3 * SPOT_EVERY)
    assert env.spots == 0
    assert len(game.states) == 1


def test_practising_from_spots_never_writes_memory() -> None:
    env, game = env_at(0, seed=9, idle_steps=10_000)
    for _ in range(12):
        walk_then_die(env, SPOT_EVERY + 3)
        game.ram[LIVES] = 3
    assert env.spots > 0
    assert game.history.writes == ()
    assert game.wrote is False


def test_letting_go_of_the_moments_frees_them_all() -> None:
    env, game = env_at(0, seed=9, idle_steps=10_000)
    for _ in range(5):
        walk_then_die(env, SPOT_EVERY + 3)
    env.step(move(env, "Right"))
    env.let_go()
    assert env.spots == 0
    assert len(game.states) == 1  # only the starting point, which is not the env's to free
