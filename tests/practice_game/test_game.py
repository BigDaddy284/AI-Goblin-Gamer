"""Tests of the practice game itself. These may read its internals; lab tests may not."""

from __future__ import annotations

import pytest

from practice_game import BUTTONS, RAM_SIZE, SCREEN_HEIGHT, SCREEN_WIDTH, Mode, PracticeGame
from practice_game.autopilot import play_until
from practice_game.game import (
    BODY,
    COIN_SCORE,
    ENEMY_DAMAGE,
    FRAMES_PER_SECOND,
    INVULNERABLE_FRAMES,
    LEVEL_CLEAR_FRAMES,
    LEVEL_COUNT,
    LEVEL_LENGTH,
    MAX_HEALTH,
    START_LIVES,
    START_TIMER,
    STOMP_SCORE,
)


def started(seed: int = 0, difficulty: int = 0) -> PracticeGame:
    game = PracticeGame(seed)
    for _ in range(difficulty):
        game.step(["Right"])
        game.step([])
    game.step(["Start"])
    game.step([])
    assert Mode(game.peek("mode")) is Mode.PLAYING
    return game


def hold(game: PracticeGame, buttons: tuple[str, ...], frames: int) -> None:
    for _ in range(frames):
        game.step(buttons)


def place_player(game: PracticeGame, x: int) -> None:
    address = game.address_of("player_x")
    game.ram[address : address + 2] = x.to_bytes(2, "little")


def script(frames: int) -> list[tuple[str, ...]]:
    pattern: list[tuple[str, ...]] = [("Start",), (), ("Right",), ("Right", "Jump"), ("Left",)]
    return [pattern[(i * 7 + i // 13) % len(pattern)] for i in range(frames)]


# --- power-on and inputs ------------------------------------------------------------------


def test_power_on_state() -> None:
    game = PracticeGame()
    assert len(game.ram) == RAM_SIZE
    assert game.frame == 0
    assert Mode(game.peek("mode")) is Mode.TITLE
    assert BUTTONS == ("Left", "Right", "Jump", "Start")


@pytest.mark.parametrize("bad", ["Select", "left", "", 1, None])
def test_unknown_buttons_rejected(bad: object) -> None:
    game = PracticeGame()
    with pytest.raises(ValueError, match="unknown button"):
        game.step([bad])  # type: ignore[list-item]
    assert game.frame == 0


@pytest.mark.parametrize("seed", ["1", 1.0, True])
def test_seed_must_be_int(seed: object) -> None:
    with pytest.raises(TypeError):
        PracticeGame(seed)  # type: ignore[arg-type]


# --- determinism, layout, snapshots -------------------------------------------------------


def test_same_inputs_same_result() -> None:
    a, b = PracticeGame(7), PracticeGame(7)
    for buttons in script(3000):
        a.step(buttons)
        b.step(buttons)
    assert a.ram == b.ram
    assert a.frame == b.frame == 3000
    assert a.render() == b.render()


def test_seeds_change_memory_layout() -> None:
    names = ("lives", "health", "score", "player_x", "timer", "level")
    layouts = {tuple(PracticeGame(seed).address_of(n) for n in names) for seed in range(5)}
    assert len(layouts) == 5
    assert PracticeGame(1).rom_sha1() != PracticeGame(2).rom_sha1()


def test_snapshot_round_trip_and_replay() -> None:
    game = started()
    hold(game, ("Right",), 50)
    snap = game.snapshot()
    inputs = script(400)
    for buttons in inputs:
        game.step(buttons)
    after_ram, after_frame = bytes(game.ram), game.frame
    game.restore(snap)
    assert game.snapshot() == snap
    for buttons in inputs:
        game.step(buttons)
    assert bytes(game.ram) == after_ram
    assert game.frame == after_frame


@pytest.mark.parametrize("bad", [b"", b"\x00" * 10, bytearray(8 + RAM_SIZE), "x"])
def test_bad_snapshot_rejected(bad: object) -> None:
    with pytest.raises(ValueError, match="snapshot"):
        PracticeGame().restore(bad)  # type: ignore[arg-type]


def test_power_on_resets() -> None:
    game = started()
    hold(game, ("Right",), 30)
    game.power_on()
    assert game.frame == 0
    assert game.ram == PracticeGame().ram


# --- title --------------------------------------------------------------------------------


def test_difficulty_select_steps_once_per_press_and_clamps() -> None:
    game = PracticeGame()
    hold(game, ("Right",), 10)  # held: one step only
    assert game.peek("difficulty") == 1
    game.step([])
    game.step(["Right"])
    game.step([])
    game.step(["Right"])
    assert game.peek("difficulty") == 2
    for _ in range(4):
        game.step([])
        game.step(["Left"])
    assert game.peek("difficulty") == 0


def test_start_begins_level_one() -> None:
    game = started()
    assert game.peek("lives") == START_LIVES
    assert game.peek("health") == MAX_HEALTH
    assert game.peek("timer") == START_TIMER
    assert game.peek("level") == 0
    assert game.peek("score") == 0


# --- movement -----------------------------------------------------------------------------


def test_walk_and_edges() -> None:
    game = started()
    hold(game, ("Left",), 5)
    assert game.peek("player_x") == 0
    hold(game, ("Right",), 10)
    assert game.peek("player_x") == 20
    hold(game, ("Left",), 3)
    assert game.peek("player_x") == 14


def test_jump_arc_and_no_double_jump() -> None:
    game = started()
    game.step(["Jump"])
    heights = [game.peek("player_y")]
    frame = 0
    while heights[-1] > 0:
        game.step(["Jump"] if frame % 2 else [])  # mashing Jump in the air does nothing
        heights.append(game.peek("player_y"))
        frame += 1
    peak = heights.index(max(heights))
    assert max(heights) == 28
    assert heights[: peak + 1] == sorted(heights[: peak + 1])
    assert heights[peak:] == sorted(heights[peak:], reverse=True)
    assert len(heights) == 15


# --- coins and enemies --------------------------------------------------------------------


def test_coin_adds_score_once() -> None:
    game = started(seed=3)
    _, coins = game.level_data(0)
    place_player(game, coins[0] - 2)
    game.step([])
    assert game.peek("score") == COIN_SCORE
    hold(game, (), 5)
    assert game.peek("score") == COIN_SCORE


@pytest.mark.parametrize("difficulty", [0, 2])
def test_enemy_contact_costs_health_then_invulnerable(difficulty: int) -> None:
    game = started(difficulty=difficulty)
    place_player(game, game.peek("enemy_x0"))
    game.step([])
    expected = MAX_HEALTH - ENEMY_DAMAGE[difficulty]
    assert game.peek("health") == expected
    assert game.peek("invulnerable") == INVULNERABLE_FRAMES
    place_player(game, game.peek("enemy_x0"))
    game.step([])
    assert game.peek("health") == expected  # invulnerable


def test_landing_on_enemy_defeats_it() -> None:
    game = started()
    game.step(["Jump"])
    # Fall until the next frame lands the player low enough to touch an enemy from above.
    while not (
        game.peek("player_vy") < 0 and 0 < game.peek("player_y") + game.peek("player_vy") < BODY
    ):
        game.step([])
    place_player(game, game.peek("enemy_x0") + 1)
    game.ram[game.address_of("coins_taken")] = 0xFF  # keep coin score out of the sum
    game.step([])
    assert game.peek("enemy_alive0") == 0
    assert game.peek("score") == STOMP_SCORE
    assert game.peek("health") == MAX_HEALTH
    assert game.peek("player_vy") > 0  # bounced


# --- lives, game over, timer --------------------------------------------------------------


def lose_life_by_damage(game: PracticeGame) -> None:
    for _ in range(MAX_HEALTH):
        address = game.address_of("invulnerable")
        game.ram[address] = 0
        place_player(game, game.peek(f"enemy_x{0}"))
        game.step([])


def test_health_zero_loses_life_and_restarts_level() -> None:
    game = started()
    hold(game, ("Right",), 20)
    lose_life_by_damage(game)
    assert game.peek("lives") == START_LIVES - 1
    assert game.peek("health") == MAX_HEALTH
    assert game.peek("player_x") == 0
    assert Mode(game.peek("mode")) is Mode.PLAYING


def test_last_life_gives_game_over_then_title() -> None:
    game = started()
    for _ in range(START_LIVES):
        lose_life_by_damage(game)
    assert Mode(game.peek("mode")) is Mode.GAME_OVER
    assert game.peek("lives") == 0
    hold(game, (), 200)
    assert Mode(game.peek("mode")) is Mode.TITLE


def test_timer_counts_down_and_timeout_costs_life() -> None:
    game = started()
    hold(game, (), FRAMES_PER_SECOND)
    assert game.peek("timer") == START_TIMER - 1
    address = game.address_of("timer")
    game.ram[address : address + 2] = (1).to_bytes(2, "little")
    hold(game, (), FRAMES_PER_SECOND)
    assert game.peek("lives") == START_LIVES - 1
    assert game.peek("timer") == START_TIMER


# --- levels and the ending ----------------------------------------------------------------


def test_level_clear_bonus_and_next_level() -> None:
    game = started()
    place_player(game, LEVEL_LENGTH - BODY)
    timer = game.peek("timer")
    score = game.peek("score")
    game.step([])
    assert Mode(game.peek("mode")) is Mode.LEVEL_CLEAR
    assert game.peek("score") == score + timer
    hold(game, (), LEVEL_CLEAR_FRAMES)
    assert Mode(game.peek("mode")) is Mode.PLAYING
    assert game.peek("level") == 1


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_autopilot_reaches_ending_with_buttons_only(seed: int) -> None:
    game = PracticeGame(seed)
    play_until(game, Mode.ENDING)
    assert game.peek("level") == LEVEL_COUNT - 1
    hold(game, ("Start", "Right"), 300)
    assert Mode(game.peek("mode")) is Mode.ENDING


def test_writing_lives_is_a_real_cheat() -> None:
    game = started()
    game.ram[game.address_of("lives")] = 9
    for _ in range(START_LIVES):
        lose_life_by_damage(game)
    assert Mode(game.peek("mode")) is Mode.PLAYING
    assert game.peek("lives") == 9 - START_LIVES


# --- screen -------------------------------------------------------------------------------


def test_screen_size_and_changes() -> None:
    game = PracticeGame()
    title = game.render()
    assert len(title) == SCREEN_WIDTH * SCREEN_HEIGHT * 3
    game.step(["Start"])
    playing = game.render()
    hold(game, ("Right",), 5)
    moved = game.render()
    assert len({title, playing, moved}) == 3
    game.ram[game.address_of("mode")] = Mode.ENDING
    assert game.render() not in {title, playing, moved}
