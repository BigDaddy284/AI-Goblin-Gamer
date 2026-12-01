"""A simple player used by the practice game's own tests. It reads the game's internals;
lab code never sees any of this."""

from __future__ import annotations

from practice_game import Mode, PracticeGame
from practice_game.game import BODY, MAX_ENEMIES

JUMP_WINDOW = range(6, 18)  # distance ahead of the player at which to jump


def choose(game: PracticeGame) -> tuple[str, ...]:
    mode = Mode(game.peek("mode"))
    if mode is Mode.TITLE:
        return ("Start",) if game.frame % 2 == 0 else ()
    if mode is not Mode.PLAYING:
        return ()
    x = game.peek("player_x")
    on_ground = game.peek("player_y") == 0 and game.peek("player_vy") == 0
    threat = any(
        game.peek(f"enemy_alive{i}") and (game.peek(f"enemy_x{i}") - x - BODY) in JUMP_WINDOW
        for i in range(MAX_ENEMIES)
    )
    if on_ground and threat and not game.peek("prev_buttons") & 0b100:
        return ("Right", "Jump")
    return ("Right",)


def play_until(game: PracticeGame, mode: Mode, max_frames: int = 20_000) -> int:
    """Play until the game reaches ``mode``; returns frames used."""
    for used in range(max_frames):
        if Mode(game.peek("mode")) is mode:
            return used
        game.step(choose(game))
    raise AssertionError(f"did not reach {mode.name} in {max_frames} frames")
