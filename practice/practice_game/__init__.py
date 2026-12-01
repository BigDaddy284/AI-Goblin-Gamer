"""A small deterministic game used to test the lab without a real emulator.

This package is test infrastructure. The lab (``ai_goblin_gamer``) must never import it:
the lab may only reach it through an emulator adapter, exactly as it would a real game.
"""

from practice_game.game import BUTTONS, RAM_SIZE, SCREEN_HEIGHT, SCREEN_WIDTH, Mode, PracticeGame

__all__ = ["BUTTONS", "RAM_SIZE", "SCREEN_HEIGHT", "SCREEN_WIDTH", "Mode", "PracticeGame"]
