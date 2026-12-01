"""The player AI (layer 7): thinking ahead, practising and attempting challenges."""

from ai_goblin_gamer.player.exploring import explore_inputs, explorer_for
from ai_goblin_gamer.player.player import (
    Aims,
    AttemptReport,
    AttemptSettings,
    PlayerAI,
    PlayerSettings,
    aims_for,
    attempt,
    moves,
)
from ai_goblin_gamer.player.thinking import (
    Aim,
    Evaluate,
    Guard,
    Option,
    Plan,
    Scorer,
    WroteWhileThinkingError,
    think_ahead,
)

__all__ = [
    "Aim",
    "Aims",
    "AttemptReport",
    "AttemptSettings",
    "Evaluate",
    "Guard",
    "Option",
    "Plan",
    "PlayerAI",
    "PlayerSettings",
    "Scorer",
    "WroteWhileThinkingError",
    "aims_for",
    "attempt",
    "explore_inputs",
    "explorer_for",
    "moves",
    "think_ahead",
]
