"""The player AI (layer 7): thinking ahead, practising and attempting challenges."""

from ai_goblin_gamer.player.exploring import explore_inputs, explorer_for
from ai_goblin_gamer.player.player import (
    Aims,
    AttemptReport,
    AttemptSettings,
    HitGuard,
    PlayerAI,
    PlayerSettings,
    StageGuard,
    WayAim,
    aims_for,
    attempt,
    moves,
)
from ai_goblin_gamer.player.showing import replay_with_cheat
from ai_goblin_gamer.player.thinking import (
    Aim,
    Evaluate,
    Future,
    Guard,
    Listener,
    Option,
    Plan,
    Scorer,
    WroteWhileThinkingError,
    think_ahead,
    watching_thoughts,
)

__all__ = [
    "Aim",
    "Aims",
    "AttemptReport",
    "AttemptSettings",
    "Evaluate",
    "Future",
    "Guard",
    "HitGuard",
    "Listener",
    "Option",
    "Plan",
    "PlayerAI",
    "PlayerSettings",
    "Scorer",
    "StageGuard",
    "WayAim",
    "WroteWhileThinkingError",
    "aims_for",
    "attempt",
    "explore_inputs",
    "explorer_for",
    "moves",
    "replay_with_cheat",
    "think_ahead",
    "watching_thoughts",
]
