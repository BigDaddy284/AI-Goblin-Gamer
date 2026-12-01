"""AI Goblin Gamer: learns a retro game from the game itself, then plays your challenges."""

from ai_goblin_gamer.core import offline as _offline

__version__ = "0.1.0.dev0"

# The lab works offline: from the moment it is imported, it may only connect to this computer.
_offline.install()

__all__ = ["__version__"]
