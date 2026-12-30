"""A practice farm of the made-up corridor's copies (``spike_game``), for the tests of its
search (T-827, T-830)."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

from spike_game import MAP, Spikes

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.core import GameId
from ai_goblin_gamer.player.farm import Farm
from ai_goblin_gamer.storage.learning import LearningStore
from ai_goblin_gamer.understanding.value_maps import ValueMap

ROLLOUT, HOLD, GB = 8, 4, 1 << 30
MADE: list[Farm] = []


def stop_every_farm() -> None:
    while MADE:
        MADE.pop().stop()


def store_of(folder: Path, game: EmulatorAdapter) -> LearningStore:
    game.connect()
    game.take_over()
    store = LearningStore(folder, GameId("TEST", "crc32", "825a0001"))
    game.save_state_file(store.start_path)
    return store


class Copies:
    def __init__(self, kind: Callable[[], EmulatorAdapter] = Spikes) -> None:
        self.kind = kind
        self.made: list[tuple[int, EmulatorAdapter]] = []

    def __call__(self, index: int) -> EmulatorAdapter:
        game = self.kind()
        game.connect()
        self.made.append((index, game))
        return game


def farm_of(
    store: LearningStore, copies: Copies, the_map: ValueMap = MAP, **settings: object
) -> Farm:
    chosen = {
        "rollout": ROLLOUT,
        "checkpoint_seconds": 0.0,
        "search_seconds": 1.0,
        "learn_seconds": 0.2,
        "free_memory": lambda: 64 * GB,
        **settings,
    }
    farm = Farm(copies, 3, store, the_map, **chosen)  # type: ignore[arg-type]
    MADE.append(farm)
    return farm


def wait_for(what: Callable[[], object], seconds: float = 120.0) -> None:
    end = time.monotonic() + seconds
    while not what():
        assert time.monotonic() < end, "waited too long"
        time.sleep(0.01)


__all__ = [
    "HOLD",
    "MADE",
    "ROLLOUT",
    "Copies",
    "farm_of",
    "stop_every_farm",
    "store_of",
    "wait_for",
]
