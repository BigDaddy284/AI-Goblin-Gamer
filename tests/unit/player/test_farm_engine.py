"""T-816: the farm practises on engine copies as on any others. The engine is made up."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

from made_engine import AT, COMMAND, GAME, LIVES, start_file

from ai_goblin_gamer.adapters.engine import EngineAdapter
from ai_goblin_gamer.core import GameId
from ai_goblin_gamer.player.farm import Farm
from ai_goblin_gamer.storage.learning import LearningStore
from ai_goblin_gamer.understanding.value_maps import ValueMap, ValueSpec

A_MAP = ValueMap(
    values={"view": ValueSpec(AT, "|u1"), "lives": ValueSpec(LIVES, "|u1")},
    reward={},
    done={},
)


def test_the_farm_practises_on_engine_copies_and_leaves_none_running(tmp_path: Path) -> None:
    game = tmp_path / "game.nes"
    game.write_bytes(GAME)
    store = LearningStore(tmp_path, GameId("NES", "sha1", "ab" * 20))
    start_file(store.start_path)
    programs: list[subprocess.Popen[bytes]] = []

    def start(*args: object, **more: object) -> subprocess.Popen[bytes]:
        programs.append(subprocess.Popen(*args, **more))  # type: ignore[call-overload]
        return programs[-1]

    def make(index: int) -> EngineAdapter:
        adapter = EngineAdapter(Path("good"), game, command=COMMAND, starter=start)
        adapter.connect()
        return adapter

    farm = Farm(
        make, 3, store, A_MAP, rollout=32, checkpoint_seconds=0.0, max_steps=60,
        free_memory=lambda: 64 << 30,
    )  # fmt: skip
    farm.start()
    try:
        end = time.monotonic() + 60
        while farm.updates < 3 and time.monotonic() < end:
            time.sleep(0.05)
        programs[1].kill()  # one ends by itself: it is made again and practice goes on
        reached = farm.updates + 3
        while farm.updates < reached and time.monotonic() < end:
            time.sleep(0.05)
        assert farm.updates >= reached
        assert farm.status().copies == 3
        assert farm.status().attempts > 0
        shown = farm.picture()
        assert shown is not None
        time.sleep(0.3)  # long after the copy has let go of it, the window can still draw it
        assert len(shown.pixels) == shown.width * shown.height * 3
    finally:
        farm.stop()
    assert len(programs) == 4
    assert all(program.poll() is not None for program in programs)
