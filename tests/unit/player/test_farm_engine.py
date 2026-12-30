"""T-816: the farm practises on engine copies as on any others. The engine is made up."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import pytest
from made_engine import AT, COMMAND, GAME, LIVES, PLAIN, start_file

from ai_goblin_gamer.adapters.engine import EngineAdapter
from ai_goblin_gamer.adapters.nes_engine import RAM_SIZE
from ai_goblin_gamer.core import GameId
from ai_goblin_gamer.player.farm import Farm
from ai_goblin_gamer.player.practice_env import PracticeEnv
from ai_goblin_gamer.storage.learning import LearningStore
from ai_goblin_gamer.understanding.ground import GroundCount, GroundFinder
from ai_goblin_gamer.understanding.value_maps import ValueMap, ValueSpec

A_MAP = ValueMap(
    values={"view": ValueSpec(AT, "|u1"), "lives": ValueSpec(LIVES, "|u1")},
    reward={},
    done={},
)
A_MAP_OF_LIVES = ValueMap(values={"lives": ValueSpec(LIVES, "|u1")}, reward={}, done={})


@pytest.mark.parametrize(("searches", "learns"), [(0.0, 60.0), (0.5, 0.5)])  # T-830: both
def test_the_farm_practises_on_engine_copies_and_leaves_none_running(
    tmp_path: Path, searches: float, learns: float
) -> None:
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
        free_memory=lambda: 64 << 30, search_seconds=searches, learn_seconds=learns,
    )  # fmt: skip
    farm.start()
    try:
        end = time.monotonic() + 120
        while farm.updates < 3 and time.monotonic() < end:
            time.sleep(0.05)
        programs[1].kill()  # one ends by itself: it is made again and practice goes on
        reached = farm.updates + 3
        while farm.updates < reached and time.monotonic() < end:
            time.sleep(0.05)
        assert farm.updates >= reached
        assert farm.status().copies == 3
        assert farm.status().attempts > 0
        while (shown := farm.picture()) is None and time.monotonic() < end:
            time.sleep(0.05)
        assert shown is not None
        time.sleep(0.3)  # long after the copy has let go of it, the window can still draw it
        assert len(shown.pixels) == shown.width * shown.height * 3
    finally:
        farm.stop()
    assert len(programs) == 4
    assert all(program.poll() is not None for program in programs)


def test_the_window_never_waits_for_a_copy_that_hangs(tmp_path: Path) -> None:
    game = tmp_path / "game.nes"
    game.write_bytes(GAME)
    store = LearningStore(tmp_path, GameId("NES", "sha1", "ab" * 20))
    start_file(store.start_path, clock=0)
    made: list[EngineAdapter] = []

    def make(index: int) -> EngineAdapter:
        made.append(EngineAdapter(Path("hangs"), game, command=COMMAND, reply_timeout=20.0))
        made[-1].connect()
        return made[-1]

    farm = Farm(make, 1, store, A_MAP, rollout=32, free_memory=lambda: 64 << 30)
    farm.start()
    try:
        end = time.monotonic() + 15
        while time.monotonic() < end and not (
            made and made[0]._since is not None and time.monotonic() - made[0]._since > 0.5
        ):
            time.sleep(0.01)
        began = time.monotonic()
        farm.picture()
        assert time.monotonic() - began < 0.5
    finally:
        made[0].close()
        farm.stop()


def test_a_place_that_is_back_after_a_long_plain_picture_is_known(tmp_path: Path) -> None:
    """The copy's program has long let go of the picture from before it, so practice keeps
    that one itself; what the view moved meanwhile is paid (as T-814 has it)."""
    game = tmp_path / "game.nes"
    game.write_bytes(GAME)
    start = start_file(tmp_path / "start.State", clock=0)
    copy = EngineAdapter(Path("plain"), game, command=COMMAND)
    copy.connect()
    try:
        finder = GroundFinder(RAM_SIZE)
        finder.recall((GroundCount(AT, 1, 5000, 5000, 5000, 5000), None))
        env = PracticeEnv(copy, A_MAP_OF_LIVES, start, ground=finder, spots=False)
        env.reset()
        moves = {frozenset(b.name for b in move): n for n, move in enumerate(env.moves)}
        right, rest = moves[frozenset({"P1 Right"})], moves[frozenset()]
        # To the plain picture and three steps into it, then a rest till long after it.
        going = PLAIN[0] // 4 - env.idle_begun + 3
        paid = 0.0
        for step in range(40):
            paid += env.step(right if step < going else rest)[1]
    finally:
        copy.close()
    assert paid == going * 8 / 8
