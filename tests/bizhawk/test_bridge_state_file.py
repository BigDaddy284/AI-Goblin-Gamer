"""T-761: the starting point as a file, on EmuHawk (SAVEFILE and LOADFILE, protocol 8)."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fake_bridge import FakeBridge
from mock_emuhawk import MockEmuHawk

from ai_goblin_gamer.adapters.bizhawk import BizHawkAdapter
from ai_goblin_gamer.core import Button, Capability

MakePair = Callable[..., tuple[BizHawkAdapter, FakeBridge]]
LuaPair = tuple[BizHawkAdapter, MockEmuHawk]


@pytest.fixture
def lua_pairs() -> Iterator[Callable[..., LuaPair]]:
    made: list[LuaPair] = []

    def make(seed: int = 0, **options: Any) -> LuaPair:
        adapter = BizHawkAdapter(port=0, accept_timeout=5, reply_timeout=2)
        emuhawk = MockEmuHawk(adapter.start_listening(), seed=seed, **options).start()
        made.append((adapter, emuhawk))
        adapter.connect()
        return adapter, emuhawk

    yield make
    for adapter, emuhawk in made:
        adapter.close()
        emuhawk.stop()
        assert emuhawk.errors == []


def test_emuhawk_offers_state_files(make_pair: MakePair) -> None:
    adapter, _ = make_pair()
    assert adapter.capabilities.supports(Capability.STATE_FILES)


def test_the_path_goes_as_hex_and_the_lab_never_opens_the_file(
    make_pair: MakePair, tmp_path: Path
) -> None:
    adapter, bridge = make_pair()
    path = tmp_path / "a folder" / "start.state"
    path.parent.mkdir()
    adapter.save_state_file(path)
    assert bridge.received[-1].split(" ", 1)[1] == "SAVEFILE " + str(path).encode().hex()
    adapter.load_state_file(path)
    assert bridge.received[-1].split(" ", 1)[1] == "LOADFILE " + str(path).encode().hex()


def test_a_state_saved_by_one_emuhawk_loads_in_another(
    lua_pairs: Callable[..., LuaPair], tmp_path: Path
) -> None:
    first, _ = lua_pairs(seed=6)
    for buttons, frames in [(("Start",), 1), ((), 1), (("Right",), 30)]:
        first.play_step([Button(b) for b in buttons], frames)
    path = tmp_path / "start.state"
    first.save_state_file(path)
    screen, frame = first.screen(), first.current_frame()
    size = first.capabilities.region("RAM").size
    ram = first.read_memory("RAM", 0, size)

    second, emuhawk = lua_pairs(seed=6)
    assert second.current_frame().number == 0
    second.load_state_file(path)
    assert second.current_frame() == frame
    assert second.read_memory("RAM", 0, size) == ram
    assert second.screen() == screen
    assert second.handed_over  # the user's starting point, brought to this copy
    assert second.history.clean_start
    assert emuhawk.paused


def test_after_a_state_file_is_loaded_the_lab_does_not_power_on(
    lua_pairs: Callable[..., LuaPair], tmp_path: Path
) -> None:
    from ai_goblin_gamer.core import InvalidValueError  # noqa: PLC0415

    adapter, _ = lua_pairs()
    path = tmp_path / "start.state"
    adapter.save_state_file(path)
    adapter.load_state_file(path)
    with pytest.raises(InvalidValueError, match="handed over"):
        adapter.power_on()
