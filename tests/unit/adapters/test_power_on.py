"""Power-on (T-501): what the base adapter promises around the emulator's own reset."""

from __future__ import annotations

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.core import (
    AdapterError,
    Button,
    Capabilities,
    Capability,
    CapabilityError,
    Frame,
    GameId,
    MemoryRegion,
    NotConnectedError,
)
from practice_adapter import PracticeAdapter


@pytest.fixture
def adapter() -> PracticeAdapter:
    a = PracticeAdapter(4)
    a.connect()
    return a


def test_power_on_is_a_clean_start(adapter: PracticeAdapter) -> None:
    adapter.advance_frames(10)
    adapter.write_memory("RAM", 3, b"\x09", source="cheat:x")
    assert not adapter.history.clean
    adapter.power_on()
    assert adapter.history.clean_start
    assert adapter.current_frame() == Frame(0)
    assert len(adapter.write_log) == 1  # the session's log keeps every write
    adapter.write_memory("RAM", 3, b"\x01", source="cheat:x")
    assert adapter.history.from_power_on
    assert not adapter.history.clean_start


def test_failure_during_power_on_claims_nothing(adapter: PracticeAdapter) -> None:
    record = adapter.write_memory("RAM", 3, b"\x09", source="cheat:x")
    adapter.inject("power_on")
    with pytest.raises(AdapterError, match="injected fault"):
        adapter.power_on()
    assert not adapter.history.from_power_on
    assert adapter.history.writes == (record,)
    adapter.power_on()  # the fault was for one call only
    assert adapter.history.clean_start


def test_frame_hooks_keep_running_and_their_writes_count(adapter: PracticeAdapter) -> None:
    def hold() -> None:
        adapter.write_memory("RAM", 3, b"\x05", source="cheat:x")

    adapter.add_frame_hook(hold)
    adapter.power_on()
    assert adapter.history.clean_start
    adapter.advance_frames(2)
    assert len(adapter.history.writes) == 2
    assert not adapter.history.clean_start


def test_needs_connection_and_capability() -> None:
    adapter = PracticeAdapter(4)
    with pytest.raises(NotConnectedError):
        adapter.power_on()
    without = PracticeAdapter(4, capabilities=frozenset(Capability) - {Capability.POWER_ON})
    without.connect()
    with pytest.raises(CapabilityError):
        without.power_on()


class _ClaimsPowerOn(EmulatorAdapter):
    """Reports power-on but never implemented it."""

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            frozenset({Capability.POWER_ON}), (MemoryRegion("RAM", 4),), (Button("A"),)
        )

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GameId("TEST", "crc32", "00000501")

    def _do_current_frame(self) -> Frame:
        return Frame(0)

    def _do_advance_frames(self, count: int) -> None:
        pass

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return bytes(length)

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        pass

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes(3))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        pass

    def _do_save_state(self) -> StateHandle:
        return StateHandle("s")

    def _do_load_state(self, handle: StateHandle) -> None:
        pass


def test_reporting_power_on_without_implementing_it_is_an_error() -> None:
    adapter = _ClaimsPowerOn()
    adapter.connect()
    with pytest.raises(AdapterError, match="doesn't implement it"):
        adapter.power_on()
    assert not adapter.history.from_power_on
