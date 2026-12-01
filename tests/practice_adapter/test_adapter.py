"""Tests for the practice-game adapter. Black-box: the game is driven only through the adapter."""

from __future__ import annotations

import pytest

from ai_goblin_gamer.adapters import StateHandle
from ai_goblin_gamer.core import (
    AdapterError,
    Button,
    Capability,
    CapabilityError,
    Frame,
    InvalidValueError,
)
from practice_adapter import OPERATIONS, REGION, SYSTEM, EmulatorCrashedError, PracticeAdapter

START = Button("Start")
RIGHT = Button("Right")


def connected(
    seed: int = 0, caps: frozenset[Capability] = frozenset(Capability)
) -> PracticeAdapter:
    adapter = PracticeAdapter(seed, caps)
    adapter.connect()
    return adapter


def ram(adapter: PracticeAdapter) -> bytes:
    return adapter.read_memory(REGION, 0, adapter.capabilities.region(REGION).size)


def press_start(adapter: PracticeAdapter) -> None:
    adapter.set_buttons([START])
    adapter.advance_frames()
    adapter.set_buttons([])
    adapter.advance_frames()


# --- connection and capabilities ----------------------------------------------------------


def test_full_capabilities() -> None:
    caps = PracticeAdapter().connect()
    assert caps.supported == frozenset(Capability)
    region = caps.region(REGION)
    assert region.writable
    assert region.size > 0
    assert {b.name for b in caps.buttons} >= {"Start", "Right", "Left"}


def test_without_write_capability_region_is_read_only() -> None:
    adapter = connected(caps=frozenset(Capability) - {Capability.WRITE_MEMORY})
    assert not adapter.capabilities.region(REGION).writable
    with pytest.raises(CapabilityError):
        adapter.write_memory(REGION, 0, b"\x00", source="cheat-1")
    assert adapter.write_log.is_clean


def test_without_screen_capability() -> None:
    adapter = connected(caps=frozenset(Capability) - {Capability.SCREEN})
    with pytest.raises(CapabilityError):
        adapter.screen()


def test_minimal_emulator() -> None:
    adapter = connected(caps=frozenset())
    assert adapter.capabilities.regions == ()
    assert adapter.capabilities.buttons == ()
    assert adapter.current_frame() == Frame(0)


@pytest.mark.parametrize("caps", [{Capability.SCREEN}, frozenset({"screen"})])
def test_bad_capability_argument(caps: object) -> None:
    with pytest.raises(InvalidValueError):
        PracticeAdapter(0, caps)  # type: ignore[arg-type]


# --- identity -----------------------------------------------------------------------------


def test_game_id() -> None:
    first = connected(1).game_id()
    assert first == connected(1).game_id()
    assert first != connected(2).game_id()
    assert (first.system, first.algorithm) == (SYSTEM, "sha1")


# --- playing through the adapter ----------------------------------------------------------


def test_buttons_and_frames_drive_the_game() -> None:
    adapter = connected()
    title_ram, title_screen = ram(adapter), adapter.screen()
    press_start(adapter)
    assert adapter.current_frame() == Frame(2)
    assert ram(adapter) != title_ram
    assert adapter.screen() != title_screen


def test_held_buttons_persist_until_changed() -> None:
    held, stepped = connected(), connected()
    for adapter in (held, stepped):
        press_start(adapter)
    before = held.screen()
    held.set_buttons([RIGHT])
    assert held.advance_frames(30) == Frame(32)
    held.set_buttons([])
    held.advance_frames(10)
    for _ in range(30):
        stepped.set_buttons([RIGHT])
        stepped.advance_frames()
    for _ in range(10):
        stepped.set_buttons([])
        stepped.advance_frames()
    assert ram(held) == ram(stepped)
    assert held.screen() != before


def test_read_and_write_memory() -> None:
    adapter = connected()
    before = adapter.read_memory(REGION, 0x100, 4)
    assert len(before) == 4
    record = adapter.write_memory(REGION, 0x100, b"\x01\x02\x03\x04", source="cheat-9")
    assert adapter.read_memory(REGION, 0x100, 4) == b"\x01\x02\x03\x04"
    assert record.frame == adapter.current_frame()
    assert adapter.write_log.records == (record,)


def test_screen_image() -> None:
    image = connected().screen()
    assert len(image.pixels) == image.width * image.height * 3


def test_speed_recorded() -> None:
    adapter = connected()
    adapter.set_speed(400)
    assert adapter.speed == 400


# --- save states --------------------------------------------------------------------------


def test_save_and_load_restore_everything() -> None:
    adapter = connected()
    press_start(adapter)
    first = adapter.save_state()
    first_ram, first_frame = ram(adapter), adapter.current_frame()
    adapter.set_buttons([RIGHT])
    adapter.advance_frames(40)
    second = adapter.save_state()
    second_ram = ram(adapter)
    adapter.advance_frames(40)
    adapter.load_state(first)
    assert ram(adapter) == first_ram
    assert adapter.current_frame() == first_frame
    adapter.load_state(second)
    assert ram(adapter) == second_ram
    assert first != second


def test_foreign_and_unknown_states_rejected() -> None:
    a, b = connected(), connected()
    handle = a.save_state()
    with pytest.raises(InvalidValueError):
        b.load_state(handle)
    with pytest.raises(InvalidValueError):
        a.load_state(StateHandle("nope"))


def test_determinism_through_adapter() -> None:
    a, b = connected(5), connected(5)
    for adapter in (a, b):
        press_start(adapter)
        for i in range(60):
            adapter.set_buttons([RIGHT, Button("Jump")] if i % 9 == 0 else [RIGHT])
            adapter.advance_frames(3)
    assert ram(a) == ram(b)


# --- faults -------------------------------------------------------------------------------


def test_fault_once_then_recovers() -> None:
    adapter = connected()
    adapter.inject("screen")
    with pytest.raises(AdapterError, match="injected"):
        adapter.screen()
    adapter.screen()


def test_fault_n_times() -> None:
    adapter = connected()
    adapter.inject("advance_frames", times=2)
    for _ in range(2):
        with pytest.raises(AdapterError):
            adapter.advance_frames()
    assert adapter.advance_frames() == Frame(1)


def test_fault_always() -> None:
    adapter = connected()
    adapter.inject("game_id", times=None)
    for _ in range(5):
        with pytest.raises(AdapterError):
            adapter.game_id()


def test_fault_on_connect() -> None:
    adapter = PracticeAdapter()
    adapter.inject("connect")
    with pytest.raises(AdapterError):
        adapter.connect()
    assert not adapter.is_connected
    adapter.connect()


def test_short_read() -> None:
    adapter = connected()
    adapter.inject("read_memory", "short_read")
    with pytest.raises(AdapterError):
        adapter.read_memory(REGION, 0, 4)
    assert len(adapter.read_memory(REGION, 0, 4)) == 4


def test_bad_screen() -> None:
    adapter = connected()
    adapter.inject("screen", "bad_screen")
    with pytest.raises(AdapterError):
        adapter.screen()


def test_failing_write_still_logged() -> None:
    adapter = connected()
    adapter.inject("write_memory")
    with pytest.raises(AdapterError):
        adapter.write_memory(REGION, 0, b"\x01", source="cheat-1")
    assert len(adapter.write_log) == 1


def test_crash_fails_everything_but_disconnect() -> None:
    adapter = connected()
    adapter.crash()
    for operation in (adapter.screen, adapter.game_id, adapter.current_frame, adapter.save_state):
        with pytest.raises(AdapterError) as exc:
            operation()
        assert isinstance(exc.value.__cause__, EmulatorCrashedError)
    adapter.disconnect()
    assert not adapter.is_connected


@pytest.mark.parametrize(
    ("operation", "kind", "times"),
    [
        ("explode", "raise", 1),
        ("screen", "melt", 1),
        ("screen", "short_read", 1),
        ("read_memory", "bad_screen", 1),
        ("screen", "raise", 0),
        ("screen", "raise", -1),
        ("screen", "raise", True),
    ],
)
def test_bad_fault_requests_rejected(operation: str, kind: str, times: int) -> None:
    with pytest.raises(InvalidValueError):
        PracticeAdapter().inject(operation, kind, times)  # type: ignore[arg-type]


def test_every_operation_can_fault() -> None:
    for operation in OPERATIONS:
        PracticeAdapter().inject(operation)
