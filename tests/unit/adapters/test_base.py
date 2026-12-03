"""Tests for the adapter template, using an in-test fake backend (not the practice game)."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import pytest

from ai_goblin_gamer.adapters import (
    MAX_SPEED_PERCENT,
    EmulatorAdapter,
    ScreenImage,
    StateHandle,
    WriteLog,
    WriteRecord,
)
from ai_goblin_gamer.core import (
    AdapterError,
    Button,
    Capabilities,
    Capability,
    CapabilityError,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
    NotConnectedError,
)

GAME = GameId("TEST", "crc32", "deadbeef")
BUTTONS = (Button("A"), Button("B"))
REGIONS = (MemoryRegion("RAM", 16, writable=True), MemoryRegion("ROM", 8))


class FakeAdapter(EmulatorAdapter):
    """A byte-array emulator that records which backend methods were called."""

    def __init__(self, supported: frozenset[Capability] = frozenset(Capability)) -> None:
        super().__init__()
        self.supported = supported
        self.ram = bytearray(range(16))
        self.frame = 0
        self.speed = 100
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.calls: list[str] = []
        self.fail: dict[str, BaseException] = {}
        self.override: dict[str, Any] = {}

    def _hook(self, name: str) -> None:
        self.calls.append(name)
        if name in self.fail:
            raise self.fail[name]

    def _do_connect(self) -> Capabilities:
        self._hook("connect")
        if "connect" in self.override:
            return self.override["connect"]  # type: ignore[no-any-return]
        regions = REGIONS if Capability.WRITE_MEMORY in self.supported else (REGIONS[1],)
        return Capabilities(
            self.supported,
            regions if Capability.READ_MEMORY in self.supported else (),
            BUTTONS if Capability.INPUT in self.supported else (),
        )

    def _do_disconnect(self) -> None:
        self._hook("disconnect")

    def _do_game_id(self) -> GameId:
        self._hook("game_id")
        return self.override.get("game_id", GAME)  # type: ignore[no-any-return]

    def _do_current_frame(self) -> Frame:
        self._hook("current_frame")
        return self.override.get("current_frame", Frame(self.frame))  # type: ignore[no-any-return]

    def _do_advance_frames(self, count: int) -> None:
        self._hook("advance_frames")
        self.frame += count

    def _do_set_speed(self, percent: int) -> None:
        self._hook("set_speed")
        self.speed = percent

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        self._hook("read_memory")
        if "read_memory" in self.override:
            return self.override["read_memory"]  # type: ignore[no-any-return]
        return bytes(self.ram[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self._hook("write_memory")
        self.ram[address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        self._hook("screen")
        return self.override.get("screen", ScreenImage(2, 1, bytes(6)))  # type: ignore[no-any-return]

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self._hook("set_buttons")
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        self._hook("save_state")
        handle = self.override.get("save_state", StateHandle(f"s{len(self.states)}"))
        if isinstance(handle, StateHandle):
            self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle  # type: ignore[no-any-return]

    def _do_load_state(self, handle: StateHandle) -> None:
        self._hook("load_state")
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram


def connected(supported: frozenset[Capability] = frozenset(Capability)) -> FakeAdapter:
    adapter = FakeAdapter(supported)
    adapter.connect()
    adapter.calls.clear()
    return adapter


GUARDED: dict[str, Callable[[EmulatorAdapter], object]] = {
    "capabilities": lambda a: a.capabilities,
    "game_id": lambda a: a.game_id(),
    "current_frame": lambda a: a.current_frame(),
    "advance_frames": lambda a: a.advance_frames(),
    "set_speed": lambda a: a.set_speed(100),
    "read_memory": lambda a: a.read_memory("RAM", 0, 1),
    "write_memory": lambda a: a.write_memory("RAM", 0, b"\x01", source="cheat-1"),
    "screen": lambda a: a.screen(),
    "set_buttons": lambda a: a.set_buttons(()),
    "save_state": lambda a: a.save_state(),
    "load_state": lambda a: a.load_state(StateHandle("s0")),
}

NEEDS: dict[Capability, Callable[[EmulatorAdapter], object]] = {
    Capability.READ_MEMORY: GUARDED["read_memory"],
    Capability.WRITE_MEMORY: GUARDED["write_memory"],
    Capability.SCREEN: GUARDED["screen"],
    Capability.INPUT: GUARDED["set_buttons"],
    Capability.FRAME_ADVANCE: GUARDED["advance_frames"],
    Capability.SPEED: GUARDED["set_speed"],
    Capability.SAVE_STATES: GUARDED["save_state"],
}

# --- connection ---------------------------------------------------------------------------


def test_connect_returns_capabilities() -> None:
    adapter = FakeAdapter()
    assert not adapter.is_connected
    caps = adapter.connect()
    assert adapter.is_connected
    assert caps is adapter.capabilities
    assert caps.supported == frozenset(Capability)


def test_double_connect_rejected() -> None:
    adapter = connected()
    with pytest.raises(AdapterError, match="already connected"):
        adapter.connect()


def test_disconnect_when_not_connected_is_noop() -> None:
    adapter = FakeAdapter()
    adapter.disconnect()
    assert adapter.calls == []


def test_disconnect_then_reconnect() -> None:
    adapter = connected()
    adapter.disconnect()
    assert not adapter.is_connected
    assert adapter.calls == ["disconnect"]
    adapter.connect()
    assert adapter.is_connected


@pytest.mark.parametrize("operation", GUARDED.values(), ids=GUARDED.keys())
def test_guarded_operations_need_connection(
    operation: Callable[[EmulatorAdapter], object],
) -> None:
    fresh = FakeAdapter()
    with pytest.raises(NotConnectedError):
        operation(fresh)
    gone = connected()
    gone.disconnect()
    with pytest.raises(NotConnectedError):
        operation(gone)
    assert [c for c in fresh.calls + gone.calls if c != "disconnect"] == []


def test_failed_connect_leaves_adapter_disconnected() -> None:
    adapter = FakeAdapter()
    adapter.fail["connect"] = OSError("no emulator listening")
    with pytest.raises(AdapterError, match="no emulator listening"):
        adapter.connect()
    assert not adapter.is_connected


def test_invalid_capabilities_from_backend_rejected() -> None:
    adapter = FakeAdapter()
    adapter.override["connect"] = {"read": True}
    with pytest.raises(AdapterError, match="invalid capabilities"):
        adapter.connect()
    assert not adapter.is_connected
    assert adapter.calls == ["connect", "disconnect"]


# --- capability checks --------------------------------------------------------------------


@pytest.mark.parametrize("capability", list(NEEDS), ids=[c.name for c in NEEDS])
def test_missing_capability_raises_without_calling_backend(capability: Capability) -> None:
    adapter = connected(frozenset(Capability) - {capability})
    with pytest.raises(CapabilityError) as exc:
        NEEDS[capability](adapter)
    assert exc.value.capability is capability
    assert capability.value in str(exc.value)
    assert adapter.calls == []


def test_load_state_needs_save_state_capability() -> None:
    adapter = connected(frozenset(Capability) - {Capability.SAVE_STATES})
    with pytest.raises(CapabilityError):
        adapter.load_state(StateHandle("s0"))
    assert adapter.calls == []


# --- reads --------------------------------------------------------------------------------


def test_read_memory() -> None:
    adapter = connected()
    assert adapter.read_memory("RAM", 2, 3) == bytes([2, 3, 4])
    assert adapter.read_memory("RAM", 0, 16) == bytes(range(16))


@pytest.mark.parametrize(
    ("region", "address", "length"),
    [("VRAM", 0, 1), ("RAM", 15, 2), ("RAM", 16, 1), ("RAM", -1, 1), ("RAM", 0, 0), ("RAM", 0, -1)],
)
def test_bad_reads_rejected_before_backend(region: str, address: int, length: int) -> None:
    adapter = connected()
    with pytest.raises(InvalidValueError):
        adapter.read_memory(region, address, length)
    assert adapter.calls == []


@pytest.mark.parametrize("returned", [b"\x00", b"\x00" * 3, bytearray(2), None])
def test_backend_wrong_read_result_raises(returned: object) -> None:
    adapter = connected()
    adapter.override["read_memory"] = returned
    with pytest.raises(AdapterError):
        adapter.read_memory("RAM", 0, 2)


# --- writes and the write log -------------------------------------------------------------


def test_write_memory_changes_memory_and_logs() -> None:
    adapter = connected()
    adapter.frame = 42
    record = adapter.write_memory("RAM", 4, b"\xaa\xbb", source="cheat-7")
    assert adapter.read_memory("RAM", 4, 2) == b"\xaa\xbb"
    assert record == WriteRecord(Frame(42), "RAM", 4, b"\xaa\xbb", "cheat-7")
    assert adapter.write_log.records == (record,)
    assert not adapter.write_log.is_clean


def test_bytearray_write_stored_as_bytes() -> None:
    adapter = connected()
    data = bytearray(b"\x01\x02")
    record = adapter.write_memory("RAM", 0, data, source="cheat-1")
    data[0] = 0xFF
    assert record.data == b"\x01\x02"
    assert isinstance(record.data, bytes)


@pytest.mark.parametrize(
    ("region", "address", "data", "source"),
    [
        ("ROM", 0, b"\x01", "cheat-1"),
        ("VRAM", 0, b"\x01", "cheat-1"),
        ("RAM", 15, b"\x01\x02", "cheat-1"),
        ("RAM", -1, b"\x01", "cheat-1"),
        ("RAM", 0, b"", "cheat-1"),
        ("RAM", 0, "x", "cheat-1"),
        ("RAM", 0, [1], "cheat-1"),
        ("RAM", 0, b"\x01", ""),
        ("RAM", 0, b"\x01", "   "),
    ],
)
def test_rejected_writes_are_not_attempted_or_logged(
    region: str, address: int, data: Any, source: str
) -> None:
    adapter = connected()
    with pytest.raises(InvalidValueError):
        adapter.write_memory(region, address, data, source=source)
    assert "write_memory" not in adapter.calls
    assert adapter.write_log.is_clean
    assert adapter.ram == bytearray(range(16))


def test_failed_write_is_still_logged() -> None:
    adapter = connected()
    adapter.fail["write_memory"] = OSError("pipe broke mid-write")
    with pytest.raises(AdapterError, match="pipe broke"):
        adapter.write_memory("RAM", 0, b"\x01", source="cheat-1")
    assert len(adapter.write_log) == 1
    assert not adapter.write_log.is_clean


def test_write_log_order_and_immutability() -> None:
    adapter = connected()
    first = adapter.write_memory("RAM", 0, b"\x01", source="a")
    adapter.advance_frames(3)
    second = adapter.write_memory("RAM", 1, b"\x02", source="b")
    records = adapter.write_log.records
    assert records == (first, second)
    assert second.frame == Frame(3)
    assert isinstance(records, tuple)
    with pytest.raises(dataclasses.FrozenInstanceError):
        first.address = 9  # type: ignore[misc]
    public = {name for name in dir(WriteLog) if not name.startswith("_")}
    assert public == {"records", "is_clean"}


def test_write_log_starts_clean() -> None:
    log = WriteLog()
    assert log.is_clean
    assert len(log) == 0
    assert log.records == ()


def test_write_log_rejects_non_records() -> None:
    with pytest.raises(InvalidValueError):
        WriteLog()._append("not a record")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"frame": 0},
        {"region": ""},
        {"address": -1},
        {"address": True},
        {"data": b""},
        {"data": bytearray(b"\x01")},
        {"source": " "},
    ],
)
def test_write_record_validates(kwargs: dict[str, Any]) -> None:
    fields: dict[str, Any] = {
        "frame": Frame(0),
        "region": "RAM",
        "address": 0,
        "data": b"\x01",
        "source": "cheat-1",
    }
    fields.update(kwargs)
    with pytest.raises(InvalidValueError):
        WriteRecord(**fields)


# --- screen -------------------------------------------------------------------------------


def test_screen() -> None:
    assert connected().screen() == ScreenImage(2, 1, bytes(6))


@pytest.mark.parametrize(
    ("width", "height", "pixels"),
    [(0, 1, b""), (1, -1, b""), (2, 2, bytes(11)), (2, 2, bytes(13)), (1, 1, bytearray(3))],
)
def test_screen_image_validates(width: int, height: int, pixels: Any) -> None:
    with pytest.raises(InvalidValueError):
        ScreenImage(width, height, pixels)


def test_backend_bad_screen_raises() -> None:
    adapter = connected()
    adapter.override["screen"] = b"\x00\x00\x00"
    with pytest.raises(AdapterError):
        adapter.screen()


# --- input --------------------------------------------------------------------------------


def test_set_buttons() -> None:
    adapter = connected()
    adapter.set_buttons([Button("A"), Button("B"), Button("A")])
    assert adapter.held == frozenset(BUTTONS)
    adapter.set_buttons(())
    assert adapter.held == frozenset()


@pytest.mark.parametrize("pressed", [[Button("C")], ["A"], [Button("A"), 1]])
def test_set_buttons_rejects_unreported(pressed: list[Any]) -> None:
    adapter = connected()
    with pytest.raises(InvalidValueError):
        adapter.set_buttons(pressed)
    assert adapter.calls == []


# --- frames and speed ---------------------------------------------------------------------


def test_advance_frames() -> None:
    adapter = connected()
    assert adapter.advance_frames() == Frame(1)
    assert adapter.advance_frames(5) == Frame(6)
    assert adapter.current_frame() == Frame(6)


@pytest.mark.parametrize("count", [0, -1, 1.0, True, "2"])
def test_advance_frames_rejects_bad_counts(count: Any) -> None:
    adapter = connected()
    with pytest.raises(InvalidValueError):
        adapter.advance_frames(count)
    assert adapter.calls == []


@pytest.mark.parametrize("percent", [1, 100, 200, MAX_SPEED_PERCENT])
def test_set_speed(percent: int) -> None:
    adapter = connected()
    adapter.set_speed(percent)
    assert adapter.speed == percent


@pytest.mark.parametrize("percent", [0, -100, MAX_SPEED_PERCENT + 1, 1.5, True])
def test_set_speed_rejects_bad_values(percent: Any) -> None:
    adapter = connected()
    with pytest.raises(InvalidValueError):
        adapter.set_speed(percent)
    assert adapter.calls == []


def test_backend_bad_frame_raises() -> None:
    adapter = connected()
    adapter.override["current_frame"] = 7
    with pytest.raises(AdapterError):
        adapter.current_frame()


# --- save states and identity -------------------------------------------------------------


def test_save_and_load_state() -> None:
    adapter = connected()
    handle = adapter.save_state()
    adapter.advance_frames(10)
    adapter.write_memory("RAM", 0, b"\xff", source="cheat-1")
    adapter.load_state(handle)
    assert adapter.current_frame() == Frame(0)
    assert adapter.read_memory("RAM", 0, 1) == b"\x00"
    # Loading a state never erases the record that a write happened.
    assert len(adapter.write_log) == 1


def test_load_state_rejects_non_handle() -> None:
    adapter = connected()
    with pytest.raises(InvalidValueError):
        adapter.load_state("s0")  # type: ignore[arg-type]
    assert adapter.calls == []


@pytest.mark.parametrize("state_id", ["", "  ", 3])
def test_state_handle_validates(state_id: Any) -> None:
    with pytest.raises(InvalidValueError):
        StateHandle(state_id)


def test_backend_bad_state_handle_raises() -> None:
    adapter = connected()
    adapter.override["save_state"] = "s0"
    with pytest.raises(AdapterError):
        adapter.save_state()


def test_game_id() -> None:
    assert connected().game_id() == GAME


def test_backend_bad_game_id_raises() -> None:
    adapter = connected()
    adapter.override["game_id"] = "NES"
    with pytest.raises(AdapterError):
        adapter.game_id()


# --- error wrapping -----------------------------------------------------------------------


def test_plain_backend_exception_wrapped_with_cause() -> None:
    adapter = connected()
    original = RuntimeError("socket closed")
    adapter.fail["screen"] = original
    with pytest.raises(AdapterError) as exc:
        adapter.screen()
    assert exc.value.__cause__ is original


def test_goblin_error_from_backend_passes_through() -> None:
    adapter = connected()
    original = NotConnectedError("emulator went away")
    adapter.fail["screen"] = original
    with pytest.raises(NotConnectedError) as exc:
        adapter.screen()
    assert exc.value is original


def test_adapter_is_abstract() -> None:
    with pytest.raises(TypeError):
        EmulatorAdapter()  # type: ignore[abstract]


# --- T-628b: patience with an emulator that has gone quiet -----------------------------------


def test_patience_is_seconds_none_by_default() -> None:
    adapter = FakeAdapter()
    assert adapter.patience == 0
    adapter.patience = 300
    assert adapter.patience == 300
    adapter.patience = 0.5
    assert adapter.patience == 0.5


@pytest.mark.parametrize("bad", [-1, True, "5", None, float("nan"), float("inf")])
def test_bad_patience_refused(bad: object) -> None:
    adapter = FakeAdapter()
    with pytest.raises(InvalidValueError):
        adapter.patience = bad  # type: ignore[assignment]
    assert adapter.patience == 0
