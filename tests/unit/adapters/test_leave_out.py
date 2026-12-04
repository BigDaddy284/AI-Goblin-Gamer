"""Leaving memory regions out of what the lab watches (T-704): T5, and the memory panel (T10)."""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QApplication

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
    NotConnectedError,
)
from ai_goblin_gamer.ui.memory_grid import MemoryWatch
from ai_goblin_gamer.ui.memory_grid_view import MemoryGridView
from ai_goblin_gamer.ui.vision import Readout, read_values

GAME = GameId("TEST", "crc32", "07040005")
BUTTONS = (Button("A"), Button("B"))
SUPPORTED = frozenset(Capability) - {Capability.POWER_ON}
REGIONS = (
    MemoryRegion("RAM", 32, writable=True),
    MemoryRegion("Bus", 96, writable=True),
    MemoryRegion("ROM", 16),
)


class Three(EmulatorAdapter):
    """Three regions of bytes; records every read and write it is asked for."""

    def __init__(self) -> None:
        super().__init__()
        self.memory = {r.name: bytearray(range(r.size)) for r in REGIONS}
        self.reads: list[str] = []
        self.writes: list[str] = []
        self.connections = 0

    def _do_connect(self) -> Capabilities:
        self.connections += 1
        return Capabilities(SUPPORTED, REGIONS, BUTTONS)

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(0)

    def _do_advance_frames(self, count: int) -> None:
        pass

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        self.reads.append(region)
        return bytes(self.memory[region][address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.writes.append(region)
        self.memory[region][address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes(3))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        pass

    def _do_save_state(self) -> StateHandle:
        return StateHandle("s")

    def _do_load_state(self, handle: StateHandle) -> None:
        pass


def connected() -> Three:
    adapter = Three()
    adapter.connect()
    return adapter


def test_the_capabilities_afterwards() -> None:
    adapter = connected()
    before = adapter.capabilities
    assert not adapter.left_out
    adapter.leave_out(["Bus"])
    after = adapter.capabilities
    assert after.supported == before.supported
    assert after.buttons == before.buttons
    assert after.regions == (REGIONS[0], REGIONS[2])  # the rest, in order
    assert adapter.left_out == ("Bus",)
    adapter.leave_out(iter(["ROM"]))  # any iterable of names
    assert adapter.capabilities.regions == (REGIONS[0],)
    assert list(adapter.left_out) == ["Bus", "ROM"]
    assert before.regions == REGIONS  # capabilities given out before are unchanged


def test_a_name_given_twice_is_left_out_once_and_nothing_given_changes_nothing() -> None:
    adapter = connected()
    caps = adapter.capabilities
    adapter.leave_out([])
    assert adapter.capabilities is caps
    assert not adapter.left_out
    adapter.leave_out(("Bus", "Bus"))
    assert adapter.left_out == ("Bus",)
    assert [r.name for r in adapter.capabilities.regions] == ["RAM", "ROM"]


def test_reads_and_writes_of_a_left_out_region_are_refused_as_any_unknown_regions_are() -> None:
    adapter = connected()
    adapter.leave_out(["Bus"])
    with pytest.raises(InvalidValueError, match="no memory region named 'Bus'"):
        adapter.read_memory("Bus", 0, 1)
    with pytest.raises(InvalidValueError, match="no memory region named 'Bus'"):
        adapter.write_memory("Bus", 0, b"\x01", source="test")
    with pytest.raises(InvalidValueError, match="no memory region named 'Nowhere'"):
        adapter.read_memory("Nowhere", 0, 1)  # the same refusal
    assert adapter.reads == []
    assert adapter.writes == []
    assert adapter.write_log.is_clean  # a refused write is never logged
    assert adapter.read_memory("RAM", 0, 2) == bytes([0, 1])
    adapter.write_memory("RAM", 0, b"\x07", source="test")
    assert adapter.writes == ["RAM"]


@pytest.mark.parametrize(
    "bad",
    [
        ["Nowhere"],
        ["Bus", "Nowhere"],
        ["RAM", "Bus", "ROM"],  # every region
        "Bus",  # text, not a list of names
        [3],
        [["Bus"]],
        None,
        7,
    ],
)
def test_bad_input_is_refused_and_nothing_changes(bad: object) -> None:
    adapter = connected()
    caps = adapter.capabilities
    with pytest.raises(InvalidValueError):
        adapter.leave_out(bad)  # type: ignore[arg-type]
    assert adapter.capabilities is caps
    assert adapter.left_out == ()


def test_a_region_already_left_out_is_unknown_and_the_last_cant_go() -> None:
    adapter = connected()
    adapter.leave_out(["Bus", "ROM"])
    with pytest.raises(InvalidValueError):
        adapter.leave_out(["Bus"])
    with pytest.raises(InvalidValueError):
        adapter.leave_out(["RAM"])
    assert adapter.left_out == ("Bus", "ROM")
    assert [r.name for r in adapter.capabilities.regions] == ["RAM"]


def test_a_new_connection_starts_whole() -> None:
    adapter = connected()
    adapter.leave_out(["Bus"])
    adapter.disconnect()
    assert adapter.left_out == ()
    adapter.connect()
    assert adapter.capabilities.regions == REGIONS
    assert adapter.left_out == ()
    assert adapter.read_memory("Bus", 0, 1) == b"\x00"
    adapter.leave_out(["ROM"])
    adapter.disconnect()
    adapter.connect()  # also without a disconnect in between
    assert adapter.left_out == ()
    assert adapter.connections == 3


def test_not_connected() -> None:
    adapter = Three()
    with pytest.raises(NotConnectedError):
        adapter.leave_out(["Bus"])
    assert adapter.left_out == ()


# --- T10 (AC 10): the memory panel after a region is left out ---------------------------------


def readout(region: str, address: int) -> Readout:
    return Readout("value", f"{region} 0x{address:04X}", region, address, 1, "little")


def test_t10_the_memory_panel_shows_a_remaining_region(qapp: QApplication) -> None:
    adapter = connected()
    watch = MemoryWatch(adapter)
    named = (readout("Bus", 0x40), readout("Bus", 0x41), readout("RAM", 0x05))
    grid = watch.look(named)
    assert grid is not None
    assert grid.page.region == "Bus"  # most named values are there, while it is watched
    adapter.leave_out(["Bus"])
    adapter.reads.clear()
    grid = watch.look(named)
    assert grid is not None
    assert grid.page.region == "RAM"
    assert grid.data == bytes(range(32))
    assert [n.place for n in grid.named] == ["RAM 0x0005"]
    view = MemoryGridView()
    view.show_grid(grid)
    assert view.showing_grid
    assert view.title.text().endswith("RAM 0x0000-0x001F")
    assert view.cell_text(5) == "05"
    assert view.legend_texts() == ("value: RAM 0x0005",)
    # with nothing named in what is left, the first page of the first remaining region
    grid = watch.look((readout("Bus", 0x40),))
    assert grid is not None
    assert grid.page.region == "RAM"
    assert grid.named == ()
    # the readouts over the game: one in a left-out region is "can't read", never an error
    values = read_values(adapter, named)
    assert [v for _, v in values] == [None, None, 5]
    assert "Bus" not in adapter.reads
