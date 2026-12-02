"""The game's memory grid (T-611): which page, the named values on it, and what changed."""

from __future__ import annotations

import pytest

from ai_goblin_gamer.core import (
    AdapterError,
    Capabilities,
    Capability,
    InvalidValueError,
    MemoryRegion,
)
from ai_goblin_gamer.ui.memory_grid import (
    PAGE_BYTES,
    Grid,
    GridPage,
    MemoryWatch,
    Named,
    named_on,
    pick_page,
)
from ai_goblin_gamer.ui.vision import Readout
from practice_adapter import PracticeAdapter

RAM = MemoryRegion("RAM", 0x0800, True)
VRAM = MemoryRegion("VRAM", 0x4000)
SMALL = MemoryRegion("Cart", 0x40)


def readout(name: str, address: int, size: int = 1, region: str = "RAM") -> Readout:
    end = f"-0x{address + size - 1:04X}" if size > 1 else ""
    return Readout(name, f"{region} 0x{address:04X}{end}", region, address, size, "little")


@pytest.fixture
def game() -> PracticeAdapter:
    adapter = PracticeAdapter(6)
    adapter.connect()
    return adapter


# --- which page ------------------------------------------------------------------------------


def test_with_nothing_named_the_first_page_of_the_first_region() -> None:
    assert pick_page((), (RAM, VRAM)) == GridPage("RAM", 0, PAGE_BYTES)
    assert pick_page((), (VRAM, RAM)) == GridPage("VRAM", 0, PAGE_BYTES)
    assert pick_page((), ()) is None


def test_the_page_holding_most_named_values() -> None:
    one = (readout("health", 0x0193),)
    assert pick_page(one, (RAM,)) == GridPage("RAM", 0x0100, PAGE_BYTES)
    many = (readout("a", 0x0010), readout("b", 0x0310), readout("c", 0x0320))
    assert pick_page(many, (RAM,)) == GridPage("RAM", 0x0300, PAGE_BYTES)


def test_a_tie_goes_to_the_first_region_then_the_lowest_address() -> None:
    tied = (readout("a", 0x0420), readout("b", 0x0110))
    assert pick_page(tied, (RAM,)) == GridPage("RAM", 0x0100, PAGE_BYTES)
    across = (readout("v", 0x0010, region="VRAM"), readout("r", 0x0700))
    assert pick_page(across, (RAM, VRAM)) == GridPage("RAM", 0x0700, PAGE_BYTES)
    assert pick_page(across, (VRAM, RAM)) == GridPage("VRAM", 0, PAGE_BYTES)


def test_never_past_the_end_of_a_region() -> None:
    assert pick_page((), (SMALL,)) == GridPage("Cart", 0, 0x40)
    odd = MemoryRegion("RAM", 0x0150)
    assert pick_page((readout("h", 0x014F),), (odd,)) == GridPage("RAM", 0x0100, 0x50)


def test_values_outside_the_emulators_memory_are_left_out() -> None:
    lost = (readout("gone", 0x0010, region="WRAM"), readout("far", 0x0900))
    assert pick_page(lost, (RAM,)) == GridPage("RAM", 0, PAGE_BYTES)


# --- the named values on it ------------------------------------------------------------------


def test_named_values_on_the_page_with_the_bytes_they_cover() -> None:
    page = GridPage("RAM", 0x0100, PAGE_BYTES)
    shown = (
        readout("health", 0x0193),
        readout("score", 0x01FF, size=2),  # runs off the page's end
        readout("timer", 0x00FF, size=2),  # starts before it
        readout("elsewhere", 0x0300),
        readout("other region", 0x0110, region="VRAM"),
    )
    assert named_on(page, shown) == (
        Named("health", "RAM 0x0193", 0x93, 1),
        Named("score", "RAM 0x01FF-0x0200", 0xFF, 1),
        Named("timer", "RAM 0x00FF-0x0100", 0x00, 1),
    )
    assert named_on(page, ()) == ()


# --- looking through the adapter -------------------------------------------------------------


def test_a_look_reads_the_page_as_the_emulator_holds_it(game: PracticeAdapter) -> None:
    watch = MemoryWatch(game)
    shown = (readout("a", 0x0105), readout("b", 0x0106, size=2))
    grid = watch.look(shown)
    assert grid is not None
    assert grid.page == GridPage("RAM", 0x0100, PAGE_BYTES)
    assert grid.data == game.read_memory("RAM", 0x0100, PAGE_BYTES)
    assert grid.named == (Named("a", "RAM 0x0105", 5, 1), Named("b", "RAM 0x0106-0x0107", 6, 2))
    assert grid.changed == frozenset()  # nothing to compare with yet


def test_the_bytes_that_changed_since_the_last_look(game: PracticeAdapter) -> None:
    watch = MemoryWatch(game)
    first = watch.look(())
    assert first is not None
    assert first.data is not None
    game.write_memory("RAM", 0x0003, bytes([first.data[3] ^ 0xFF]), source="test")
    game.write_memory("RAM", 0x0040, bytes([first.data[0x40] ^ 0x01]), source="test")
    second = watch.look(())
    assert second is not None
    assert second.changed == frozenset({0x03, 0x40})
    third = watch.look(())
    assert third is not None
    assert third.changed == frozenset()  # nothing changed between these two looks
    moved = watch.look((readout("x", 0x0200),))  # another page: nothing to compare with
    assert moved is not None
    assert moved.page.start == 0x0200
    assert moved.changed == frozenset()


def test_looking_changes_nothing(game: PracticeAdapter) -> None:
    other = PracticeAdapter(6)
    other.connect()
    for adapter in (game, other):
        adapter.advance_frames(30)
    watch = MemoryWatch(game)
    before = (len(game.write_log), game.history.clean_start, game.current_frame())
    for _ in range(5):
        watch.look((readout("a", 0x0010),))
    assert (len(game.write_log), game.history.clean_start, game.current_frame()) == before
    assert game.read_memory("RAM", 0, 512) == other.read_memory("RAM", 0, 512)


def test_a_page_that_cant_be_read_says_so_and_the_next_look_carries_on(
    game: PracticeAdapter, monkeypatch: pytest.MonkeyPatch
) -> None:
    watch = MemoryWatch(game)
    good = watch.look(())
    assert good is not None
    real = game._do_read_memory

    def broken(*_args: object) -> bytes:
        raise AdapterError("the emulator went away")

    monkeypatch.setattr(game, "_do_read_memory", broken)
    bad = watch.look((readout("a", 0x0010),))
    assert bad is not None
    assert bad.data is None
    assert bad.named == (Named("a", "RAM 0x0010", 0x10, 1),)
    assert bad.changed == frozenset()
    monkeypatch.setattr(game, "_do_read_memory", real)
    game.write_memory("RAM", 0x0007, bytes([game.read_memory("RAM", 7, 1)[0] ^ 1]), source="t")
    again = watch.look(())
    assert again is not None
    assert again.data == game.read_memory("RAM", 0, PAGE_BYTES)
    assert again.changed == frozenset({7})  # against the last page it did read


class ListsButCantRead(PracticeAdapter):
    """An emulator that lists its memory but says it can't read it."""

    def _do_connect(self) -> Capabilities:
        caps = super()._do_connect()
        return Capabilities(caps.supported - {Capability.READ_MEMORY}, (RAM,), caps.buttons)


def test_no_memory_reading_no_grid() -> None:
    blind = PracticeAdapter(6, frozenset(Capability) - {Capability.READ_MEMORY})
    blind.connect()
    assert MemoryWatch(blind).look(()) is None
    listed = ListsButCantRead(6)
    listed.connect()
    assert listed.capabilities.regions
    assert MemoryWatch(listed).look(()) is None


# --- invalid input ---------------------------------------------------------------------------


def test_invalid_input_is_refused(game: PracticeAdapter) -> None:
    page = GridPage("RAM", 0, 16)
    for bad in (
        lambda: GridPage("", 0, 16),
        lambda: GridPage("RAM", -1, 16),
        lambda: GridPage("RAM", 0, 0),
        lambda: GridPage("RAM", 0, PAGE_BYTES + 1),
        lambda: GridPage("RAM", True, 16),
        lambda: Grid("page", None),  # type: ignore[arg-type]
        lambda: Grid(page, bytes(15)),
        lambda: Grid(page, "bytes"),  # type: ignore[arg-type]
        lambda: Grid(page, bytes(16), ("named",)),  # type: ignore[arg-type]
        lambda: Grid(page, bytes(16), (), frozenset({16})),
        lambda: pick_page(("health",), (RAM,)),  # type: ignore[arg-type]
        lambda: pick_page((), ("RAM",)),  # type: ignore[arg-type]
        lambda: named_on("page", ()),  # type: ignore[arg-type]
        lambda: named_on(page, ("health",)),  # type: ignore[arg-type]
        lambda: MemoryWatch("adapter"),  # type: ignore[arg-type]
        lambda: MemoryWatch(game).look(("health",)),  # type: ignore[arg-type]
    ):
        with pytest.raises(InvalidValueError):
            bad()
