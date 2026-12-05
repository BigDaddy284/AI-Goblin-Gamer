"""The game's memory grid (T-611): which page, the named values on it, and what changed."""

from __future__ import annotations

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.core import (
    AdapterError,
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
)
from ai_goblin_gamer.ui.memory_grid import (
    PAGE_BYTES,
    SURVEY_MOST,
    SURVEY_S,
    Grid,
    GridPage,
    MemoryWatch,
    Named,
    busiest_page,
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


# --- T-718: while nothing is named, the page where memory changes ----------------------------


class Ticking:
    """The test's clock: it stands still until the test moves it."""

    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class Changing(EmulatorAdapter):
    """A scripted emulator defined here, nothing in it any real game's: each listed region is
    filled with a byte, and on every frame each address in ``moving[region]`` goes up by one.
    It notes every read, and can be told that regions (or every read) fail."""

    def __init__(self, regions: tuple[MemoryRegion, ...] = (), **fill: int) -> None:
        super().__init__()
        self.regions = regions or (MemoryRegion("Still", 0x0800), MemoryRegion("Busy", 0x0800))
        self.memory = {
            r.name: bytearray([fill.get(r.name, 0xFF if r.name == "Still" else 0)]) * r.size
            for r in self.regions
        }
        self.moving: dict[str, range] = {"Busy": range(0x0300, 0x0310)}
        self.frame = 0
        self.reads: list[tuple[str, int, int]] = []
        self.failing: set[str] = set()
        self.broken = False

    def whole_reads(self) -> list[str]:
        sizes = {r.name: r.size for r in self.regions}
        return [n for n, a, length in self.reads if a == 0 and length == sizes[n] > PAGE_BYTES]

    def _do_connect(self) -> Capabilities:
        return Capabilities(frozenset(Capability), self.regions, (Button("A"),))

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GameId("TEST", "crc32", "00000718")

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self.frame += 1
            for region, addresses in self.moving.items():
                for a in addresses:
                    self.memory[region][a] = (self.memory[region][a] + 1) % 256

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        self.reads.append((region, address, length))
        if self.broken or region in self.failing:
            raise AdapterError("the emulator didn't answer")
        return bytes(self.memory[region][address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.memory[region][address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes(3))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        pass

    def _do_save_state(self) -> StateHandle:
        raise AdapterError("no save states here")

    def _do_load_state(self, handle: StateHandle) -> None:
        raise AdapterError("no save states here")

    def _do_release_state(self, handle: StateHandle) -> None:
        pass


def changing(*regions: MemoryRegion, **fill: int) -> Changing:
    game = Changing(regions, **fill)
    game.connect()
    return game


def look(watch: MemoryWatch) -> Grid:
    grid = watch.look(())
    assert grid is not None
    return grid


def test_t1_the_page_with_most_changes_wins() -> None:
    """T1 (AC 1): the most changes wins."""
    changes = {("RAM", 0x0000): 3, ("RAM", 0x0300): 16, ("VRAM", 0x0100): 15}
    assert busiest_page(changes, (RAM, VRAM)) == GridPage("RAM", 0x0300, PAGE_BYTES)
    assert busiest_page({("VRAM", 0x3F00): 1}, (RAM, VRAM)) == GridPage("VRAM", 0x3F00, 256)


def test_t1_ties_go_to_the_region_listed_first_then_the_lowest_address() -> None:
    """T1 (AC 1): ties."""
    tied = {("VRAM", 0x0000): 4, ("RAM", 0x0700): 4, ("RAM", 0x0200): 4}
    assert busiest_page(tied, (RAM, VRAM)) == GridPage("RAM", 0x0200, PAGE_BYTES)
    assert busiest_page(tied, (VRAM, RAM)) == GridPage("VRAM", 0x0000, PAGE_BYTES)
    same = {("RAM", 0x0500): 9, ("RAM", 0x0100): 9}
    assert busiest_page(same, (RAM,)) == GridPage("RAM", 0x0100, PAGE_BYTES)


def test_t1_nothing_changed_gives_none() -> None:
    """T1 (AC 1)."""
    assert busiest_page({}, (RAM, VRAM)) is None
    assert busiest_page({("RAM", 0x0100): 0, ("VRAM", 0): 0}, (RAM, VRAM)) is None
    assert busiest_page({}, ()) is None


def test_t1_a_last_page_shorter_than_a_page() -> None:
    """T1 (AC 1): a region of 0x150 bytes: its last page is 0x50 bytes long."""
    odd = MemoryRegion("Odd", 0x0150)
    assert busiest_page({("Odd", 0x0100): 2}, (odd,)) == GridPage("Odd", 0x0100, 0x50)
    assert busiest_page({("Cart", 0): 1}, (SMALL,)) == GridPage("Cart", 0, 0x40)


def test_t1_bad_input_is_refused() -> None:
    """T1 (AC 1)."""
    for changes, regions in (
        ("changes", (RAM,)),  # not a mapping
        ({"RAM": 1}, (RAM,)),  # a key that isn't (region, start)
        ({("RAM", 0, 1): 1}, (RAM,)),
        ({(1, 0): 1}, (RAM,)),
        ({("WRAM", 0): 1}, (RAM,)),  # a region that isn't listed
        ({("RAM", -256): 1}, (RAM,)),
        ({("RAM", 0x0010): 1}, (RAM,)),  # not the start of a page
        ({("RAM", 0x0800): 1}, (RAM,)),  # past the region's end
        ({("RAM", True): 1}, (RAM,)),
        ({("RAM", 0): -1}, (RAM,)),  # a count below nothing
        ({("RAM", 0): 1.5}, (RAM,)),
        ({("RAM", 0): True}, (RAM,)),
        ({("RAM", 0): 1}, ("RAM",)),  # not MemoryRegions
    ):
        with pytest.raises(InvalidValueError):
            busiest_page(changes, regions)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        MemoryWatch(PracticeAdapter(6), clock=12.0)  # type: ignore[arg-type]


def test_t2_the_panel_moves_to_where_memory_changes() -> None:
    """T2 (AC 2): a first region that never changes (every byte FF), a second whose bytes at
    0x0300-0x030F change every frame."""
    game, clock = changing(), Ticking()
    watch = MemoryWatch(game, clock)
    first = look(watch)
    assert first.page == GridPage("Still", 0, PAGE_BYTES)  # nothing known yet
    assert first.data == b"\xff" * PAGE_BYTES
    game.advance_frames(1)
    clock.now += SURVEY_S
    moved = look(watch)  # the next survey
    assert moved.page == GridPage("Busy", 0x0300, PAGE_BYTES)
    assert moved.changed == frozenset()  # a new page: nothing to compare with yet
    game.advance_frames(1)
    after = look(watch)
    assert after.page == GridPage("Busy", 0x0300, PAGE_BYTES)
    assert after.changed == frozenset(range(16))  # its changing bytes, marked
    assert after.data is not None
    assert after.data[:16] == bytes([2] * 16)


def test_t3_a_survey_at_most_every_five_seconds() -> None:
    """T3 (AC 3): with the clock still, one survey; five seconds on, one more."""
    game, clock = changing(), Ticking()
    watch = MemoryWatch(game, clock)
    look(watch)
    assert game.whole_reads() == ["Still", "Busy"]  # the first look surveys
    for _ in range(10):
        game.advance_frames(1)
        look(watch)
    clock.now += SURVEY_S - 0.01
    look(watch)
    assert game.whole_reads() == ["Still", "Busy"]  # no second survey yet
    assert look(watch).page.region == "Still"  # nothing surveyed since the first look
    clock.now += 0.01
    look(watch)
    assert game.whole_reads() == ["Still", "Busy"] * 2
    look(watch)
    assert game.whole_reads() == ["Still", "Busy"] * 2


def test_t4_when_everything_stops_changing_the_page_stays() -> None:
    """T4 (AC 4): a paused game doesn't make the panel jump."""
    game, clock = changing(), Ticking()
    watch = MemoryWatch(game, clock)
    look(watch)
    game.advance_frames(1)
    clock.now += SURVEY_S
    assert look(watch).page == GridPage("Busy", 0x0300, PAGE_BYTES)
    game.moving = {}  # paused: nothing changes any more
    for _ in range(3):
        game.advance_frames(1)
        clock.now += SURVEY_S
        grid = look(watch)
        assert grid.page == GridPage("Busy", 0x0300, PAGE_BYTES)
        assert grid.changed == frozenset()
    assert game.whole_reads() == ["Still", "Busy"] * 5  # it went on surveying


def test_t4_the_panel_moves_when_another_page_changes_more() -> None:
    """T4 (AC 4): another page changing as much stays put; changing more, it moves there at the
    next survey."""
    game, clock = changing(), Ticking()
    watch = MemoryWatch(game, clock)
    look(watch)
    game.advance_frames(1)
    clock.now += SURVEY_S
    assert look(watch).page == GridPage("Busy", 0x0300, PAGE_BYTES)
    game.moving = {"Busy": range(0x0300, 0x0310), "Still": range(0x0000, 0x0010)}
    game.advance_frames(1)
    clock.now += SURVEY_S
    assert look(watch).page == GridPage("Busy", 0x0300, PAGE_BYTES)  # a tie: no move
    game.moving = {"Busy": range(0x0300, 0x0310), "Still": range(0x0100, 0x0111)}
    game.advance_frames(1)
    clock.now += SURVEY_S - 1
    assert look(watch).page == GridPage("Busy", 0x0300, PAGE_BYTES)  # no survey yet
    clock.now += 1
    assert look(watch).page == GridPage("Still", 0x0100, PAGE_BYTES)  # 17 changed against 16


def test_t5_a_region_too_large_is_never_read_whole() -> None:
    """T5 (AC 5): a region of more than 65,536 bytes is left out of every survey."""
    huge = MemoryRegion("Huge", SURVEY_MOST + 1)
    most = MemoryRegion("Most", SURVEY_MOST)
    game, clock = changing(huge, most), Ticking()
    game.moving = {"Huge": range(0x2000, 0x2080), "Most": range(0xFF00, 0xFF01)}
    watch = MemoryWatch(game, clock)
    for _ in range(3):
        grid = look(watch)
        game.advance_frames(1)
        clock.now += SURVEY_S
    assert grid.page == GridPage("Most", 0xFF00, PAGE_BYTES)  # the one it could survey
    assert ("Huge", 0, huge.size) not in game.reads
    assert all(length <= PAGE_BYTES for name, _, length in game.reads if name == "Huge")
    assert game.reads.count(("Most", 0, SURVEY_MOST)) == 3  # one at most 65,536 bytes is read


def test_t5_an_unreadable_region_is_skipped_and_the_others_surveyed() -> None:
    """T5 (AC 5)."""
    third = MemoryRegion("Third", 0x0400)
    game = changing(MemoryRegion("Still", 0x0800), MemoryRegion("Busy", 0x0800), third)
    clock = Ticking()
    game.failing = {"Busy"}
    game.moving = {"Busy": range(0x0300, 0x0310), "Third": range(0x0200, 0x0204)}
    watch = MemoryWatch(game, clock)
    look(watch)
    game.advance_frames(1)
    clock.now += SURVEY_S
    grid = look(watch)
    assert grid.page == GridPage("Third", 0x0200, PAGE_BYTES)  # Busy couldn't be read
    assert ("Busy", 0, 0x0800) in game.reads  # it was tried
    assert game.whole_reads().count("Third") == 2
    game.failing = set()  # readable again: what it changes is seen from the next survey on
    game.advance_frames(1)
    clock.now += SURVEY_S
    assert look(watch).page == GridPage("Third", 0x0200, PAGE_BYTES)  # nothing to compare yet
    game.advance_frames(1)
    clock.now += SURVEY_S
    assert look(watch).page == GridPage("Busy", 0x0300, PAGE_BYTES)


def test_t5_an_emulator_that_fails_during_a_survey_gives_the_page_as_before() -> None:
    """T5 (AC 5): no error reaches the caller, the page stays the one shown."""
    game, clock = changing(), Ticking()
    watch = MemoryWatch(game, clock)
    look(watch)
    game.advance_frames(1)
    clock.now += SURVEY_S
    assert look(watch).page == GridPage("Busy", 0x0300, PAGE_BYTES)
    game.broken = True
    clock.now += SURVEY_S
    grid = look(watch)  # the survey and the page fail: no error
    assert grid.page == GridPage("Busy", 0x0300, PAGE_BYTES)
    assert grid.data is None
    # a failure while nothing was found yet: the page is pick_page's, as before
    fresh, clock = changing(), Ticking()
    fresh.broken = True
    watch = MemoryWatch(fresh, clock)
    grid = look(watch)
    assert grid.page == GridPage("Still", 0, PAGE_BYTES)
    assert grid.data is None
    assert fresh.whole_reads() == ["Still", "Busy"]  # the survey was tried
    fresh.broken = False
    clock.now += SURVEY_S
    assert look(watch).page == GridPage("Still", 0, PAGE_BYTES)


def test_t6_once_a_value_is_named_pick_pages_page_and_no_survey() -> None:
    """T6 (AC 6)."""
    game, clock = changing(), Ticking()
    watch = MemoryWatch(game, clock)
    named = (readout("counter", 0x0042, region="Still"),)
    for _ in range(4):
        grid = watch.look(named)
        assert grid is not None
        assert grid.page == pick_page(named, game.capabilities.regions)
        assert grid.page == GridPage("Still", 0, PAGE_BYTES)
        game.advance_frames(1)
        clock.now += SURVEY_S
    assert game.whole_reads() == []
    # after surveys had found a busy page, naming a value still gives pick_page's page
    look(watch)
    game.advance_frames(1)
    clock.now += SURVEY_S
    assert look(watch).page == GridPage("Busy", 0x0300, PAGE_BYTES)
    surveys = len(game.whole_reads())
    for _ in range(3):
        clock.now += SURVEY_S
        game.advance_frames(1)
        grid = watch.look(named)
        assert grid is not None
        assert grid.page == GridPage("Still", 0, PAGE_BYTES)
    assert len(game.whole_reads()) == surveys
