"""The game's memory as show mode draws it (DESIGN.md §6.1): one page, the named values on it.

No Qt here. The page is read through the adapter like any other read: nothing is written, and
nothing about any game is written in; the named values are the lab's own readouts. While no
value is named yet, the page is the one where memory is seen changing (T-718): found by reading,
never assumed.
"""

from __future__ import annotations

import contextlib
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.core import Capability, GoblinError, InvalidValueError, MemoryRegion
from ai_goblin_gamer.ui.vision import Readout

PAGE_BYTES = 256
ROW_BYTES = 16
SURVEY_S = 5.0  # while nothing is named: how often every region is read whole (T-718)
SURVEY_MOST = 65_536  # a region larger than this is never read whole


def _whole(value: object, name: str, least: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise InvalidValueError(f"{name} must be a whole number >= {least}, got {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class GridPage:
    """Where the grid looks: ``size`` bytes of ``region`` from ``start``."""

    region: str
    start: int
    size: int

    def __post_init__(self) -> None:
        if not isinstance(self.region, str) or not self.region.strip():
            raise InvalidValueError(f"a page's region is text, got {self.region!r}")
        _whole(self.start, "a page's start", 0)
        _whole(self.size, "a page's size", 1)
        if self.size > PAGE_BYTES:
            raise InvalidValueError(f"a page is at most {PAGE_BYTES} bytes, got {self.size}")

    @property
    def end(self) -> int:
        return self.start + self.size


@dataclass(frozen=True, slots=True)
class Named:
    """A named value on the page: its plain name, its place, and the bytes it covers there."""

    name: str
    place: str
    offset: int  # from the page's start
    size: int  # bytes on this page


@dataclass(frozen=True, slots=True)
class Grid:
    """One look at the page: its bytes (None: they couldn't be read), the named values on it,
    and the offsets of the bytes that changed since the last look at the same page."""

    page: GridPage
    data: bytes | None
    named: tuple[Named, ...] = ()
    changed: frozenset[int] = frozenset()

    def __post_init__(self) -> None:
        if not isinstance(self.page, GridPage):
            raise InvalidValueError(f"expected a GridPage, got {self.page!r}")
        if self.data is not None and (
            not isinstance(self.data, bytes) or len(self.data) != self.page.size
        ):
            raise InvalidValueError(f"expected {self.page.size} bytes or None")
        if not all(isinstance(n, Named) for n in self.named):
            raise InvalidValueError("expected Named values")
        if any(not 0 <= o < self.page.size for o in self.changed):
            raise InvalidValueError("a changed byte must be on the page")


def _readouts(shown: Iterable[Readout]) -> tuple[Readout, ...]:
    out = tuple(shown)
    if not all(isinstance(r, Readout) for r in out):
        raise InvalidValueError("expected Readouts")
    return out


def pick_page(shown: Iterable[Readout], regions: Iterable[MemoryRegion]) -> GridPage | None:
    """The page holding most named values (ties: the first region, then the lowest address);
    with none named, the first page of the first region. None if there is no memory."""
    named = _readouts(shown)
    listed = _regions(regions)
    if not listed:
        return None
    order = {r.name: i for i, r in reversed(list(enumerate(listed)))}
    sizes = {r.name: r.size for r in listed}
    pages = Counter(
        (r.region, r.address - r.address % PAGE_BYTES)
        for r in named
        if r.region in sizes and r.address < sizes[r.region]
    )
    if pages:
        region, start = min(pages, key=lambda p: (-pages[p], order[p[0]], p[1]))
    else:
        region, start = listed[0].name, 0
    return GridPage(region, start, min(PAGE_BYTES, sizes[region] - start))


def _regions(regions: Iterable[MemoryRegion]) -> tuple[MemoryRegion, ...]:
    listed = tuple(regions)
    if not all(isinstance(r, MemoryRegion) for r in listed):
        raise InvalidValueError("expected MemoryRegions")
    return listed


def busiest_page(
    changes: Mapping[tuple[str, int], int], regions: Iterable[MemoryRegion]
) -> GridPage | None:
    """The page with the most changed bytes, from ``changes`` (the count for each region and
    page start); ties: the region listed first, then the lowest address. None when nothing
    changed. Every page counted must be a page of a listed region."""
    listed = _regions(regions)
    if not isinstance(changes, Mapping):
        raise InvalidValueError(f"expected changes by page, got {changes!r}")
    order = {r.name: i for i, r in reversed(list(enumerate(listed)))}
    sizes = {r.name: r.size for r in listed}
    counted: dict[tuple[str, int], int] = {}
    for key, count in changes.items():
        if not (isinstance(key, tuple) and len(key) == 2 and isinstance(key[0], str)):
            raise InvalidValueError(f"a page is (region, start), got {key!r}")
        region, start = key
        if region not in sizes:
            raise InvalidValueError(f"no region {region!r} is listed")
        _whole(start, "a page's start", 0)
        if start % PAGE_BYTES or start >= sizes[region]:
            raise InvalidValueError(f"{start:#x} is not the start of a page of {region!r}")
        if _whole(count, "a count of changed bytes", 0):
            counted[(region, start)] = count
    if not counted:
        return None
    region, start = min(counted, key=lambda p: (-counted[p], order[p[0]], p[1]))
    return GridPage(region, start, min(PAGE_BYTES, sizes[region] - start))


def _named_in(named: tuple[Readout, ...], listed: tuple[MemoryRegion, ...]) -> bool:
    """Whether any named value lies in one of the listed regions (as ``pick_page`` counts)."""
    sizes = {r.name: r.size for r in listed}
    return any(r.region in sizes and r.address < sizes[r.region] for r in named)


def named_on(page: GridPage, shown: Iterable[Readout]) -> tuple[Named, ...]:
    """The named values on ``page``, each with the bytes it covers there."""
    if not isinstance(page, GridPage):
        raise InvalidValueError(f"expected a GridPage, got {page!r}")
    out = []
    for r in _readouts(shown):
        first, last = max(r.address, page.start), min(r.address + r.size, page.end)
        if r.region == page.region and first < last:
            out.append(Named(r.name, r.place, first - page.start, last - first))
    return tuple(out)


class MemoryWatch:
    """Looks at the page holding the named values, through the adapter, and remembers the
    bytes it saw to mark the ones that change.

    While no named value lies in any listed region it surveys (T-718): at its first such look and
    then every ``SURVEY_S`` seconds of ``clock`` it reads whole every listed region of at most
    ``SURVEY_MOST`` bytes and counts, page by page, the bytes changed since the last survey. It
    shows the busiest page found, keeps it while nothing changes, and moves only to a page that
    changed more than the shown one in the newest survey. Before any survey has seen a change
    the page is ``pick_page``'s."""

    def __init__(
        self, adapter: EmulatorAdapter, clock: Callable[[], float] = time.monotonic
    ) -> None:
        if not isinstance(adapter, EmulatorAdapter):
            raise InvalidValueError(f"expected an EmulatorAdapter, got {adapter!r}")
        if not callable(clock):
            raise InvalidValueError("clock must be a function that gives seconds")
        self.adapter = adapter
        self.clock = clock
        self._last: tuple[GridPage, bytes] | None = None
        self._surveyed_at: float | None = None  # when the last survey was made
        self._surveyed: dict[str, bytes] = {}  # each region as the last survey read it
        self._busy: GridPage | None = None  # the page chosen by the surveys

    def _survey(self, listed: tuple[MemoryRegion, ...]) -> None:
        """Read every listed region small enough whole, if a survey is due, and choose the
        busiest page. A region that can't be read is left out; nothing is raised."""
        now = self.clock()
        if self._surveyed_at is not None and now - self._surveyed_at < SURVEY_S:
            return
        self._surveyed_at = now
        changes: dict[tuple[str, int], int] = {}
        read: dict[str, bytes] = {}
        for region in listed:
            if region.size > SURVEY_MOST:
                continue
            try:
                data = self.adapter.read_memory(region.name, 0, region.size)
            except GoblinError:  # left out of this survey; the others are still judged
                continue
            read[region.name] = data
            before = self._surveyed.get(region.name)
            if before is None or len(before) != len(data):
                continue
            for start in range(0, len(data), PAGE_BYTES):
                now_page, old = data[start : start + PAGE_BYTES], before[start : start + PAGE_BYTES]
                if now_page != old:
                    changes[(region.name, start)] = sum(
                        a != b for a, b in zip(now_page, old, strict=True)
                    )
        self._surveyed = read
        best = busiest_page(changes, listed)
        if best is None:
            return  # nothing changing (a paused game): the page stays
        shown = self._busy
        if shown is None or changes[(best.region, best.start)] > changes.get(
            (shown.region, shown.start), 0
        ):
            self._busy = best

    def _surveyed_page(self, listed: tuple[MemoryRegion, ...]) -> GridPage | None:
        """The page the surveys chose, if it is still in the listed memory."""
        busy = self._busy
        size = {r.name: r.size for r in listed}.get(busy.region) if busy is not None else None
        if busy is None or size is None or busy.start >= size:
            return None
        return GridPage(busy.region, busy.start, min(PAGE_BYTES, size - busy.start))

    def look(self, shown: Iterable[Readout]) -> Grid | None:
        """The page now; None if the emulator can't read memory or has none."""
        named = _readouts(shown)
        caps = self.adapter.capabilities
        if not caps.supports(Capability.READ_MEMORY):
            return None
        listed = caps.regions
        page = pick_page(named, listed)
        if page is None:
            return None
        if not _named_in(named, listed):  # nothing named yet: where memory changes (T-718)
            self._survey(listed)
            page = self._surveyed_page(listed) or page
        data: bytes | None = None
        with contextlib.suppress(GoblinError):  # shown as "can't read"; the lab carries on
            data = self.adapter.read_memory(page.region, page.start, page.size)
        changed: frozenset[int] = frozenset()
        if data is not None:
            if self._last is not None and self._last[0] == page:
                before = self._last[1]
                changed = frozenset(i for i in range(page.size) if data[i] != before[i])
            self._last = (page, data)
        return Grid(page, data, named_on(page, named), changed)
