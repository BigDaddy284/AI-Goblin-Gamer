"""The game's memory as show mode draws it (DESIGN.md §6.1): one page, the named values on it.

No Qt here. The page is read through the adapter like any other read: nothing is written, and
nothing about any game is written in; the named values are the lab's own readouts.
"""

from __future__ import annotations

import contextlib
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.core import Capability, GoblinError, InvalidValueError, MemoryRegion
from ai_goblin_gamer.ui.vision import Readout

PAGE_BYTES = 256
ROW_BYTES = 16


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
    listed = tuple(regions)
    if not all(isinstance(r, MemoryRegion) for r in listed):
        raise InvalidValueError("expected MemoryRegions")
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
    bytes it saw to mark the ones that change."""

    def __init__(self, adapter: EmulatorAdapter) -> None:
        if not isinstance(adapter, EmulatorAdapter):
            raise InvalidValueError(f"expected an EmulatorAdapter, got {adapter!r}")
        self.adapter = adapter
        self._last: tuple[GridPage, bytes] | None = None

    def look(self, shown: Iterable[Readout]) -> Grid | None:
        """The page now; None if the emulator can't read memory or has none."""
        named = _readouts(shown)
        caps = self.adapter.capabilities
        if not caps.supports(Capability.READ_MEMORY):
            return None
        page = pick_page(named, caps.regions)
        if page is None:
            return None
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
