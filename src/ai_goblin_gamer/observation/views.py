"""Memory areas that only show the bytes of another area (T-704, decision A-030; T-723).

An emulator may offer the same memory more than once: one area that is the game's own memory,
and a larger one (a whole address space, say) that shows those bytes again, once or several
times over. Watching both makes the lab do its work twice and name the same value twice.
Which areas are such views is never assumed: it is found by reading them.

The rule: area A is shown in a larger area B when, at every one of the moments sampled, A's
bytes appear whole inside B at one same offset, A having changed between those moments in at
least ``MIN_CHANGING`` of its bytes (an area that never changes proves nothing, and neither
does a chance match). The areas are decided smallest first. B is a view only when the areas
already decided not to be views, smaller than B, that are shown in it cover all but at most
``MOST_UNWATCHED`` of B's changing bytes: a view shows nothing of its own. An area that is
shown in a larger one may be a copy of part of it, made by the game or the console every frame
(T-723): then the larger area is the game's own memory, not a view, and it is kept. An area
that changes in no byte at all is never a view. A view is never shown in a larger area: the
areas it shows are. The bytes of a view that changed but lie outside every area it shows are
counted, so what leaving it out costs is said, never hidden; an area kept for bytes of its own
is said too, with how many.

Amended 2026-12-06 (T-729): a stretch of B may also be a window onto read-only memory that can
be switched: what it shows at one moment is a stretch of an area the emulator says can't be
written, whose bytes never changed between the moments, and at another moment another stretch
of it. B is cut into blocks of ``WINDOW_BLOCK`` bytes from its start (a shorter last piece is
never a window); a block in which some byte changed is a window onto such an area when, at every
moment, its bytes appear whole somewhere in that area (the place may differ from moment to
moment) and at one moment at least it holds ``WINDOW_VARIETY`` different byte values or more
(a blank block proves nothing). Its changing bytes then count as covered, as if inside a shown
area. B is a view when it shows at least one smaller kept area or one window and all but at
most ``MOST_UNWATCHED`` of its changing bytes are covered. B is never a source of its own
windows.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle
from ai_goblin_gamer.core import Capability, GoblinError, InvalidValueError, MemoryRegion

MIN_CHANGING = 16  # bytes of A that must change between the moments for A to prove anything
MOST_UNWATCHED = 64  # changing bytes of B in no area it shows, at most, for B to be a view
WINDOW_BLOCK = 256  # B is looked at in blocks of this many bytes for windows onto read-only areas
WINDOW_VARIETY = 16  # different byte values a block must hold at one moment to prove a window
DEFAULT_MOMENTS = 8
DEFAULT_FRAMES = 10


def _whole(value: object, name: str, least: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise InvalidValueError(f"{name} must be a whole number of at least {least}, got {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class View:
    """An area (``region``, B) that shows the bytes of other areas.

    ``shows``: each area A it shows, with every offset in B at which A's bytes appeared at all
    the moments. ``windows``: each read-only area that blocks of B were windows onto, with how
    many blocks (T-729), in the emulator's order. ``changed``: bytes of B that differed between
    any two moments. ``covered``: how many of those lie inside some shown A or some window, so
    ``changed - covered`` is what is no longer watched once B is left out. An area kept for
    bytes of its own (``Views.kept``) is said the same way: there ``changed - covered`` are its
    own. A view shows at least one area or one window.
    """

    region: str
    shows: tuple[tuple[str, tuple[int, ...]], ...]
    changed: int
    covered: int
    windows: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.region, str) or not self.region.strip():
            raise InvalidValueError("a view's region must be non-empty text")
        if not isinstance(self.shows, tuple) or not isinstance(self.windows, tuple):
            raise InvalidValueError("a view's shows and windows must be tuples")
        if not self.shows and not self.windows:
            raise InvalidValueError("a view must show at least one other area or window")
        for window in self.windows:
            if (
                not isinstance(window, tuple)
                or len(window) != 2
                or not isinstance(window[0], str)
                or not window[0].strip()
                or window[0] == self.region
                or isinstance(window[1], bool)
                or not isinstance(window[1], int)
                or window[1] < 1
            ):
                raise InvalidValueError(
                    f"each window is (another area, how many blocks, at least 1): {window!r}"
                )
        if len({name for name, _ in self.windows}) != len(self.windows):
            raise InvalidValueError("each read-only area is listed once among the windows")
        for shown in self.shows:
            if (
                not isinstance(shown, tuple)
                or len(shown) != 2
                or not isinstance(shown[0], str)
                or not shown[0].strip()
                or shown[0] == self.region
                or not isinstance(shown[1], tuple)
                or not shown[1]
                or not all(
                    isinstance(o, int) and not isinstance(o, bool) and o >= 0 for o in shown[1]
                )
            ):
                raise InvalidValueError(
                    f"each shown area is (another area, its offsets): {shown!r}"
                )
        _whole(self.changed, "changed", 0)
        _whole(self.covered, "covered", 0)
        if self.covered > self.changed:
            raise InvalidValueError("covered can't be more than changed")

    @property
    def unwatched(self) -> int:
        """Changing bytes of this area that are in no area it shows: no longer watched."""
        return self.changed - self.covered


class Views(tuple[View, ...]):
    """The views found (each a ``View``), smallest area first, ties in the emulator's order.

    ``kept``: the areas found to show other areas but kept, because more than
    ``MOST_UNWATCHED`` changing bytes of them are their own (their ``unwatched``), in the same
    order. It compares as the tuple of views alone.
    """

    kept: tuple[View, ...]

    def __new__(cls, views: Iterable[View] = (), kept: Iterable[View] = ()) -> Views:
        made = super().__new__(cls, tuple(views))
        made.kept = tuple(kept)
        if not all(isinstance(v, View) for v in (*made, *made.kept)):
            raise InvalidValueError("views and kept areas must be Views")
        if any(k.unwatched <= MOST_UNWATCHED for k in made.kept):
            raise InvalidValueError(
                f"an area is kept only for more than {MOST_UNWATCHED} changing bytes of its own"
            )
        return made

    def __repr__(self) -> str:
        return f"Views({tuple(self)!r}, kept={self.kept!r})"


def find_views(
    adapter: EmulatorAdapter, *, moments: int = DEFAULT_MOMENTS, frames: int = DEFAULT_FRAMES
) -> Views:
    """The memory areas that show other areas' bytes, found by reading every area.

    From the current moment, every area is read whole at ``moments`` moments, ``frames``
    frames apart, a different button held for each stretch between moments (the pad's buttons
    in order, round and round; none if there are none), so that memory changes. The game is
    then put back where it was, with nothing held, also when the emulator fails part-way (the
    error reaches the caller). Nothing is written. An area that can't be read is neither shown
    nor a view. The rule is ``judge``'s.
    """
    if not isinstance(adapter, EmulatorAdapter):
        raise InvalidValueError(f"expected an EmulatorAdapter, got {adapter!r}")
    _whole(moments, "moments", 2)
    _whole(frames, "frames", 1)
    caps = adapter.capabilities
    for needed in (Capability.READ_MEMORY, Capability.FRAME_ADVANCE, Capability.SAVE_STATES):
        caps.require(needed)
    pressing = caps.supports(Capability.INPUT)
    buttons = caps.buttons if pressing else ()
    regions = caps.regions
    seen: dict[str, list[bytes]] = {r.name: [] for r in regions}
    unreadable: set[str] = set()
    start = adapter.save_state()
    try:
        for moment in range(moments):
            if moment:
                if pressing:
                    adapter.set_buttons([buttons[(moment - 1) % len(buttons)]] if buttons else [])
                adapter.advance_frames(frames)
            for region in regions:
                if region.name in unreadable:
                    continue
                try:
                    seen[region.name].append(adapter.read_memory(region.name, 0, region.size))
                except GoblinError:
                    unreadable.add(region.name)
    except BaseException:
        with contextlib.suppress(GoblinError):
            _put_back(adapter, start, pressing)
        raise
    _put_back(adapter, start, pressing)
    readable = [r for r in regions if r.name not in unreadable]
    return judge(readable, {r.name: seen[r.name] for r in readable})


def _put_back(adapter: EmulatorAdapter, start: StateHandle, pressing: bool) -> None:
    """Let go of every button, load the moment it started from, and free that state."""
    try:
        if pressing:
            adapter.set_buttons(())
        adapter.load_state(start)
    finally:
        adapter.release_state(start)


def _changed(snapshots: Sequence[bytes]) -> np.ndarray:
    """Which bytes differed between any two of the snapshots, as booleans."""
    rows = np.array([np.frombuffer(s, dtype=np.uint8) for s in snapshots])
    flags: np.ndarray = (rows != rows[0]).any(axis=0)
    return flags


def _offsets(big: Sequence[bytes], small: Sequence[bytes]) -> tuple[int, ...]:
    """Every offset in ``big`` at which ``small`` appears whole at all moments."""
    first, needle = big[0], small[0]
    found = []
    at = first.find(needle)
    while at >= 0:
        found.append(at)
        at = first.find(needle, at + 1)
    end = len(needle)
    return tuple(
        o
        for o in found
        if all(b[o : o + end] == s for b, s in zip(big[1:], small[1:], strict=True))
    )


def _window_sources(
    regions: Sequence[MemoryRegion],
    seen: Mapping[str, Sequence[bytes]],
    changed: Mapping[str, np.ndarray],
) -> list[MemoryRegion]:
    """The areas a window may show, in the order given: ones the emulator says can't be
    written, at least ``WINDOW_BLOCK`` bytes long, whose bytes never changed between the
    moments."""
    return [
        r
        for r in regions
        if not r.writable
        and r.size >= WINDOW_BLOCK
        and len(seen[r.name]) > 0
        and not changed[r.name].any()
    ]


def _windows(
    big: MemoryRegion,
    snapshots: Sequence[bytes],
    moved: np.ndarray,
    sources: Sequence[MemoryRegion],
    seen: Mapping[str, Sequence[bytes]],
) -> tuple[list[tuple[str, int]], np.ndarray]:
    """The blocks of ``big`` that are windows onto one of ``sources`` (the first that fits, in
    the order given), counted by source, and which bytes of ``big`` they hold."""
    inside = np.zeros(big.size, dtype=bool)
    counts: dict[str, int] = {}
    others = [s for s in sources if s.name != big.name]  # B is never its own source
    if not others:
        return [], inside
    for start in range(0, big.size - WINDOW_BLOCK + 1, WINDOW_BLOCK):
        end = start + WINDOW_BLOCK
        if not moved[start:end].any():
            continue  # a block that never changed: nothing to cover
        blocks = [snap[start:end] for snap in snapshots]
        if max(len(set(block)) for block in blocks) < WINDOW_VARIETY:
            continue  # a blank block proves nothing
        for source in others:
            content = seen[source.name][0]  # it never changed
            if all(content.find(block) >= 0 for block in blocks):
                counts[source.name] = counts.get(source.name, 0) + 1
                inside[start:end] = True
                break
    return [(s.name, counts[s.name]) for s in others if s.name in counts], inside


def judge(regions: Sequence[MemoryRegion], seen: Mapping[str, Sequence[bytes]]) -> Views:
    """The views among ``regions``, from each one's bytes at the same moments (``seen``).

    The areas are decided in order of size, smallest first (ties: the order given). An area B
    is a view when the areas already decided not to be views, smaller than B, that are shown
    in it (each changing in at least ``MIN_CHANGING`` bytes and appearing whole in B at one
    offset at every moment) cover all but at most ``MOST_UNWATCHED`` of B's changing bytes.
    Otherwise B is kept, and may be shown in larger areas: a smaller area shown in B may be a
    copy of part of B, made by the game or the console every frame, and then B is the game's
    own memory, not a view (T-723). Blocks of B that are windows onto a read-only area (see the
    module's notes, T-729) count as covered too, and B may be a view of windows alone. An area
    that changes in no byte is never a view. The views, and the areas kept though they show
    others (``Views.kept``), come smallest first.
    """
    order = sorted(regions, key=lambda r: r.size)  # stable: ties keep the order given
    changed = {r.name: _changed(seen[r.name]) for r in order}
    sources = _window_sources(regions, seen, changed)  # the emulator's order
    kept: list[MemoryRegion] = []  # decided not to be views, smallest first
    views: list[View] = []
    showing: list[View] = []
    for big in order:
        moved = changed[big.name]
        shown = []
        windows: list[tuple[str, int]] = []
        inside = np.zeros(big.size, dtype=bool)
        if moved.any():
            for small in kept:
                if small.size >= big.size or int(changed[small.name].sum()) < MIN_CHANGING:
                    continue
                offsets = _offsets(seen[big.name], seen[small.name])
                if offsets:
                    shown.append((small, offsets))
            windows, inside = _windows(big, seen[big.name], moved, sources, seen)
        if not shown and not windows:
            kept.append(big)
            continue
        for small, offs in shown:
            for o in offs:
                inside[o : o + small.size] = True
        view = View(
            big.name,
            tuple((small.name, offs) for small, offs in shown),
            int(moved.sum()),
            int((moved & inside).sum()),
            tuple(windows),
        )
        if view.unwatched <= MOST_UNWATCHED:
            views.append(view)
        else:
            kept.append(big)
            showing.append(view)
    return Views(views, showing)
