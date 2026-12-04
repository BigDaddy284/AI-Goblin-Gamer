"""Memory areas that only show the bytes of another area (T-704, decision A-030).

An emulator may offer the same memory more than once: one area that is the game's own memory,
and a larger one (a whole address space, say) that shows those bytes again, once or several
times over. Watching both makes the lab do its work twice and name the same value twice.
Which areas are such views is never assumed: it is found by reading them.

The rule: area B is a view when it is larger than some other area A and, at every one of the
moments sampled, A's bytes appear whole inside B at one same offset, A having changed between
those moments in at least ``MIN_CHANGING`` of its bytes (an area that never changes proves
nothing, and neither does a chance match). The bytes of B that changed but lie outside every
area it shows are counted, so what leaving B out costs is said, never hidden.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle
from ai_goblin_gamer.core import Capability, GoblinError, InvalidValueError, MemoryRegion

MIN_CHANGING = 16  # bytes of A that must change between the moments for A to prove anything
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
    the moments. ``changed``: bytes of B that differed between any two moments. ``covered``: how
    many of those lie inside some shown A, so ``changed - covered`` is what is no longer
    watched once B is left out.
    """

    region: str
    shows: tuple[tuple[str, tuple[int, ...]], ...]
    changed: int
    covered: int

    def __post_init__(self) -> None:
        if not isinstance(self.region, str) or not self.region.strip():
            raise InvalidValueError("a view's region must be non-empty text")
        if not isinstance(self.shows, tuple) or not self.shows:
            raise InvalidValueError("a view must show at least one other area")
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


def find_views(
    adapter: EmulatorAdapter, *, moments: int = DEFAULT_MOMENTS, frames: int = DEFAULT_FRAMES
) -> tuple[View, ...]:
    """The memory areas that show other areas' bytes, found by reading every area.

    From the current moment, every area is read whole at ``moments`` moments, ``frames``
    frames apart, a different button held for each stretch between moments (the pad's buttons
    in order, round and round; none if there are none), so that memory changes. The game is
    then put back where it was, with nothing held, also when the emulator fails part-way (the
    error reaches the caller). Nothing is written. An area that can't be read is neither shown
    nor a view. Views come in the order the emulator lists its areas.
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


def judge(regions: Sequence[MemoryRegion], seen: Mapping[str, Sequence[bytes]]) -> tuple[View, ...]:
    """The views among ``regions``, from each one's bytes at the same moments (``seen``)."""
    changed = {r.name: _changed(seen[r.name]) for r in regions}
    proving = [r for r in regions if int(changed[r.name].sum()) >= MIN_CHANGING]
    shows: dict[str, list[tuple[MemoryRegion, tuple[int, ...]]]] = {}
    for big in regions:
        for small in proving:
            if big.size <= small.size:
                continue
            offsets = _offsets(seen[big.name], seen[small.name])
            if offsets:
                shows.setdefault(big.name, []).append((small, offsets))
    views = []
    for big in regions:
        shown = [
            (small, offs) for small, offs in shows.get(big.name, ()) if small.name not in shows
        ]
        if not shown:
            continue
        inside = np.zeros(big.size, dtype=bool)
        for small, offs in shown:
            for o in offs:
                inside[o : o + small.size] = True
        moved = changed[big.name]
        views.append(
            View(
                big.name,
                tuple((small.name, offs) for small, offs in shown),
                int(moved.sum()),
                int((moved & inside).sum()),
            )
        )
    return tuple(views)
