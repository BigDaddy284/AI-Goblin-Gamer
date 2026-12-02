"""AI vision (DESIGN.md §6.1): the values the lab has named, read live, and how fast it plays.

No Qt here. Only the lab's own findings name a readout: nothing about any game is written in.
"""

from __future__ import annotations

import contextlib
import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.core import Capability, GoblinError, InvalidValueError
from ai_goblin_gamer.ui.wording import Wording
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    HIT_KIND,
    SETTING,
    Notebook,
    Role,
    role_place,
)
from ai_goblin_gamer.understanding.countdowns import COUNTDOWN
from ai_goblin_gamer.understanding.places import first_details, usable

if TYPE_CHECKING:
    from ai_goblin_gamer.ui.memory_grid import Grid

MOST_READOUTS = 6  # small readouts along the screen's edge, not a wall of numbers
NOMINAL_FPS = 60  # real time: the frames a second most retro systems show (A-020)
REAL_TIME_MARGIN = 1.05  # at or under this many times real time, there is no badge
SPEED_WINDOW_S = 1.0  # the speed is measured over about the last second
CANT_READ = "can't read"


@dataclass(frozen=True, slots=True)
class Readout:
    """One named value to read out: its plain name and where it is."""

    name: str
    place: str  # "RAM 0x01D7"
    region: str
    address: int
    size: int
    order: str  # "little" or "big"

    def __post_init__(self) -> None:
        for field in ("name", "place", "region"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise InvalidValueError(f"a readout's {field} is text, got {value!r}")
        for field, least in (("address", 0), ("size", 1)):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < least:
                raise InvalidValueError(f"a readout's {field} must be a whole number >= {least}")
        if self.order not in ("little", "big"):
            raise InvalidValueError(f"byte order is little or big, got {self.order!r}")


@dataclass(frozen=True, slots=True)
class Vision:
    """What the lab sees at one moment: each readout's value (None: it couldn't be read),
    how many times faster than real time it plays (None: not measured yet), and the page of
    memory holding the named values (None: the emulator can't read memory)."""

    values: tuple[tuple[Readout, int | None], ...] = ()
    speed: float | None = None
    memory: Grid | None = None  # the page of memory holding the named values (T-611)

    def texts(self) -> tuple[str, ...]:
        """ "health: 3", one a readout; "health: can't read" when it couldn't be."""
        return tuple(f"{r.name}: {CANT_READ if v is None else v}" for r, v in self.values)

    @property
    def badge(self) -> str | None:
        return badge_text(self.speed)


def badge_text(speed: float | None) -> str | None:
    """ "2x speed" when faster than real time; None at or under it, or not measured."""
    if speed is None:
        return None
    if isinstance(speed, bool) or not isinstance(speed, int | float) or not math.isfinite(speed):
        raise InvalidValueError(f"speed must be a number, got {speed!r}")
    if speed <= REAL_TIME_MARGIN:
        return None
    shown = f"{speed:.1f}".removesuffix(".0") if speed < 10 else f"{round(speed):,}"
    return f"{shown}x speed"


class SpeedGauge:
    """How many times faster than real time the lab plays, over about the last second.

    Told the total frames played now and then (``note``); ``clock`` gives seconds.
    """

    def __init__(self, fps: int = NOMINAL_FPS) -> None:
        if isinstance(fps, bool) or not isinstance(fps, int) or fps < 1:
            raise InvalidValueError(f"fps must be a whole number of at least 1, got {fps!r}")
        self.fps = fps
        self._seen: deque[tuple[float, int]] = deque()

    def note(self, frames: int, now: float) -> float | None:
        """The speed since about a second ago, given ``frames`` played in all at ``now``."""
        if isinstance(frames, bool) or not isinstance(frames, int) or frames < 0:
            raise InvalidValueError(f"frames must be a whole number >= 0, got {frames!r}")
        if isinstance(now, bool) or not isinstance(now, int | float) or not math.isfinite(now):
            raise InvalidValueError(f"now must be a number of seconds, got {now!r}")
        if self._seen and (now < self._seen[-1][0] or frames < self._seen[-1][1]):
            raise InvalidValueError("time and frames only go forward")
        self._seen.append((now, frames))
        while len(self._seen) > 1 and now - self._seen[1][0] >= SPEED_WINDOW_S:
            self._seen.popleft()  # keep one sample at least a second old
        then, before = self._seen[0]
        if now <= then:
            return None
        return (frames - before) / (now - then) / self.fps


def _order(notebook: Notebook, region: str, address: int) -> str:
    """The byte order the lab's own evidence gives for the value at that place."""
    for finding in notebook:
        for evidence in finding.evidence:
            details = evidence.details
            same = details.get("region") == region and details.get("address") == address
            if same and details.get("order") in ("little", "big"):
                return str(details["order"])
    return "little"


def _named_places(notebook: Notebook, wording: Wording) -> Iterable[str]:
    """The places the lab named itself, most telling first."""
    for role in Role:
        finding = notebook.get(role.subject)
        named = role_place(notebook, role)
        if finding is not None and named is not None and usable(finding):
            yield named[0]
    level = notebook.get(END_OF_LEVEL)
    details = first_details(level) if level is not None and usable(level) else None
    if details is not None and isinstance(details.get("value_subject"), str):
        yield details["value_subject"]
    for prefix in (SETTING, COUNTDOWN, HIT_KIND):
        found = [f for f in notebook if f.subject.startswith(prefix) and usable(f)]
        places = [f.subject.removeprefix(prefix) for f in found]
        spans = {p: s for p in places if (s := wording.span(p)) is not None}
        yield from sorted(spans, key=spans.__getitem__)


def readouts(notebook: Notebook, most: int = MOST_READOUTS) -> tuple[Readout, ...]:
    """The values the lab has named, in the Map's order, at most ``most`` of them."""
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    if isinstance(most, bool) or not isinstance(most, int) or most < 0:
        raise InvalidValueError(f"most must be a whole number >= 0, got {most!r}")
    wording = Wording(notebook)
    out: dict[str, Readout] = {}
    for place in _named_places(notebook, wording):
        span = wording.span(place)
        if span is None:  # pragma: no cover - every named place is one
            continue
        region, start, end = span
        size = end - start + 1
        order = _order(notebook, region, start)
        name = wording.name(place).removeprefix("the ")  # "level counter: 2"
        out[place] = Readout(name, place, region, start, size, order)
    return tuple(out.values())[:most]


def read_values(
    adapter: EmulatorAdapter, shown: Iterable[Readout]
) -> tuple[tuple[Readout, int | None], ...]:
    """Each readout's value now, one read each; None for one that couldn't be read.

    An emulator that can't read memory gives none at all.
    """
    if not isinstance(adapter, EmulatorAdapter):
        raise InvalidValueError(f"expected an EmulatorAdapter, got {adapter!r}")
    shown = tuple(shown)
    if not all(isinstance(r, Readout) for r in shown):
        raise InvalidValueError("expected Readouts")
    if not adapter.capabilities.supports(Capability.READ_MEMORY):
        return ()
    values: list[tuple[Readout, int | None]] = []
    for readout in shown:
        value: int | None = None
        with contextlib.suppress(GoblinError):  # shown as "can't read"; the lab carries on
            data = adapter.read_memory(readout.region, readout.address, readout.size)
            value = int.from_bytes(data, "big" if readout.order == "big" else "little")
        values.append((readout, value))
    return tuple(values)
