"""How fast the emulator answers (T-623a): request counts and times, summed up now and then.

The adapter tells ``RequestStats`` about every request it makes. Once at least ``every``
seconds of use have passed, the next request sends one summary line to ``report``: per
command, how many, their average and longest time, and the bytes received; how many frames
the game was run; and how many failed. ``flush`` sends what is left (when the connection
ends). Nothing here talks to the emulator; it only counts.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from ai_goblin_gamer.core import InvalidValueError

EVERY_S = 10.0


@dataclass(slots=True)
class _Tally:
    count: int = 0
    seconds: float = 0.0
    longest: float = 0.0
    received: int = 0
    failed: int = 0


def _size(count: int) -> str:
    if count >= 1_000_000:
        return f"{count / 1_000_000:.1f} MB"
    if count >= 1_000:
        return f"{count / 1_000:.1f} kB"
    return f"{count} B"


def _times(tally: _Tally) -> str:
    average = tally.seconds / tally.count * 1000
    return (
        f"(average {average:.0f} ms, longest {tally.longest * 1000:.0f} ms, "
        f"{_size(tally.received)})"
    )


class RequestStats:
    def __init__(
        self,
        report: Callable[[str], None],
        *,
        every: float = EVERY_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not callable(report) or not callable(clock):
            raise InvalidValueError("report and clock must be callables")
        if isinstance(every, bool) or not isinstance(every, int | float) or every <= 0:
            raise InvalidValueError(f"every must be a positive number of seconds, got {every!r}")
        self._report = report
        self._every = float(every)
        self._clock = clock
        self._tallies: dict[str, _Tally] = {}
        self._began: float | None = None
        self._frames = 0
        self._pictures = _Tally()

    def record(
        self, command: str, seconds: float, received: int, *, ok: bool = True, frames: int = 0
    ) -> None:
        """One request: how long it took, how many bytes came back and how many frames of the
        game it ran."""
        now = self._clock()
        if self._began is None:
            self._began = now - seconds
        tally = self._tallies.setdefault(command, _Tally())
        tally.count += 1
        tally.seconds += seconds
        tally.longest = max(tally.longest, seconds)
        tally.received += received
        tally.failed += 0 if ok else 1
        self._frames += frames
        if now - self._began >= self._every:
            self.flush()

    def picture(self, seconds: float, received: int) -> None:
        """One picture, which comes after its request's reply: how long after, and its size."""
        self._pictures.count += 1
        self._pictures.seconds += seconds
        self._pictures.longest = max(self._pictures.longest, seconds)
        self._pictures.received += received

    def flush(self) -> None:
        """Report what has been counted since the last report (nothing if nothing was)."""
        if self._began is None:
            return
        self._report(self.summary())
        self._tallies = {}
        self._began = None
        self._frames = 0
        self._pictures = _Tally()

    def summary(self) -> str:
        if self._began is None:
            return "EmuHawk: no requests"
        span = self._clock() - self._began
        total = sum(t.count for t in self._tallies.values())
        failed = sum(t.failed for t in self._tallies.values())
        busiest = sorted(self._tallies.items(), key=lambda item: (-item[1].seconds, item[0]))
        parts = [f"{command} {t.count} {_times(t)}" for command, t in busiest]
        ran = f" and ran {self._frames} frames" if self._frames else ""
        line = f"EmuHawk answered {total} requests{ran} in {span:.1f} s: " + ", ".join(parts)
        if self._pictures.count:
            line += f"; then {self._pictures.count} pictures {_times(self._pictures)}"
        return line + (f"; {failed} failed" if failed else "")
