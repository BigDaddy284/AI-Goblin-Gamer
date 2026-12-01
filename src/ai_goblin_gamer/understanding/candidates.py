"""Candidate values: memory worth testing, found from how bytes behaved (DESIGN.md §3.2).

Nothing here knows what a value means. It reports counters, numbers spread over several
bytes, and other changing values, each as a finding at medium confidence with the recording
as its evidence. Experiments (T-304 onwards) decide what they are.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from ai_goblin_gamer.core import Frame, InvalidValueError
from ai_goblin_gamer.observation.memory_changes import MemoryChanges
from ai_goblin_gamer.observation.recording import Recording
from ai_goblin_gamer.understanding.findings import Confidence, Evidence, EvidenceKind, Finding

MIN_COUNTER_CHANGES = 3
MAX_LISTED_VALUES = 8
MAX_NUMBER_BYTES = 4
EVIDENCE_FRAMES = 10

ByteOrder = Literal["little", "big"]


class CandidateKind(Enum):
    COUNTER = "counter"
    NUMBER = "multi-byte number"
    BOUNDED = "bounded value"


@dataclass(frozen=True, slots=True)
class Candidate:
    """A memory value worth a closer look, with what was seen of it."""

    kind: CandidateKind
    region: str
    address: int
    size: int
    order: ByteOrder | None
    claim: str
    change_frames: tuple[Frame, ...]
    frames_watched: int
    details: Mapping[str, Any] = field(default_factory=dict)

    @property
    def subject(self) -> str:
        if self.size == 1:
            return f"{self.region} 0x{self.address:04X}"
        return f"{self.region} 0x{self.address:04X}-0x{self.address + self.size - 1:04X}"

    def to_finding(self) -> Finding:
        evidence = Evidence(
            EvidenceKind.RECORDING,
            f"watched {self.frames_watched} frames: it {self.claim}",
            frames=self.change_frames[:EVIDENCE_FRAMES],
            details={
                "kind": self.kind.value,
                "region": self.region,
                "address": self.address,
                "size": self.size,
                "order": self.order,
                **self.details,
            },
        )
        return Finding(self.subject, f"it {self.claim}", Confidence.MEDIUM, (evidence,))


def _carry_links(
    values: npt.NDArray[np.int16],
    changed: npt.NDArray[np.bool_],
    low: slice,
    high: slice,
) -> npt.NDArray[np.bool_]:
    """For each (low, high) byte pair: do the two bytes move together as one number?

    Read as one 16-bit number N, a pair is linked when the low byte visibly carries into the
    high byte at least once (the low byte moves against N's direction while the high byte
    moves with it), and the high byte never makes N jump further than the low byte alone
    does. If the high byte moves on every change, N must move at a steady rate instead.
    """
    number = values[:, low].astype(np.int32) + 256 * values[:, high].astype(np.int32)
    step = np.mod(number[1:] - number[:-1] + 32768, 65536) - 32768
    size = np.abs(step)
    low_raw = values[1:, low] - values[:-1, low]
    high_moved, low_moved = changed[:, high], changed[:, low]
    carries = high_moved & low_moved & (step != 0) & (np.sign(low_raw) == -np.sign(step))
    low_only = low_moved & ~high_moved
    largest_with_high = np.where(high_moved, size, 0).max(axis=0, initial=0)
    largest_low_only = np.where(low_only, size, 0).max(axis=0, initial=0)
    smallest_with_high = np.where(high_moved, size, 65536).min(axis=0, initial=65536)
    coupled = ~(high_moved & ~low_moved).any(axis=0)
    steady = coupled & (largest_with_high <= 2 * smallest_with_high)
    linked: npt.NDArray[np.bool_] = carries.any(axis=0) & np.where(
        low_only.any(axis=0), largest_with_high <= largest_low_only, steady
    )
    return linked


def _chains(links: npt.NDArray[np.bool_]) -> list[tuple[int, int]]:
    """(first, last) link-index runs, each cut to at most MAX_NUMBER_BYTES bytes."""
    runs: list[tuple[int, int]] = []
    index = 0
    while index < len(links):
        if not links[index]:
            index += 1
            continue
        start = index
        while index < len(links) and links[index] and index - start < MAX_NUMBER_BYTES - 1:
            index += 1
        runs.append((start, index))  # links start..index-1 join bytes start..index
        if index < len(links) and links[index]:
            index += 1  # a capped run: its last byte can't also start the next one
    return runs


@dataclass(frozen=True, slots=True)
class _Region:
    """The arrays one analysis works from."""

    name: str
    bytes: npt.NDArray[np.uint8]  # records x addresses
    values: npt.NDArray[np.int16]
    changed: npt.NDArray[np.bool_]  # steps x addresses
    step: npt.NDArray[np.int16]  # wrap-aware change per step: 255 -> 0 is +1
    frames: tuple[Frame, ...]  # frame of each record

    @property
    def watched(self) -> int:
        return len(self.frames) - 1

    def frames_where(self, mask: npt.NDArray[np.bool_]) -> tuple[Frame, ...]:
        return tuple(self.frames[int(i) + 1] for i in np.flatnonzero(mask))


def _numbers(data: _Region, used: npt.NDArray[np.bool_]) -> list[Candidate]:
    found: list[Candidate] = []
    if data.bytes.shape[1] < 2:
        return found
    orders: tuple[tuple[ByteOrder, slice, slice], ...] = (
        ("little", slice(0, -1), slice(1, None)),
        ("big", slice(1, None), slice(0, -1)),
    )
    for order, low, high in orders:
        links = _carry_links(data.values, data.changed, low, high)
        for first, last in _chains(links):
            columns = list(range(first, last + 1))
            if used[columns].any():
                continue
            used[columns] = True
            weights = [1 << (8 * i) for i in range(len(columns))]
            if order == "big":
                weights.reverse()
            number: npt.NDArray[np.int64] = np.zeros(len(data.frames), dtype=np.int64)
            for column, weight in zip(columns, weights, strict=True):
                number += data.bytes[:, column].astype(np.int64) * weight
            moved: npt.NDArray[np.bool_] = np.any(data.changed[:, columns], axis=1)
            lo, hi = int(np.min(number)), int(np.max(number))
            start, end = int(number[0]), int(number[-1])
            first_byte = "low" if order == "little" else "high"
            found.append(
                Candidate(
                    CandidateKind.NUMBER,
                    data.name,
                    first,
                    len(columns),
                    order,
                    f"is a number stored in {len(columns)} bytes ({first_byte} byte first), "
                    f"went from {start} to {end} and stayed between {lo} and {hi}",
                    data.frames_where(moved),
                    data.watched,
                    {
                        "first": start,
                        "last": end,
                        "min": lo,
                        "max": hi,
                        "changes": int(moved.sum()),
                    },
                )
            )
    return found


def _counter(data: _Region, address: int) -> Candidate | None:
    moments = np.flatnonzero(data.changed[:, address])
    steps = data.step[moments, address]
    if len(moments) < MIN_COUNTER_CHANGES or not bool((steps == steps[0]).all()):
        return None
    k = int(steps[0])
    gaps = np.diff([data.frames[int(i) + 1].number for i in moments])
    interval: int | None
    if bool((gaps == gaps[0]).all()):
        interval = int(gaps[0])
        how_often = "every frame" if interval == 1 else f"every {interval} frames"
    else:
        how_often, interval = "at irregular times", None
    column = data.bytes[:, address]
    return Candidate(
        CandidateKind.COUNTER,
        data.name,
        address,
        1,
        None,
        f"counts {'up' if k > 0 else 'down'} by {abs(k)} {how_often}",
        data.frames_where(data.changed[:, address]),
        data.watched,
        {
            "step": k,
            "interval": interval,
            "changes": len(moments),
            "first": int(column[0]),
            "last": int(column[-1]),
        },
    )


def _bounded(data: _Region, address: int) -> Candidate:
    distinct = [int(x) for x in np.unique(data.bytes[:, address])]
    lo, hi = distinct[0], distinct[-1]
    if len(distinct) == 2:
        claim = f"switches between {lo} and {hi}"
    elif len(distinct) <= MAX_LISTED_VALUES:
        claim = f"takes {len(distinct)} values: {', '.join(map(str, distinct))}"
    else:
        claim = f"ranges from {lo} to {hi} ({len(distinct)} different values)"
    details: dict[str, Any] = {
        "min": lo,
        "max": hi,
        "distinct": len(distinct),
        "changes": int(data.changed[:, address].sum()),
    }
    if len(distinct) <= MAX_LISTED_VALUES:
        details["values"] = distinct
    return Candidate(
        CandidateKind.BOUNDED,
        data.name,
        address,
        1,
        None,
        claim,
        data.frames_where(data.changed[:, address]),
        data.watched,
        details,
    )


def find_candidates(recording: Recording, region: str) -> tuple[Candidate, ...]:
    """Counters, multi-byte numbers and other changing values in one region, by address."""
    if not isinstance(region, str):
        raise InvalidValueError("region must be a region name")
    changes = MemoryChanges(recording, region)
    if changes.steps == 0:
        return ()
    values = changes.values.astype(np.int16)
    raw = values[1:] - values[:-1]
    data = _Region(
        region,
        changes.values,
        values,
        raw != 0,
        (np.mod(raw + 128, 256) - 128).astype(np.int16),
        tuple(r.frame for r in recording.records),
    )
    used = np.zeros(changes.size, dtype=bool)
    found = _numbers(data, used)
    for address in np.flatnonzero(data.changed.any(axis=0) & ~used):
        a = int(address)
        found.append(_counter(data, a) or _bounded(data, a))
    return tuple(sorted(found, key=lambda c: c.address))
