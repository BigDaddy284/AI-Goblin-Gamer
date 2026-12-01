"""How each memory byte behaved over a recording: raw evidence for mapping (E-3).

Nothing here knows any game: it only compares bytes across frames.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.observation.recording import Recording


@dataclass(frozen=True, slots=True)
class ByteChange:
    region: str
    address: int
    before: int
    after: int


def diff_memory(before: Mapping[str, bytes], after: Mapping[str, bytes]) -> tuple[ByteChange, ...]:
    """Every byte that differs between two memory snapshots, region by region."""
    if set(before) != set(after):
        raise InvalidValueError(
            f"snapshots cover different regions: {sorted(before)} vs {sorted(after)}"
        )
    changes: list[ByteChange] = []
    for region in sorted(before):
        old, new = before[region], after[region]
        if len(old) != len(new):
            raise InvalidValueError(f"region {region!r} changed size: {len(old)} vs {len(new)}")
        a = np.frombuffer(old, dtype=np.uint8)
        b = np.frombuffer(new, dtype=np.uint8)
        for address in np.flatnonzero(a != b):
            changes.append(ByteChange(region, int(address), int(a[address]), int(b[address])))
    return tuple(changes)


class MemoryChanges:
    """Byte-level change analysis of one region across a recording.

    Steps are numbered by record index: step i is the change from record i-1 to record i.
    """

    def __init__(self, recording: Recording, region: str) -> None:
        if region not in recording.regions:
            raise InvalidValueError(f"region {region!r} was not recorded")
        records = recording.records
        if not records:
            raise InvalidValueError("the recording is empty")
        self.region = region
        self.values: npt.NDArray[np.uint8] = np.stack(
            [np.frombuffer(r.memory[region], dtype=np.uint8) for r in records]
        )
        self._changed: npt.NDArray[np.bool_] = self.values[1:] != self.values[:-1]

    @property
    def steps(self) -> int:
        return len(self.values) - 1

    @property
    def size(self) -> int:
        return int(self.values.shape[1])

    def _index(self, index: int, what: str) -> int:
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or not 0 <= index < len(self.values)
        ):
            raise InvalidValueError(f"{what} must be a record index 0-{len(self.values) - 1}")
        return index

    def _address(self, address: int) -> int:
        if (
            isinstance(address, bool)
            or not isinstance(address, int)
            or not 0 <= address < self.size
        ):
            raise InvalidValueError(f"address must be 0-{self.size - 1}, got {address!r}")
        return address

    def change_counts(self) -> npt.NDArray[np.int64]:
        """How many steps changed each byte."""
        counts: npt.NDArray[np.int64] = self._changed.sum(axis=0).astype(np.int64)
        return counts

    def never_changed(self) -> list[int]:
        return [int(a) for a in np.flatnonzero(self.change_counts() == 0)]

    def changed_between(self, start: int, end: int) -> list[int]:
        """Bytes whose value differs between record ``start`` and record ``end``."""
        a, b = self._index(start, "start"), self._index(end, "end")
        return [int(x) for x in np.flatnonzero(self.values[a] != self.values[b])]

    def changed_at(self, step: int) -> list[int]:
        """Bytes that changed in step ``step`` (record step-1 to record step)."""
        if self._index(step, "step") == 0:
            raise InvalidValueError("step 0 is the baseline; steps start at 1")
        return [int(x) for x in np.flatnonzero(self._changed[step - 1])]

    def changed_only_at(self, steps: Iterable[int]) -> list[int]:
        """Bytes that changed at every one of ``steps`` and at no other step."""
        wanted = sorted(set(steps))
        if not wanted:
            raise InvalidValueError("give at least one step")
        for step in wanted:
            if self._index(step, "step") == 0:
                raise InvalidValueError("step 0 is the baseline; steps start at 1")
        mask = np.zeros(self.steps, dtype=bool)
        mask[[s - 1 for s in wanted]] = True
        matches = np.all(self._changed == mask[:, None], axis=0)
        return [int(x) for x in np.flatnonzero(matches)]

    def steady_counters(self, step: int = 1) -> list[int]:
        """Bytes that moved by exactly ``step`` (mod 256) on every frame of the recording."""
        if self.steps == 0:
            return []
        deltas = (self.values[1:].astype(np.int16) - self.values[:-1].astype(np.int16)) % 256
        return [int(x) for x in np.flatnonzero(np.all(deltas == step % 256, axis=0))]

    def history(self, address: int) -> tuple[int, ...]:
        return tuple(int(v) for v in self.values[:, self._address(address)])

    def value_range(self, address: int) -> tuple[int, int]:
        column = self.values[:, self._address(address)]
        return int(np.min(column)), int(np.max(column))

    def distinct_values(self, address: int) -> tuple[int, ...]:
        return tuple(int(v) for v in np.unique(self.values[:, self._address(address)]))
