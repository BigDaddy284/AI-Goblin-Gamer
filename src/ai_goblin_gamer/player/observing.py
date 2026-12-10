"""What the player's network sees of the game (T-734 Part D).

The observation is made only from the game's memory and the values the lab named itself:
the bytes of the watched memory areas, at most ``OBS_MOST`` bytes in all, each area taken
whole (first the areas that hold a named value, smallest first, then the other watched areas,
smallest first, while the total still fits), each byte divided by 255; then each named value
scaled to the range the lab has seen it in; then the last action, one-hot.

The named values (T-748d6): where step 2 proved the value that goes down at a setback (a
confirmed, not imported setback finding, ``setback_place``), that value first, labelled
``SETBACK``, its range the finding's lowest and highest, and **no** value for lives or health
(the older, indirect method names them without proof); then each progress value and the game
score. With no proven setback value: lives and health as named, then each progress value and
the game score, as before. How to make it is kept as an ``ObservationSpec``, plain
data the network keeps beside its weights, so the same inputs are made wherever the network
is used.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.player.network import Array
from ai_goblin_gamer.understanding import (
    Notebook,
    Role,
    Watched,
    score_place,
    setback_place,
    value_places,
    watch_role,
    watched_at,
)
from ai_goblin_gamer.understanding.places import usable

OBS_MOST = 4096
PROGRESS = "progress: "
LIVES, HEALTH, SCORE = "lives", "health", "game score"
SETBACK = "setback"  # the value step 2 proved goes down at a setback (T-748d6)


@dataclass(frozen=True, slots=True)
class NamedValue:
    """A value the lab named, where it is, and the range it was seen in."""

    label: str  # "setback", "lives", "health", "game score" or "progress: <subject>"
    watched: Watched
    low: int
    high: int

    def scaled(self, value: int) -> float:
        return (value - self.low) / (self.high - self.low)

    def to_data(self) -> dict[str, Any]:
        w = self.watched
        return {
            "label": self.label,
            "subject": w.subject,
            "region": w.region,
            "address": w.address,
            "size": w.size,
            "order": w.order,
            "low": self.low,
            "high": self.high,
        }

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> NamedValue:
        try:
            watched = Watched(
                data["subject"], data["region"], data["address"], data["size"], data["order"]
            )
            low, high = data["low"], data["high"]
            if not all(isinstance(v, int) and not isinstance(v, bool) for v in (low, high)):
                raise InvalidValueError("a named value's range must be whole numbers")
            if high <= low:
                raise InvalidValueError("a named value's range must be above its low end")
            return cls(str(data["label"]), watched, low, high)
        except (KeyError, TypeError) as exc:
            raise InvalidValueError(f"a named value is damaged: {exc}") from exc


def read_value(memory: Mapping[str, bytes], watched: Watched) -> int | None:
    data = memory.get(watched.region)
    if data is None or watched.address + watched.size > len(data):
        return None
    raw = data[watched.address : watched.address + watched.size]
    return int.from_bytes(raw, "big" if watched.order == "big" else "little")


@dataclass(frozen=True, slots=True)
class ObservationSpec:
    areas: tuple[tuple[str, int], ...]  # (memory area, size), in the order they are seen
    values: tuple[NamedValue, ...]
    actions: tuple[str, ...]  # the actions' names, for the last action seen

    def names(self) -> tuple[str, ...]:
        """One name for each input, in order: the network's layout."""
        names = [f"{area} 0x{i:04X}" for area, size in self.areas for i in range(size)]
        names += [f"value {v.label} ({v.watched.subject})" for v in self.values]
        names += [f"last action: {a}" for a in self.actions]
        return tuple(names)

    @property
    def size(self) -> int:
        return sum(s for _, s in self.areas) + len(self.values) + len(self.actions)

    def read(self, adapter: EmulatorAdapter) -> dict[str, bytes]:
        """The memory the observation is made from: each area whole, and the bytes of each
        named value outside them (read where they are; the rest of their area isn't)."""
        memory = {area: adapter.read_memory(area, 0, size) for area, size in self.areas}
        for value in self.values:
            w = value.watched
            if w.region not in memory:
                raw = adapter.read_memory(w.region, w.address, w.size)
                memory[f"{w.region}@{w.address}"] = raw
        return memory

    def value(self, memory: Mapping[str, bytes], named: NamedValue) -> int | None:
        w = named.watched
        if w.region in memory:
            return read_value(memory, w)
        raw = memory.get(f"{w.region}@{w.address}")
        if raw is None:
            return None
        return int.from_bytes(raw, "big" if w.order == "big" else "little")

    def observe(self, memory: Mapping[str, bytes], last_action: int | None) -> Array:
        parts: list[Array] = []
        for area, size in self.areas:
            data = memory.get(area)
            if data is None or len(data) != size:
                raise InvalidValueError(f"the observation needs all {size} bytes of {area}")
            parts.append(np.frombuffer(data, dtype=np.uint8).astype(np.float64) / 255.0)
        values = []
        for named in self.values:
            value = self.value(memory, named)
            values.append(0.0 if value is None else named.scaled(value))
        parts.append(np.asarray(values, dtype=np.float64))
        last = np.zeros(len(self.actions))
        if last_action is not None:
            last[last_action] = 1.0
        parts.append(last)
        return np.concatenate(parts)

    def to_data(self) -> dict[str, Any]:
        return {
            "areas": [[a, s] for a, s in self.areas],
            "values": [v.to_data() for v in self.values],
            "actions": list(self.actions),
        }

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> ObservationSpec:
        try:
            areas = tuple((str(a), int(s)) for a, s in data["areas"])
            values = tuple(NamedValue.from_data(v) for v in data["values"])
            actions = tuple(str(a) for a in data["actions"])
        except (KeyError, TypeError, ValueError) as exc:
            raise InvalidValueError(f"the network's observation is damaged: {exc}") from exc
        return cls(areas, values, actions)


def watched_areas(adapter: EmulatorAdapter) -> tuple[tuple[str, int], ...]:
    """The memory areas the lab watches (the writable ones, or all when none is), and sizes."""
    regions = adapter.capabilities.regions
    chosen = [r for r in regions if r.writable] or list(regions)
    return tuple((r.name, r.size) for r in chosen)


def _range(place: Mapping[str, Any], size: int) -> tuple[int, int]:
    """The range the value was seen in, from what the lab recorded about it."""
    low = place.get("min")
    high = place.get("max")
    if not (isinstance(low, int) and isinstance(high, int)):
        seen = place.get("values")
        if isinstance(seen, list | tuple) and seen and all(isinstance(v, int) for v in seen):
            low, high = min(seen), max(seen)
        elif isinstance(place.get("first"), int) and isinstance(place.get("last"), int):
            low = min(place["first"], place["last"])
            high = max(place["first"], place["last"])
        else:
            low, high = 0, (1 << (8 * size)) - 1
    if high <= low:
        high = low + 1
    return int(low), int(high)


def named_values(notebook: Notebook) -> tuple[NamedValue, ...]:
    """The proven setback value (and then neither lives nor health) or else lives and health,
    then each progress value and the game score, as far as the lab named them (the module's
    text says the rule)."""
    places = value_places(notebook)
    found: list[NamedValue] = []
    setback = setback_place(notebook)
    if setback is not None:
        named, where = setback
        proven = watched_at(named, where)
        found.append(NamedValue(SETBACK, proven, *_range(where, proven.size)))
    else:
        for label, role in ((LIVES, Role.LIVES), (HEALTH, Role.HEALTH)):
            watched = watch_role(notebook, role)
            if watched is not None:
                place = places.get(watched.subject, {})
                found.append(NamedValue(label, watched, *_range(place, watched.size)))
    for finding in notebook:
        if not finding.subject.startswith(PROGRESS) or not usable(finding):
            continue
        subject = finding.subject.removeprefix(PROGRESS)
        at = places.get(subject)
        if at is not None and "region" in at:
            watched = watched_at(subject, at)
            found.append(NamedValue(finding.subject, watched, *_range(at, watched.size)))
    score = score_place(notebook)
    if score is not None:
        subject, where = score
        watched = watched_at(subject, where)
        found.append(NamedValue(SCORE, watched, *_range(places.get(subject, {}), watched.size)))
    return tuple(found)


def observation_spec(
    adapter: EmulatorAdapter, notebook: Notebook, actions: Sequence[str]
) -> ObservationSpec:
    """How the network sees this game, by the rule in the module's docstring."""
    values = named_values(notebook)
    holding = {v.watched.region for v in values}
    areas = watched_areas(adapter)
    first = sorted((a for a in areas if a[0] in holding), key=lambda a: a[1])
    rest = sorted((a for a in areas if a[0] not in holding), key=lambda a: a[1])
    chosen: list[tuple[str, int]] = []
    total = 0
    for name, size in first:
        if total + size <= OBS_MOST:
            chosen.append((name, size))
            total += size
    for name, size in rest:
        if total + size > OBS_MOST:
            break
        chosen.append((name, size))
        total += size
    return ObservationSpec(tuple(chosen), values, tuple(actions))
