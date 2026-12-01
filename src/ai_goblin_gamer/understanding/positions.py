"""Position: the value two opposite buttons move (DESIGN.md §10 step 2, T-512b3).

The lab knows no button's meaning. From its own control experiments (each button held,
compared with doing nothing from the same moment) it looks for a value that one held button
always moves up and another always moves down. A value with only two states (a facing flag)
is not a position, and neither is a copy of the pad. When more than one value fits, the lab
says it isn't sure rather than pick one.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ai_goblin_gamer.understanding.controls import Press
from ai_goblin_gamer.understanding.findings import Finding
from ai_goblin_gamer.understanding.places import first_details, usable

MIN_DISTINCT = 4  # a value seen at fewer different values is a switch, not a position
CONTROL = "button "


@dataclass(frozen=True, slots=True)
class PositionReading:
    """A value one held button moved up and another moved down, every time."""

    value: str
    place: Mapping[str, Any]
    up: tuple[str, ...]  # buttons that moved it up
    down: tuple[str, ...]  # buttons that moved it down
    findings: tuple[Finding, ...]  # the control findings it rests on


def _held_controls(findings: Iterable[Finding]) -> list[tuple[Finding, Mapping[str, Any]]]:
    held = []
    for finding in findings:
        if not finding.subject.startswith(CONTROL) or not usable(finding):
            continue
        details = first_details(finding)
        if details is None or details.get("press") != Press.HOLD.value:
            continue
        memory = details.get("memory")
        if isinstance(details.get("button"), str) and isinstance(memory, (list, tuple)):
            held.append((finding, details))
    return held


def _distinct(place: Mapping[str, Any]) -> int | None:
    distinct = place.get("distinct")
    if isinstance(distinct, int) and not isinstance(distinct, bool):
        return distinct
    low, high = place.get("min"), place.get("max")
    if isinstance(low, int) and isinstance(high, int):
        return high - low + 1  # at most this many
    return None


def _significance(place: Mapping[str, Any], address: int) -> int:
    """How significant this byte is within the value: higher means it counts for more."""
    offset = address - int(place["address"])
    size = int(place.get("size", 1))
    return size - 1 - offset if place.get("order") == "big" else offset


def _direction(place: Mapping[str, Any], memory: Sequence[Any]) -> int:
    """+1, -1 or 0: how holding the button left the value compared with doing nothing."""
    region, start = place.get("region"), int(place["address"])
    size = int(place.get("size", 1))
    changed = [
        c
        for c in memory
        if isinstance(c, Mapping)
        and c.get("region") == region
        and isinstance(c.get("address"), int)
        and start <= c["address"] < start + size
        and isinstance(c.get("idle"), int)
        and isinstance(c.get("pressed"), int)
        and c["idle"] != c["pressed"]
    ]
    if not changed:
        return 0
    top = max(changed, key=lambda c: _significance(place, int(c["address"])))
    return 1 if top["pressed"] > top["idle"] else -1


def find_positions(
    findings: Iterable[Finding], places: Mapping[str, Mapping[str, Any]], excluded: set[str]
) -> tuple[PositionReading, ...]:
    """Values that fit a position: one held button always raised it, another always lowered
    it, no button did both, and it has been seen at enough different values."""
    controls = _held_controls(findings)
    readings = []
    for value, place in sorted(places.items()):
        if value in excluded:
            continue
        distinct = _distinct(place)
        if distinct is None or distinct < MIN_DISTINCT:
            continue
        ways: dict[str, set[int]] = {}
        used: list[Finding] = []
        for finding, details in controls:
            way = _direction(place, details["memory"])
            if way:
                ways.setdefault(str(details["button"]), set()).add(way)
                used.append(finding)
        if any(len(w) != 1 for w in ways.values()):
            continue  # a button that moved it both ways: not something the button steers
        up = tuple(sorted(b for b, w in ways.items() if w == {1}))
        down = tuple(sorted(b for b, w in ways.items() if w == {-1}))
        if up and down:
            readings.append(PositionReading(value, place, up, down, tuple(used)))
    return tuple(readings)
