"""Cheat proposals: cheats the lab builds from its own findings (DESIGN.md §3.4, A-011).

Every proposal is untested. Nothing here writes memory or decides a cheat works.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

from ai_goblin_gamer.cheats.model import MAX_CHEAT_BYTES, Cheat, CheatKind, make_cheat
from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.understanding import Confidence, Finding

COUNTER, NUMBER, BOUNDED = "counter", "multi-byte number", "bounded value"


def _usable(finding: Finding) -> bool:
    return (
        not finding.imported
        and finding.confidence >= Confidence.MEDIUM
        and not finding.found_with_cheats
    )


def _details(finding: Finding) -> Mapping[str, Any] | None:
    """The raw details of the finding's first supporting evidence, if any."""
    for evidence in finding.evidence:
        if evidence.supports:
            return evidence.details
    return None


def _encode(value: int, size: int, order: str | None) -> bytes | None:
    if not 1 <= size <= MAX_CHEAT_BYTES or not 0 <= value < 256**size:
        return None
    return value.to_bytes(size, "big" if order == "big" else "little")


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


class _Builder:
    def __init__(self) -> None:
        self.cheats: dict[str, Cheat] = {}

    def add(
        self,
        finding: Finding,
        kind: CheatKind,
        place: Mapping[str, Any],
        value: int,
        why: str,
    ) -> None:
        region, address = place.get("region"), place.get("address")
        size, order = place.get("size", 1), place.get("order")
        if not isinstance(region, str) or not isinstance(address, int) or not isinstance(size, int):
            return
        data = _encode(value, size, order if isinstance(order, str) else None)
        if data is None:
            return
        prefix = {CheatKind.HOLD: "hold", CheatKind.SET_ONCE: "set", CheatKind.LOCK: "lock"}[kind]
        id_ = f"{prefix}-{_slug(region)}-{address:x}-{value}"[:48].rstrip("-")
        if id_ in self.cheats:
            return
        where = f"{region} 0x{address:04X}"
        verb = "set" if kind is CheatKind.SET_ONCE else "keep"
        self.cheats[id_] = make_cheat(
            finding,
            id=id_,
            kind=kind,
            region=region,
            address=address,
            data=data,
            description=f"{verb} {where} at {value}, {why}",
        )


def _from_candidate(builder: _Builder, finding: Finding, details: Mapping[str, Any]) -> None:
    kind = details.get("kind")
    values = details.get("values")
    low, high = details.get("min"), details.get("max")
    if kind == BOUNDED and isinstance(values, tuple | list) and len(values) == 2:
        for value in values:
            if isinstance(value, int):
                builder.add(finding, CheatKind.LOCK, details, value, "one of its two values")
        return
    if kind in (BOUNDED, NUMBER) and isinstance(low, int) and isinstance(high, int):
        builder.add(finding, CheatKind.HOLD, details, high, "its highest seen value")
        builder.add(finding, CheatKind.HOLD, details, low, "its lowest seen value")
        if kind == NUMBER:
            builder.add(finding, CheatKind.SET_ONCE, details, high, "its highest seen value")
        return
    first = details.get("first")
    if kind == COUNTER and isinstance(first, int):
        builder.add(finding, CheatKind.HOLD, details, first, "to stop it counting")


def _from_relationship(
    builder: _Builder,
    finding: Finding,
    details: Mapping[str, Any],
    places: Mapping[str, Mapping[str, Any]],
) -> None:
    subject, value = details.get("value_subject"), details.get("value")
    if details.get("relation") != "at limit" or not isinstance(subject, str):
        return
    place = places.get(subject)
    if place is None or not isinstance(value, int):
        return
    builder.add(finding, CheatKind.SET_ONCE, place, value, "the value at which the event happened")


def value_places(findings: Iterable[Finding]) -> dict[str, Mapping[str, Any]]:
    """Where each value is (region, address, size, order), from the lab's own usable findings."""
    places: dict[str, Mapping[str, Any]] = {}
    for finding in findings:
        if not isinstance(finding, Finding) or not _usable(finding):
            continue
        details = _details(finding)
        if details is not None and details.get("kind") in (COUNTER, NUMBER, BOUNDED):
            places[finding.subject] = details
    return places


def propose_cheats(findings: Iterable[Finding]) -> tuple[Cheat, ...]:
    """Untested cheats built from the lab's own findings, in a stable order."""
    chosen = tuple(findings)
    for finding in chosen:
        if not isinstance(finding, Finding):
            raise InvalidValueError(f"expected a Finding, got {finding!r}")
    usable = [f for f in chosen if _usable(f)]
    places = value_places(usable)
    builder = _Builder()
    for finding in sorted(usable, key=lambda f: f.subject):
        details = _details(finding)
        if details is None:
            continue
        if finding.subject in places:
            _from_candidate(builder, finding, details)
        else:
            _from_relationship(builder, finding, details, places)
    return tuple(builder.cheats.values())
