"""Kinds of hit: what was going on each time health went down (DESIGN.md §3.2, §3.5; A-017).

The lab can't know what an opponent's punch is. It can see that health only ever went down
while one value was in a few uncommon states, and name the hits by those states ("5 hits
while RAM 0x0030 was 1"). A hit is a frame where health goes down; what was going on is read
on the frame before, so what the hit itself sets off (a flash, a timer) isn't counted. A
value tells hits apart when each of its values at hits was seen at two hits or more, it had
at most four such values, and it held them on at most half of all frames. Anything else is
"not found": nothing is guessed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from ai_goblin_gamer.core import Frame, InvalidValueError
from ai_goblin_gamer.observation.memory_changes import MemoryChanges
from ai_goblin_gamer.observation.recording import Recording
from ai_goblin_gamer.understanding.events import value_series
from ai_goblin_gamer.understanding.findings import Confidence, Evidence, EvidenceKind, Finding
from ai_goblin_gamer.understanding.notebook import Notebook
from ai_goblin_gamer.understanding.roles import Role, role_place

HIT_KIND = "kinds of hit: "
HITS = "kinds of hit"
MIN_HITS = 4  # fewer can't be told apart
MIN_REPEATS = 2  # each kind seen at this many hits at least
MAX_KINDS = 4
MOST_SHARE = 0.5  # the kinds' values held on at most this share of all frames


@dataclass(frozen=True, slots=True)
class _Hit:
    play: int  # which recording
    index: int  # the record where health is already down


@dataclass(frozen=True, slots=True)
class _Teller:
    share: float
    region: str
    address: int
    values: tuple[int, ...]
    counts: tuple[int, ...]


def _not_found(why: str, *, with_cheats: bool) -> Finding:
    looked = Evidence(EvidenceKind.RECORDING, why, supports=False, with_cheats=with_cheats)
    return Finding(HITS, "not found: no value tells the hits apart", Confidence.UNKNOWN, (looked,))


def _named_bytes(notebook: Notebook) -> dict[str, set[int]]:
    """Every byte of a named role: health and the others aren't what was going on."""
    named: dict[str, set[int]] = {}
    for role in Role:
        found = role_place(notebook, role)
        if found is None:
            continue
        _, place, _ = found
        start, size = int(place["address"]), int(place.get("size", 1))
        named.setdefault(str(place["region"]), set()).update(range(start, start + size))
    return named


def _hits(recordings: Sequence[Recording], place: Mapping[str, Any]) -> list[_Hit]:
    region = str(place["region"])
    address, size = int(place["address"]), int(place.get("size", 1))
    order = str(place["order"]) if isinstance(place.get("order"), str) else None
    hits: list[_Hit] = []
    for play, recording in enumerate(recordings):
        if region not in recording.regions or len(recording) < 2:
            continue
        health = value_series(recording, region, address, size, order)
        hits.extend(_Hit(play, int(i) + 1) for i in np.flatnonzero(np.diff(health) < 0))
    return hits


def _tellers(
    recordings: Sequence[Recording], hits: Sequence[_Hit], skip: dict[str, set[int]]
) -> list[_Teller]:
    regions = set.intersection(*(set(r.regions) for r in recordings))
    tellers: list[_Teller] = []
    for region in sorted(regions):
        values = [MemoryChanges(r, region).values for r in recordings]
        every: npt.NDArray[np.uint8] = np.concatenate(values)
        before = np.stack([values[h.play][h.index - 1] for h in hits])
        for address in range(every.shape[1]):
            if address in skip.get(region, set()):
                continue
            seen, counts = np.unique(before[:, address], return_counts=True)
            if len(seen) > MAX_KINDS or min(counts.tolist()) < MIN_REPEATS:
                continue
            share = float(np.isin(every[:, address], seen).mean())
            if share > MOST_SHARE:
                continue
            tellers.append(
                _Teller(
                    share,
                    region,
                    address,
                    tuple(int(v) for v in seen),
                    tuple(int(c) for c in counts),
                )
            )
    return sorted(tellers, key=lambda t: (t.share, t.region, t.address))


def _finding(
    teller: _Teller,
    rank: int,
    recordings: Sequence[Recording],
    hits: Sequence[_Hit],
    health: str,
    *,
    with_cheats: bool,
) -> Finding:
    subject = f"{teller.region} 0x{teller.address:04X}"
    kinds = " or ".join(
        f"{v} ({c} hit{'s' if c != 1 else ''})"
        for v, c in zip(teller.values, teller.counts, strict=True)
    )
    evidence = []
    for play, recording in enumerate(recordings):
        mine = [h for h in hits if h.play == play]
        if not mine:
            continue
        values = MemoryChanges(recording, teller.region).values[:, teller.address]
        at = [int(values[h.index - 1]) for h in mine]
        frames = tuple(Frame(recording.records[h.index].frame.number) for h in mine)
        evidence.append(
            Evidence(
                EvidenceKind.RECORDING,
                f"in a play of {len(recording)} frames, {health} went down {len(mine)} "
                f"time(s); just before, {subject} was {', '.join(str(v) for v in at)}",
                frames=frames,
                with_cheats=with_cheats,
                details={
                    "kind": "hit kind",
                    "region": teller.region,
                    "address": teller.address,
                    "size": 1,
                    "order": None,
                    "values": teller.values,
                    "counts": teller.counts,
                    "share": round(teller.share, 4),
                    "rank": rank,
                    "health": health,
                    "at": tuple(at),
                },
            )
        )
    confidence = Confidence.HIGH if len(evidence) >= 2 else Confidence.MEDIUM
    return Finding(
        f"{HIT_KIND}{subject}",
        f"{health} went down only while {subject} was {kinds}; it held those values on "
        f"{teller.share:.0%} of all frames",
        confidence,
        tuple(evidence),
    )


def find_hit_kinds(
    notebook: Notebook, recordings: Sequence[Recording], *, with_cheats: bool = False
) -> tuple[Finding, ...]:
    """One finding per value that tells hits apart, best first; or one "not found"."""
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    if not isinstance(recordings, Sequence) or not all(
        isinstance(r, Recording) for r in recordings
    ):
        raise InvalidValueError("recordings must be a sequence of Recording")
    if not isinstance(with_cheats, bool):
        raise InvalidValueError("with_cheats must be True or False")
    named = role_place(notebook, Role.HEALTH)
    if named is None:
        return (
            _not_found("health isn't named yet, so hits can't be seen", with_cheats=with_cheats),
        )
    where, place, _ = named
    health = f"health ({where})"
    hits = _hits(recordings, place) if recordings else []
    if len(hits) < MIN_HITS:
        why = f"{health} went down {len(hits)} time(s); at least {MIN_HITS} are needed"
        return (_not_found(why, with_cheats=with_cheats),)
    used = sorted({h.play for h in hits})
    plays = [recordings[p] for p in used]
    remap = {p: k for k, p in enumerate(used)}
    hits = [_Hit(remap[h.play], h.index) for h in hits]
    tellers = _tellers(plays, hits, _named_bytes(notebook))
    if not tellers:
        why = (
            f"{len(hits)} hits seen; no value held only a few uncommon values just before "
            "them, each seen at two hits or more"
        )
        return (_not_found(why, with_cheats=with_cheats),)
    return tuple(
        _finding(t, rank, plays, hits, health, with_cheats=with_cheats)
        for rank, t in enumerate(tellers, 1)
    )
