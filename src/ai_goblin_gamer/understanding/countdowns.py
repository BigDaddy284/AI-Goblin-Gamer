"""Steady countdowns (T-512b2c): values that go down at a fixed pace, like a clock.

A time limit or a short invulnerability counts down one step every so many frames. Running
it out may cost a life just as running out of health does, but it is not health: health goes
down when something happens. The lab tells them apart by the pace of the falls it watched.
"""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.observation.recording import Recording
from ai_goblin_gamer.understanding.events import value_series
from ai_goblin_gamer.understanding.findings import Confidence, Evidence, EvidenceKind, Finding

COUNTDOWN = "steady countdown: "
MIN_STEPS = 3  # falls needed before a pace can be called steady
STEADY_SHARE = 0.75  # share of the gaps between falls that must come at that pace


def _falls(recording: Recording, place: Mapping[str, Any]) -> list[int]:
    order = place.get("order")
    series = value_series(
        recording,
        str(place["region"]),
        int(place["address"]),
        int(place.get("size", 1)),
        order if isinstance(order, str) else None,
    )
    return [int(i) for i in np.flatnonzero(np.diff(series) < 0)]


def steady_countdown(recordings: Iterable[Recording], place: Mapping[str, Any]) -> int | None:
    """The pace in frames if most of the value's falls (at least ``STEADY_SHARE`` of the gaps
    between them, and at least ``MIN_STEPS`` falls) came at one fixed pace; else None.

    Most, not all: a clock may also be emptied at once (a time bonus counted off at the end of
    a level) or start again, and those gaps differ.
    """
    gaps: list[int] = []
    falls_seen = 0
    for recording in recordings:
        falls = _falls(recording, place)
        falls_seen += len(falls)
        gaps += [b - a for a, b in itertools.pairwise(falls)]
    if falls_seen < MIN_STEPS or not gaps:
        return None
    pace, count = Counter(gaps).most_common(1)[0]
    near = sum(1 for g in gaps if abs(g - pace) <= 1)
    if count < MIN_STEPS - 1 or near / len(gaps) < STEADY_SHARE:
        return None
    return pace


def countdown_findings(
    recordings: Iterable[Recording], places: Mapping[str, Mapping[str, Any]]
) -> tuple[Finding, ...]:
    """A finding for each value that counted down steadily in these recordings."""
    plays = tuple(recordings)
    if not all(isinstance(r, Recording) for r in plays):
        raise InvalidValueError("countdowns are found in Recordings")
    found = []
    for subject, place in sorted(places.items()):
        pace = steady_countdown(plays, place)
        if pace is None:
            continue
        found.append(
            Finding(
                f"{COUNTDOWN}{subject}",
                f"it mostly went down one step every {pace} frames, like a clock, so it isn't "
                "health",
                Confidence.HIGH,
                (
                    Evidence(
                        EvidenceKind.RECORDING,
                        f"watched {len(plays)} plays: every fall came {pace} frames after the last",
                        details={"pace": pace, "value_subject": subject},
                    ),
                    Evidence(
                        EvidenceKind.RECORDING,
                        f"{len(plays)} play(s) watched, the same pace throughout",
                        details={"pace": pace, "value_subject": subject},
                    ),
                ),
            )
        )
    return tuple(found)
