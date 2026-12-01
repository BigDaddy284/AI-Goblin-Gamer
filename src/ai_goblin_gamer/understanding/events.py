"""Events: moments when values that usually hold still change (DESIGN.md §3.2).

Nothing here knows what an event means. It notices rare changes in candidate values and
scene cuts on screen, groups changes that happen together into occurrences, and groups
occurrences that look the same (the same values moving the same way) into kinds of event.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ai_goblin_gamer.core import Frame, InvalidValueError
from ai_goblin_gamer.observation.memory_changes import MemoryChanges
from ai_goblin_gamer.observation.recording import Recording
from ai_goblin_gamer.observation.screen_changes import ScreenChanges
from ai_goblin_gamer.understanding.candidates import Candidate, CandidateKind
from ai_goblin_gamer.understanding.findings import Confidence, Evidence, EvidenceKind, Finding

SCREEN = "the screen"
DEFAULT_WINDOW = 2
DEFAULT_RARE = 0.1
DEFAULT_SCREEN_CUT = 0.5


def value_series(
    recording: Recording, region: str, address: int, size: int = 1, order: str | None = None
) -> npt.NDArray[np.int64]:
    """A value's number at every record of the recording (little end first unless "big")."""
    values = MemoryChanges(recording, region).values
    if address < 0 or size < 1 or address + size > values.shape[1]:
        raise InvalidValueError(f"{region} 0x{address:04X} is outside the recorded region")
    series: npt.NDArray[np.int64] = np.zeros(len(values), dtype=np.int64)
    for k in range(size):
        shift = 8 * k if order != "big" else 8 * (size - 1 - k)
        series += values[:, address + k].astype(np.int64) << shift
    return series


def candidate_series(recording: Recording, candidate: Candidate) -> npt.NDArray[np.int64]:
    """The candidate's value at every record of the recording."""
    if not isinstance(candidate, Candidate):
        raise InvalidValueError(f"expected a Candidate, got {candidate!r}")
    try:
        return value_series(
            recording, candidate.region, candidate.address, candidate.size, candidate.order
        )
    except InvalidValueError as exc:
        raise InvalidValueError(f"{candidate.subject} is outside the recorded region") from exc


@dataclass(frozen=True, slots=True)
class Change:
    """One value moving at one frame. For the screen, ``before`` and ``after`` are 0 and 1."""

    subject: str
    frame: Frame
    before: int
    after: int

    @property
    def direction(self) -> str:
        if self.subject == SCREEN:
            return "cuts"
        return "goes up" if self.after > self.before else "goes down"


@dataclass(frozen=True, slots=True)
class Occurrence:
    changes: tuple[Change, ...]

    @property
    def frames(self) -> tuple[Frame, ...]:
        return tuple(sorted({c.frame for c in self.changes}, key=lambda f: f.number))

    @property
    def signature(self) -> tuple[tuple[str, str], ...]:
        return tuple(sorted({(c.subject, c.direction) for c in self.changes}))


@dataclass(frozen=True, slots=True)
class EventKind:
    """Occurrences that looked the same: the same values moving the same way together."""

    signature: tuple[tuple[str, str], ...]
    occurrences: tuple[Occurrence, ...]

    @property
    def subject(self) -> str:
        return "event: " + ", ".join(f"{who} {way}" for who, way in self.signature)

    def claim(self) -> str:
        parts = [f"{who} {way}" for who, way in self.signature]
        together = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
        moment = " at the same moment" if len(parts) > 1 else ""
        times = len(self.occurrences)
        return f"{together}{moment}, seen {times} time{'s' if times != 1 else ''}"

    def to_finding(self) -> Finding:
        evidence = tuple(
            Evidence(
                EvidenceKind.RECORDING,
                f"at frame {o.frames[0].number}: "
                + ", ".join(
                    f"{c.subject} {c.before} to {c.after}"
                    if c.subject != SCREEN
                    else f"{SCREEN} cut"
                    for c in o.changes
                ),
                frames=o.frames,
                details={
                    "changes": [
                        {
                            "subject": c.subject,
                            "frame": c.frame.number,
                            "before": c.before,
                            "after": c.after,
                        }
                        for c in o.changes
                    ]
                },
            )
            for o in self.occurrences
        )
        confidence = Confidence.HIGH if len(evidence) >= 2 else Confidence.MEDIUM
        return Finding(self.subject, self.claim(), confidence, evidence)


def _is_clock(candidate: Candidate) -> bool:
    return candidate.kind is CandidateKind.COUNTER and candidate.details.get("interval") is not None


def _value_changes(
    recording: Recording, candidates: Sequence[Candidate], rare: float
) -> list[Change]:
    frames = [r.frame for r in recording.records]
    steps = len(frames) - 1
    found: list[Change] = []
    for candidate in candidates:
        if _is_clock(candidate):
            continue
        series = candidate_series(recording, candidate)
        moments = np.flatnonzero(series[1:] != series[:-1])
        if len(moments) == 0 or len(moments) > rare * steps:
            continue
        for moment in moments:
            i = int(moment)
            found.append(
                Change(candidate.subject, frames[i + 1], int(series[i]), int(series[i + 1]))
            )
    return found


def _screen_changes(recording: Recording, threshold: float) -> list[Change]:
    screens = ScreenChanges(recording)
    frames = [r.frame for r in recording.records]
    return [Change(SCREEN, frames[i], 0, 1) for i in screens.scene_cuts(threshold)]


def find_events(
    recording: Recording,
    candidates: Iterable[Candidate],
    *,
    window: int = DEFAULT_WINDOW,
    rare: float = DEFAULT_RARE,
    screen_cut: float = DEFAULT_SCREEN_CUT,
) -> tuple[EventKind, ...]:
    """Kinds of event in a recording, most often seen first."""
    if isinstance(window, bool) or not isinstance(window, int) or window < 0:
        raise InvalidValueError(f"window must be a whole number of frames, got {window!r}")
    for value, name in ((rare, "rare"), (screen_cut, "screen_cut")):
        if isinstance(value, bool) or not isinstance(value, int | float) or not 0 < value <= 1:
            raise InvalidValueError(f"{name} must be a fraction in (0, 1], got {value!r}")
    chosen = tuple(candidates)
    for candidate in chosen:
        if not isinstance(candidate, Candidate):
            raise InvalidValueError(f"expected a Candidate, got {candidate!r}")
    if len(recording) < 2:
        return ()
    changes = _value_changes(recording, chosen, rare) + _screen_changes(recording, screen_cut)
    changes.sort(key=lambda c: (c.frame.number, c.subject))
    occurrences: list[list[Change]] = []
    for change in changes:
        if occurrences and change.frame.number - occurrences[-1][-1].frame.number <= window:
            occurrences[-1].append(change)
        else:
            occurrences.append([change])
    kinds: dict[tuple[tuple[str, str], ...], list[Occurrence]] = {}
    for group in occurrences:
        occurrence = Occurrence(tuple(group))
        kinds.setdefault(occurrence.signature, []).append(occurrence)
    return tuple(
        sorted(
            (EventKind(signature, tuple(found)) for signature, found in kinds.items()),
            key=lambda k: (-len(k.occurrences), k.occurrences[0].frames[0].number),
        )
    )
