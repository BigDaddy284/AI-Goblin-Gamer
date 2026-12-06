"""Events: moments when values that usually hold still change (DESIGN.md §3.2).

Nothing here knows what an event means. It notices rare changes in candidate values and
scene cuts on screen, groups changes that happen together into occurrences, and groups
occurrences that look the same (the same values moving the same way) into kinds of event.
A moment at which more than ``MOST_TOGETHER`` different values change is a big change: all
big changes are one kind, "many values change at once", so neither the kinds nor what is
written about them grow with how many values moved (T-711). Nor does an ordinary occurrence's
evidence line: it names the first ``MOST_TOGETHER`` changes and counts the rest; its details
keep them all (T-712).

While it goes through the values it can tell how far it has got ("value V of N"), at least
every ``TELL_EVERY_S`` seconds of a clock it is given (T-729): what it finds never depends on
that clock. ``ValueTeller`` does the telling for this stage and the stages that use it.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from ai_goblin_gamer.core import Frame, InvalidValueError
from ai_goblin_gamer.observation.recording import Recording
from ai_goblin_gamer.observation.screen_changes import ScreenChanges
from ai_goblin_gamer.understanding.candidates import Candidate, CandidateKind
from ai_goblin_gamer.understanding.findings import Confidence, Evidence, EvidenceKind, Finding

SCREEN = "the screen"
DEFAULT_WINDOW = 2
DEFAULT_RARE = 0.1
DEFAULT_SCREEN_CUT = 0.5
MOST_TOGETHER = 24  # more different values than this changing in one occurrence: a big change
MANY = "many values"  # a big change's part: not a memory value, never a place (as the screen)
AT_ONCE = "change at once"
BIG_CHANGE: tuple[tuple[str, str], ...] = ((MANY, AT_ONCE),)
TELL_EVERY_S = 10.0  # while going through values, how far it has got is told at least this often


def check_telling(progress: object, clock: object) -> None:
    """Refuse a ``progress`` that can't be told and a ``clock`` that can't be read."""
    if progress is not None and not callable(progress):
        raise InvalidValueError(f"progress must be callable, got {progress!r}")
    if not callable(clock):
        raise InvalidValueError(f"clock must be a function that gives seconds, got {clock!r}")


class ValueTeller:
    """Tells ``progress`` "value V of N" once ``TELL_EVERY_S`` seconds of ``clock`` have gone
    by since it began or last told; with no ``progress`` it tells nothing and reads no clock."""

    def __init__(
        self, progress: Callable[[str], None] | None, clock: Callable[[], float], values: int
    ) -> None:
        self._progress, self._clock, self._values = progress, clock, values
        self._last = clock() if progress is not None else 0.0

    def at(self, value: int) -> None:
        if self._progress is None:
            return
        now = self._clock()
        if now - self._last >= TELL_EVERY_S:
            self._last = now
            self._progress(f"value {value} of {self._values}")


def value_series(
    recording: Recording, region: str, address: int, size: int = 1, order: str | None = None
) -> npt.NDArray[np.int64]:
    """A value's number at every record of the recording (little end first unless "big")."""
    values = recording.values(region)  # made once for each recording and area (T-729)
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
    # The frames of its changes, in order: worked out once, when it is made (T-729).
    frames: tuple[Frame, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        frames = tuple(sorted({c.frame for c in self.changes}, key=lambda f: f.number))
        object.__setattr__(self, "frames", frames)

    @property
    def values(self) -> int:
        """How many different memory values changed (the screen is not a value)."""
        return len({c.subject for c in self.changes if c.subject != SCREEN})

    @property
    def big(self) -> bool:
        return self.values > MOST_TOGETHER

    @property
    def signature(self) -> tuple[tuple[str, str], ...]:
        if self.big:
            return BIG_CHANGE
        return tuple(sorted({(c.subject, c.direction) for c in self.changes}))

    def evidence(self) -> Evidence:
        """What was seen at this occurrence: for a big change, the count and the first
        ``MOST_TOGETHER`` changes only; otherwise every change, of which the line names the
        first ``MOST_TOGETHER`` and counts the rest."""
        changes = self.changes[:MOST_TOGETHER] if self.big else self.changes
        if self.big:
            summary = f"{self.values} values changed at once"
        else:
            named = [
                f"{c.subject} {c.before} to {c.after}" if c.subject != SCREEN else f"{SCREEN} cut"
                for c in self.changes[:MOST_TOGETHER]
            ]
            more = len(self.changes) - MOST_TOGETHER
            if more > 0:
                named.append(f"and {more} more change{'' if more == 1 else 's'}")
            summary = ", ".join(named)
        details: dict[str, object] = {
            "changes": [
                {
                    "subject": c.subject,
                    "frame": c.frame.number,
                    "before": c.before,
                    "after": c.after,
                }
                for c in changes
            ]
        }
        if self.big:
            details["values"] = self.values
            details["count"] = len(self.changes)
        return Evidence(
            EvidenceKind.RECORDING,
            f"at frame {self.frames[0].number}: {summary}",
            frames=self.frames,
            details=details,
        )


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
        evidence = tuple(o.evidence() for o in self.occurrences)
        confidence = Confidence.HIGH if len(evidence) >= 2 else Confidence.MEDIUM
        return Finding(self.subject, self.claim(), confidence, evidence)


def _is_clock(candidate: Candidate) -> bool:
    return candidate.kind is CandidateKind.COUNTER and candidate.details.get("interval") is not None


def _value_changes(
    recording: Recording, candidates: Sequence[Candidate], rare: float, teller: ValueTeller
) -> list[Change]:
    frames = [r.frame for r in recording.records]
    steps = len(frames) - 1
    found: list[Change] = []
    for v, candidate in enumerate(candidates, 1):
        teller.at(v)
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
    progress: Callable[[str], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[EventKind, ...]:
    """Kinds of event in a recording, most often seen first. ``progress``, when given, is told
    "value V of N" at least every ``TELL_EVERY_S`` seconds of ``clock`` while the values are
    gone through; if it raises, the search stops there."""
    check_telling(progress, clock)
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
    teller = ValueTeller(progress, clock, len(chosen))
    changes = _value_changes(recording, chosen, rare, teller) + _screen_changes(
        recording, screen_cut
    )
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
