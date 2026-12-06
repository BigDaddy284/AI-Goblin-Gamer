"""Relationships between events and values (DESIGN.md §3.2).

Found from recordings and kept only when they hold every time, in every recording given.
They stay at most "high": changing a value on purpose to see what follows needs cheats (E-4).

The search is bounded (T-711): only the ``MOST_KINDS`` kinds of event seen most often are
compared, each recording's occurrences are indexed by kind once, and each candidate's series is
built once for each recording. Where no bound is reached it finds what it always found, in the
same order.

While it compares it can tell how far it has got, at least every ``TELL_EVERY_S`` seconds of a
clock it is given (T-712), and while it compares each value at its limit which value too
(T-729): what it finds never depends on that clock.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np
import numpy.typing as npt

from ai_goblin_gamer.core import Frame, InvalidValueError
from ai_goblin_gamer.observation.recording import Recording
from ai_goblin_gamer.understanding.candidates import Candidate, CandidateKind
from ai_goblin_gamer.understanding.events import (
    TELL_EVERY_S,
    EventKind,
    Occurrence,
    candidate_series,
    check_telling,
)
from ai_goblin_gamer.understanding.findings import Confidence, Evidence, EvidenceKind, Finding

DEFAULT_WITHIN = 60
MIN_TIMES = 2
MAX_SHARE_AT_LIMIT = 0.25
MOST_KINDS = 40  # only the kinds of event seen most often are compared, as cause and effect

Signature = tuple[tuple[str, str], ...]
Observation = tuple[Recording, Sequence[EventKind]]


class RelationKind(Enum):
    FOLLOWS = "follows"
    AT_LIMIT = "at limit"


def describe(signature: Signature) -> str:
    parts = [f"{who} {way}" for who, way in signature]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


@dataclass(frozen=True, slots=True)
class Support:
    """One time the relationship was seen: the frames and a plain description."""

    frames: tuple[Frame, ...]
    summary: str
    delay: int | None = None
    value: int | None = None


@dataclass(frozen=True, slots=True)
class Relationship:
    kind: RelationKind
    effect: Signature
    cause: Signature | None  # for FOLLOWS
    value_subject: str | None  # for AT_LIMIT
    limit: str | None  # "lowest" or "highest"
    value: int | None
    supports: tuple[Support, ...]

    @property
    def subject(self) -> str:
        if self.kind is RelationKind.FOLLOWS:
            assert self.cause is not None
            return f"relationship: after {describe(self.cause)}, {describe(self.effect)}"
        return f"relationship: {describe(self.effect)} when {self.value_subject} is at {self.value}"

    def claim(self) -> str:
        times = len(self.supports)
        if self.kind is RelationKind.FOLLOWS:
            assert self.cause is not None
            delays = [s.delay for s in self.supports if s.delay is not None]
            return (
                f"after {describe(self.cause)}, {describe(self.effect)} follows within "
                f"{min(delays)}-{max(delays)} frames, every time ({times} times)"
                if min(delays) != max(delays)
                else f"after {describe(self.cause)}, {describe(self.effect)} follows "
                f"{delays[0]} frames later, every time ({times} times)"
            )
        return (
            f"{describe(self.effect)} only when {self.value_subject} is at its {self.limit} "
            f"value ({self.value}), every time ({times} times)"
        )

    def to_finding(self) -> Finding:
        evidence = tuple(
            Evidence(
                EvidenceKind.RECORDING,
                support.summary,
                frames=support.frames,
                details={
                    "delay": support.delay,
                    "value": support.value,
                    "value_subject": self.value_subject,
                    "relation": self.kind.value,
                    "limit": self.limit,
                    "effect": [[who, way] for who, way in self.effect],
                },
            )
            for support in self.supports
        )
        confidence = Confidence.HIGH if len(evidence) >= MIN_TIMES else Confidence.MEDIUM
        return Finding(self.subject, self.claim(), confidence, evidence)


def _start(occurrence: Occurrence) -> int:
    return occurrence.frames[0].number


@dataclass(frozen=True, slots=True)
class _Seen:
    """One recording, its occurrences indexed by kind once, and its candidates' series."""

    recording: Recording
    by_kind: Mapping[Signature, Sequence[Occurrence]]
    series: dict[tuple[str, int, int, str | None], npt.NDArray[np.int64]]

    def occurrences(self, signature: Signature) -> Sequence[Occurrence]:
        return self.by_kind.get(signature, ())

    def series_of(self, candidate: Candidate) -> npt.NDArray[np.int64]:
        """The candidate's series in this recording, built once (by where the value is)."""
        place = (candidate.region, candidate.address, candidate.size, candidate.order)
        found = self.series.get(place)
        if found is None:
            found = self.series[place] = candidate_series(self.recording, candidate)
        return found


def _seen(observation: Observation) -> _Seen:
    recording, kinds = observation
    by_kind: dict[Signature, list[Occurrence]] = {}
    for kind in kinds:  # in the kinds' order, as a walk over them would meet them
        by_kind.setdefault(kind.signature, []).extend(kind.occurrences)
    return _Seen(recording, by_kind, {})


def _follows(
    observations: Sequence[_Seen], cause: Signature, effect: Signature, within: int
) -> Relationship | None:
    supports: list[Support] = []
    effects_total = 0
    effects_after_cause = 0
    for seen in observations:
        last_frame = seen.recording.records[-1].frame.number
        causes = seen.occurrences(cause)
        effects = seen.occurrences(effect)
        effects_total += len(effects)
        for e in effects:
            if any(0 < _start(e) - c.frames[-1].number <= within for c in causes):
                effects_after_cause += 1
        for c in causes:
            end = c.frames[-1].number
            later = [e for e in effects if _start(e) - end > 0 and _start(e) - _start(c) <= within]
            if later:
                first = min(later, key=_start)
                delay = _start(first) - _start(c)
                supports.append(
                    Support(
                        (*c.frames, *first.frames),
                        f"at frame {_start(c)} {describe(cause)}; {delay} frames later "
                        f"{describe(effect)}",
                        delay=delay,
                    )
                )
            elif end + within <= last_frame:
                return None  # a contradiction: it had room to follow and didn't
    if len(supports) < MIN_TIMES or effects_after_cause * 2 < effects_total:
        return None
    return Relationship(RelationKind.FOLLOWS, effect, cause, None, None, None, tuple(supports))


def _limit_of(series: npt.NDArray[np.int64], value: int) -> str | None:
    """ "lowest" or "highest" if ``value`` is a rare extreme of a value that moves."""
    if len(np.unique(series)) < 2:
        return None
    if float(np.mean(series == value)) > MAX_SHARE_AT_LIMIT:
        return None
    if value == int(np.min(series)):
        return "lowest"
    if value == int(np.max(series)):
        return "highest"
    return None


def _at_limit(
    observations: Sequence[_Seen], effect: Signature, candidate: Candidate
) -> Relationship | None:
    series_all = []
    before_values: list[tuple[Occurrence, int]] = []
    for seen in observations:
        series = seen.series_of(candidate)
        series_all.append(series)
        first_frame = seen.recording.records[0].frame.number
        for occurrence in seen.occurrences(effect):
            index = _start(occurrence) - first_frame - 1
            if index < 0:
                return None  # can't see the value before it
            before_values.append((occurrence, int(series[index])))
    if len(before_values) < MIN_TIMES:
        return None
    values = {v for _, v in before_values}
    if len(values) != 1:
        return None
    (value,) = values
    limit = _limit_of(np.concatenate(series_all), value)
    if limit is None:
        return None
    supports = tuple(
        Support(
            o.frames,
            f"at frame {_start(o)} {describe(effect)}, with {candidate.subject} at {value}",
            value=value,
        )
        for o, _ in before_values
    )
    return Relationship(
        RelationKind.AT_LIMIT, effect, None, candidate.subject, limit, value, supports
    )


def _checked_observations(observations: Iterable[Observation]) -> tuple[Observation, ...]:
    chosen = tuple(observations)
    for item in chosen:
        if (
            not isinstance(item, tuple)
            or len(item) != 2
            or not isinstance(item[0], Recording)
            or not all(isinstance(k, EventKind) for k in item[1])
        ):
            raise InvalidValueError("observations must be (recording, event kinds) pairs")
        if len(item[0]) == 0:
            raise InvalidValueError("a recording is empty")
    return chosen


@dataclass(frozen=True, slots=True)
class RelationshipSearch:
    """What a search found, and how far it looked: ``kinds`` kinds of event were seen over
    all the recordings and the ``compared`` seen most often were compared."""

    relationships: tuple[Relationship, ...]
    kinds: int
    compared: int


def most_seen(observations: Iterable[Observation], most: int = MOST_KINDS) -> list[Signature]:
    """The ``most`` kinds of event seen most often over all the recordings (ties: the
    signature's order), in the signature's order."""
    times: Counter[Signature] = Counter()
    for _, kinds in observations:
        for kind in kinds:
            times[kind.signature] += len(kind.occurrences)
    chosen = sorted(times, key=lambda s: (-times[s], s))[:most]
    return sorted(chosen)


class _Teller:
    """Tells ``progress`` "looking for relationships, kind K of N" (and, comparing each value
    at its limit, ", value V of M") once ``TELL_EVERY_S`` seconds of ``clock`` have gone by
    since it began or last told."""

    def __init__(
        self,
        progress: Callable[[str], None] | None,
        clock: Callable[[], float],
        kinds: int,
        values: int,
    ) -> None:
        self._progress, self._clock, self._kinds, self._values = progress, clock, kinds, values
        self._last = clock() if progress is not None else 0.0

    def at(self, kind: int, value: int | None = None) -> None:
        if self._progress is None:
            return
        now = self._clock()
        if now - self._last >= TELL_EVERY_S:
            self._last = now
            text = f"looking for relationships, kind {kind} of {self._kinds}"
            if value is not None:
                text += f", value {value} of {self._values}"
            self._progress(text)


def relationship_search(
    observations: Iterable[Observation],
    candidates: Iterable[Candidate],
    *,
    within: int = DEFAULT_WITHIN,
    progress: Callable[[str], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> RelationshipSearch:
    """Relationships that hold in every one of the given recordings, among the kinds of event
    seen most often (``MOST_KINDS``). ``progress``, when given, is told which kind is being
    compared at least every ``TELL_EVERY_S`` seconds of ``clock`` (first as the cause of others,
    then as an effect of each value at its limit, saying which value too); if it raises, the
    search stops there."""
    check_telling(progress, clock)
    if isinstance(within, bool) or not isinstance(within, int) or within < 1:
        raise InvalidValueError(f"within must be a positive number of frames, got {within!r}")
    chosen = _checked_observations(observations)
    values = tuple(candidates)
    for candidate in values:
        if not isinstance(candidate, Candidate):
            raise InvalidValueError(f"expected a Candidate, got {candidate!r}")
    every = {k.signature for _, kinds in chosen for k in kinds}
    signatures = most_seen(chosen)
    seen = [_seen(o) for o in chosen]
    teller = _Teller(progress, clock, len(signatures), len(values))
    found: list[Relationship] = []
    for k, cause in enumerate(signatures, 1):
        for effect in signatures:
            teller.at(k)
            if cause != effect:
                relation = _follows(seen, cause, effect, within)
                if relation is not None:
                    found.append(relation)
    for k, effect in enumerate(signatures, 1):
        for v, candidate in enumerate(values, 1):
            teller.at(k, v)
            if candidate.kind is CandidateKind.COUNTER and candidate.details.get("interval"):
                continue  # clocks are at every value sooner or later
            relation = _at_limit(seen, effect, candidate)
            if relation is not None:
                found.append(relation)
    return RelationshipSearch(tuple(found), len(every), len(signatures))


def find_relationships(
    observations: Iterable[Observation],
    candidates: Iterable[Candidate],
    *,
    within: int = DEFAULT_WITHIN,
) -> tuple[Relationship, ...]:
    """Relationships that hold in every one of the given recordings (``relationship_search``'s)."""
    return relationship_search(observations, candidates, within=within).relationships
