"""Relationships between events and values (DESIGN.md §3.2).

Found from recordings and kept only when they hold every time, in every recording given.
They stay at most "high": changing a value on purpose to see what follows needs cheats (E-4).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np
import numpy.typing as npt

from ai_goblin_gamer.core import Frame, InvalidValueError
from ai_goblin_gamer.observation.recording import Recording
from ai_goblin_gamer.understanding.candidates import Candidate, CandidateKind
from ai_goblin_gamer.understanding.events import EventKind, Occurrence, candidate_series
from ai_goblin_gamer.understanding.findings import Confidence, Evidence, EvidenceKind, Finding

DEFAULT_WITHIN = 60
MIN_TIMES = 2
MAX_SHARE_AT_LIMIT = 0.25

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


def _follows(
    observations: Sequence[Observation], cause: Signature, effect: Signature, within: int
) -> Relationship | None:
    supports: list[Support] = []
    effects_total = 0
    effects_after_cause = 0
    for recording, kinds in observations:
        last_frame = recording.records[-1].frame.number
        causes = [o for k in kinds if k.signature == cause for o in k.occurrences]
        effects = [o for k in kinds if k.signature == effect for o in k.occurrences]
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
    observations: Sequence[Observation], effect: Signature, candidate: Candidate
) -> Relationship | None:
    series_all = []
    before_values: list[tuple[Occurrence, int]] = []
    for recording, kinds in observations:
        series = candidate_series(recording, candidate)
        series_all.append(series)
        first_frame = recording.records[0].frame.number
        for kind in kinds:
            if kind.signature != effect:
                continue
            for occurrence in kind.occurrences:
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


def find_relationships(
    observations: Iterable[Observation],
    candidates: Iterable[Candidate],
    *,
    within: int = DEFAULT_WITHIN,
) -> tuple[Relationship, ...]:
    """Relationships that hold in every one of the given recordings."""
    if isinstance(within, bool) or not isinstance(within, int) or within < 1:
        raise InvalidValueError(f"within must be a positive number of frames, got {within!r}")
    chosen = _checked_observations(observations)
    values = tuple(candidates)
    for candidate in values:
        if not isinstance(candidate, Candidate):
            raise InvalidValueError(f"expected a Candidate, got {candidate!r}")
    signatures = sorted({k.signature for _, kinds in chosen for k in kinds})
    found: list[Relationship] = []
    for cause in signatures:
        for effect in signatures:
            if cause != effect:
                relation = _follows(chosen, cause, effect, within)
                if relation is not None:
                    found.append(relation)
    for effect in signatures:
        for candidate in values:
            if candidate.kind is CandidateKind.COUNTER and candidate.details.get("interval"):
                continue  # clocks are at every value sooner or later
            relation = _at_limit(chosen, effect, candidate)
            if relation is not None:
                found.append(relation)
    return tuple(found)
