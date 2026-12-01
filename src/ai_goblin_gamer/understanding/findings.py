"""Findings, confidence levels and evidence trails (DESIGN.md §2, §3.3).

A finding can't exist without evidence, and its confidence can't be higher than its evidence
allows. A person's judgement is kept beside the evidence and never counts as evidence.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any

from ai_goblin_gamer.core import Frame, InvalidValueError


class Confidence(Enum):
    """How sure the lab is (DESIGN.md §3.3), from most to least sure."""

    CONFIRMED = "confirmed"
    HIGH = "high"
    MEDIUM = "medium"
    GUESS = "guess"
    UNKNOWN = "unknown"

    @property
    def rank(self) -> int:
        """Higher is surer: UNKNOWN 0 up to CONFIRMED 4."""
        return len(_ORDER) - 1 - _ORDER.index(self)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Confidence):
            return NotImplemented
        return self.rank < other.rank

    def __le__(self, other: object) -> bool:
        if not isinstance(other, Confidence):
            return NotImplemented
        return self.rank <= other.rank

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, Confidence):
            return NotImplemented
        return self.rank > other.rank

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, Confidence):
            return NotImplemented
        return self.rank >= other.rank


_ORDER = list(Confidence)


class EvidenceKind(Enum):
    """Where a piece of evidence came from (DESIGN.md §2)."""

    MEMORY_CHANGE = "memory change"
    SCREEN_CHANGE = "screen change"
    EXPERIMENT = "experiment"
    SAVE_STATE = "save state"
    RECORDING = "recorded play"


def _plain(value: Any, where: str) -> Any:
    """Check a detail value is plain data (for storage) and return a frozen copy."""
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise InvalidValueError(f"{where} must be a finite number")
        return value
    if isinstance(value, list | tuple):
        return tuple(_plain(v, where) for v in value)
    if isinstance(value, Mapping):
        if not all(isinstance(k, str) for k in value):
            raise InvalidValueError(f"{where} keys must be strings")
        return MappingProxyType({k: _plain(v, f"{where}.{k}") for k, v in value.items()})
    raise InvalidValueError(f"{where} must be plain data, got {type(value).__name__}")


def _text(value: object, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InvalidValueError(f"{what} must be non-empty text")
    return value


@dataclass(frozen=True, slots=True)
class Evidence:
    """One observation or experiment behind a finding.

    ``supports`` is False for evidence that contradicts the claim. ``with_cheats`` is True
    when it was gathered on a timeline with memory writes. ``details`` holds the raw values
    (addresses, numbers) shown one click deeper.
    """

    kind: EvidenceKind
    summary: str
    frames: tuple[Frame, ...] = ()
    trials: int = 0
    state: str | None = None
    supports: bool = True
    with_cheats: bool = False
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.kind, EvidenceKind):
            raise InvalidValueError(f"kind must be an EvidenceKind, got {self.kind!r}")
        _text(self.summary, "an evidence summary")
        if not isinstance(self.frames, tuple) or not all(isinstance(f, Frame) for f in self.frames):
            raise InvalidValueError("frames must be a tuple of Frame")
        if isinstance(self.trials, bool) or not isinstance(self.trials, int) or self.trials < 0:
            raise InvalidValueError(f"trials must be a non-negative integer, got {self.trials!r}")
        if self.kind is EvidenceKind.EXPERIMENT and self.trials < 1:
            raise InvalidValueError("experiment evidence must say how many trials it ran")
        if self.state is not None:
            _text(self.state, "a save state id")
        if self.kind is EvidenceKind.SAVE_STATE and self.state is None:
            raise InvalidValueError("save-state evidence must name the save state")
        for flag, name in ((self.supports, "supports"), (self.with_cheats, "with_cheats")):
            if not isinstance(flag, bool):
                raise InvalidValueError(f"{name} must be True or False")
        if not isinstance(self.details, Mapping):
            raise InvalidValueError("details must be a mapping")
        object.__setattr__(self, "details", _plain(self.details, "details"))


def allowed_confidence(evidence: tuple[Evidence, ...]) -> Confidence:
    """The highest confidence this evidence can justify.

    - Confirmed: at least two experiment trials support it and nothing contradicts it.
    - High: at least two pieces of supporting evidence and nothing contradicts it.
    - Medium: some supporting evidence.
    - Guess: evidence that doesn't support it yet (for example only contradictions).
    """
    supporting = [e for e in evidence if e.supports]
    contradicted = any(not e.supports for e in evidence)
    trials = sum(e.trials for e in supporting if e.kind is EvidenceKind.EXPERIMENT)
    if not supporting:
        return Confidence.GUESS
    if contradicted:
        return Confidence.MEDIUM
    if trials >= 2:
        return Confidence.CONFIRMED
    if len(supporting) >= 2:
        return Confidence.HIGH
    return Confidence.MEDIUM


class Verdict(Enum):
    """A person's view of a finding."""

    AGREE = "agree"
    CORRECT = "correct"
    REJECT = "reject"


@dataclass(frozen=True, slots=True)
class Judgement:
    """A person's judgement, kept beside the lab's evidence and never counted as evidence."""

    verdict: Verdict
    note: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.verdict, Verdict):
            raise InvalidValueError(f"verdict must be a Verdict, got {self.verdict!r}")
        if not isinstance(self.note, str):
            raise InvalidValueError("note must be text")
        if self.verdict is Verdict.CORRECT and not self.note.strip():
            raise InvalidValueError("a correction must say what is wrong")


@dataclass(frozen=True, slots=True)
class Finding:
    """Something the lab believes (or has not found) about the game, with its evidence trail.

    ``subject`` names what it is about ("the value at RAM 0x0012"); ``claim`` says what the
    lab believes in plain language. ``Confidence.UNKNOWN`` means "not found": its evidence
    describes the search.
    """

    subject: str
    claim: str
    confidence: Confidence
    evidence: tuple[Evidence, ...]
    judgements: tuple[Judgement, ...] = ()
    imported: bool = False

    def __post_init__(self) -> None:
        _text(self.subject, "a finding's subject")
        _text(self.claim, "a finding's claim")
        if not isinstance(self.confidence, Confidence):
            raise InvalidValueError(f"confidence must be a Confidence, got {self.confidence!r}")
        if not isinstance(self.evidence, tuple) or not all(
            isinstance(e, Evidence) for e in self.evidence
        ):
            raise InvalidValueError("evidence must be a tuple of Evidence")
        if not self.evidence:
            raise InvalidValueError(
                f"no evidence for {self.subject!r}: a finding without an evidence trail "
                "is not knowledge and is not kept"
            )
        allowed = allowed_confidence(self.evidence)
        if self.confidence > allowed:
            raise InvalidValueError(
                f"{self.subject!r} can be at most {allowed.value} on this evidence, "
                f"not {self.confidence.value}"
            )
        if not isinstance(self.judgements, tuple) or not all(
            isinstance(j, Judgement) for j in self.judgements
        ):
            raise InvalidValueError("judgements must be a tuple of Judgement")
        if not isinstance(self.imported, bool):
            raise InvalidValueError("imported must be True or False")

    @property
    def found_with_cheats(self) -> bool:
        """True while every piece of supporting evidence was gathered with cheats."""
        supporting = [e for e in self.evidence if e.supports]
        return bool(supporting) and all(e.with_cheats for e in supporting)

    @property
    def contradicted(self) -> bool:
        return any(not e.supports for e in self.evidence)

    def with_evidence(self, *evidence: Evidence, confidence: Confidence | None = None) -> Finding:
        """A copy with more evidence. The confidence stays unless a new one is given.

        New evidence never raises the confidence on its own, but a contradiction lowers it
        to what the evidence still allows.
        """
        trail = self.evidence + evidence
        level = self.confidence if confidence is None else confidence
        if confidence is None:
            level = min(level, allowed_confidence(trail))
        return Finding(self.subject, self.claim, level, trail, self.judgements, self.imported)

    def marked_with_cheats(self) -> Finding:
        """A copy whose evidence is all marked as gathered with cheats."""
        evidence = tuple(dataclasses.replace(e, with_cheats=True) for e in self.evidence)
        return Finding(
            self.subject, self.claim, self.confidence, evidence, self.judgements, self.imported
        )

    def judged(self, judgement: Judgement) -> Finding:
        """A copy with a person's judgement added. Confidence and evidence are unchanged."""
        return Finding(
            self.subject,
            self.claim,
            self.confidence,
            self.evidence,
            (*self.judgements, judgement),
            self.imported,
        )
