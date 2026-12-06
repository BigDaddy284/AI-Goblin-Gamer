"""The game's own score value (DESIGN.md §3.2; T-734 Part C).

Nothing here knows what a value means. A **game score** is a value that, over the plays
given, never goes down and goes up at least ``MIN_RISES`` times at moments when the screen
did not cut to a new scene (a value that goes up only with scene changes looks like progress
instead, which the lab looks for elsewhere). A clock (a counter that moves at a regular
interval) is not one, and nor is a value the lab has already named lives, health, continues
or progress. Of the values that qualify, the one that rose most often is taken (ties: the
smaller step, then the subject). Without screens a scene change can't be seen, so no rise can
be shown to have come without one, and the lab says it hasn't found the score.
"""

from __future__ import annotations

import itertools
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from ai_goblin_gamer.core import Frame, InvalidValueError
from ai_goblin_gamer.observation.recording import Recording
from ai_goblin_gamer.observation.screen_changes import ScreenChanges
from ai_goblin_gamer.understanding.candidates import Candidate, CandidateKind
from ai_goblin_gamer.understanding.events import (
    DEFAULT_SCREEN_CUT,
    DEFAULT_WINDOW,
    candidate_series,
)
from ai_goblin_gamer.understanding.findings import Confidence, Evidence, EvidenceKind, Finding
from ai_goblin_gamer.understanding.notebook import Notebook
from ai_goblin_gamer.understanding.places import usable
from ai_goblin_gamer.understanding.roles import Role, role_place

GAME_SCORE = "game score"
SCORE_KIND = "game score"
MIN_RISES = 3
PROGRESS = "progress: "
NAMED_ROLES = (Role.LIVES, Role.HEALTH, Role.CONTINUES)


@dataclass(frozen=True, slots=True)
class ScoreRise:
    """One time the value went up with no scene change near it."""

    frame: Frame
    before: int
    after: int


@dataclass(frozen=True, slots=True)
class GameScore:
    candidate: Candidate
    rises: tuple[ScoreRise, ...]

    @property
    def step(self) -> int:
        """The smallest rise."""
        return min(r.after - r.before for r in self.rises)

    def claim(self) -> str:
        times = len(self.rises)
        return (
            f"{self.candidate.subject}: never went down, and went up {times} "
            f"time{'s' * (times != 1)} with no scene change: it looks like the game's own score"
        )

    def to_finding(self) -> Finding:
        c = self.candidate
        evidence = tuple(
            Evidence(
                EvidenceKind.RECORDING,
                f"at frame {rise.frame.number} {c.subject} went from {rise.before} to "
                f"{rise.after}, with no scene change",
                frames=(rise.frame,),
                details={
                    "kind": SCORE_KIND,
                    "value_subject": c.subject,
                    "region": c.region,
                    "address": c.address,
                    "size": c.size,
                    "order": c.order,
                    "before": rise.before,
                    "after": rise.after,
                },
            )
            for rise in self.rises
        )
        return Finding(GAME_SCORE, self.claim(), Confidence.HIGH, evidence)


def named_values(notebook: Notebook) -> frozenset[str]:
    """The values the lab has named lives, health, continues or progress (their subjects)."""
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    named = {place[0] for role in NAMED_ROLES if (place := role_place(notebook, role))}
    named |= {
        f.subject.removeprefix(PROGRESS)
        for f in notebook
        if f.subject.startswith(PROGRESS) and usable(f)
    }
    return frozenset(named)


def _cuts(recording: Recording) -> tuple[tuple[int, ...], int] | None:
    """Scene cut indices and the widest gap between captured screens; None without screens."""
    screens = ScreenChanges(recording)
    if screens.pairs < 1:
        return None
    gap = max(b - a for a, b in itertools.pairwise(screens.indices))
    return screens.scene_cuts(DEFAULT_SCREEN_CUT), gap


def _score(
    recordings: Sequence[Recording],
    cuts: Sequence[tuple[tuple[int, ...], int]],
    candidate: Candidate,
) -> GameScore | None:
    if candidate.kind is CandidateKind.COUNTER and candidate.details.get("interval") is not None:
        return None  # a clock goes up on its own
    rises: list[ScoreRise] = []
    for recording, (cut_at, gap) in zip(recordings, cuts, strict=True):
        series = candidate_series(recording, candidate)
        steps = series[1:] - series[:-1]
        if bool(np.any(steps < 0)):
            return None  # it went down
        for moment in np.flatnonzero(steps > 0):
            i = int(moment) + 1
            if any(abs(c - i) <= DEFAULT_WINDOW + gap for c in cut_at):
                continue  # with a scene change: not counted
            rises.append(ScoreRise(recording.records[i].frame, int(series[i - 1]), int(series[i])))
    if len(rises) < MIN_RISES:
        return None
    return GameScore(candidate, tuple(rises))


def not_found(frames: int, why: str) -> Finding:
    search = Evidence(
        EvidenceKind.RECORDING,
        f"looked over {frames} frames for a value that never goes down and goes up at least "
        f"{MIN_RISES} times with no scene change; {why}",
        supports=False,
        details={"frames_watched": frames},
    )
    return Finding(GAME_SCORE, f"not found yet: {why}", Confidence.UNKNOWN, (search,))


NONE_DID = "none did"
NO_SCREENS = "without the screen a rise can't be told apart from a scene change"


def find_game_score(
    recordings: Iterable[Recording],
    candidates: Iterable[Candidate],
    *,
    named: Collection[str] = (),
) -> Finding:
    """The finding "game score": the value found (HIGH, a piece of evidence for each rise)
    or "not found yet". ``named`` holds the subjects of values already named lives, health,
    continues or progress (``named_values``), which are never taken."""
    chosen = tuple(recordings)
    for recording in chosen:
        if not isinstance(recording, Recording):
            raise InvalidValueError(f"expected a Recording, got {recording!r}")
        if len(recording) < 2:
            raise InvalidValueError("a recording needs at least two frames")
    values = tuple(candidates)
    if not all(isinstance(c, Candidate) for c in values):
        raise InvalidValueError("candidates must be Candidates")
    if isinstance(named, str) or not all(isinstance(n, str) for n in named):
        raise InvalidValueError("named must be a collection of value subjects")
    frames = sum(len(r) - 1 for r in chosen)
    cuts = [_cuts(r) for r in chosen]
    if not chosen or any(c is None for c in cuts):
        return not_found(frames, NO_SCREENS if chosen else NONE_DID)
    seen = [c for c in cuts if c is not None]
    found = [
        score
        for c in values
        if c.subject not in named and (score := _score(chosen, seen, c)) is not None
    ]
    if not found:
        return not_found(frames, NONE_DID)
    best = min(found, key=lambda s: (-len(s.rises), s.step, s.candidate.subject))
    return best.to_finding()


def score_place(notebook: Notebook) -> tuple[str, dict[str, object]] | None:
    """The game score's subject and place (region, address, size, order), when the lab's own
    finding names one; None otherwise."""
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    finding = notebook.get(GAME_SCORE)
    if finding is None or not usable(finding):
        return None
    for evidence in finding.evidence:
        details = evidence.details
        if evidence.supports and details.get("kind") == SCORE_KIND:
            subject = details.get("value_subject")
            if isinstance(subject, str) and isinstance(details.get("address"), int):
                return subject, dict(details)
    return None
