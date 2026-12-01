"""Progress values and the end-of-level signal (DESIGN.md §3.2, §4; decision A-012).

Nothing here knows what a value means. A **progress value** goes up only when the screen
cuts to something new, holds still otherwise, and only ever drops back to where it started
(a new game or a game over). The best progress value gives the end-of-level signal: "a level
ends when this value goes up". From watching, that signal is at most high.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from ai_goblin_gamer.core import Frame, InvalidValueError
from ai_goblin_gamer.observation.recording import Recording
from ai_goblin_gamer.observation.screen_changes import ScreenChanges
from ai_goblin_gamer.understanding.candidates import Candidate, CandidateKind
from ai_goblin_gamer.understanding.events import (
    DEFAULT_RARE,
    DEFAULT_SCREEN_CUT,
    DEFAULT_WINDOW,
    candidate_series,
)
from ai_goblin_gamer.understanding.findings import Confidence, Evidence, EvidenceKind, Finding

END_OF_LEVEL = "finish: end of level"


@dataclass(frozen=True, slots=True)
class Rise:
    """One time a progress value went up, and the scene cut that came with it."""

    frame: Frame
    cut: Frame
    before: int
    after: int


@dataclass(frozen=True, slots=True)
class Progress:
    candidate: Candidate
    rises: tuple[Rise, ...]
    drops: int  # times it went back to its starting value

    @property
    def subject(self) -> str:
        return f"progress: {self.candidate.subject}"

    def claim(self) -> str:
        times = len(self.rises)
        return (
            f"goes up only when the screen changes scene ({times} time{'s' * (times != 1)}), "
            f"otherwise holds still, and only drops back to its start "
            f"({self.drops} time{'s' * (self.drops != 1)}): it looks like progress"
        )

    def evidence(self) -> tuple[Evidence, ...]:
        c = self.candidate
        return tuple(
            Evidence(
                EvidenceKind.RECORDING,
                f"at frame {rise.frame.number} {c.subject} went from {rise.before} to "
                f"{rise.after}, with a scene change at frame {rise.cut.number}",
                frames=tuple(sorted({rise.frame, rise.cut}, key=lambda f: f.number)),
                details={
                    "kind": "progress",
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

    def confidence(self) -> Confidence:
        return Confidence.HIGH if len(self.rises) >= 2 else Confidence.MEDIUM

    def to_finding(self) -> Finding:
        return Finding(self.subject, self.claim(), self.confidence(), self.evidence())


def _checked(
    recordings: Iterable[Recording], candidates: Iterable[Candidate]
) -> tuple[tuple[Recording, ...], tuple[Candidate, ...]]:
    chosen = tuple(recordings)
    for recording in chosen:
        if not isinstance(recording, Recording):
            raise InvalidValueError(f"expected a Recording, got {recording!r}")
        if len(recording) < 2:
            raise InvalidValueError("a recording needs at least two frames")
    values = tuple(candidates)
    for candidate in values:
        if not isinstance(candidate, Candidate):
            raise InvalidValueError(f"expected a Candidate, got {candidate!r}")
    return chosen, values


def _cuts(recording: Recording) -> tuple[tuple[int, ...], int] | None:
    """Scene cut indices, and the widest gap between captured screens (None if no screens)."""
    screens = ScreenChanges(recording)
    if screens.pairs < 1:
        return None
    gap = max(b - a for a, b in itertools.pairwise(screens.indices))
    return screens.scene_cuts(DEFAULT_SCREEN_CUT), gap


def _progress(
    recordings: Sequence[Recording],
    cuts: Sequence[tuple[tuple[int, ...], int]],
    candidate: Candidate,
) -> Progress | None:
    if candidate.kind is CandidateKind.COUNTER and candidate.details.get("interval") is not None:
        return None  # a clock goes up on its own
    series_all = [candidate_series(r, candidate) for r in recordings]
    lowest = min(int(np.min(s)) for s in series_all)
    rises: list[Rise] = []
    drops = 0
    for recording, series, (cut_at, gap) in zip(recordings, series_all, cuts, strict=True):
        moments = np.flatnonzero(series[1:] != series[:-1])
        if len(moments) > DEFAULT_RARE * (len(series) - 1):
            return None
        for moment in moments:
            i = int(moment) + 1
            before, after = int(series[i - 1]), int(series[i])
            if after < before:
                if after != lowest:
                    return None  # dropped somewhere other than its start
                drops += 1
                continue
            near = [c for c in cut_at if abs(c - i) <= DEFAULT_WINDOW + gap]
            if not near:
                return None  # went up without the scene changing
            cut = min(near, key=lambda c: abs(c - i))
            records = recording.records
            rises.append(Rise(records[i].frame, records[cut].frame, before, after))
    if not rises or drops >= len(rises):
        return None
    return Progress(candidate, tuple(rises), drops)


def find_progress(
    recordings: Iterable[Recording], candidates: Iterable[Candidate]
) -> tuple[Progress, ...]:
    """Progress values seen in every recording given, best first."""
    chosen, values = _checked(recordings, candidates)
    cuts = [_cuts(r) for r in chosen]
    if not chosen or any(c is None for c in cuts):
        return ()  # without screens a scene change can't be seen
    seen = [c for c in cuts if c is not None]
    found = [p for c in values if (p := _progress(chosen, seen, c)) is not None]
    return tuple(sorted(found, key=_rank))


def _rank(progress: Progress) -> tuple[int, bool, int, str]:
    """Most rises first; then values that go up one at a time (a count of levels rather
    than, say, where the level's data starts); then fewest drops; then by subject."""
    by_one = all(r.after - r.before == 1 for r in progress.rises)
    return (-len(progress.rises), not by_one, progress.drops, progress.subject)


def end_of_level(progress: Sequence[Progress]) -> Finding | None:
    """The end-of-level signal from the best progress value, if there is one."""
    if not progress:
        return None
    best = progress[0]
    if not isinstance(best, Progress):
        raise InvalidValueError(f"expected a Progress, got {best!r}")
    c = best.candidate
    times = len(best.rises)
    evidence = tuple(
        Evidence(
            e.kind,
            e.summary,
            frames=e.frames,
            details={**e.details, "value_subject": c.subject},
        )
        for e in best.evidence()
    )
    return Finding(
        END_OF_LEVEL,
        f"a level ends when {c.subject} goes up with a scene change "
        f"(seen {times} time{'s' * (times != 1)})",
        best.confidence(),
        evidence,
    )


def end_of_level_not_found(frames: int) -> Finding:
    """The honest answer when no progress value was seen."""
    search = Evidence(
        EvidenceKind.RECORDING,
        f"looked over {frames} frames for a value that goes up only when the scene changes; "
        "none did",
        supports=False,
        details={"frames_watched": frames},
    )
    return Finding(
        END_OF_LEVEL, "not found yet: no level was seen to end", Confidence.UNKNOWN, (search,)
    )


END_OF_GAME = "finish: end of game"


def end_of_game_not_seen() -> Finding:
    """The honest answer until the lab gets there (DESIGN.md §11)."""
    search = Evidence(
        EvidenceKind.RECORDING,
        "the lab learns the end of the game only by getting there, and hasn't yet",
        supports=False,
    )
    return Finding(
        END_OF_GAME,
        "not seen yet: the game's ending hasn't been reached",
        Confidence.UNKNOWN,
        (search,),
    )
