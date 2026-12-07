"""Progress values and the end-of-level signal (DESIGN.md §3.2, §4; decision A-012).

Nothing here knows what a value means. A **progress value** goes up only when the screen
cuts to something new, holds still otherwise, and only ever drops back to where it started
(a new game or a game over). The best progress value gives the end-of-level signal: "a level
ends when this value goes up". From watching, that signal is at most high.
"""

from __future__ import annotations

import dataclasses
import itertools
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from ai_goblin_gamer.core import Frame, InvalidValueError
from ai_goblin_gamer.observation.recording import Recording
from ai_goblin_gamer.observation.screen_changes import ScreenChanges
from ai_goblin_gamer.understanding.candidates import Candidate, CandidateKind
from ai_goblin_gamer.understanding.events import (
    DEFAULT_RARE,
    DEFAULT_SCREEN_CUT,
    DEFAULT_WINDOW,
    ValueTeller,
    candidate_series,
    check_telling,
    value_series,
)
from ai_goblin_gamer.understanding.findings import Confidence, Evidence, EvidenceKind, Finding
from ai_goblin_gamer.understanding.notebook import Notebook
from ai_goblin_gamer.understanding.places import first_details, value_places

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
    """Scene cut indices, and the widest gap between captured screens (None if no screens);
    kept with the recording until it grows (T-736)."""
    return recording.kept(("finish", "cuts"), lambda: _cuts_now(recording))


def _cuts_now(recording: Recording) -> tuple[tuple[int, ...], int] | None:
    screens = ScreenChanges(recording)
    if screens.pairs < 1:
        return None
    gap = max(b - a for a, b in itertools.pairwise(screens.indices))
    return screens.scene_cuts(DEFAULT_SCREEN_CUT), gap


def _rises(
    recordings: Sequence[Recording],
    cuts: Sequence[tuple[tuple[int, ...], int]],
    series_all: Sequence[npt.NDArray[np.int64]],
    known_lowest: int | None = None,
    *,
    finding: bool = True,
) -> tuple[tuple[Rise, ...], int] | str:
    """The value's rises with a scene change and its drops to its start, or why it isn't
    progress. Its start is the lowest it has been seen at, here or before (``known_lowest``).
    No rises at all is not a reason: then there is nothing to judge.

    When ``finding`` (looking for progress values), one that drops back as often as it rises
    is not taken: a poor player's game overs can't be told from something coming and going.
    When judging a value already found (``finding`` False), that alone doesn't rule it out;
    instead every drop must come with a scene change too, as a new game or a game over does.
    """
    lowest = min(int(np.min(s)) for s in series_all)
    if known_lowest is not None:
        lowest = min(lowest, known_lowest)
    rises: list[Rise] = []
    drops = 0
    for recording, series, (cut_at, gap) in zip(recordings, series_all, cuts, strict=True):
        moments = np.flatnonzero(series[1:] != series[:-1])
        if len(moments) > DEFAULT_RARE * (len(series) - 1):
            return "it changed too often"
        for moment in moments:
            i = int(moment) + 1
            before, after = int(series[i - 1]), int(series[i])
            records = recording.records
            if after < before:
                if after != lowest:
                    return (
                        f"at frame {records[i].frame.number} it dropped to {after}, not to its "
                        f"start ({lowest})"
                    )
                if not finding and not any(abs(c - i) <= DEFAULT_WINDOW + gap for c in cut_at):
                    return (
                        f"at frame {records[i].frame.number} it dropped back without the scene "
                        "changing"
                    )
                drops += 1
                continue
            near = [c for c in cut_at if abs(c - i) <= DEFAULT_WINDOW + gap]
            if not near:
                return f"at frame {records[i].frame.number} it went up without the scene changing"
            cut = min(near, key=lambda c: abs(c - i))
            rises.append(Rise(records[i].frame, records[cut].frame, before, after))
    if finding and rises and drops >= len(rises):
        return f"it dropped back {drops} times and went up only {len(rises)}"
    return tuple(rises), drops


def _progress(
    recordings: Sequence[Recording],
    cuts: Sequence[tuple[tuple[int, ...], int]],
    candidate: Candidate,
) -> Progress | None:
    if candidate.kind is CandidateKind.COUNTER and candidate.details.get("interval") is not None:
        return None  # a clock goes up on its own
    found = _rises(recordings, cuts, [candidate_series(r, candidate) for r in recordings])
    if isinstance(found, str) or not found[0]:
        return None
    return Progress(candidate, *found)


def find_progress(
    recordings: Iterable[Recording],
    candidates: Iterable[Candidate],
    *,
    progress: Callable[[str], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[Progress, ...]:
    """Progress values seen in every recording given, best first. ``progress``, when given,
    is told "value V of N" at least every ``TELL_EVERY_S`` seconds of ``clock`` while the
    values are gone through (T-729); if it raises, the search stops there."""
    check_telling(progress, clock)
    chosen, values = _checked(recordings, candidates)
    cuts = [_cuts(r) for r in chosen]
    if not chosen or any(c is None for c in cuts):
        return ()  # without screens a scene change can't be seen
    seen = [c for c in cuts if c is not None]
    teller = ValueTeller(progress, clock, len(values))
    found = []
    for v, candidate in enumerate(values, 1):
        teller.at(v)
        found_one = _progress(chosen, seen, candidate)
        if found_one is not None:
            found.append(found_one)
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


# --- judging again with further play (T-512c2) ----------------------------------------------

PROGRESS = "progress: "


@dataclass(frozen=True, slots=True)
class Rejudged:
    """What further play showed about the lab's progress values."""

    level_ends: tuple[tuple[int, str], ...] = ()  # (frame, the value that went up)
    failed: tuple[tuple[str, str], ...] = ()  # (value, why it isn't progress)
    missed: tuple[tuple[str, int], ...] = ()  # (value, frame of a level end it didn't go up at)
    end_of_level: Finding | None = None  # the signal recorded, if it was judged again
    recorded: tuple[str, ...] = ()


def _judged(finding: Finding) -> bool:
    """A progress value judged again: the lab's own, at medium or above. One seen only with
    cheats is judged too (T-731: step 3 may find one in its own play with infinite lives), so
    further play with cheats can choose the end-of-level signal from it, marked found with
    cheats, and play without them can check it again (DESIGN.md §3.4)."""
    return not finding.imported and finding.confidence >= Confidence.MEDIUM


def _progress_values(notebook: Notebook) -> dict[str, tuple[Finding, Mapping[str, Any]]]:
    found = {}
    for finding in notebook:
        if not finding.subject.startswith(PROGRESS) or not _judged(finding):
            continue
        details = first_details(finding)
        if details is None or not isinstance(details.get("address"), int):
            continue
        found[finding.subject.removeprefix(PROGRESS)] = (finding, details)
    return found


def _series(
    recordings: Sequence[Recording], place: Mapping[str, Any]
) -> list[npt.NDArray[np.int64]] | None:
    order = place.get("order")
    try:
        return [
            value_series(
                r,
                str(place.get("region")),
                int(place["address"]),
                int(place.get("size", 1)),
                order if isinstance(order, str) else None,
            )
            for r in recordings
        ]
    except InvalidValueError:
        return None  # not in what was recorded


def _rise_evidence(value: str, place: Mapping[str, Any], rise: Rise, cheats: bool) -> Evidence:
    return Evidence(
        EvidenceKind.RECORDING,
        f"at frame {rise.frame.number} {value} went from {rise.before} to {rise.after}, with a "
        f"scene change at frame {rise.cut.number}",
        frames=tuple(sorted({rise.frame, rise.cut}, key=lambda f: f.number)),
        with_cheats=cheats,
        details={
            "kind": "progress",
            "region": place.get("region"),
            "address": place.get("address"),
            "size": place.get("size", 1),
            "order": place.get("order"),
            "before": rise.before,
            "after": rise.after,
        },
    )


def rejudge_end_of_level(
    notebook: Notebook, recordings: Iterable[Recording], *, with_cheats: bool
) -> Rejudged:
    """Test the notebook's progress values again on further play, and choose the end-of-level
    signal again from those that held up. Recordings without screens or without any level
    end change nothing."""
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    if not isinstance(with_cheats, bool):
        raise InvalidValueError("with_cheats must be True or False")
    chosen = tuple(recordings)
    if not chosen or not all(isinstance(r, Recording) for r in chosen):
        raise InvalidValueError("give at least one Recording")
    cuts = [_cuts(r) for r in chosen if len(r) >= 2]
    if len(cuts) != len(chosen) or any(c is None for c in cuts):
        return Rejudged()  # without screens a scene change can't be seen
    seen = [c for c in cuts if c is not None]
    window = DEFAULT_WINDOW + max(gap for _, gap in seen)
    values = _progress_values(notebook)
    places = value_places(notebook)
    rises: dict[str, tuple[Rise, ...]] = {}
    failed: dict[str, str] = {}
    for value, (_, place) in sorted(values.items()):
        series = _series(chosen, place)
        if series is None:
            continue
        low = places.get(value, {}).get("min")
        found = _rises(chosen, seen, series, low if isinstance(low, int) else None, finding=False)
        if isinstance(found, str):
            failed[value] = found
        else:
            rises[value] = found[0]
    ends = sorted({(r.frame.number, v) for v, rs in rises.items() for r in rs})
    if not ends:
        return Rejudged()  # no level ended: nothing to judge by
    missed = sorted(
        (value, frame)
        for value in rises
        for frame, by in ends
        if by != value and not any(abs(r.frame.number - frame) <= window for r in rises[value])
    )
    recorded = _record_judgements(notebook, values, rises, failed, missed, ends, with_cheats)
    level = _choose_end_of_level(notebook)
    notebook.record(level)
    return Rejudged(
        tuple(ends),
        tuple(sorted(failed.items())),
        tuple(missed),
        level,
        (*recorded, level.subject),
    )


def _record_judgements(
    notebook: Notebook,
    values: Mapping[str, tuple[Finding, Mapping[str, Any]]],
    rises: Mapping[str, tuple[Rise, ...]],
    failed: Mapping[str, str],
    missed: Sequence[tuple[str, int]],
    ends: Sequence[tuple[int, str]],
    cheats: bool,
) -> list[str]:
    against: dict[str, list[Evidence]] = {}
    for value, why in failed.items():
        against.setdefault(value, []).append(
            Evidence(
                EvidenceKind.RECORDING,
                f"watched further: {why}, so it isn't progress",
                supports=False,
                with_cheats=cheats,
            )
        )
    for value, frame in missed:
        by = next(v for f, v in ends if f == frame)
        against.setdefault(value, []).append(
            Evidence(
                EvidenceKind.RECORDING,
                f"a level ended at frame {frame} ({by} went up with the scene) and {value} "
                "didn't go up",
                frames=(Frame(frame),),
                supports=False,
                with_cheats=cheats,
                details={"level_end_by": by},
            )
        )
    recorded = []
    for value, (finding, place) in sorted(values.items()):
        more = list(against.get(value, ()))
        if value not in against:
            # A rise the finding already holds (step 3 found the value in these very
            # recordings, T-731) is one sighting, never counted twice.
            more += [
                e
                for r in rises.get(value, ())
                if (e := _rise_evidence(value, place, r, cheats)) not in finding.evidence
            ]
        if more:
            notebook.record(finding.with_evidence(*more))
            recorded.append(finding.subject)
    return recorded


def _choose_end_of_level(notebook: Notebook) -> Finding:
    """The end-of-level signal from the progress values with nothing against them."""
    values = _progress_values(notebook)
    clear = {v: f for v, (f, _) in values.items() if not f.contradicted}
    counts = {
        v: sum(1 for e in f.evidence if e.supports and e.details.get("kind") == "progress")
        for v, f in clear.items()
    }
    best = max(counts.values(), default=0)
    top = sorted(v for v, n in counts.items() if n == best and n > 0)
    others = sorted(set(values) - set(clear))
    if len(top) != 1:
        names = " or ".join(top) if top else "none"
        search = Evidence(
            EvidenceKind.RECORDING,
            f"judged again on further play: {len(top)} values fit equally well ({names}); "
            f"{len(others)} were shown not to be progress",
            supports=False,
            details={"candidates": tuple(top), "ruled_out": tuple(others)},
        )
        claim = (
            f"not sure: a level ends when {names} goes up"
            if top
            else "not found: every value that looked like progress was shown not to be"
        )
        return Finding(END_OF_LEVEL, claim, Confidence.UNKNOWN, (search,))
    value = top[0]
    finding = clear[value]
    evidence = tuple(
        dataclasses.replace(e, details={**e.details, "value_subject": value})
        for e in finding.evidence
        if e.supports and e.details.get("kind") == "progress"
    )
    level = Finding(
        END_OF_LEVEL,
        f"a level ends when {value} goes up with a scene change (seen {best} times)",
        Confidence.HIGH if best >= 2 else Confidence.MEDIUM,
        evidence,
    )
    # The choice rests on cheats if another value was ruled out only by play with cheats.
    rests_on_cheats = any(
        all(e.with_cheats for e in values[v][0].evidence if not e.supports) for v in others
    )
    return level.marked_with_cheats() if rests_on_cheats else level
