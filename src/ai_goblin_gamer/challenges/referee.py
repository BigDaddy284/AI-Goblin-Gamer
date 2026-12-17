"""The referee: every rule on every frame of a recorded run (DESIGN.md §3.5).

Passed only when every rule held on every frame and the finish was reached. Failed names the
first frame where a rule broke. A game setup rule holds when the setting has the chosen value
on the run's first frame and never changes up to the finish; an only-certain-hits rule holds
when, every time health went down, the value that tells hits apart was allowed on the frame
before. Can't be judged when a rule needs something the lab hasn't confirmed. A run with any
write, or one that didn't begin at a clean start, can never pass.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any

import numpy as np
import numpy.typing as npt

from ai_goblin_gamer.adapters import WriteRecord
from ai_goblin_gamer.challenges.model import (
    Better,
    Challenge,
    Finish,
    Rule,
    RuleKind,
    Way,
    bonus_stages,
    hit_kind_place,
    known_values,
    lives_place,
    needs,
    setting_place,
    stage_findings,
    stages_looked_at,
)
from ai_goblin_gamer.core import Frame, InvalidValueError
from ai_goblin_gamer.observation.recording import Recording
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    Notebook,
    Role,
    role_place,
    value_series,
)
from ai_goblin_gamer.understanding.places import first_details

_ROLE_OF = {
    RuleKind.NO_DAMAGE: Role.HEALTH,
    RuleKind.NO_LIVES_LOST: Role.LIVES,
    RuleKind.NO_CONTINUES: Role.CONTINUES,
}


class Outcome(Enum):
    PASSED = "passed"
    FAILED = "failed"
    CANT_BE_JUDGED = "can't be judged"


@dataclass(frozen=True, slots=True)
class Score:
    """A particular way, measured: never part of the outcome, only reported with it."""

    way: str  # what was measured, as the way describes itself
    higher: bool  # higher is better (else lower)
    moments: tuple[tuple[int, int], ...] = ()  # (frame, value) at each moment, in order
    note: str | None = None  # why nothing could be measured, when it couldn't

    def __post_init__(self) -> None:
        if not isinstance(self.way, str) or not self.way:
            raise InvalidValueError("a score says what was measured")
        if not isinstance(self.higher, bool):
            raise InvalidValueError("higher must be True or False")
        if not isinstance(self.moments, tuple) or not all(
            isinstance(m, tuple) and len(m) == 2 and all(isinstance(v, int) for v in m)
            for m in self.moments
        ):
            raise InvalidValueError("moments must be (frame, value) pairs")
        if self.moments and self.note is not None:
            raise InvalidValueError("a measured score has no note")

    @property
    def best(self) -> int | None:
        values = [v for _, v in self.moments]
        if not values:
            return None
        return max(values) if self.higher else min(values)

    @property
    def average(self) -> float | None:
        values = [v for _, v in self.moments]
        return sum(values) / len(values) if values else None

    def describe(self) -> str:
        if self.note is not None:
            return f"{self.way}: not measured ({self.note})"
        if not self.moments:
            return f"{self.way}: nothing to measure (it never happened)"
        values = ", ".join(str(v) for _, v in self.moments)
        return (
            f"{self.way}: {len(self.moments)} time(s), {values}; best {self.best}, "
            f"average {self.average:.1f}"
        )


@dataclass(frozen=True, slots=True)
class Verdict:
    outcome: Outcome
    reason: str
    frame: Frame | None = None  # the first broken frame, or the finish for a pass
    rule: str | None = None  # the rule that broke
    unmet: tuple[str, ...] = ()  # why it can't be judged
    score: Score | None = None  # a particular way, measured; never changes the outcome

    def __post_init__(self) -> None:
        if self.score is not None and not isinstance(self.score, Score):
            raise InvalidValueError(f"score must be a Score, got {self.score!r}")
        if not isinstance(self.outcome, Outcome):
            raise InvalidValueError(f"outcome must be an Outcome, got {self.outcome!r}")
        if self.outcome is Outcome.FAILED and (self.frame is None or self.rule is None):
            raise InvalidValueError("a failed verdict names the frame and the rule")
        if self.outcome is Outcome.PASSED and self.frame is None:
            raise InvalidValueError("a pass names the frame the finish was reached")
        if self.outcome is Outcome.CANT_BE_JUDGED and not self.unmet:
            raise InvalidValueError("a verdict that can't be judged says why")


@dataclass(frozen=True, slots=True)
class RunRecord:
    """What the referee needs about one run on the real timeline."""

    recording: Recording
    writes: tuple[WriteRecord, ...]  # every write made during the run
    clean_start: bool  # began at power-on, or a state with nothing ever written on the way
    fresh_notebook: bool = False  # the lab started this run knowing nothing of the game
    ending_frame: Frame | None = None  # where the ending was seen during the run, if it was
    # Where the real timeline was taken back (a save state loaded and kept). A recording is
    # always unbroken, so the run itself says where this happened.
    rewinds: tuple[Frame, ...] = ()
    # Where the player loaded a save state while deciding (thinking ahead, DESIGN.md §3.4b).
    looked_ahead: tuple[Frame, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.recording, Recording) or len(self.recording) < 1:
            raise InvalidValueError("a run needs a recording with at least its first frame")
        if not isinstance(self.writes, tuple) or not all(
            isinstance(w, WriteRecord) for w in self.writes
        ):
            raise InvalidValueError("writes must be a tuple of WriteRecord")
        for flag, name in ((self.clean_start, "clean_start"), (self.fresh_notebook, "fresh")):
            if not isinstance(flag, bool):
                raise InvalidValueError(f"{name} must be True or False")
        if self.ending_frame is not None and not isinstance(self.ending_frame, Frame):
            raise InvalidValueError("ending_frame must be a Frame or None")
        for frames, name in ((self.rewinds, "rewinds"), (self.looked_ahead, "looked_ahead")):
            if not isinstance(frames, tuple) or not all(isinstance(f, Frame) for f in frames):
                raise InvalidValueError(f"{name} must be a tuple of Frame")


@dataclass(frozen=True, slots=True)
class _Break:
    index: int  # record index
    rule: str
    reason: str
    first: bool = False  # cheats and clean start come first among equals


def _series(recording: Recording, place: Mapping[str, Any]) -> npt.NDArray[np.int64] | None:
    region = place.get("region")
    if region not in recording.regions:
        return None
    return value_series(
        recording,
        str(region),
        int(place["address"]),
        int(place.get("size", 1)),
        place.get("order") if isinstance(place.get("order"), str) else None,
    )


def _index_of(recording: Recording, frame: Frame) -> int | None:
    for i, record in enumerate(recording.records):
        if record.frame.number >= frame.number:
            return i
    return None


def _finish(
    challenge: Challenge, notebook: Notebook, run: RunRecord
) -> tuple[int | None, str | None]:
    """The record index where the finish was reached, or why it can't be seen."""
    recording = run.recording
    if challenge.finish is Finish.FAR:
        # Reached at the run's last record: the run goes on for as long as it is played.
        return len(recording.records) - 1, None
    if challenge.finish is Finish.GAME:
        if run.ending_frame is None:
            return None, None
        return _index_of(recording, run.ending_frame), None
    level = notebook.get(END_OF_LEVEL)
    details = first_details(level) if level is not None else None
    if details is None:
        return None, "where the progress value is isn't known"
    series = _series(recording, details)
    if series is None:
        return None, f"the progress value's memory ({details.get('region')}) wasn't recorded"
    risen = np.flatnonzero(series > series[0])
    return (int(risen[0]) if len(risen) else None), None


def _value_breaks(
    rule: Rule, notebook: Notebook, recording: Recording, end: int
) -> tuple[_Break | None, str | None]:
    role = _ROLE_OF[rule.kind]
    # "No lives lost" reads the value proven to go down at a setback where there is one (T-753a).
    named = (
        lives_place(notebook) if rule.kind is RuleKind.NO_LIVES_LOST else role_place(notebook, role)
    )
    if named is None:
        return None, None  # reported by the needs
    subject, place, _ = named
    series = _series(recording, place)
    if series is None:
        return None, f"{role.value}'s memory ({place.get('region')}) wasn't recorded"
    steps = np.diff(series[: end + 1])
    broke = steps != 0 if rule.kind is RuleKind.NO_CONTINUES else steps < 0
    where = np.flatnonzero(broke)
    if not len(where):
        return None, None
    i = int(where[0]) + 1
    before, after = int(series[i - 1]), int(series[i])
    verb = "changed" if rule.kind is RuleKind.NO_CONTINUES else "went down"
    reason = f"{role.value} ({subject}) {verb} from {before} to {after}"
    return _Break(i, rule.describe(), reason), None


def _setting_breaks(
    rule: Rule, notebook: Notebook, recording: Recording, end: int
) -> tuple[_Break | None, str | None]:
    finding = notebook.get(rule.setting or "")
    place = setting_place(finding) if finding is not None else None
    if place is None:
        return None, None  # reported by the needs
    series = _series(recording, place)
    if series is None:
        return None, f"{rule.place}'s memory ({place.get('region')}) wasn't recorded"
    if int(series[0]) != rule.value:
        reason = f"{rule.place} was {int(series[0])} at the start, not {rule.value}"
        return _Break(0, rule.describe(), reason), None
    where = np.flatnonzero(series[: end + 1] != rule.value)
    if not len(where):
        return None, None
    i = int(where[0])
    reason = f"{rule.place} changed from {rule.value} to {int(series[i])}"
    return _Break(i, rule.describe(), reason), None


def _hits_breaks(
    rule: Rule, notebook: Notebook, recording: Recording, end: int
) -> tuple[_Break | None, str | None]:
    named = role_place(notebook, Role.HEALTH)
    finding = notebook.get(rule.hits or "")
    place = hit_kind_place(finding) if finding is not None else None
    if named is None or place is None:
        return None, None  # reported by the needs
    subject, health_place, _ = named
    health = _series(recording, health_place)
    if health is None:
        return None, f"health's memory ({health_place.get('region')}) wasn't recorded"
    kind = _series(recording, place)
    if kind is None:
        return None, f"{rule.place}'s memory ({place.get('region')}) wasn't recorded"
    allowed = set(rule.allowed or ())
    for step in np.flatnonzero(np.diff(health[: end + 1]) < 0):
        i = int(step) + 1
        if int(kind[i - 1]) not in allowed:
            reason = (
                f"health ({subject}) went down from {int(health[i - 1])} to {int(health[i])} "
                f"while {rule.place} was {int(kind[i - 1])}, not "
                f"{' or '.join(str(v) for v in sorted(allowed))}"
            )
            return _Break(i, rule.describe(), reason), None
    return None, None


def _stage_series(
    notebook: Notebook, recording: Recording, end: int
) -> tuple[Any | None, str | None]:
    """The progress value at each record, or why stages can't be told in this run."""
    looked, _ = stage_findings(notebook)
    level = notebook.get(END_OF_LEVEL)
    place = first_details(level) if level is not None else None
    if looked is None:
        return None, None  # reported by the needs
    if place is None:
        return None, "where the progress value is isn't known, so stages can't be told"
    series = _series(recording, place)
    if series is None:
        return None, f"the progress value's memory ({place.get('region')}) wasn't recorded"
    played = series[: max(end, 1)]  # the stages inputs were pressed in, up to the finish
    unseen = sorted({int(v) for v in played} - set(stages_looked_at(looked)))
    if unseen:
        where = ", ".join(str(v) for v in unseen)
        return None, f"the lab hasn't looked at the stage(s) at {where} for playing for real"
    return series, None


def _for_real_breaks(
    rule: Rule, notebook: Notebook, recording: Recording, end: int
) -> tuple[_Break | None, str | None]:
    series, unmet = _stage_series(notebook, recording, end)
    if series is None:
        return None, unmet
    bonus = bonus_stages(notebook)
    records = recording.records
    idle = 0
    for i in range(1, end + 1):
        stage = int(series[i - 1])  # the stage the input at record i was pressed in
        if stage not in bonus:
            idle = 0
            continue
        held = {b.name for b in records[i].inputs}
        skipped = sorted(set(bonus[stage][1]) & held)
        if skipped:
            reason = f"{skipped[0]} was pressed in the stage at {stage}, which skips it"
            return _Break(i, rule.describe(), reason), None
        idle = idle + 1 if not held else 0
        if idle > (rule.frames or 0):
            reason = f"nothing was pressed for {idle} frames in the stage at {stage}"
            return _Break(i, rule.describe(), reason), None
    return None, None


_CHECKS = {
    RuleKind.SETTING: _setting_breaks,
    RuleKind.ONLY_HITS: _hits_breaks,
    RuleKind.FOR_REAL: _for_real_breaks,
}


def _breaks(
    challenge: Challenge, notebook: Notebook, run: RunRecord, end: int, unmet: set[str]
) -> tuple[list[_Break], list[str]]:
    recording = run.recording
    breaks: list[_Break] = []
    unseen: list[str] = []
    cheats = challenge.rule(RuleKind.NO_CHEATS)
    assert cheats is not None  # every challenge has it
    if not run.clean_start:
        reason = "the run didn't begin at power-on or at a state with a clean history"
        breaks.append(_Break(0, cheats.describe(), reason, first=True))
    if run.writes:
        write = min(run.writes, key=lambda w: w.frame.number)
        i = _index_of(recording, write.frame)
        reason = f"memory was written ({write.region} 0x{write.address:04X}, by {write.source})"
        breaks.append(_Break(0 if i is None else i, cheats.describe(), reason, first=True))
    for rule in challenge.rules:
        if rule.kind is RuleKind.NO_REWINDS and run.rewinds:
            back = min(run.rewinds, key=lambda f: f.number)
            i = _index_of(recording, back)
            if i is not None and i <= end:  # after the finish nothing counts
                reason = f"the real timeline was taken back at frame {back.number}"
                breaks.append(_Break(i, rule.describe(), reason))
        elif rule.kind is RuleKind.NO_THINKING_AHEAD and run.looked_ahead:
            first = min(run.looked_ahead, key=lambda f: f.number)
            i = _index_of(recording, first)
            if i is not None and i <= end:
                reason = f"the lab loaded a save state to imagine futures at frame {first.number}"
                breaks.append(_Break(i, rule.describe(), reason))
        elif rule.kind is RuleKind.FRESH_NOTEBOOK and not run.fresh_notebook:
            reason = "the lab already knew this game before the run"
            breaks.append(_Break(0, rule.describe(), reason))
        elif (rule.kind in _CHECKS or rule.kind in _ROLE_OF) and rule.describe() not in unmet:
            check = _CHECKS.get(rule.kind, _value_breaks)
            found, missing = check(rule, notebook, recording, end)
            if found is not None:
                breaks.append(found)
            if missing is not None:
                unseen.append(missing)
    return breaks, unseen


def _moments(
    recording: Recording, way: Way, places: Mapping[str, Mapping[str, Any]]
) -> list[int] | str:
    """The record indices where the way's moment happened, or why they can't be seen."""
    button = way.button
    if button is not None:
        held = [any(b.name == button for b in r.inputs) for r in recording.records]
        return [i for i in range(1, len(held)) if held[i] and not held[i - 1]]
    series = _series(recording, places[way.when])
    if series is None:
        return f"{way.when}'s memory wasn't recorded"
    return [int(i) + 1 for i in np.flatnonzero(np.diff(series) > 0)]


def _score(challenge: Challenge, notebook: Notebook, run: RunRecord) -> Score | None:
    rule = challenge.rule(RuleKind.WAY)
    if rule is None or rule.way is None:
        return None
    way = rule.way
    score = Score(way.describe(), way.better is Better.HIGHER)
    places = known_values(notebook)
    missing = [v for v in way.values if v not in places]
    if missing:
        return replace(score, note=f"the lab hasn't found {', '.join(missing)}")
    recording = run.recording
    reads = [_series(recording, places[v]) for v in (way.measure, way.apart_from) if v]
    if any(r is None for r in reads):
        return replace(score, note="the measured value's memory wasn't recorded")
    moments = _moments(recording, way, places)
    if isinstance(moments, str):
        return replace(score, note=moments)
    finished, _ = _finish(challenge, notebook, run)
    end = len(recording) - 1 if finished is None else finished
    measured = []
    for i in moments:
        if i > end:
            break
        values = [int(r[i - 1]) for r in reads if r is not None]
        value = values[0] if len(values) == 1 else abs(values[0] - values[1])
        measured.append((recording.records[i].frame.number, value))
    return replace(score, moments=tuple(measured))


def judge(challenge: Challenge, notebook: Notebook, run: RunRecord) -> Verdict:
    """The verdict on one recorded run, with the particular way's score when one is asked."""
    if not isinstance(challenge, Challenge):
        raise InvalidValueError(f"expected a Challenge, got {challenge!r}")
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    if not isinstance(run, RunRecord):
        raise InvalidValueError(f"expected a RunRecord, got {run!r}")
    verdict = _judge(challenge, notebook, run)
    score = _score(challenge, notebook, run)
    return verdict if score is None else replace(verdict, score=score)


def _judge(challenge: Challenge, notebook: Notebook, run: RunRecord) -> Verdict:
    recording = run.recording
    records = recording.records
    last = len(records) - 1
    if challenge.finish is Finish.FAR and last == 0:
        return Verdict(
            Outcome.FAILED, "nothing was played", records[0].frame, challenge.finish.value
        )
    scored = {r.describe() for r in challenge.rules if r.kind is RuleKind.WAY}
    # A score is only reported: what it can't measure never stops a run being judged.
    missing = [n for n in needs(challenge, notebook) if not n.met and n.part not in scored]
    unmet = [f"{n.part}: {n.reason}" for n in missing]
    finished, unseen_finish = _finish(challenge, notebook, run)
    if unseen_finish is not None and not any(n.part == challenge.finish.value for n in missing):
        unmet.append(f"{challenge.finish.value}: {unseen_finish}")
    end = last if finished is None else finished
    breaks, unseen = _breaks(challenge, notebook, run, end, {n.part for n in missing})
    unmet += unseen
    limit = challenge.rule(RuleKind.TIME_LIMIT)
    if limit is not None and limit.frames is not None:
        start = records[0].frame.number
        over = next(
            (i for i, r in enumerate(records) if r.frame.number - start > limit.frames), None
        )
        if over is not None and (finished is None or over <= finished):
            reason = f"{limit.frames} frames passed without the finish"
            breaks.append(_Break(over, limit.describe(), reason))
    finish_known = not any(u.startswith(challenge.finish.value) for u in unmet)
    if finished is None and finish_known:
        breaks.append(_Break(last, challenge.finish.value, "the finish wasn't reached"))
    if not finish_known:
        # Without the finish, where the run ended isn't known: only a write or an unclean
        # start can be judged, because nothing makes those right.
        breaks = [b for b in breaks if b.first]
    if breaks:
        first = min(breaks, key=lambda b: (b.index, not b.first))
        return Verdict(
            Outcome.FAILED,
            f"at frame {records[first.index].frame.number}: {first.reason}",
            records[first.index].frame,
            first.rule,
        )
    if unmet:
        return Verdict(Outcome.CANT_BE_JUDGED, "; ".join(unmet), unmet=tuple(unmet))
    assert finished is not None
    frame = records[finished].frame
    reached = (
        f"got as far as frame {frame.number}"
        if challenge.finish is Finish.FAR
        else f"{challenge.finish.value} at frame {frame.number}"
    )
    return Verdict(Outcome.PASSED, f"{reached}; every rule held on every frame", frame)
