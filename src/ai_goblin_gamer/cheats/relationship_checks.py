"""Checking relationships by setting values (DESIGN.md §3.2 and §3.4, decision A-010).

A relationship "B happens when X is at its limit" found by watching stays at high. Here the
lab puts X at that limit with its own tested set-once cheat, from a save state, and watches
whether B follows, compared with the same moment without the cheat.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.cheats.engine import CheatEngine
from ai_goblin_gamer.cheats.model import Cheat, CheatKind, CheatStatus
from ai_goblin_gamer.cheats.proposals import propose_cheats
from ai_goblin_gamer.cheats.testing import DEFAULT_FRAMES, DEFAULT_REPEATS, try_cheat
from ai_goblin_gamer.core import Button, GoblinError, InvalidValueError
from ai_goblin_gamer.observation.experiments import Experiment
from ai_goblin_gamer.observation.recording import Recorder, Recording
from ai_goblin_gamer.observation.screen_changes import ScreenChanges
from ai_goblin_gamer.understanding import (
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    RelationKind,
    allowed_confidence,
)
from ai_goblin_gamer.understanding.events import (
    DEFAULT_SCREEN_CUT,
    DEFAULT_WINDOW,
    MANY,
    SCREEN,
    value_series,
)
from ai_goblin_gamer.understanding.places import first_details, usable, value_places
from ai_goblin_gamer.understanding.roles import record_roles

Part = tuple[str, str]
Place = Mapping[str, Any]


class CheckOutcome(Enum):
    CONFIRMED = "confirmed"  # B followed with the value set, every time, and never without
    CONTRADICTED = "contradicted"  # B never followed with the value set
    CANT_TELL = "can't tell"  # nothing was learned; nothing was recorded


@dataclass(frozen=True, slots=True)
class RelationshipCheck:
    """What a check decided. ``finding`` is the finding as the notebook now holds it."""

    finding: Finding
    outcome: CheckOutcome
    reason: str


@dataclass(frozen=True, slots=True)
class _Relation:
    value_subject: str
    value: int
    effect: tuple[Part, ...]


def _relation_details(finding: Finding) -> Mapping[str, Any]:
    for evidence in finding.evidence:
        if evidence.supports and evidence.kind is EvidenceKind.RECORDING:
            relation = evidence.details.get("relation")
            if relation in (RelationKind.AT_LIMIT.value, RelationKind.FOLLOWS.value):
                return evidence.details
    raise InvalidValueError(f"{finding.subject!r} is not a relationship the lab found by watching")


def _parse(finding: Finding) -> _Relation | str:
    """The relationship to check, or why it can't be checked (raises for refusals)."""
    details = _relation_details(finding)
    if details.get("relation") == RelationKind.FOLLOWS.value:
        raise InvalidValueError(
            "a 'follows' relationship starts with an event, not a value the lab can set, "
            "so it can't be checked by setting a value; it stays at high"
        )
    subject, value = details.get("value_subject"), details.get("value")
    if not isinstance(subject, str) or isinstance(value, bool) or not isinstance(value, int):
        raise InvalidValueError(f"{finding.subject!r} doesn't say which value is at which limit")
    effect = details.get("effect")
    if not isinstance(effect, tuple) or not effect:
        return "the finding doesn't say what the event looks like, so it can't be watched for"
    parts: list[Part] = []
    for part in effect:
        if (
            not isinstance(part, tuple)
            or len(part) != 2
            or not all(isinstance(p, str) for p in part)
        ):
            return "the finding's description of the event isn't readable"
        parts.append((part[0], part[1]))
    return _Relation(subject, value, tuple(parts))


def _check_cheat(cheat: Cheat, finding: Finding, relation: _Relation, place: Place) -> None:
    if cheat.kind is not CheatKind.SET_ONCE:
        raise InvalidValueError("a relationship is checked with a set-once cheat")
    if cheat.status is not CheatStatus.WORKS:
        raise InvalidValueError(
            f"cheat {cheat.id!r} is {cheat.status.value}; only cheats shown to work are used"
        )
    if cheat.finding != finding.subject:
        raise InvalidValueError(f"cheat {cheat.id!r} wasn't made from {finding.subject!r}")
    order: Literal["little", "big"] = "big" if place.get("order") == "big" else "little"
    if (
        cheat.region != place.get("region")
        or cheat.address != place.get("address")
        or len(cheat.data) != place.get("size", 1)
        or int.from_bytes(cheat.data, order) != relation.value
    ):
        raise InvalidValueError(
            f"cheat {cheat.id!r} doesn't put {relation.value_subject} at {relation.value}"
        )


def _check_numbers(frames: int, repeats: int) -> None:
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 1:
        raise InvalidValueError(f"frames must be a positive integer, got {frames!r}")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 2:
        raise InvalidValueError(f"repeats must be at least 2, got {repeats!r}")


def _series(recording: Recording, place: Place) -> npt.NDArray[np.int64]:
    return value_series(
        recording,
        str(place["region"]),
        int(place["address"]),
        int(place.get("size", 1)),
        place.get("order") if isinstance(place.get("order"), str) else None,
    )


def _part_moments(recording: Recording, part: Part, places: Mapping[str, Place]) -> set[int]:
    who, way = part
    if who == SCREEN:
        return set(ScreenChanges(recording).scene_cuts(DEFAULT_SCREEN_CUT))
    steps = np.diff(_series(recording, places[who]))
    moved = steps > 0 if way == "goes up" else steps < 0
    return {int(i) + 1 for i in np.flatnonzero(moved)}


def _seen(
    recording: Recording, parts: Sequence[Part], places: Mapping[str, Place]
) -> tuple[int, ...]:
    """Record indices where every part of the effect happened within the event window."""
    moments = [_part_moments(recording, part, places) for part in parts]
    return tuple(
        sorted(
            t
            for t in moments[0]
            if all(any(abs(u - t) <= DEFAULT_WINDOW for u in m) for m in moments[1:])
        )
    )


def _fingerprint(recording: Recording) -> tuple[object, ...]:
    """Everything a play saw, to tell whether plays repeated exactly."""
    return tuple(
        (
            tuple(sorted(r.memory.items())),
            None if r.screen is None else bytes(r.screen.pixels),
        )
        for r in recording.records
    )


def _plays(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    cheat: Cheat,
    experiment: Experiment,
    steps: Sequence[Sequence[Button]],
    repeats: int,
    regions: Sequence[str],
    screen: bool,
) -> tuple[list[Recording], list[Recording]]:
    without = [experiment.run(steps, "without").recording for _ in range(repeats)]
    with_ = []
    for _ in range(repeats):
        experiment.restore()
        engine.switch_on(cheat)
        recorder = Recorder(adapter, regions, screen=screen)
        recorder.start()
        for held in steps:
            recorder.step(held)
        engine.all_off()
        with_.append(recorder.recording)
    return without, with_


def check_relationship(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    subject: str,
    cheat: Cheat,
    *,
    frames: int = DEFAULT_FRAMES,
    repeats: int = DEFAULT_REPEATS,
    inputs: Iterable[Iterable[Button]] | None = None,
) -> RelationshipCheck:
    """Set the value to its limit from the current moment and see whether the event follows.

    The game is put back afterwards. Confirmed or contradicted results are recorded in the
    notebook; "can't tell" records nothing.
    """
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    finding = notebook.get(subject) if isinstance(subject, str) else None
    if finding is None:
        raise InvalidValueError(f"the notebook has no finding about {subject!r}")
    if finding.imported:
        raise InvalidValueError("only the lab's own findings are checked")
    if not isinstance(cheat, Cheat):
        raise InvalidValueError(f"expected a Cheat, got {cheat!r}")
    parsed = _parse(finding)
    places = value_places(notebook)
    if isinstance(parsed, _Relation):
        place = places.get(parsed.value_subject)
        if place is None:
            raise InvalidValueError(f"the notebook doesn't say where {parsed.value_subject} is")
        _check_cheat(cheat, finding, parsed, place)
    _check_numbers(frames, repeats)
    if engine.any_on:
        raise InvalidValueError("switch every other cheat off before checking a relationship")
    steps = [[]] * frames if inputs is None else [list(s) for s in inputs]
    if len(steps) != frames:
        raise InvalidValueError(f"give one set of buttons per frame ({frames}), got {len(steps)}")
    if not isinstance(parsed, _Relation):
        return RelationshipCheck(finding, CheckOutcome.CANT_TELL, parsed)
    # X itself is written by the cheat, so its own change can't be told apart from the write.
    parts = [p for p in parsed.effect if p[0] != parsed.value_subject]
    unseen = _unwatchable(parsed, parts, places)
    if unseen is not None:
        return RelationshipCheck(finding, CheckOutcome.CANT_TELL, unseen)
    screen = any(who == SCREEN for who, _ in parts)
    regions = sorted({str(places[w]["region"]) for w, _ in parts if w != SCREEN} | {cheat.region})
    experiment = Experiment(adapter, regions, screen=screen, keep=False)
    try:
        without, with_ = _plays(adapter, engine, cheat, experiment, steps, repeats, regions, screen)
    except BaseException:
        with contextlib.suppress(GoblinError):
            engine.all_off()
            experiment.close()
        raise
    engine.all_off()
    experiment.close()
    return _decide(notebook, finding, parsed, parts, places, experiment, without, with_)


def _unwatchable(
    relation: _Relation, parts: Sequence[Part], places: Mapping[str, Place]
) -> str | None:
    """Why the effect's ``parts`` can't be watched for, or None if they can."""
    if not parts:
        return f"the event is only {relation.value_subject} changing, which the cheat itself writes"
    if any(who == MANY for who, _ in parts):  # not a value, never a place (T-711)
        return (
            "the event is many values changing at once, not the same ones each time, so it "
            "can't be watched for"
        )
    unknown = sorted({who for who, _ in parts if who != SCREEN and who not in places})
    if unknown:
        return f"the notebook doesn't say where {', '.join(unknown)} is, so the event can't be seen"
    return None


def _decide(
    notebook: Notebook,
    finding: Finding,
    relation: _Relation,
    parts: Sequence[Part],
    places: Mapping[str, Place],
    experiment: Experiment,
    without: Sequence[Recording],
    with_: Sequence[Recording],
) -> RelationshipCheck:
    for group in (without, with_):
        if any(_fingerprint(r) != _fingerprint(group[0]) for r in group[1:]):
            return RelationshipCheck(
                finding,
                CheckOutcome.CANT_TELL,
                "the plays didn't repeat exactly, so the check can't tell",
            )
    seen_without = _seen(without[0], parts, places)
    seen_with = _seen(with_[0], parts, places)
    effect = ", ".join(f"{who} {way}" for who, way in parts)
    played = len(without[0].records) - 1
    where = f"{relation.value_subject} at {relation.value}"
    if seen_without:
        return RelationshipCheck(
            finding,
            CheckOutcome.CANT_TELL,
            f"{effect} happened without the cheat too (at frame "
            f"{without[0].records[seen_without[0]].frame.number}), so this moment can't tell",
        )
    if seen_with:
        at = with_[0].records[seen_with[0]].frame.number
        summary = (
            f"from a save state, set {where} and played {played} frames, {len(with_)} times "
            f"each with and without: {effect} followed at frame {at} every time with it, "
            "and never without"
        )
        outcome, supports = CheckOutcome.CONFIRMED, True
    else:
        summary = (
            f"from a save state, set {where} and played {played} frames, {len(with_)} times: "
            f"{effect} never followed"
        )
        outcome, supports = CheckOutcome.CONTRADICTED, False
    evidence = Evidence(
        EvidenceKind.EXPERIMENT,
        summary,
        frames=tuple(with_[0].records[i].frame for i in seen_with),
        trials=len(with_),
        state=experiment.start.id,
        supports=supports,
        with_cheats=True,
        details={
            "check": "set the value to its limit",
            "value_subject": relation.value_subject,
            "set": relation.value,
            "frames": played,
            "seen_with": list(seen_with),
            "seen_without": [],
        },
    )
    if supports:
        trail = (*finding.evidence, evidence)
        updated = finding.with_evidence(evidence, confidence=allowed_confidence(trail))
    else:
        updated = finding.with_evidence(evidence)
    return RelationshipCheck(notebook.record(updated), outcome, summary)


def check_limits(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    *,
    frames: int = DEFAULT_FRAMES,
    repeats: int = DEFAULT_REPEATS,
    inputs: Iterable[Iterable[Button]] | None = None,
    progress: Callable[[str], object] | None = None,
) -> tuple[RelationshipCheck, ...]:
    """Check every "at its limit" relationship found by watching and not checked yet.

    Each is checked with the set-once cheat the lab proposes for it, once that cheat is shown
    to work; a cheat that doesn't work leaves the relationship as it was ("can't tell"). Roles
    are named again afterwards, so a role resting on a contradicted relationship is withdrawn.
    ``progress`` is told "check K of N: <subject>" before each check (T-719).
    """
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    _check_numbers(frames, repeats)
    if progress is not None and not callable(progress):
        raise InvalidValueError(f"progress must be callable, got {progress!r}")
    steps = None if inputs is None else [list(s) for s in inputs]
    proposals = {c.finding: c for c in propose_cheats(notebook) if c.kind is CheatKind.SET_ONCE}
    chosen = [
        (finding, proposals[finding.subject])
        for finding in list(notebook)
        if _unchecked_limit(finding) and finding.subject in proposals
    ]
    checks = []
    for number, (finding, cheat) in enumerate(chosen, start=1):
        if progress is not None:
            progress(f"check {number} of {len(chosen)}: {finding.subject}")
        tested = try_cheat(adapter, engine, cheat, frames=frames, repeats=repeats, inputs=steps)
        if tested.cheat.status is not CheatStatus.WORKS:
            checks.append(
                RelationshipCheck(
                    finding,
                    CheckOutcome.CANT_TELL,
                    f"the cheat that sets it ({cheat.description}) didn't work",
                )
            )
            continue
        checks.append(
            check_relationship(
                adapter,
                engine,
                notebook,
                finding.subject,
                tested.cheat,
                frames=frames,
                repeats=repeats,
                inputs=steps,
            )
        )
    record_roles(notebook)
    return tuple(checks)


def _unchecked_limit(finding: Finding) -> bool:
    if not finding.subject.startswith("relationship: ") or not usable(finding):
        return False
    if finding.imported or finding.found_with_cheats or finding.contradicted:
        return False
    if any(e.kind is EvidenceKind.EXPERIMENT for e in finding.evidence):
        return False  # already checked by setting the value
    details = first_details(finding)
    return details is not None and details.get("relation") == RelationKind.AT_LIMIT.value
