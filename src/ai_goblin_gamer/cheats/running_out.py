"""What running out of a value costs (DESIGN.md §3.2, §3.4; decision A-016; T-512b2c).

Play may never show a value running out. So the lab holds it at its lowest seen value, and
at 0 if play never took it that low, with a tested cheat, and plays the same inputs from the
same moment with and without the cheat. A byte that goes down in every play with the cheat
and in none without it is what running out costs; it may be a value play never moved, which
is then recorded as a value too. Each finding carries both halves as evidence, because the
claim is about the difference. Roles are named again afterwards.

On a game with a thousand values that is hours of play (T-722), so the search is bounded
(T-719): the holds are tried in ``run_out_order``, the values that changed least in play first
(something spent changes seldom), each on the first ``RUN_OUT_FRAMES`` of the inputs, at most
``MOST_RUN_OUTS`` of them and for at most ``RUN_OUT_SECONDS``; what was left untried is recorded.

A byte's fall is read as a signed step modulo 256 (T-729): from 0 to 255 is a fall of 1, from
255 to 0 a rise of 1. A value found this way is said to take only the values seen in the plays
without the cheat.
"""

from __future__ import annotations

import contextlib
import logging
import math
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal, cast

import numpy as np
import numpy.typing as npt

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.cheats.engine import CheatEngine
from ai_goblin_gamer.cheats.model import Cheat, CheatKind, CheatStatus, cheat_id
from ai_goblin_gamer.cheats.relationship_checks import _fingerprint, _plays
from ai_goblin_gamer.cheats.testing import try_cheat
from ai_goblin_gamer.core import Button, GoblinError, InvalidValueError
from ai_goblin_gamer.observation.experiments import Experiment
from ai_goblin_gamer.observation.recording import Recording
from ai_goblin_gamer.understanding import (
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    RelationKind,
    allowed_confidence,
    record_roles,
)
from ai_goblin_gamer.understanding.controls import INPUT_COPY
from ai_goblin_gamer.understanding.countdowns import countdown_findings
from ai_goblin_gamer.understanding.places import first_details, usable, value_places
from ai_goblin_gamer.understanding.starting import _step

# T-724's signed step, applied to whole arrays of bytes at once (its arithmetic is numpy's too).
_signed_step = cast(
    Callable[[npt.NDArray[np.int16], npt.NDArray[np.int16]], npt.NDArray[np.int16]], _step
)

LOG = logging.getLogger(__name__)

RUN_OUT_FRAMES = 300  # the frames of the inputs each hold is played on
MOST_RUN_OUTS = 40  # the most holds tried
RUN_OUT_SECONDS = 600.0  # no hold is begun after this long
RUN_OUT_LIMITS = "limits of the running-out search"


class RunOutOutcome(Enum):
    COSTS = "costs something"
    NOTHING = "costs nothing seen"
    CANT_TELL = "can't tell"


@dataclass(frozen=True, slots=True)
class RunOut:
    value_subject: str
    cheat: Cheat
    outcome: RunOutOutcome
    costs: tuple[str, ...]  # values spent (first move a fall) only with the value held low
    reason: str
    finding: Finding | None = None  # the relationship recorded, if any


def _holds(notebook: Notebook, places: Mapping[str, Mapping[str, Any]]) -> list[tuple[Cheat, int]]:
    """For each value (not a pad copy): a hold at its lowest seen value, and at 0 if play
    never took it that low (counters are usually spent down to nothing)."""
    copies = {
        f.subject.removeprefix(INPUT_COPY)
        for f in notebook
        if f.subject.startswith(INPUT_COPY) and usable(f)
    }
    chosen = []
    for subject, place in sorted(places.items()):
        low, region, address = place.get("min"), place.get("region"), place.get("address")
        size = place.get("size", 1)
        if subject in copies or not isinstance(low, int) or low < 0:
            continue
        if not isinstance(region, str) or not isinstance(address, int) or not isinstance(size, int):
            continue
        order: Literal["little", "big"] = "big" if place.get("order") == "big" else "little"
        for value in (low, 0) if low > 0 else (low,):
            try:
                data = value.to_bytes(size, order)
            except OverflowError:
                continue
            why = "its lowest seen" if value == low else "run out"
            cheat = Cheat(
                cheat_id("runout", region, address, value),
                CheatKind.HOLD,
                region,
                address,
                data,
                subject,
                f"keep {subject} at {value} ({why})",
            )
            chosen.append((cheat, value))
    return chosen


@dataclass(frozen=True, slots=True)
class _Setup:
    steps: list[list[Button]]
    repeats: int
    places: Mapping[str, Mapping[str, Any]]
    regions: list[str]


def _bytes(recording: Recording, region: str) -> npt.NDArray[np.int16]:
    rows = [np.frombuffer(r.memory[region], dtype=np.uint8) for r in recording.records]
    return np.array(rows, dtype=np.int16)


def _steps(play: Recording, region: str) -> npt.NDArray[np.int16]:
    """Each byte's change from one frame to the next, as a signed step modulo 256 (T-729):
    from 0 to 255 is a fall of 1, from 255 to 0 a rise of 1. It is ``starting._step`` (T-724),
    applied to every byte of every frame at once."""
    values = _bytes(play, region)
    steps: npt.NDArray[np.int16] = _signed_step(values[:-1], values[1:])
    return steps


def _down_bytes(plays: list[Recording], region: str) -> list[set[int]]:
    """For each play, the addresses that went down at least once."""
    return [set(np.flatnonzero((_steps(p, region) < 0).any(axis=0)).tolist()) for p in plays]


def _spent_bytes(plays: list[Recording], region: str) -> list[set[int]]:
    """For each play, the addresses whose first change was a fall: something spent.

    A counter that the loss sets off (a death's countdown) first goes up, so it is not a cost.
    """
    spent = []
    for play in plays:
        steps = _steps(play, region)
        moved = steps != 0
        first = np.argmax(moved, axis=0)
        falls = moved.any(axis=0) & (steps[first, np.arange(steps.shape[1])] < 0)
        spent.append(set(np.flatnonzero(falls).tolist()))
    return spent


def find_running_out_costs(  # noqa: PLR0913 - the search's bounds, each a keyword after the first four
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    inputs: Sequence[Iterable[Button]],
    *,
    repeats: int = 2,
    frames: int = RUN_OUT_FRAMES,
    most: int = MOST_RUN_OUTS,
    seconds: float = RUN_OUT_SECONDS,
    clock: Callable[[], float] = time.monotonic,
    progress: Callable[[str], object] | None = None,
) -> tuple[RunOut, ...]:
    """Hold values at their lowest and see what that costs; the game is put back after.

    The countdown watch plays the whole of ``inputs``; the holds are played on its first
    ``frames`` only (all of them if fewer). The holds are tried in ``run_out_order``; no hold
    is begun once ``most`` have been tried or ``seconds`` have passed on ``clock`` since the
    search began (one already begun is finished). ``progress`` is told "value K of N:
    <subject>" before each hold. What was left untried is recorded as ``RUN_OUT_LIMITS``.
    """
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 2:
        raise InvalidValueError(f"repeats must be at least 2, got {repeats!r}")
    if isinstance(inputs, str | bytes) or not isinstance(inputs, Sequence) or not inputs:
        raise InvalidValueError("inputs must be a non-empty sequence of button sets")
    for name, number in (("frames", frames), ("most", most)):
        if isinstance(number, bool) or not isinstance(number, int) or number < 1:
            raise InvalidValueError(f"{name} must be a whole number of at least 1, got {number!r}")
    if (
        isinstance(seconds, bool)
        or not isinstance(seconds, int | float)
        or not math.isfinite(seconds)
        or seconds <= 0
    ):
        raise InvalidValueError(f"seconds must be a finite number above 0, got {seconds!r}")
    if not callable(clock):
        raise InvalidValueError(f"clock must be callable, got {clock!r}")
    if progress is not None and not callable(progress):
        raise InvalidValueError(f"progress must be callable, got {progress!r}")
    watched = [list(held) for held in inputs]
    steps = watched[:frames]  # the holds are played on the first ``frames`` only
    if engine.any_on:
        raise InvalidValueError("switch every cheat off first")
    began = clock()
    places = value_places(notebook)
    regions = sorted({str(p["region"]) for p in places.values()})
    results: list[RunOut] = []
    setup = _Setup(steps, repeats, places, regions)
    _record_countdowns(adapter, notebook, watched, places, regions)
    holds = run_out_order(_holds(notebook, places), places)
    shown = min(most, len(holds))
    for cheat, low in holds:
        if len(results) >= most or clock() - began >= seconds:
            break
        if progress is not None:
            progress(f"value {len(results) + 1} of {shown}: {cheat.finding}")
        results.append(_try(adapter, engine, notebook, cheat, low, setup))
    _record_limits(notebook, len(results), len(holds), repeats, most, seconds)
    LOG.info(
        "running out: tried %d of %d holds, the values that changed least first; %d not tried; "
        "took %.1f s",
        len(results),
        len(holds),
        len(holds) - len(results),
        clock() - began,
    )
    record_roles(notebook)
    return tuple(results)


def run_out_order(
    holds: Iterable[tuple[Cheat, int]], places: Mapping[str, Mapping[str, Any]]
) -> list[tuple[Cheat, int]]:
    """The holds in the order to try them: the value's number of changes in play (fewest
    first; missing counts as 0), then its number of different values (fewest first; missing:
    its ``max - min + 1``, else last), the hold at 0 after the hold at the lowest seen of the
    same value, then the value's subject.

    Something spent changes seldom, so the values that changed most are tried last; that is
    the only reason for the order, which uses only what the lab measured.
    """

    def key(hold: tuple[Cheat, int]) -> tuple[int, int, int, int, str]:
        cheat, value = hold
        place = places.get(cheat.finding, {})
        changes = _whole(place.get("changes"))
        distinct = _whole(place.get("distinct"))
        low, high = _whole(place.get("min")), _whole(place.get("max"))
        if distinct is None and low is not None and high is not None:
            distinct = high - low + 1
        run_out = value == 0 and low != 0  # the hold at 0 beside the one at its lowest seen
        return (
            0 if changes is None else changes,
            0 if distinct is not None else 1,
            0 if distinct is None else distinct,
            1 if run_out else 0,
            cheat.finding,
        )

    return sorted(holds, key=key)


def _whole(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _record_limits(
    notebook: Notebook, tried: int, holds: int, repeats: int, most: int, seconds: float
) -> None:
    """Record what the bounds left untried; when every hold was tried, say so only in place
    of an earlier record that some weren't."""
    if tried == holds and notebook.get(RUN_OUT_LIMITS) is None:
        return
    if tried < holds:
        claim = (
            f"tried {tried} of {holds} holds, the values that changed least first; "
            f"{holds - tried} not tried"
        )
    else:
        claim = f"tried every hold, {tried} of {holds}"
    evidence = Evidence(
        EvidenceKind.EXPERIMENT,
        f"held values at their lowest, each played {repeats} times with and without: {claim}",
        trials=repeats,
        details={
            "holds": holds,
            "tried": tried,
            "not_tried": holds - tried,
            "most": most,
            "seconds": float(seconds),
        },
    )
    notebook.record(Finding(RUN_OUT_LIMITS, claim, allowed_confidence((evidence,)), (evidence,)))


def _try(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    cheat: Cheat,
    low: int,
    setup: _Setup,
) -> RunOut:
    subject = cheat.finding
    steps, repeats, places, regions = setup.steps, setup.repeats, setup.places, setup.regions
    tested = try_cheat(adapter, engine, cheat, frames=min(len(steps), 60), repeats=repeats)
    if tested.cheat.status is not CheatStatus.WORKS:
        return RunOut(subject, cheat, RunOutOutcome.CANT_TELL, (), "the cheat didn't hold it")
    experiment = Experiment(adapter, regions, screen=False, keep=False)
    try:
        without, with_ = _plays(
            adapter, engine, tested.cheat, experiment, steps, repeats, regions, False
        )
    finally:
        with contextlib.suppress(GoblinError):
            engine.all_off()
        with contextlib.suppress(GoblinError):
            experiment.close()
    for plays in (without, with_):
        if len({_fingerprint(p) for p in plays}) != 1:
            return RunOut(subject, cheat, RunOutOutcome.CANT_TELL, (), "the plays didn't repeat")
    held = set(range(cheat.address, cheat.address + len(cheat.data)))
    costs_at: list[tuple[str, int]] = []
    for region in regions:
        with_down = set.intersection(*_spent_bytes(with_, region))
        without_down = set.union(*_down_bytes(without, region))
        skip = held if region == cheat.region else set()
        costs_at += [(region, a) for a in sorted(with_down - without_down - skip)]
    costs = tuple(_subject_of(region, a, places) for region, a in costs_at)
    _contradict_watched(notebook, subject, low, costs, len(with_))
    for (region, address), name in zip(costs_at, costs, strict=True):
        if name not in places:
            value = _value_finding(name, region, address, with_, without, subject)
            if value is not None:
                notebook.record(value)
    if not costs:
        return RunOut(subject, cheat, RunOutOutcome.NOTHING, (), "nothing went down only with it")
    finding = _finding(subject, low, costs, len(steps), repeats, experiment.start.id)
    notebook.record(finding)
    return RunOut(
        subject, cheat, RunOutOutcome.COSTS, costs, f"{', '.join(costs)} went down", finding
    )


def _finding(
    subject: str, value: int, costs: tuple[str, ...], frames: int, repeats: int, state: str
) -> Finding:
    effect = tuple((c, "goes down") for c in costs)
    details = {
        "relation": RelationKind.AT_LIMIT.value,
        "limit": "lowest",
        "value_subject": subject,
        "value": value,
        "effect": effect,
        "check": "held at its lowest, compared with the same play without",
    }
    held = Evidence(
        EvidenceKind.EXPERIMENT,
        f"held {subject} at {value} (its lowest seen) and played {frames} frames, {repeats} "
        f"times: {', '.join(costs)} went down every time",
        trials=repeats,
        state=state,
        with_cheats=True,
        details=details,
    )
    control = Evidence(
        EvidenceKind.EXPERIMENT,
        f"the same {frames} frames from the same moment without the cheat, {repeats} times: "
        f"{', '.join(costs)} never went down",
        trials=repeats,
        state=state,
        details=details,
    )
    went = " and ".join(f"{c} goes down" for c in costs)
    return Finding(
        f"relationship: {went} when {subject} runs out",
        f"holding {subject} at its lowest ({value}) makes {went}; the same play without it doesn't",
        Confidence.CONFIRMED,
        (held, control),
    )


def _subject_of(region: str, address: int, places: Mapping[str, Mapping[str, Any]]) -> str:
    """The known value at that byte, or a name for the byte itself."""
    for subject, place in places.items():
        start, size = place.get("address"), place.get("size", 1)
        if (
            place.get("region") == region
            and isinstance(start, int)
            and isinstance(size, int)
            and start <= address < start + size
        ):
            return subject
    return f"{region} 0x{address:04X}"


def _value_finding(
    name: str,
    region: str,
    address: int,
    with_: list[Recording],
    without: list[Recording],
    because: str,
) -> Finding | None:
    """A byte play never moved, seen going down only when ``because`` ran out.

    The values it is said to take come only from the plays without the cheat (T-729): what
    it showed while a cheat held something else is no measure of its range. The plays with the
    cheat are still counted in the first evidence's trials, and the values it fell through in
    them are kept apart as ``fell_through`` (sorted), never used for its range: they tell a
    count from a switch when it held still in plain play (``roles.is_count``), with the most
    changes in any one play of each kind (``changes_without``, ``changes_fell``). With no play
    without the cheat no finding is made (None)."""
    if not without:
        LOG.info(
            "running out: %s went down only with %s held, but no play without the cheat was "
            "seen, so it is not recorded",
            name,
            because,
        )
        return None
    seen = sorted({int(v) for p in without for v in _bytes(p, region)[:, address].tolist()})
    # What it fell through while ``because`` was held: kept apart, never its range (T-729).
    fell = sorted({int(v) for p in with_ for v in _bytes(p, region)[:, address].tolist()})

    def most_changes(plays: list[Recording]) -> int:  # in any one play
        return max(
            (int((np.diff(_bytes(p, region)[:, address]) != 0).sum()) for p in plays), default=0
        )

    details = {
        "kind": "bounded value",
        "region": region,
        "address": address,
        "size": 1,
        "order": None,
        "min": seen[0],
        "max": seen[-1],
        "distinct": len(seen),
        "values": tuple(seen),
        "fell_through": tuple(fell),
        "changes_without": most_changes(without),
        "changes_fell": most_changes(with_),
    }
    return Finding(
        name,
        f"it held still in play and went down only when {because} ran out "
        f"(values seen {', '.join(map(str, seen[:8]))})",
        Confidence.MEDIUM,
        (
            Evidence(
                EvidenceKind.EXPERIMENT,
                f"went down in every play with {because} held at its limit",
                trials=len(with_),
                with_cheats=True,
                details=details,
            ),
            Evidence(
                EvidenceKind.EXPERIMENT,
                "held still in the same plays without the cheat",
                trials=len(without),
                details=details,
            ),
        ),
    )


def _record_countdowns(
    adapter: EmulatorAdapter,
    notebook: Notebook,
    steps: list[list[Button]],
    places: Mapping[str, Mapping[str, Any]],
    regions: list[str],
) -> None:
    """Watch the plain play once and record the values that count down like a clock."""
    experiment = Experiment(adapter, regions, screen=False, keep=False)
    try:
        play = experiment.run(steps, "watching the pace of falls").recording
    finally:
        with contextlib.suppress(GoblinError):
            experiment.close()
    for finding in countdown_findings([play], places):
        notebook.record(finding)


def _contradict_watched(
    notebook: Notebook, subject: str, value: int, costs: tuple[str, ...], trials: int
) -> None:
    """A watched "goes down when X is at its lowest" whose effect didn't follow when the lab
    held X there itself is contradicted by that experiment (as A-010's check would)."""
    for finding in list(notebook):
        if not finding.subject.startswith("relationship: ") or not usable(finding):
            continue
        if finding.contradicted or any(e.kind is EvidenceKind.EXPERIMENT for e in finding.evidence):
            continue
        details = first_details(finding)
        if details is None or details.get("relation") != RelationKind.AT_LIMIT.value:
            continue
        if details.get("value_subject") != subject or details.get("limit") != "lowest":
            continue
        effect = details.get("effect")
        downs = {
            str(p[0])
            for p in (effect if isinstance(effect, tuple) else ())
            if isinstance(p, tuple) and len(p) == 2 and p[1] == "goes down" and p[0] != subject
        }
        missing = sorted(downs - set(costs))
        if not downs or not missing:
            continue
        notebook.record(
            finding.with_evidence(
                Evidence(
                    EvidenceKind.EXPERIMENT,
                    f"held {subject} at {value} and played the same inputs {trials} times with "
                    f"and without it: {', '.join(missing)} didn't go down only with it",
                    trials=trials,
                    supports=False,
                    with_cheats=True,
                    details={"check": "held at its lowest", "value_subject": subject},
                )
            )
        )
