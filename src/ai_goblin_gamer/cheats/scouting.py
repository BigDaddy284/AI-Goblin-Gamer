"""The scouting run (DESIGN.md §3.4 and §3.2 "the route").

Early on, the lab may play right through the game with working cheats on, purely to see the
whole route and the ending. A scouting run is labelled, says why it was done, never counts
for anything, and everything learned from it is marked found with cheats.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.cheats.engine import CheatEngine
from ai_goblin_gamer.cheats.model import Cheat, CheatStatus
from ai_goblin_gamer.core import Capability, Frame, GoblinError, InvalidValueError, StorageError
from ai_goblin_gamer.observation.recording import Recorder, Recording
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    Confidence,
    EndingOutcome,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    end_of_level,
    find_candidates,
    find_progress,
    lab_inputs,
    look_for_ending,
    value_series,
)

REASON = "cheated on purpose, only to scout"
LABEL = f"scouting run ({REASON}); it never counts"
ROUTE = "the route"
RUNS = "scouting run"


def _whole(value: object, name: str, least: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise InvalidValueError(f"{name} must be a whole number of at least {least}")


@dataclass(frozen=True, slots=True)
class ScoutSettings:
    frames: int = 6000  # the most frames the run may play
    chunk: int = 600  # frames between looks at what was seen
    block: int = 10  # frames each choice of buttons is held
    screen_every: int = 4
    ending_frames: int = 900  # how long the game must ignore every button
    seed: int = 0

    def __post_init__(self) -> None:
        _whole(self.frames, "frames")
        _whole(self.chunk, "chunk", 2)
        _whole(self.block, "block")
        _whole(self.screen_every, "screen_every")
        _whole(self.ending_frames, "ending_frames")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise InvalidValueError(f"seed must be a whole number, got {self.seed!r}")


@dataclass(frozen=True, slots=True)
class ScoutingRun:
    """What a scouting run saw. It never counts for anything."""

    cheats: tuple[str, ...]
    start_frame: int
    frames_played: int
    route: tuple[tuple[int, int], ...]  # (frame, progress value) each time progress went up
    ending_seen: bool
    recorded: tuple[str, ...] = field(default=())
    label: str = LABEL
    reason: str = REASON

    def __post_init__(self) -> None:
        if self.label != LABEL or self.reason != REASON:
            raise InvalidValueError("a scouting run is always labelled as one, with its reason")
        if not self.cheats or not all(isinstance(c, str) and c for c in self.cheats):
            raise InvalidValueError("a scouting run names the cheats it used")

    @property
    def counts(self) -> bool:
        """Never: a scouting run is cheated on purpose."""
        return False


def _check(
    adapter: EmulatorAdapter, engine: CheatEngine, notebook: Notebook, cheats: Iterable[Cheat]
) -> tuple[Cheat, ...]:
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    chosen = tuple(cheats)
    if not chosen:
        raise InvalidValueError("a scouting run needs at least one cheat that works")
    for cheat in chosen:
        if not isinstance(cheat, Cheat):
            raise InvalidValueError(f"expected a Cheat, got {cheat!r}")
        if cheat.status is not CheatStatus.WORKS:
            raise InvalidValueError(
                f"cheat {cheat.id!r} is {cheat.status.value}; only cheats shown to work are used"
            )
    if engine.any_on:
        raise InvalidValueError("switch other cheats off first")
    caps = adapter.capabilities
    for needed in (Capability.INPUT, Capability.FRAME_ADVANCE, Capability.READ_MEMORY):
        caps.require(needed)
    caps.require(Capability.SAVE_STATES)
    if adapter.game_id() != notebook.game:
        raise InvalidValueError("that notebook belongs to another game")
    return chosen


def _keep(notebook: Notebook, finding: Finding, recorded: list[str]) -> None:
    """Record a finding seen with cheats, unless the notebook knows it without cheats."""
    held = notebook.get(finding.subject)
    if held is not None and held.confidence > Confidence.UNKNOWN and not held.found_with_cheats:
        return
    notebook.record(finding.marked_with_cheats())
    if finding.subject not in recorded:
        recorded.append(finding.subject)


def _learn(notebook: Notebook, recording: Recording, recorded: list[str]) -> None:
    candidates = tuple(c for r in recording.regions for c in find_candidates(recording, r))
    progress = find_progress([recording], candidates)
    for p in progress:
        _keep(notebook, p.to_finding(), recorded)
    level = end_of_level(progress)
    if level is not None:
        _keep(notebook, level, recorded)


def _progress_place(notebook: Notebook) -> Mapping[str, Any] | None:
    level = notebook.get(END_OF_LEVEL)
    if level is None or level.confidence <= Confidence.GUESS:
        return None
    for evidence in level.evidence:
        if evidence.supports:
            return evidence.details
    return None


def _route(recordings: list[Recording], place: Mapping[str, Any]) -> tuple[tuple[int, int], ...]:
    region = place.get("region")
    route: list[tuple[int, int]] = []
    for recording in recordings:
        if region not in recording.regions:
            return ()
        series = value_series(
            recording,
            str(region),
            int(place["address"]),
            int(place.get("size", 1)),
            place.get("order") if isinstance(place.get("order"), str) else None,
        )
        for i in np.flatnonzero(series[1:] > series[:-1]):
            k = int(i) + 1
            route.append((recording.records[k].frame.number, int(series[k])))
    return tuple(route)


def _route_finding(route: tuple[tuple[int, int], ...], subject: str) -> Finding:
    steps = " then ".join(str(v) for _, v in route)
    return Finding(
        ROUTE,
        f"{subject} went to {steps}, seen while scouting with cheats",
        Confidence.MEDIUM,
        (
            Evidence(
                EvidenceKind.RECORDING,
                f"during a scouting run {subject} went up {len(route)} "
                f"time{'s' * (len(route) != 1)}",
                frames=tuple(Frame(f) for f, _ in route),
                with_cheats=True,
                details={"value_subject": subject, "steps": [[f, v] for f, v in route]},
            ),
        ),
    )


def scout(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    cheats: Iterable[Cheat],
    settings: ScoutSettings | None = None,
) -> ScoutingRun:
    """Play through the game with working cheats on, only to see the route and the ending.

    The game is put back at the starting moment afterwards, with every cheat off.
    """
    chosen = _check(adapter, engine, notebook, cheats)
    settings = ScoutSettings() if settings is None else settings
    if not isinstance(settings, ScoutSettings):
        raise InvalidValueError(f"expected ScoutSettings, got {settings!r}")
    back = adapter.save_state()
    start = adapter.current_frame().number
    try:
        run = _play(adapter, engine, notebook, chosen, settings, start)
    except BaseException:
        with contextlib.suppress(GoblinError):
            engine.all_off()
            adapter.load_state(back)
        raise
    proof = engine.all_off()
    adapter.load_state(back)
    engine.verify_off(proof)  # nothing runs before frames and nothing was written since
    return run


def _play(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    cheats: tuple[Cheat, ...],
    settings: ScoutSettings,
    start: int,
) -> ScoutingRun:
    caps = adapter.capabilities
    regions = [r.name for r in caps.regions if r.writable] or [r.name for r in caps.regions]
    screen = caps.supports(Capability.SCREEN)
    for cheat in cheats:
        engine.switch_on(cheat)
    recordings: list[Recording] = []
    recorded: list[str] = []
    played, ending = 0, False
    while played < settings.frames and not ending:
        length = min(settings.chunk, settings.frames - played)
        steps = lab_inputs(caps.buttons, length, settings.block, settings.seed + 1 + played)
        recorder = Recorder(adapter, regions, screen=screen, screen_every=settings.screen_every)
        recorder.start()
        for held in steps:
            recorder.step(held)
        played += length
        recordings.append(recorder.recording)
        if len(recorder.recording) >= 2:
            _learn(notebook, recorder.recording, recorded)
        look = look_for_ending(
            adapter, notebook, frames=settings.ending_frames, seed=settings.seed + played
        )
        ending = look.outcome is EndingOutcome.ENDING
        if ending and look.finding is not None and look.finding.subject not in recorded:
            recorded.append(look.finding.subject)
    place = _progress_place(notebook)
    route = _route(recordings, place) if place is not None else ()
    if route and place is not None:
        subject = str(place.get("value_subject", "the progress value"))
        _keep(notebook, _route_finding(route, subject), recorded)
    return ScoutingRun(tuple(c.id for c in cheats), start, played, route, ending, tuple(recorded))


# --- storage --------------------------------------------------------------------------------


def _record(run: ScoutingRun) -> dict[str, Any]:
    return {
        "label": run.label,
        "reason": run.reason,
        "cheats": list(run.cheats),
        "start_frame": run.start_frame,
        "frames_played": run.frames_played,
        "route": [list(step) for step in run.route],
        "ending_seen": run.ending_seen,
        "recorded": list(run.recorded),
    }


def save_scouting_run(store: GameStore, run: ScoutingRun) -> str:
    """Keep a scouting run; returns its key (runs are numbered in order)."""
    if not isinstance(run, ScoutingRun):
        raise InvalidValueError(f"expected a ScoutingRun, got {run!r}")
    key = f"{len(store.all(RUNS)) + 1:06d}"
    store.put(RUNS, key, _record(run))
    return key


def load_scouting_runs(store: GameStore) -> tuple[ScoutingRun, ...]:
    runs = []
    for key, record in sorted(store.all(RUNS).items()):
        try:
            runs.append(
                ScoutingRun(
                    tuple(record["cheats"]),
                    int(record["start_frame"]),
                    int(record["frames_played"]),
                    tuple((int(f), int(v)) for f, v in record["route"]),
                    bool(record["ending_seen"]),
                    tuple(record["recorded"]),
                    str(record["label"]),
                    str(record["reason"]),
                )
            )
        except (KeyError, TypeError, ValueError, InvalidValueError) as exc:
            raise StorageError(f"{store.path}: scouting run {key!r} is damaged: {exc}") from exc
    return tuple(runs)
