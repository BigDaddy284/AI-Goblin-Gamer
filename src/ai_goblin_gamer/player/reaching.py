"""Reaching further with infinite lives (DESIGN.md §10 step 3, T-512c1).

The lab makes an infinite-lives cheat from its own lives value, tests it, and plays on with it
so a game over can't send it back to the start. The player still thinks ahead before each
stretch of play, but always with every cheat off: thinking never writes memory. Only the real
play, the one recorded, has the cheat on. Like a scouting run it is labelled, never counts,
and everything it shows is marked found with cheats. How far it got is judged only by the
lab's progress values. With none named, it plays all the same and looks in its own play for a
value that goes up with a scene change, as step 2 does (T-731): one found is reaching somewhere
new, recorded as found with cheats; with none found it says no level end was seen. Only an
emulator without screens, where a scene change can't be seen, leaves it unable to judge: then
it plays nothing beyond the cheat's test (T-729).
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.cheats import Cheat, CheatEngine, CheatStatus, infinite_lives, try_cheat
from ai_goblin_gamer.core import Capability, GoblinError, InvalidValueError
from ai_goblin_gamer.observation.recording import Recorder, Recording
from ai_goblin_gamer.player.exploring import explore_inputs, explorer_for
from ai_goblin_gamer.player.player import PlayerSettings
from ai_goblin_gamer.understanding import (
    Candidate,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    Rejudged,
    find_candidates,
    find_progress,
    rejudge_end_of_level,
)
from ai_goblin_gamer.understanding.places import usable, value_places

REASON = "infinite lives on, only to reach a part of the game not reached before"
LABEL = f"reaching further ({REASON}); it never counts"
REACHED = "reached with cheats: "
PROGRESS = "progress: "
DEFAULT_FRAMES = 6000
DEFAULT_CHUNK = 300
TEST_FRAMES = 60


class ReachOutcome(Enum):
    REACHED_NEW = "reached a part of the game not reached before"
    NOTHING_NEW = "nothing further than before"
    NO_CHEAT = "no infinite-lives cheat: lives isn't named"
    CHEAT_FAILED = "the infinite-lives cheat didn't hold"
    CANT_JUDGE = "can't judge how far it got: no progress value is named"
    NO_LEVEL_END = "no level end seen, even with infinite lives"


@dataclass(frozen=True, slots=True)
class Reach:
    """What playing on with infinite lives reached. It never counts for anything."""

    outcome: ReachOutcome
    cheat: Cheat | None
    before: Mapping[str, int] = field(default_factory=dict)  # progress value: highest seen
    after: Mapping[str, int] = field(default_factory=dict)  # highest seen in this play
    frames: int = 0
    recordings: tuple[Recording, ...] = ()
    recorded: tuple[str, ...] = ()
    label: str = LABEL
    reason: str = REASON

    @property
    def counts(self) -> bool:
        """Never: the cheat was on on purpose."""
        return False

    @property
    def new(self) -> dict[str, tuple[int, int]]:
        """Progress values that went higher: (highest before, highest now)."""
        return {
            s: (self.before[s], v)
            for s, v in self.after.items()
            if s in self.before and v > self.before[s]
        }


def _whole(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise InvalidValueError(f"{name} must be a whole number of at least 1, got {value!r}")
    return value


def _progress_places(notebook: Notebook) -> dict[str, Mapping[str, Any]]:
    places = value_places(notebook)
    chosen = {}
    for finding in notebook:
        if finding.subject.startswith(PROGRESS) and usable(finding):
            subject = finding.subject.removeprefix(PROGRESS)
            place = places.get(subject)
            if place is not None and isinstance(place.get("max"), int):
                chosen[subject] = place
    return chosen


def _read(memory: Mapping[str, bytes], place: Mapping[str, Any]) -> int | None:
    data = memory.get(str(place.get("region")))
    address, size = place.get("address"), place.get("size", 1)
    if data is None or not isinstance(address, int) or not isinstance(size, int):
        return None
    if address + size > len(data):
        return None
    raw = data[address : address + size]
    return (
        int.from_bytes(raw, "big") if place.get("order") == "big" else int.from_bytes(raw, "little")
    )


def _highest(recordings: Sequence[Recording], place: Mapping[str, Any]) -> int | None:
    values = [
        v for rec in recordings for r in rec.records if (v := _read(r.memory, place)) is not None
    ]
    return max(values) if values else None


def _finding(subject: str, before: int, after: int, cheat: Cheat, frames: int) -> Finding:
    evidence = Evidence(
        EvidenceKind.RECORDING,
        f"played {frames} frames with {cheat.id} on ({cheat.description}): {subject} reached "
        f"{after}, higher than the {before} seen before",
        with_cheats=True,
        details={"value_subject": subject, "before": before, "after": after, "cheat": cheat.id},
    )
    return Finding(
        f"{REACHED}{subject}",
        f"with infinite lives the lab reached {subject} = {after}; before, the highest it had "
        f"seen was {before}",
        Confidence.MEDIUM,  # one play, with cheats on
        (evidence,),
    )


def reach_further(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    *,
    frames: int = DEFAULT_FRAMES,
    chunk: int = DEFAULT_CHUNK,
    settings: PlayerSettings | None = None,
) -> Reach:
    """Make, test and play with an infinite-lives cheat; the game is put back afterwards."""
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    if not isinstance(engine, CheatEngine):
        raise InvalidValueError(f"expected a CheatEngine, got {engine!r}")
    _whole(frames, "frames")
    _whole(chunk, "chunk")
    if settings is not None and not isinstance(settings, PlayerSettings):
        raise InvalidValueError(f"expected PlayerSettings, got {settings!r}")
    if engine.any_on:
        raise InvalidValueError("switch every cheat off first")
    caps = adapter.capabilities
    for needed in (
        Capability.INPUT,
        Capability.FRAME_ADVANCE,
        Capability.READ_MEMORY,
        Capability.WRITE_MEMORY,
        Capability.SAVE_STATES,
    ):
        caps.require(needed)
    if adapter.game_id() != notebook.game:
        raise InvalidValueError("that notebook belongs to another game")
    made = infinite_lives(notebook)
    if made is None:
        return Reach(ReachOutcome.NO_CHEAT, None)
    tested = try_cheat(adapter, engine, made, frames=TEST_FRAMES).cheat
    if tested.status is not CheatStatus.WORKS:
        return Reach(ReachOutcome.CHEAT_FAILED, tested)
    places = _progress_places(notebook)
    if not places:
        if not caps.supports(Capability.SCREEN):
            # "Further" is judged only by progress values, and without screens one can't be
            # found (a scene change can't be seen): nothing is played (T-729).
            return Reach(ReachOutcome.CANT_JUDGE, tested)
        # None named: play all the same and look for one in this play (T-731).
        recordings = _play_with(adapter, engine, notebook, tested, frames, chunk, settings)
        return _level_end(notebook, tested, frames, recordings)
    before = {s: int(p["max"]) for s, p in places.items()}
    recordings = _play_with(adapter, engine, notebook, tested, frames, chunk, settings)
    after = {s: h for s, p in places.items() if (h := _highest(recordings, p)) is not None}
    reach = Reach(ReachOutcome.NOTHING_NEW, tested, before, after, frames, tuple(recordings))
    recorded = []
    for subject, (was, now) in sorted(reach.new.items()):
        finding = _finding(subject, was, now, tested, frames).marked_with_cheats()
        notebook.record(finding)
        recorded.append(finding.subject)
    if not recorded:
        return reach
    return Reach(
        ReachOutcome.REACHED_NEW, tested, before, after, frames, tuple(recordings), tuple(recorded)
    )


def _play_with(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    cheat: Cheat,
    frames: int,
    chunk: int,
    settings: PlayerSettings | None,
) -> list[Recording]:
    """Play with the cheat on while recording; the game is put back and every cheat verified
    off afterwards."""
    back = adapter.save_state()
    try:
        recordings = _play(adapter, engine, notebook, cheat, frames, chunk, settings)
    except BaseException:
        with contextlib.suppress(GoblinError):
            engine.all_off()
            adapter.load_state(back)
            adapter.release_state(back)
        raise
    proof = engine.all_off()
    adapter.load_state(back)
    adapter.release_state(back)
    engine.verify_off(proof)
    return recordings


def _candidates(recordings: Sequence[Recording]) -> tuple[Candidate, ...]:
    """Candidate values from each recording of the play, one per place (the first one met)."""
    merged: dict[tuple[str, int, int, str | None], Candidate] = {}
    for recording in recordings:
        for region in recording.regions:
            for c in find_candidates(recording, region):
                merged.setdefault((c.region, c.address, c.size, c.order), c)
    return tuple(merged.values())


def _level_end(
    notebook: Notebook, cheat: Cheat, frames: int, recordings: Sequence[Recording]
) -> Reach:
    """Look in a play with infinite lives for progress values, found as step 2 finds them,
    and record each as found with cheats; never over one the lab has shown isn't (T-731)."""
    recorded: list[str] = []
    after: dict[str, int] = {}
    for progress in find_progress(recordings, _candidates(recordings)):
        held = notebook.get(progress.subject)
        if held is not None and held.contradicted:
            continue  # further play showed it isn't progress; seeing it rise doesn't undo that
        c = progress.candidate
        place = {"region": c.region, "address": c.address, "size": c.size, "order": c.order}
        finding = notebook.record(progress.to_finding().marked_with_cheats())
        recorded.append(finding.subject)
        if (highest := _highest(recordings, place)) is not None:
            after[c.subject] = highest
    played = tuple(recordings)
    if not recorded:
        return Reach(ReachOutcome.NO_LEVEL_END, cheat, frames=frames, recordings=played)
    return Reach(ReachOutcome.REACHED_NEW, cheat, {}, after, frames, played, tuple(recorded))


@dataclass(frozen=True, slots=True)
class FurtherCheck:
    """A long exploration with no cheats at all, and what it showed about progress."""

    frames: int
    recordings: tuple[Recording, ...]
    rejudged: Rejudged
    reached: Mapping[str, int] = field(default_factory=dict)  # progress value: highest seen


def recheck_further(
    adapter: EmulatorAdapter,
    notebook: Notebook,
    *,
    frames: int = DEFAULT_FRAMES,
    chunk: int = DEFAULT_CHUNK,
    settings: PlayerSettings | None = None,
) -> FurtherCheck:
    """Play the same long exploration with no cheats, then judge the progress values again
    on it (DESIGN.md §3.4: what was seen with cheats is checked again without them).

    The game is put back at the starting moment; nothing is written.
    """
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    _whole(frames, "frames")
    _whole(chunk, "chunk")
    if settings is not None and not isinstance(settings, PlayerSettings):
        raise InvalidValueError(f"expected PlayerSettings, got {settings!r}")
    caps = adapter.capabilities
    for needed in (
        Capability.INPUT,
        Capability.FRAME_ADVANCE,
        Capability.READ_MEMORY,
        Capability.SAVE_STATES,
    ):
        caps.require(needed)
    if adapter.game_id() != notebook.game:
        raise InvalidValueError("that notebook belongs to another game")
    writes = len(adapter.write_log)
    back = adapter.save_state()
    try:
        recordings = _play(adapter, None, notebook, None, frames, chunk, settings)
    finally:
        with contextlib.suppress(GoblinError):
            adapter.load_state(back)
            adapter.release_state(back)
    if len(adapter.write_log) != writes:
        raise InvalidValueError("memory was written during a play meant to have no cheats")
    places = _progress_places(notebook)
    reached = {s: h for s, p in places.items() if (h := _highest(recordings, p)) is not None}
    rejudged = rejudge_end_of_level(notebook, recordings, with_cheats=False)
    return FurtherCheck(frames, tuple(recordings), rejudged, reached)


def _play(
    adapter: EmulatorAdapter,
    engine: CheatEngine | None,
    notebook: Notebook,
    cheat: Cheat | None,
    frames: int,
    chunk: int,
    settings: PlayerSettings | None,
) -> list[Recording]:
    caps = adapter.capabilities
    regions = [r.name for r in caps.regions if r.writable] or [r.name for r in caps.regions]
    screen = caps.supports(Capability.SCREEN)
    recordings = []
    played = 0
    # One explorer for the whole run: it remembers what it saw, and heads for the
    # least-visited ways when nothing in reach is new.
    chosen = replace(PlayerSettings() if settings is None else settings, revisits=True)
    explorer = explorer_for(adapter, notebook, settings=chosen)
    while played < frames:
        length = min(chunk, frames - played)
        # Thinking ahead happens with every cheat off, and never writes.
        steps = explore_inputs(adapter, notebook, length, explorer=explorer)
        if engine is not None and cheat is not None:
            engine.switch_on(cheat)
        recorder = Recorder(adapter, regions, screen=screen, screen_every=4)
        recorder.start()
        for held in steps:
            recorder.step(held)
        if engine is not None:
            engine.all_off()
        recordings.append(recorder.recording)
        played += length
    return recordings
