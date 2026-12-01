"""Counted runs (DESIGN.md §3.5, CLAUDE.md §6).

A run that counts starts with every cheat off and verified off, from power-on or a save
state with a clean history. Every input comes from the lab's player and is recorded on the
real timeline. The referee gives the verdict; any write during the run can never pass.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle
from ai_goblin_gamer.challenges.model import (
    Challenge,
    Finish,
    RuleKind,
    challenge_from_record,
    challenge_to_record,
)
from ai_goblin_gamer.challenges.referee import Outcome, RunRecord, Verdict, judge
from ai_goblin_gamer.cheats import CheatEngine, CheatsOnError
from ai_goblin_gamer.core import Button, Capability, Frame, InvalidValueError, StorageError
from ai_goblin_gamer.observation.recording import FrameRecord, Recorder
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    EndingOutcome,
    Notebook,
    look_for_ending,
)
from ai_goblin_gamer.understanding.places import first_details

POWER_ON = "power-on"
RUNS = "challenge run"

# The lab's player: given the latest frame, the buttons to hold next, or None to stop.
Player = Callable[[FrameRecord], Iterable[Button] | None]


@dataclass(frozen=True, slots=True)
class CountedRun:
    """A run on the real timeline: where it started, the exact inputs, and the verdict."""

    challenge: Challenge
    start: str  # POWER_ON, or the id of the clean save state it started from
    start_frame: int
    inputs: tuple[tuple[str, ...], ...]  # the buttons held on each frame, in order
    verdict: Verdict
    record: RunRecord | None = None  # the full record, while it is in memory

    @property
    def passed(self) -> bool:
        return self.verdict.outcome is Outcome.PASSED


def _level_place(notebook: Notebook, finish: Finish) -> dict[str, Any] | None:
    if finish is not Finish.LEVEL:
        return None
    level = notebook.get(END_OF_LEVEL)
    details = first_details(level) if level is not None else None
    return dict(details) if details is not None else None


def _progress(record: FrameRecord, place: dict[str, Any] | None) -> int | None:
    """The progress value in this frame's memory, if the lab knows where it is."""
    if place is None or place.get("region") not in record.memory:
        return None
    data = record.memory[str(place["region"])]
    address, size = int(place["address"]), int(place.get("size", 1))
    if address < 0 or size < 1 or address + size > len(data):
        return None
    big = place.get("order") == "big"
    return int.from_bytes(data[address : address + size], "big" if big else "little")


def _begin(adapter: EmulatorAdapter, start: StateHandle | None) -> str:
    if start is None:
        adapter.power_on()
        return POWER_ON
    if not isinstance(start, StateHandle):
        raise InvalidValueError(f"start must be a StateHandle or None (power-on), got {start!r}")
    if not adapter.state_history(start).clean_start:
        raise InvalidValueError(
            "that save state isn't a clean start (not from power-on, or written to on the way)"
        )
    adapter.load_state(start)
    return start.id


def _check_arguments(
    adapter: EmulatorAdapter,
    notebook: Notebook,
    challenge: Challenge,
    player: Player,
    max_frames: int,
) -> None:
    if not isinstance(challenge, Challenge):
        raise InvalidValueError(f"expected a Challenge, got {challenge!r}")
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    if not callable(player):
        raise InvalidValueError("the player must be the lab's own function")
    if isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 1:
        raise InvalidValueError(f"max_frames must be a positive whole number, got {max_frames!r}")
    caps = adapter.capabilities
    for needed in (Capability.INPUT, Capability.FRAME_ADVANCE, Capability.READ_MEMORY):
        caps.require(needed)
    if challenge.finish is Finish.GAME:
        caps.require(Capability.SAVE_STATES)  # the ending is looked for from a saved moment
    if adapter.game_id() != notebook.game:
        raise InvalidValueError("that notebook belongs to another game")


def _same_moment(adapter: EmulatorAdapter, latest: FrameRecord) -> bool:
    """Is the game still exactly where the run left it?"""
    if adapter.current_frame() != latest.frame:
        return False
    return all(
        adapter.read_memory(name, 0, len(data)) == data for name, data in latest.memory.items()
    )


@dataclass(slots=True)
class _Played:
    latest: FrameRecord
    inputs: list[tuple[str, ...]]
    rewinds: list[Frame]


def _play(
    adapter: EmulatorAdapter,
    recorder: Recorder,
    player: Player,
    place: dict[str, Any] | None,
    max_frames: int,
) -> _Played:
    played = _Played(recorder.start(), [], [])
    first_progress = _progress(played.latest, place)
    while len(played.inputs) < max_frames:
        chosen = player(played.latest)
        if chosen is None:
            break
        held = frozenset(chosen)
        if not all(isinstance(b, Button) for b in held):
            raise InvalidValueError("the player must return Buttons")
        # Thinking ahead may load states, but must come back to exactly this moment.
        if not _same_moment(adapter, played.latest):
            played.rewinds.append(played.latest.frame)
            break  # the real timeline was broken: the run ends here
        played.latest = recorder.step(held)
        played.inputs.append(tuple(sorted(b.name for b in held)))
        progress = _progress(played.latest, place)
        if first_progress is not None and progress is not None and progress > first_progress:
            break  # a level was finished
    return played


def play_counted_run(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    challenge: Challenge,
    player: Player,
    *,
    start: StateHandle | None = None,
    max_frames: int = 36000,
    ending_frames: int = 900,
) -> CountedRun:
    """Play one counted run with the lab's player and judge it.

    ``start`` is None for power-on, or a save state whose history is a clean start.
    """
    _check_arguments(adapter, notebook, challenge, player, max_frames)
    # Every cheat off and verified off before the first frame.
    proof = engine.all_off()
    engine.verify_off(proof)
    fresh = notebook.started_empty
    origin = _begin(adapter, start)
    clean_start = adapter.history.clean_start
    writes_before = len(adapter.write_log)
    regions = adapter.capabilities.regions
    names = [r.name for r in regions if r.writable] or [r.name for r in regions]
    recorder = Recorder(adapter, names, screen=False)
    played = _play(adapter, recorder, player, _level_place(notebook, challenge.finish), max_frames)
    writes = adapter.write_log.records[writes_before:]
    ending = None
    if challenge.finish is Finish.GAME and not played.rewinds:
        # After the run: the lab checks the last moment is the ending (T-408).
        look = look_for_ending(adapter, notebook, frames=ending_frames)
        if look.outcome is EndingOutcome.ENDING:
            ending = played.latest.frame
    try:
        engine.verify_off(proof)  # still off, and nothing was written since
        still_off = None
    except CheatsOnError as exc:
        still_off = str(exc)
    record = RunRecord(
        recorder.recording,
        writes,
        clean_start,
        fresh_notebook=fresh,
        ending_frame=ending,
        rewinds=tuple(played.rewinds),
    )
    verdict = judge(challenge, notebook, record)
    if still_off is not None and verdict.outcome is not Outcome.FAILED:
        # Something ran or wrote behind the run's back: it can never pass.
        rule = challenge.rule(RuleKind.NO_CHEATS)
        assert rule is not None  # every challenge has it
        verdict = Verdict(Outcome.FAILED, still_off, played.latest.frame, rule.describe())
    inputs = tuple(played.inputs)
    return CountedRun(
        challenge, origin, record.recording.records[0].frame.number, inputs, verdict, record
    )


# --- storage --------------------------------------------------------------------------------


def _verdict_record(verdict: Verdict) -> dict[str, Any]:
    return {
        "outcome": verdict.outcome.value,
        "reason": verdict.reason,
        "frame": None if verdict.frame is None else verdict.frame.number,
        "rule": verdict.rule,
        "unmet": list(verdict.unmet),
    }


def save_counted_run(store: GameStore, run: CountedRun) -> str:
    """Keep a counted run (its start, inputs, challenge and verdict); returns its key."""
    if not isinstance(run, CountedRun):
        raise InvalidValueError(f"expected a CountedRun, got {run!r}")
    key = f"{len(store.all(RUNS)) + 1:06d}"
    store.put(
        RUNS,
        key,
        {
            "challenge": challenge_to_record(run.challenge),
            "start": run.start,
            "start_frame": run.start_frame,
            "inputs": [list(step) for step in run.inputs],
            "verdict": _verdict_record(run.verdict),
        },
    )
    return key


def load_counted_runs(store: GameStore) -> tuple[CountedRun, ...]:
    runs = []
    for key, record in sorted(store.all(RUNS).items()):
        try:
            v = record["verdict"]
            verdict = Verdict(
                Outcome(v["outcome"]),
                str(v["reason"]),
                None if v["frame"] is None else Frame(int(v["frame"])),
                v["rule"],
                tuple(v["unmet"]),
            )
            runs.append(
                CountedRun(
                    challenge_from_record(record["challenge"]),
                    str(record["start"]),
                    int(record["start_frame"]),
                    tuple(tuple(str(b) for b in step) for step in record["inputs"]),
                    verdict,
                )
            )
        except (KeyError, TypeError, ValueError, InvalidValueError) as exc:
            raise StorageError(f"{store.path}: challenge run {key!r} is damaged: {exc}") from exc
    return tuple(runs)
