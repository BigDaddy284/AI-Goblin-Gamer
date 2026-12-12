"""Counted runs (DESIGN.md §3.5, CLAUDE.md §6).

A run that counts starts with every cheat off and verified off, from power-on or a save
state with a clean history (since a power-on, or since the user's hand-over: T-751e). Every
input comes from the lab's player and is recorded on the real timeline. The referee gives
the verdict; any write during the run can never pass.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle
from ai_goblin_gamer.challenges.model import (
    Challenge,
    Finish,
    RuleKind,
    challenge_from_record,
    challenge_to_record,
)
from ai_goblin_gamer.challenges.referee import Outcome, RunRecord, Score, Verdict, judge
from ai_goblin_gamer.cheats import CheatEngine, CheatsOff, CheatsOnError
from ai_goblin_gamer.core import (
    AdapterError,
    Button,
    Capability,
    Frame,
    GoblinError,
    InvalidValueError,
    StorageError,
)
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
USER_START = "the user's starting point"  # the words of ``History.origin`` (T-751e)
RUNS = "challenge run"

# The lab's player: given the latest frame, the buttons to hold next, or None to stop.
Player = Callable[[FrameRecord], Iterable[Button] | None]
Watch = Callable[[FrameRecord], object]  # told each real frame of a run as it is recorded


@dataclass(frozen=True, slots=True)
class RunMoment:
    """One real frame of a counted run (or of its replay), for show mode's run strip."""

    challenge: Challenge
    record: FrameRecord
    number: int  # frames into the run: 0 is its first moment, before any input
    replay: bool = False


RunListener = Callable[[RunMoment], object]
_runs = threading.local()


@contextlib.contextmanager
def watching_runs(listener: RunListener) -> Iterator[None]:
    """While open, tell ``listener`` every real frame of each counted run, and of each replay,
    played on this thread. Nested watchers: the innermost one listens until it closes."""
    if not callable(listener):
        raise InvalidValueError("a listener must be a function that takes a RunMoment")
    stack: list[RunListener] = getattr(_runs, "stack", [])
    _runs.stack = stack
    stack.append(listener)
    try:
        yield
    finally:
        stack.pop()


def _tell(challenge: Challenge, record: FrameRecord, number: int, *, replay: bool) -> None:
    stack: list[RunListener] = getattr(_runs, "stack", [])
    if stack:
        stack[-1](RunMoment(challenge, record, number, replay))


@dataclass(frozen=True, slots=True)
class ReplayProof:
    """Whether the run's inputs, replayed from the same clean start, reached the same verdict."""

    holds: bool
    reason: str
    verdict: Verdict | None = None  # the replay's own verdict, if it got that far


@dataclass(frozen=True, slots=True)
class CountedRun:
    """A run on the real timeline: where it started, the exact inputs, and the verdict."""

    challenge: Challenge
    start: str  # POWER_ON, or the id of the clean save state it started from
    start_frame: int
    inputs: tuple[tuple[str, ...], ...]  # the buttons held on each frame, in order
    verdict: Verdict
    fresh_notebook: bool = False  # the lab knew nothing of the game before this session
    # What the run did off the timeline, which a replay can't see for itself:
    rewinds: tuple[Frame, ...] = ()  # where the real timeline was taken back
    looked_ahead: tuple[Frame, ...] = ()  # where the player loaded states to think ahead
    proof: ReplayProof | None = None
    record: RunRecord | None = None  # the full record, while it is in memory
    # Where the run's timeline starts (T-751e): POWER_ON, USER_START, or "" (a run kept before
    # T-751e, or a save state of unknown origin).
    origin: str = ""

    @property
    def passed(self) -> bool:
        return self.verdict.outcome is Outcome.PASSED

    @property
    def proven(self) -> bool:
        """A pass stands only once its replay reached the same verdict (DESIGN.md §3.5)."""
        return self.passed and self.proof is not None and self.proof.holds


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


def started_from(run: CountedRun) -> str:
    """Where a run started, in plain words (CLAUDE.md §6: "its result says which")."""
    if run.start == POWER_ON:
        return "power-on"
    if run.origin == USER_START:
        return f"your starting point (save state {run.start})"
    return f"save state {run.start}"


def _origin(adapter: EmulatorAdapter, start: StateHandle | None) -> str:
    """Where the timeline of a run begun at ``start`` starts: POWER_ON, USER_START or ""."""
    if start is None:
        return POWER_ON
    origin = adapter.state_history(start).origin
    return origin if origin in (POWER_ON, USER_START) else ""


def _begin(adapter: EmulatorAdapter, start: StateHandle | None) -> str:
    """Start the run's timeline; returns its start: POWER_ON or the state's id."""
    if start is None:
        adapter.power_on()
        return POWER_ON
    if not isinstance(start, StateHandle):
        raise InvalidValueError(f"start must be a StateHandle or None (power-on), got {start!r}")
    history = adapter.state_history(start)
    if not history.clean_start:
        raise InvalidValueError(
            "that save state isn't a clean start "
            "(not from power-on or the user's starting point, or written to on the way)"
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
    if not callable(player):
        raise InvalidValueError("the player must be the lab's own function")
    if isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 1:
        raise InvalidValueError(f"max_frames must be a positive whole number, got {max_frames!r}")
    _check_game(adapter, notebook, challenge)


def _check_game(adapter: EmulatorAdapter, notebook: Notebook, challenge: Challenge) -> None:
    if not isinstance(challenge, Challenge):
        raise InvalidValueError(f"expected a Challenge, got {challenge!r}")
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    caps = adapter.capabilities
    for needed in (Capability.INPUT, Capability.FRAME_ADVANCE, Capability.READ_MEMORY):
        caps.require(needed)
    if challenge.finish is Finish.GAME:
        caps.require(Capability.SAVE_STATES)  # the ending is looked for from a saved moment
    if adapter.game_id() != notebook.game:
        raise InvalidValueError("that notebook belongs to another game")


def _same_moment(adapter: EmulatorAdapter, frame: Frame, whole: Mapping[str, bytes]) -> bool:
    """Is the game still exactly where the run left it? ``whole`` is the latest reading of
    every area a run recorded before T-753c (the writable ones, or all), however few the
    run's recording keeps: the check is as strong as it was."""
    if adapter.current_frame() != frame:
        return False
    return all(adapter.read_memory(name, 0, len(data)) == data for name, data in whole.items())


def _read_whole(
    adapter: EmulatorAdapter, names: tuple[str, ...], record: FrameRecord
) -> dict[str, bytes]:
    """One reading of each of ``names``, whole, at ``record``'s moment; a run holds only the
    latest (T-753c). An area the record holds was read whole for it just now: its bytes are
    that reading, so each area is read once a step."""
    caps = adapter.capabilities
    return {
        name: record.memory[name]
        if name in record.memory
        else adapter.read_memory(name, 0, caps.region(name).size)
        for name in names
    }


@dataclass(slots=True)
class _Played:
    latest: FrameRecord
    inputs: list[tuple[str, ...]]
    rewinds: list[Frame]
    looked_ahead: list[Frame]
    whole: dict[str, bytes] = field(default_factory=dict)  # the latest reading of every area


def _check_watch(watch: Watch | None) -> None:
    if watch is not None and not callable(watch):
        raise InvalidValueError("watch must be a function that takes each recorded frame")


def _release_buttons(adapter: EmulatorAdapter) -> None:
    """Nothing left held once a run or replay is over, however it ended."""
    with contextlib.suppress(GoblinError):
        adapter.set_buttons(frozenset())


def _play(
    adapter: EmulatorAdapter,
    recorder: Recorder,
    player: Player,
    place: dict[str, Any] | None,
    max_frames: int,
    watch: Watch | None = None,
    challenge: Challenge | None = None,
) -> _Played:
    every = _every_area(adapter)
    played = _Played(recorder.start(), [], [], [])
    played.whole = _read_whole(adapter, every, played.latest)
    if challenge is not None:
        _tell(challenge, played.latest, 0, replay=False)
    first_progress = _progress(played.latest, place)
    while len(played.inputs) < max_frames:
        loads = adapter.state_loads
        chosen = player(played.latest)
        if adapter.state_loads != loads:
            played.looked_ahead.append(played.latest.frame)
        if chosen is None:
            break
        held = frozenset(chosen)
        if not all(isinstance(b, Button) for b in held):
            raise InvalidValueError("the player must return Buttons")
        # Thinking ahead may load states, but must come back to exactly this moment.
        if not _same_moment(adapter, played.latest.frame, played.whole):
            played.rewinds.append(played.latest.frame)
            break  # the real timeline was broken: the run ends here
        played.latest = recorder.step(held)
        played.whole = _read_whole(adapter, every, played.latest)
        played.inputs.append(tuple(sorted(b.name for b in held)))
        if watch is not None:
            watch(played.latest)  # a real frame of the run, never an imagined one
        if challenge is not None:
            _tell(challenge, played.latest, len(played.inputs), replay=False)
        progress = _progress(played.latest, place)
        if first_progress is not None and progress is not None and progress > first_progress:
            break  # a level was finished
    return played


def play_counted_run(  # noqa: PLR0913 - the run's parts, each a keyword after the first five
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    challenge: Challenge,
    player: Player,
    *,
    start: StateHandle | None = None,
    max_frames: int = 36000,
    ending_frames: int = 900,
    watch: Watch | None = None,
) -> CountedRun:
    """Play one counted run with the lab's player and judge it.

    ``start`` is None for power-on, or a save state whose history is a clean start.
    ``watch(record)`` is told each real frame as it is recorded; if it raises, the run stops
    there and the error goes to the caller (nothing is judged).
    """
    _check_arguments(adapter, notebook, challenge, player, max_frames)
    _check_watch(watch)
    # Every cheat off and verified off before the first frame.
    cheats_off = engine.all_off()
    engine.verify_off(cheats_off)
    fresh = notebook.started_empty
    begun = _begin(adapter, start)
    origin = _origin(adapter, start)
    clean_start = adapter.history.clean_start
    writes_before = len(adapter.write_log)
    recorder = _recorder(adapter, notebook)
    place = _level_place(notebook, challenge.finish)
    try:
        played = _play(adapter, recorder, player, place, max_frames, watch, challenge)
    except BaseException:
        _release_buttons(adapter)
        raise
    record, verdict = _close(
        adapter,
        engine,
        cheats_off,
        notebook,
        challenge,
        _Ran(
            recorder,
            writes_before,
            clean_start,
            fresh,
            played.latest.frame,
            tuple(played.rewinds),
            tuple(played.looked_ahead),
        ),
        ending_frames,
    )
    _release_buttons(adapter)
    return CountedRun(
        challenge,
        begun,
        record.recording.records[0].frame.number,
        tuple(played.inputs),
        verdict,
        fresh_notebook=fresh,
        rewinds=record.rewinds,
        looked_ahead=record.looked_ahead,
        record=record,
        origin=origin,
    )


@dataclass(frozen=True, slots=True)
class _Ran:
    recorder: Recorder
    writes_before: int
    clean_start: bool
    fresh: bool
    last: Frame
    rewinds: tuple[Frame, ...]
    looked_ahead: tuple[Frame, ...]


def _close(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    cheats_off: CheatsOff,
    notebook: Notebook,
    challenge: Challenge,
    ran: _Ran,
    ending_frames: int,
) -> tuple[RunRecord, Verdict]:
    """After the last input: look for the ending if needed, check cheats again, and judge."""
    writes = adapter.write_log.records[ran.writes_before :]
    ending = None
    if challenge.finish is Finish.GAME and not ran.rewinds:
        # After the run: the lab checks the last moment is the ending (T-408).
        look = look_for_ending(adapter, notebook, frames=ending_frames)
        if look.outcome is EndingOutcome.ENDING:
            ending = ran.last
    try:
        engine.verify_off(cheats_off)  # still off, and nothing was written since
        still_off = None
    except CheatsOnError as exc:
        still_off = str(exc)
    record = RunRecord(
        ran.recorder.recording,
        writes,
        ran.clean_start,
        fresh_notebook=ran.fresh,
        ending_frame=ending,
        rewinds=ran.rewinds,
        looked_ahead=ran.looked_ahead,
    )
    verdict = judge(challenge, notebook, record)
    if still_off is not None and verdict.outcome is not Outcome.FAILED:
        # Something ran or wrote behind the run's back: it can never pass.
        rule = challenge.rule(RuleKind.NO_CHEATS)
        assert rule is not None  # every challenge has it
        verdict = Verdict(Outcome.FAILED, still_off, ran.last, rule.describe())
    return record, verdict


def _every_area(adapter: EmulatorAdapter) -> tuple[str, ...]:
    """The areas a counted run recorded before T-753c: the writable ones, or all when none
    is. The same-moment check still compares every one of them."""
    regions = adapter.capabilities.regions
    return tuple(r.name for r in regions if r.writable) or tuple(r.name for r in regions)


def _named_areas(value: object, named: set[str]) -> None:
    """Every text under a ``region`` key in ``value``, nested mappings and lists searched."""
    if isinstance(value, Mapping):
        for key, inner in value.items():
            if key == "region" and isinstance(inner, str):
                named.add(inner)
            _named_areas(inner, named)
    elif isinstance(value, list | tuple):
        for inner in value:
            _named_areas(inner, named)


def judged_areas(adapter: EmulatorAdapter, notebook: Notebook) -> tuple[str, ...]:
    """The areas a counted run and its replay keep for every frame (T-753c): the emulator's
    areas, in its own order, named under a ``region`` key anywhere in the details of any
    evidence of any of the notebook's findings (a name the emulator doesn't have is left
    out). With none named, the areas recorded before T-753c."""
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    named: set[str] = set()
    for finding in notebook:
        for evidence in finding.evidence:
            _named_areas(evidence.details, named)
    kept = tuple(r.name for r in adapter.capabilities.regions if r.name in named)
    return kept or _every_area(adapter)


def _recorder(adapter: EmulatorAdapter, notebook: Notebook) -> Recorder:
    return Recorder(adapter, judged_areas(adapter, notebook), screen=False)


# --- replay proof ---------------------------------------------------------------------------


def prove_counted_run(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    run: CountedRun,
    *,
    ending_frames: int = 900,
    watch: Watch | None = None,
) -> CountedRun:
    """Replay the run's inputs from the same clean start and judge again (DESIGN.md §3.5).

    No player, no save state loaded after the start, no memory written. Returns the run with
    its proof attached; the proof holds only if the replay reached exactly the same verdict.
    ``watch(record)`` is told each replayed frame, as with a run.
    """
    if not isinstance(run, CountedRun):
        raise InvalidValueError(f"expected a CountedRun, got {run!r}")
    _check_watch(watch)
    if run.start != POWER_ON:
        _still_known(adapter, StateHandle(run.start))
    challenge = run.challenge
    _check_game(adapter, notebook, challenge)
    named = {b.name: b for b in adapter.capabilities.buttons}
    unknown = sorted({name for step in run.inputs for name in step} - set(named))
    if unknown:
        reason = f"the run holds buttons this emulator doesn't have ({', '.join(unknown)})"
        return replace(run, proof=ReplayProof(False, reason))
    cheats_off = engine.all_off()
    engine.verify_off(cheats_off)
    try:
        _begin(adapter, None if run.start == POWER_ON else StateHandle(run.start))
    except InvalidValueError as exc:
        return replace(run, proof=ReplayProof(False, f"can't start the replay the same way: {exc}"))
    clean_start = adapter.history.clean_start
    writes_before = len(adapter.write_log)
    recorder = _recorder(adapter, notebook)
    latest = recorder.start()
    if latest.frame.number != run.start_frame:
        reason = (
            f"the replay started at frame {latest.frame.number}, "
            f"but the run started at frame {run.start_frame}"
        )
        return replace(run, proof=ReplayProof(False, reason))
    _tell(run.challenge, latest, 0, replay=True)
    try:
        for number, step in enumerate(run.inputs, start=1):
            latest = recorder.step(named[name] for name in step)
            if watch is not None:
                watch(latest)
            _tell(run.challenge, latest, number, replay=True)
    except AdapterError as exc:
        _release_buttons(adapter)
        return replace(run, proof=ReplayProof(False, f"the replay was broken: {exc}"))
    except BaseException:
        _release_buttons(adapter)
        raise
    # What the run did off the timeline is taken from the run, as with a fresh notebook.
    ran = _Ran(
        recorder,
        writes_before,
        clean_start,
        run.fresh_notebook,
        latest.frame,
        run.rewinds,
        run.looked_ahead,
    )
    _, verdict = _close(adapter, engine, cheats_off, notebook, challenge, ran, ending_frames)
    _release_buttons(adapter)
    start = started_from(run)
    if verdict == run.verdict:
        reason = (
            f"{len(run.inputs)} inputs replayed from {start} with no state loaded and nothing "
            f"written; the referee gave the same verdict ({verdict.outcome.value})"
        )
        return replace(run, proof=ReplayProof(True, reason, verdict))
    reason = (
        f"the replay's verdict differs: {verdict.outcome.value} ({verdict.reason}), "
        f"the run's was {run.verdict.outcome.value} ({run.verdict.reason})"
    )
    return replace(run, proof=ReplayProof(False, reason, verdict))


GONE = (
    "this run started from a starting point that is gone (it lasts while EmuHawk stays "
    "connected): it can't be replayed now"
)


def _still_known(adapter: EmulatorAdapter, start: StateHandle) -> None:
    """Refuse, before anything is asked of the game, a replay whose start state is gone."""
    try:
        adapter.state_history(start)
    except InvalidValueError as exc:
        raise InvalidValueError(GONE) from exc


# --- storage --------------------------------------------------------------------------------


def _verdict_record(verdict: Verdict) -> dict[str, Any]:
    return {
        "outcome": verdict.outcome.value,
        "reason": verdict.reason,
        "frame": None if verdict.frame is None else verdict.frame.number,
        "rule": verdict.rule,
        "unmet": list(verdict.unmet),
        "score": None
        if verdict.score is None
        else {
            "way": verdict.score.way,
            "higher": verdict.score.higher,
            "moments": [list(m) for m in verdict.score.moments],
            "note": verdict.score.note,
        },
    }


def _verdict_from(v: dict[str, Any]) -> Verdict:
    return Verdict(
        Outcome(v["outcome"]),
        str(v["reason"]),
        None if v["frame"] is None else Frame(int(v["frame"])),
        v["rule"],
        tuple(v["unmet"]),
        _score_from(v.get("score")),
    )


def _score_from(record: dict[str, Any] | None) -> Score | None:
    if record is None:
        return None
    return Score(
        str(record["way"]),
        bool(record["higher"]),
        tuple((int(f), int(v)) for f, v in record["moments"]),
        record.get("note"),
    )


def _proof_record(proof: ReplayProof | None) -> dict[str, Any] | None:
    if proof is None:
        return None
    verdict = None if proof.verdict is None else _verdict_record(proof.verdict)
    return {"holds": proof.holds, "reason": proof.reason, "verdict": verdict}


def _proof_from(p: dict[str, Any] | None) -> ReplayProof | None:
    if p is None:
        return None
    if not isinstance(p["holds"], bool):
        raise InvalidValueError("holds must be true or false")
    verdict = None if p["verdict"] is None else _verdict_from(p["verdict"])
    return ReplayProof(p["holds"], str(p["reason"]), verdict)


def save_counted_run(store: GameStore, run: CountedRun, *, key: str | None = None) -> str:
    """Keep a counted run (its start, inputs, challenge, verdict and proof); returns its key.

    Give the key of a stored run to update it, for example with its proof.
    """
    if not isinstance(run, CountedRun):
        raise InvalidValueError(f"expected a CountedRun, got {run!r}")
    if key is None:
        key = f"{len(store.all(RUNS)) + 1:06d}"
    elif store.get(RUNS, key) is None:
        raise InvalidValueError(f"there is no stored challenge run {key!r} to update")
    store.put(
        RUNS,
        key,
        {
            "challenge": challenge_to_record(run.challenge),
            "start": run.start,
            "start_frame": run.start_frame,
            "inputs": [list(step) for step in run.inputs],
            "verdict": _verdict_record(run.verdict),
            "fresh_notebook": run.fresh_notebook,
            "rewinds": [f.number for f in run.rewinds],
            "looked_ahead": [f.number for f in run.looked_ahead],
            "proof": _proof_record(run.proof),
            "origin": run.origin,
        },
    )
    return key


def _frames(numbers: object) -> tuple[Frame, ...]:
    if not isinstance(numbers, list):
        raise InvalidValueError("frames must be a list of frame numbers")
    return tuple(Frame(n) for n in numbers)


def _origin_from(value: object) -> str:
    """A kept run's origin; a run kept before T-751e has none, and reads as ""."""
    if value not in ("", POWER_ON, USER_START):
        raise InvalidValueError(f"origin must be {POWER_ON!r}, {USER_START!r} or empty")
    return str(value)


def load_counted_runs(store: GameStore) -> dict[str, CountedRun]:
    """Every stored counted run, by key, oldest first."""
    runs = {}
    for key, record in sorted(store.all(RUNS).items()):
        try:
            if not isinstance(record["fresh_notebook"], bool):
                raise InvalidValueError("fresh_notebook must be true or false")
            runs[key] = CountedRun(
                challenge_from_record(record["challenge"]),
                str(record["start"]),
                int(record["start_frame"]),
                tuple(tuple(str(b) for b in step) for step in record["inputs"]),
                _verdict_from(record["verdict"]),
                fresh_notebook=record["fresh_notebook"],
                rewinds=_frames(record["rewinds"]),
                looked_ahead=_frames(record["looked_ahead"]),
                proof=_proof_from(record["proof"]),
                origin=_origin_from(record.get("origin", "")),
            )
        except (KeyError, TypeError, ValueError, InvalidValueError) as exc:
            raise StorageError(f"{store.path}: challenge run {key!r} is damaged: {exc}") from exc
    return runs
