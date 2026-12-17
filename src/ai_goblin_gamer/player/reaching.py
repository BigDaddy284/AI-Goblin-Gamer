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

With ``most`` (T-733, folded into T-734) it plays on in stretches of ``frames``, looking after
each for what it is after (a progress value higher than before, or with none named one found),
until it finds it or the next stretch would take it past ``most``. With a ``network`` (T-734)
and no progress value named, the network chooses the moves, drawn from its policy, and goes on
learning as it plays (``practise`` with the cheat on), each stretch carrying on where the last
one stopped, from the clean start ``start``. With a progress value named it plays exactly as
without a network (the planner's plan change of 6 December: the explorer found further on
the practice game where the network, there, did not).
"""

from __future__ import annotations

import contextlib
import functools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle
from ai_goblin_gamer.cheats import (
    Cheat,
    CheatEngine,
    CheatStatus,
    LivesSearch,
    LivesTest,
    SetbackTest,
    search_lives,
    setback_holds,
    test_setback_hold,
)
from ai_goblin_gamer.cheats.lives import LIVES_CHECK_EVERY, LIVES_TEST_FRAMES
from ai_goblin_gamer.core import Button, Capability, GoblinError, InvalidValueError
from ai_goblin_gamer.observation.recording import Recorder, Recording
from ai_goblin_gamer.player.exploring import explore_inputs, explorer_for
from ai_goblin_gamer.player.learning import GameEnvironment, Practice, practise
from ai_goblin_gamer.player.network import Network
from ai_goblin_gamer.player.player import PlayerSettings
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.understanding import (
    Candidate,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    Progress,
    Rejudged,
    find_candidates,
    find_progress,
    rejudge_end_of_level,
)
from ai_goblin_gamer.understanding.level_end import (
    LEVEL_FRAMES,
    LevelPlay,
    check_level_frames,
    find_level_end,
)
from ai_goblin_gamer.understanding.places import usable, value_places
from ai_goblin_gamer.understanding.starting import Opposed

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
    CHEAT_UNJUDGED = "the infinite-lives cheat can't be judged, so it isn't trusted"
    CANT_JUDGE = "can't judge how far it got: no progress value is named"
    NO_LEVEL_END = "no level end seen, even with infinite lives"
    TESTED = "made and tested the cheat; nothing more was asked"  # T-755b: scout=False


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
    practice: Practice | None = None  # the network's practice with the cheat, if it played
    lives: tuple[LivesTest, ...] = ()  # each lives value whose cheat was tested (T-736)
    setback: SetbackTest | None = None  # the no-setback cheat's test, if one was made (T-751d)
    setbacks: tuple[SetbackTest, ...] = ()  # every no-setback cheat's test, in order (T-752b)
    level: LevelPlay | None = None  # the unbroken play with the cheat on, if one was made (T-753b)

    @property
    def line(self) -> str:
        """Step 3's line on what it reached (T-733's words when no level end was seen)."""
        if self.outcome is ReachOutcome.NO_LEVEL_END:
            return f"no level end seen in {self.frames} frames, even with infinite lives"
        if self.outcome is ReachOutcome.CHEAT_UNJUDGED and self.lives:
            return f"{self.outcome.value}: {self.lives[-1].reason}"
        return str(self.outcome.value)

    @property
    def lives_line(self) -> str | None:
        """Step 3's line on each lives value whose cheat was tested, if any (T-736)."""
        return LivesSearch(self.lives).line if self.lives else None

    @property
    def setback_line(self) -> str | None:
        """Step 3's line on the no-setback cheat's test, if it was tested (T-751d)."""
        return None if self.setback is None else f"the cheat's test: {self.setback.reason}"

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


def stretch_text(frame: int, most: int) -> str:
    """What step 3 says after each stretch that showed no level end (T-733)."""
    return f"frame {frame} of up to {most}, no level end seen yet"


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


def reach_further(  # noqa: PLR0912, PLR0913 - the play's parts, each a keyword after the first three
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    *,
    frames: int = DEFAULT_FRAMES,
    chunk: int = DEFAULT_CHUNK,
    settings: PlayerSettings | None = None,
    most: int | None = None,
    progress: Callable[[str], None] | None = None,
    network: Network | None = None,
    start: StateHandle | None = None,
    store: GameStore | None = None,
    seed: int = 0,
    inputs: Sequence[Sequence[Button]] | None = None,
    opposed: Opposed | None = None,
    moves: Sequence[Sequence[Button]] | None = None,
    unbroken: Callable[[str], object] | None = None,
    level_frames: int = LEVEL_FRAMES,
    scout: bool = True,
) -> Reach:
    """Make, test and play with an infinite-lives cheat; the game is put back afterwards.

    The cheat is tested by whether it keeps the game going (``search_lives``, T-736: from
    ``start``, playing ``inputs``, step 2's first exploring play; with none it can't be judged
    and nothing more is played); a lives value whose cheat fails is
    contradicted and the next one tried.

    ``most``: play on in stretches of ``frames`` until what it is after is seen or the next
    stretch would pass ``most``; ``progress`` is told after each stretch that showed nothing.
    ``network``: with no progress value named, the network chooses and learns (see the
    module's docstring), from ``start`` (the moment it is called at when None), keeping it in
    ``store`` when given; with one named it is not used.

    First (T-751d) the no-setback cheat (``setback_hold``): made, and with ``opposed``,
    ``moves`` and ``start`` all given, tested (``test_setback_hold``). When it works it is the
    cheat played on with and the lives search is not run; anything else: the lives search as
    before. ``Reach.setback`` says what its test found either way.

    T-752b: each of ``setback_holds`` (the proven value's cheat, then one for each value tied
    with it) is tested in turn, every cheat off between two tests; the first that works is
    played on with and no further one is tested; none works: the lives search as before.
    ``Reach.setbacks`` holds every test made, in order, ``Reach.setback`` the last.

    T-753b: with no progress value named, a cheat that works, an emulator with screens and
    ``opposed``, ``moves`` and ``start`` all given, the level's end is looked for in one unbroken
    play with the cheat on (``find_level_end``) in place of the network's scouting: ``start``
    loaded, no button held, the cheat switched on; afterwards, on an error too, every cheat off
    and verified off, no button held, ``start`` loaded. A value found: its finding recorded
    (made with cheats), ``REACHED_NEW``, ``Reach.level`` the play and ``Reach.recorded`` the
    finding's subject; none: ``NO_LEVEL_END`` with the frames played. No network is used and no
    recording made. ``unbroken``, when given, is told how far the play is ("frame D of F");
    ``level_frames`` is the play's frames (checked as ``find_level_end`` checks them).

    T-755b: with ``scout`` False it returns as soon as the cheats are made and tested, playing
    nothing more (no unbroken play, no practice, no scouting): ``TESTED``, with ``cheat``,
    ``lives``, ``setback`` and ``setbacks`` filled as above; a ``Reach`` the cheats' making
    itself gives (no cheat that works) is returned as before.
    """
    _check_reach(adapter, engine, notebook, frames, chunk, settings)
    if most is not None and _whole(most, "most") < frames:
        raise InvalidValueError(f"most must be at least frames ({frames}), got {most!r}")
    if progress is not None and not callable(progress):
        raise InvalidValueError("progress must be a function that takes a line of text")
    if unbroken is not None and not callable(unbroken):
        raise InvalidValueError("unbroken must be a function that takes a line of text")
    check_level_frames(level_frames)
    if network is not None and not isinstance(network, Network):
        raise InvalidValueError(f"expected a Network, got {network!r}")
    if start is not None and not isinstance(start, StateHandle):
        raise InvalidValueError(f"start must be a save state, got {start!r}")
    if not isinstance(scout, bool):
        raise InvalidValueError(f"scout must be True or False, got {scout!r}")
    made = _cheat(adapter, engine, notebook, inputs, start, opposed, moves)
    if isinstance(made, Reach):
        return made
    tested, lives, setbacks = made
    setback = setbacks[-1] if setbacks else None
    if not scout:  # T-755b: the cheat is made and tested; nothing more is played
        return Reach(ReachOutcome.TESTED, tested, lives=lives, setback=setback, setbacks=setbacks)
    places = _progress_places(notebook)
    if not places and not adapter.capabilities.supports(Capability.SCREEN):
        # "Further" is judged only by progress values, and without screens one can't be
        # found (a scene change can't be seen): nothing is played (T-729).
        return Reach(
            ReachOutcome.CANT_JUDGE, tested, lives=lives, setback=setback, setbacks=setbacks
        )
    if not places and opposed is not None and moves is not None and start is not None:
        # T-753b: one unbroken play with the cheat on finds the level's end.
        reach = _unbroken(
            adapter, engine, notebook, tested, (opposed, moves, start), unbroken, level_frames
        )
        return replace(reach, lives=lives, setback=setback, setbacks=setbacks)
    before = {s: int(p["max"]) for s, p in places.items()}
    tell = progress if progress is not None else (lambda _: None)
    limit = frames if most is None else most

    def seen(played: int, recordings: Sequence[Recording]) -> bool:
        """After a stretch: whether what it is after was seen (else it says how far it got)."""
        if places:
            found = any(
                (h := _highest(recordings, p)) is not None and h > before[s]
                for s, p in places.items()
            )
        else:
            found = bool(_progress_found(notebook, recordings))
        if not found:
            tell(stretch_text(played, limit))
        return found

    practice = None
    if network is not None and not places:
        learning = _Learning(network, start, store, seed, tell)
        practice = _learn(adapter, engine, notebook, tested, frames, limit, learning, seen)
        recordings, played = list(practice.recordings), practice.frames
    else:
        # T-733: with no progress value named, play on; otherwise exactly as before.
        onward = _Onward(most, seen) if most is not None and not places else None
        recordings = _play_with(adapter, engine, notebook, tested, frames, chunk, settings, onward)
        played = sum(len(r) - 1 for r in recordings)
    if not places:
        # None named: look for one in this play (T-731).
        reach = replace(_level_end(notebook, tested, played, recordings), practice=practice)
    else:
        reach = _further(notebook, tested, before, places, played, recordings, practice)
    return replace(reach, lives=lives, setback=setback, setbacks=setbacks)


def _unbroken(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    cheat: Cheat,
    given: tuple[Opposed, Sequence[Sequence[Button]], StateHandle],
    told: Callable[[str], object] | None,
    frames: int,
) -> Reach:
    """One unbroken play from ``start`` with ``cheat`` on, and the level's end found in it
    (T-753b); the game is put back at ``start`` with every cheat off and verified off."""
    opposed, moves, start = given
    adapter.load_state(start)
    adapter.set_buttons(())
    engine.switch_on(cheat)
    try:
        play = find_level_end(adapter, opposed, moves, frames=frames, progress=told)
    except BaseException:
        with contextlib.suppress(GoblinError):
            engine.all_off()
        with contextlib.suppress(GoblinError):
            adapter.set_buttons(())
        with contextlib.suppress(GoblinError):
            adapter.load_state(start)
        raise
    proof = engine.all_off()
    adapter.set_buttons(())
    adapter.load_state(start)
    engine.verify_off(proof)
    played = 0 if play is None else play.frames
    finding = None if play is None else play.to_finding(with_cheats=True)
    if finding is None:
        return Reach(ReachOutcome.NO_LEVEL_END, cheat, frames=played, level=play)
    recorded = notebook.record(finding)
    return Reach(
        ReachOutcome.REACHED_NEW, cheat, frames=played, recorded=(recorded.subject,), level=play
    )


def _cheat(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    inputs: Sequence[Sequence[Button]] | None,
    start: StateHandle | None,
    opposed: Opposed | None,
    moves: Sequence[Sequence[Button]] | None,
) -> tuple[Cheat, tuple[LivesTest, ...], tuple[SetbackTest, ...]] | Reach:
    """The cheat to play on with, the lives values tried and the no-setback cheats' tests; or,
    when no cheat that works was found, what step 3 reached (nothing). The no-setback cheats
    first (T-751d), each in turn (T-752b): when one works the lives search is not run."""
    tests: list[SetbackTest] = []
    if opposed is not None and moves is not None and start is not None:
        for hold in setback_holds(notebook):
            tests.append(
                test_setback_hold(adapter, engine, notebook, hold, opposed, moves, start=start)
            )
            if tests[-1].status is CheatStatus.WORKS:
                return tests[-1].cheat, (), tuple(tests)
    setbacks = tuple(tests)
    setback = setbacks[-1] if setbacks else None
    search = search_lives(
        adapter,
        engine,
        notebook,
        inputs=inputs,
        start=start,
        frames=LIVES_TEST_FRAMES,
        every=LIVES_CHECK_EVERY,
    )
    last = search.last
    if last is None:
        return Reach(ReachOutcome.NO_CHEAT, None, setback=setback, setbacks=setbacks)
    tested, lives = last.cheat, search.tried
    if last.status is CheatStatus.FAILED:
        return Reach(
            ReachOutcome.CHEAT_FAILED, tested, lives=lives, setback=setback, setbacks=setbacks
        )
    if last.status is not CheatStatus.WORKS:
        return Reach(
            ReachOutcome.CHEAT_UNJUDGED, tested, lives=lives, setback=setback, setbacks=setbacks
        )
    return tested, lives, setbacks


def _check_reach(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    frames: int,
    chunk: int,
    settings: PlayerSettings | None,
) -> None:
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


def _further(
    notebook: Notebook,
    cheat: Cheat,
    before: dict[str, int],
    places: Mapping[str, Mapping[str, Any]],
    played: int,
    recordings: Sequence[Recording],
    practice: Practice | None,
) -> Reach:
    """Record each named progress value that went higher than before, found with cheats."""
    after = {s: h for s, p in places.items() if (h := _highest(recordings, p)) is not None}
    reach = Reach(
        ReachOutcome.NOTHING_NEW,
        cheat,
        before,
        after,
        played,
        tuple(recordings),
        practice=practice,
    )
    recorded = []
    for subject, (was, now) in sorted(reach.new.items()):
        finding = _finding(subject, was, now, cheat, played).marked_with_cheats()
        notebook.record(finding)
        recorded.append(finding.subject)
    if not recorded:
        return reach
    return replace(reach, outcome=ReachOutcome.REACHED_NEW, recorded=tuple(recorded))


@dataclass(frozen=True, slots=True)
class _Learning:
    """How the network plays and learns in step 3 (T-734)."""

    network: Network
    start: StateHandle | None
    store: GameStore | None
    seed: int
    tell: Callable[[str], None]


def _learn(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    cheat: Cheat,
    frames: int,
    limit: int,
    learning: _Learning,
    seen: Callable[[int, Sequence[Recording]], bool],
) -> Practice:
    """The network plays on with the cheat and learns as it goes, in stretches of ``frames``,
    one long attempt from ``start`` (T-734)."""
    begin = adapter.save_state() if learning.start is None else learning.start
    try:
        return practise(
            adapter,
            engine,
            notebook,
            start=begin,
            frames=limit,
            cheat=cheat,
            store=learning.store,
            progress=learning.tell,
            seed=learning.seed,
            network=learning.network,
            stretch=frames,
            look=lambda env: _look(env, seen),
            record=True,
            episode_frames=limit,
        )
    finally:
        if learning.start is None:
            with contextlib.suppress(GoblinError):
                adapter.release_state(begin)


def _look(env: GameEnvironment, seen: Callable[[int, Sequence[Recording]], bool]) -> bool:
    return seen(env.played, env.recordings)


def _progress_found(notebook: Notebook, recordings: Sequence[Recording]) -> list[Progress]:
    """Progress values in the play, found as step 2 finds them, leaving out any the lab has
    shown isn't progress (T-731)."""
    found = []
    for progress in find_progress(recordings, _candidates(recordings)):
        held = notebook.get(progress.subject)
        if held is not None and held.contradicted:
            continue
        found.append(progress)
    return found


def _play_with(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    cheat: Cheat,
    frames: int,
    chunk: int,
    settings: PlayerSettings | None,
    onward: _Onward | None = None,
) -> list[Recording]:
    """Play with the cheat on while recording; the game is put back and every cheat verified
    off afterwards. With ``onward``, it plays on in stretches (see ``_play``)."""
    back = adapter.save_state()
    try:
        recordings = _play(adapter, engine, notebook, cheat, frames, chunk, settings, onward)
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
            # kept with the recording: a play is looked through after each stretch (T-736)
            found = recording.kept(
                ("candidates", region), functools.partial(find_candidates, recording, region)
            )
            for c in found:
                merged.setdefault((c.region, c.address, c.size, c.order), c)
    return tuple(merged.values())


def _level_end(
    notebook: Notebook, cheat: Cheat, frames: int, recordings: Sequence[Recording]
) -> Reach:
    """Look in a play with infinite lives for progress values, found as step 2 finds them,
    and record each as found with cheats; never over one the lab has shown isn't (T-731)."""
    recorded: list[str] = []
    after: dict[str, int] = {}
    # Further play may have shown one isn't progress; seeing it rise doesn't undo that.
    for progress in _progress_found(notebook, recordings):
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


@dataclass(frozen=True, slots=True)
class _Onward:
    """Playing on in stretches (T-733): at most ``most`` frames, asking ``look(frames
    played, recordings)`` after each stretch whether what it is after was seen."""

    most: int
    look: Callable[[int, Sequence[Recording]], bool]


def _play(
    adapter: EmulatorAdapter,
    engine: CheatEngine | None,
    notebook: Notebook,
    cheat: Cheat | None,
    frames: int,
    chunk: int,
    settings: PlayerSettings | None,
    onward: _Onward | None = None,
) -> list[Recording]:
    """Explore ``frames`` frames, recording. With ``onward``, it plays on in stretches of
    ``frames`` with the same explorer until ``onward.look`` says what it is after was seen or
    the next stretch would pass ``onward.most``."""
    caps = adapter.capabilities
    regions = [r.name for r in caps.regions if r.writable] or [r.name for r in caps.regions]
    screen = caps.supports(Capability.SCREEN)
    recordings: list[Recording] = []
    played = 0
    # One explorer for the whole run: it remembers what it saw, and heads for the
    # least-visited ways when nothing in reach is new.
    chosen = replace(PlayerSettings() if settings is None else settings, revisits=True)
    explorer = explorer_for(adapter, notebook, settings=chosen)
    limit = frames
    while True:
        while played < limit:
            length = min(chunk, limit - played)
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
        if onward is None or onward.look(played, recordings) or played + frames > onward.most:
            return recordings
        limit += frames
