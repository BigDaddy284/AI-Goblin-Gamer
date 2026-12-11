"""Buttons that stop the game (T-731 Part B).

A held button can stop the game: a pause, or a box drawn over play that stays until it is
pressed again. A player that holds such a button learns nothing and gets nowhere, so the lab
finds them by experiment and leaves them out of every move it plays.

From one moment, for doing nothing and for each button: hold it ``hold`` frames, then nothing
for ``after`` frames, twice. Over the last ``last`` frames of the hold and over the last
``last`` frames of the whole trial, it counts the bytes of the watched areas that changed from
one frame to the next (each byte at most once). A button stops the game when either count is
less than ``STILL_SHARE`` of doing nothing's count over the same frames, in both trials. When
doing nothing changes no byte there is nothing to stop, and no button is found to. Nothing is
written, and the game is put back afterwards.

Buttons that take control away (T-748d4). That test misses a button the game ignores at the
moment it is tried from, and one whose tap opens a screen over play that the bytes of the watched
areas keep changing on. So the lab also asks its own ``control`` (T-748b2): from the start of
play, at each lead of ``TAP_LEADS`` frames at which doing nothing keeps control, each button is
held ``TAP_FRAMES`` frames and let go, and control is asked at once. A button that takes control
away at every usable lead is left out of every move as a stop button is (``stop_buttons``). A
known limit: a button whose tap takes control away for a moment for a reason the player needs
would be left out too; the finding says which buttons and why, so it can be seen.

Buttons that end play (T-752a). A game may ignore its pause at one of the two leads, so the old
rule misses it. So the test goes on at moments: each usable lead's, then moments reached by play
(random one-button moves from the last moment, ``AWAY_STEP`` frames a step, a step that loses
control tried again, the chain started again from the start after ``AWAY_TRIES``). At each
moment where doing nothing keeps control each button is tapped, and when control is not in hand
at once it is asked every ``AWAY_CHECK`` frames to ``AWAY_WAIT``: back or not. A moment is judged
when doing nothing has control in hand at a check from ``AWAY_LATE`` on (the go goes on by
itself). A button ends play when control stays away after its tap at 2 or more judged moments
and at more than half of them; it is left out of every move as the others are.
"""

from __future__ import annotations

import contextlib
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle
from ai_goblin_gamer.core import Button, Capability, GoblinError, InvalidValueError
from ai_goblin_gamer.observation.experiments import Experiment
from ai_goblin_gamer.observation.recording import Recording
from ai_goblin_gamer.understanding.findings import Confidence, Evidence, EvidenceKind, Finding
from ai_goblin_gamer.understanding.measuring import STILL_SHARE
from ai_goblin_gamer.understanding.notebook import Notebook
from ai_goblin_gamer.understanding.playing import alive_least_of, control
from ai_goblin_gamer.understanding.starting import Opposed

STOP_BUTTONS = "buttons that stop the game"
DEFAULT_HOLD = 20
DEFAULT_AFTER = 40
DEFAULT_LAST = 10
TRIALS = 2
AWAY_BUTTONS = "buttons that take control away"
TAP_LEADS = (60, 200)  # frames of nothing after the start of play before a tap (T-748d4)
TAP_FRAMES = 8  # frames a tap holds the button
NOT_TESTED = "not tested: doing nothing loses control at every moment tried"
AWAY_MOMENTS = 10  # moments reached by play at which each button is tapped too (T-752a)
AWAY_STEP = 100  # frames of moves from one moment reached by play to the next
AWAY_MOVE = 8  # frames each move of a step holds its button (or nothing)
AWAY_TRIES = 5  # tries of a step that loses control before the chain starts again
AWAY_RESTARTS = 4  # starts again of the chain before it ends
AWAY_CHECK = 100  # frames between asks of control while waiting for it to come back
AWAY_WAIT = 900  # frames waited at most for control to come back
AWAY_LATE = 300  # frames from which doing nothing must have control for a moment to be judged
IN_CONTROL = "in control"
BACK = "back"
STAYS_AWAY = "stays away"

Counts = tuple[int, int]  # changing bytes over the hold's last frames, the trial's last frames


@dataclass(frozen=True, slots=True)
class StopButtons:
    """What the experiment found: doing nothing's counts, each button's counts in each trial,
    and the buttons that stop the game (in the emulator's order)."""

    regions: tuple[str, ...]
    hold: int
    after: int
    last: int
    nothing: Counts
    counts: Mapping[str, tuple[Counts, ...]]  # button: its counts in each trial
    stops: tuple[str, ...]

    def stopped_by(self, button: str) -> Counts:
        """The button's count that showed it stops the game, and doing nothing's over the same
        frames (the hold's when that one did, else the whole trial's)."""
        held, after = self.counts[button][0]
        if _still(held, self.nothing[0]):
            return held, self.nothing[0]
        return after, self.nothing[1]

    def claim(self) -> str:
        if not self.stops:
            return "no button stops the game"
        return "; ".join(
            f"{b} stops the game ({n} bytes changing against {m} with nothing held)"
            for b in self.stops
            for n, m in (self.stopped_by(b),)
        )

    def to_finding(self) -> Finding:
        evidence = Evidence(
            EvidenceKind.EXPERIMENT,
            f"from one moment, nothing and each button held {self.hold} frames then nothing "
            f"for {self.after}, {TRIALS} times each; bytes of {', '.join(self.regions)} "
            f"changing over the last {self.last} frames of the hold and of the whole trial: "
            f"nothing {self.nothing[0]} and {self.nothing[1]}; "
            + "; ".join(f"{b} {c[0][0]} and {c[0][1]}" for b, c in self.counts.items()),
            trials=TRIALS,
            details={
                "regions": self.regions,
                "hold": self.hold,
                "after": self.after,
                "last": self.last,
                "nothing": self.nothing,
                "counts": {b: tuple(c) for b, c in self.counts.items()},
                "stops": self.stops,
            },
        )
        return Finding(STOP_BUTTONS, self.claim(), Confidence.CONFIRMED, (evidence,))


def _still(count: int, idle: int) -> bool:
    return idle > 0 and count < STILL_SHARE * idle


def _changing(recording: Recording, regions: Iterable[str], first: int, last: int) -> int:
    """Bytes of the areas that changed from one record to the next between records ``first``
    and ``last`` (both counted), each byte once."""
    total = 0
    for region in regions:
        values = recording.values(region)[first : last + 1]
        total += int((values[1:] != values[:-1]).any(axis=0).sum())
    return total


def _counts(recording: Recording, regions: tuple[str, ...], hold: int, last: int) -> Counts:
    end = len(recording) - 1
    return (
        _changing(recording, regions, hold - last, hold),
        _changing(recording, regions, end - last, end),
    )


def _whole(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise InvalidValueError(f"{name} must be a whole number of at least 1, got {value!r}")
    return value


def find_stop_buttons(
    adapter: EmulatorAdapter,
    regions: Iterable[str],
    *,
    hold: int = DEFAULT_HOLD,
    after: int = DEFAULT_AFTER,
    last: int = DEFAULT_LAST,
) -> StopButtons:
    """Find the buttons that stop the game from the current moment (see the module's notes)."""
    chosen = tuple(regions)
    if not chosen or not all(isinstance(r, str) for r in chosen):
        raise InvalidValueError("give at least one memory area by name")
    _whole(hold, "hold")
    _whole(after, "after")
    _whole(last, "last")
    if last > hold or last > after:
        raise InvalidValueError("last can't be longer than the hold or the frames after it")
    for needed in (Capability.INPUT, Capability.FRAME_ADVANCE, Capability.READ_MEMORY):
        adapter.capabilities.require(needed)
    buttons = adapter.capabilities.buttons
    experiment = Experiment(adapter, chosen, screen=False, keep=False)

    def tried(pressed: frozenset[Button], label: str) -> tuple[Counts, ...]:
        steps = [pressed] * hold + [frozenset[Button]()] * after
        return tuple(
            _counts(experiment.run(steps, label).recording, chosen, hold, last)
            for _ in range(TRIALS)
        )

    try:
        nothing = tried(frozenset(), "nothing")[0]
        trials = {b.name: tried(frozenset({b}), f"hold {b.name}") for b in buttons}
    finally:
        experiment.close()
    stops = tuple(
        b.name
        for b in buttons
        if all(
            _still(held, nothing[0]) or _still(rest, nothing[1]) for held, rest in trials[b.name]
        )
    )
    return StopButtons(chosen, hold, after, last, nothing, trials, stops)


@dataclass(frozen=True, slots=True)
class AwayButtons:
    """What the test of the buttons that take control away found (T-748d4): the usable leads,
    the frames of a tap, the least alive control was asked with, each button's result at each
    usable lead (away or not, in the emulator's order) and the buttons away at every one."""

    leads: tuple[int, ...]
    tap: int
    alive_least: int
    taps: Mapping[str, tuple[bool, ...]]
    away: tuple[str, ...]
    # T-752a: the usable moments' names, each button's mark at each, whether each was judged,
    # the buttons that end play by the new rule, and the asks of control at the moments (0: the
    # test at moments was not played, and the record is T-748d4's)
    moments: tuple[str, ...] = ()
    marks: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    judged: tuple[bool, ...] = ()
    ends: tuple[str, ...] = ()
    asked: int = 0

    def _old(self) -> tuple[str, ...]:
        """The buttons of T-748d4's rule: away at every usable lead."""
        return tuple(b for b, seen in self.taps.items() if self.leads and all(seen))

    def claim(self) -> str:
        if not self.leads and not self.moments:
            return NOT_TESTED
        if not self.away:
            return "no button takes control away"
        n = len(self.leads)
        old = self._old()
        judged = sum(self.judged)

        def said(b: str) -> str:
            if b in old or b not in self.ends:
                return f"{b} takes control away (right after a tap, at {n} of {n} moments)"
            k = sum(j and m == STAYS_AWAY for j, m in zip(self.judged, self.marks[b], strict=True))
            return (
                f"{b} ends play (after a tap control did not come back within {AWAY_WAIT} "
                f"frames, at {k} of {judged} moments)"
            )

        return "; ".join(said(b) for b in self.away)

    def to_finding(self) -> Finding:
        def said(seen: tuple[bool, ...]) -> str:
            return ", ".join("away" if s else "in control" for s in seen) or "not tried"

        # control was asked once at the start of play, at least once for a lead, and after
        # every tap (each at a usable lead)
        asked = 1 + max(1, len(self.leads)) + sum(len(seen) for seen in self.taps.values())
        summary = (
            f"from the start of play, at each lead of frames of nothing after which doing "
            f"nothing for {self.tap} frames more keeps control, each button held {self.tap} "
            f"frames and let go, control asked at once (least alive {self.alive_least}); "
            f"usable leads: {', '.join(map(str, self.leads)) or 'none'}; "
            + "; ".join(f"{b} {said(seen)}" for b, seen in self.taps.items())
        )
        details: dict[str, object] = {
            "leads": self.leads,
            "tap": self.tap,
            "alive_least": self.alive_least,
            "taps": {b: tuple(seen) for b, seen in self.taps.items()},
            "away": self.away,
        }
        if self.asked:  # the test at moments was played (T-752a)
            # control was asked at each of these moments as well: counted as it was played
            asked += self.asked
            judged = ", ".join(n for n, j in zip(self.moments, self.judged, strict=True) if j)
            summary += (
                f". Then at the moments at which doing nothing for {self.tap} frames keeps "
                f"control, each lead's and ones reached by play "
                f"({', '.join(self.moments) or 'none'}"
                f"; judged, doing nothing having control again from {AWAY_LATE} frames on: "
                f"{judged or 'none'}), each button held {self.tap} frames and let go, control "
                f"asked at once and, when away, every {AWAY_CHECK} frames to {AWAY_WAIT}: "
                + "; ".join(f"{b} {', '.join(m) or 'not tried'}" for b, m in self.marks.items())
                + f"; ending play (stays away at 2 or more judged moments and more than half): "
                f"{', '.join(self.ends) or 'none'}"
            )
            details |= {
                "moments": self.moments,
                "marks": {b: tuple(m) for b, m in self.marks.items()},
                "judged": self.judged,
                "ends": self.ends,
            }
        evidence = Evidence(EvidenceKind.EXPERIMENT, summary, trials=asked, details=details)
        return Finding(AWAY_BUTTONS, self.claim(), Confidence.CONFIRMED, (evidence,))


def _leads(value: object) -> tuple[int, ...]:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence) or not value:
        raise InvalidValueError(f"leads must be a non-empty sequence, got {value!r}")
    for lead in value:
        if isinstance(lead, bool) or not isinstance(lead, int) or lead < 0:
            raise InvalidValueError(f"each lead must be a whole number of 0 or more, got {lead!r}")
    return tuple(value)


def _count(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise InvalidValueError(f"{name} must be a whole number of 0 or more, got {value!r}")
    return value


def find_away_buttons(
    adapter: EmulatorAdapter,
    opposed: Opposed,
    *,
    leads: Sequence[int] = TAP_LEADS,
    tap: int = TAP_FRAMES,
    moments: int = AWAY_MOMENTS,
    seed: int = 0,
    progress: Callable[[str], object] | None = None,
) -> AwayButtons | None:
    """Find the buttons whose tap takes control away, from the current moment (the start of
    play; T-748d4), and those after whose tap control does not come back (T-752a). None,
    nothing played, when ``control`` has no usable sign.

    ``control`` is asked once; its ``alive_least_of`` is the least alive of every later ask.
    The game's state is saved. A lead is usable when, from that state, nothing held for
    ``lead + tap`` frames, the game is in control. At each usable lead each button (in the
    emulator's order) is tapped: the state loaded, nothing held for ``lead`` frames, the button
    held ``tap`` frames, no button held, control asked at once; away or not (None counts as
    away). A button takes control away when it is away at every usable lead, and one or more
    is usable.

    With ``moments`` above 0 (0: only the above), the test goes on at moments: each usable
    lead's (the state loaded, nothing held ``lead`` frames), named "lead N", then up to
    ``moments`` reached by play, named "play K": from the last moment (the start at first), the
    state loaded, ``AWAY_STEP // AWAY_MOVE`` moves, each ``random.Random(seed)``'s choice of
    nothing or a button held ``AWAY_MOVE`` frames, then no button and control asked: in control,
    a save state there is the next moment; else the step again from the same moment, up to
    ``AWAY_TRIES`` times, then the chain again from the start (a restart), up to
    ``AWAY_RESTARTS``. ``progress``, when given, is told "moment K of N" before each moment's
    test. At each moment: the state loaded, nothing held ``tap`` frames, control asked; not in
    control: the moment is not usable. Else it is judged when, nothing held on, control is in
    hand at a check every ``AWAY_CHECK`` frames from ``AWAY_LATE`` to ``AWAY_WAIT`` frames
    on; and each button is tapped from it, control asked at once (``IN_CONTROL``), else every
    ``AWAY_CHECK`` frames to ``AWAY_WAIT``, nothing held: in hand at one, ``BACK``; at none,
    ``STAYS_AWAY``. A button ends play when it stays away at 2 or more judged moments and at
    more than half of them. ``away`` is the buttons of either rule, in the emulator's order.

    At the end the game is put back at the state, every state let go, no button held; on an
    error too, and the error raised. Nothing is written."""
    chosen = _leads(leads)
    _whole(tap, "tap")
    _count(moments, "moments")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise InvalidValueError(f"seed must be a whole number, got {seed!r}")
    if progress is not None and not callable(progress):
        raise InvalidValueError(f"progress must be a function or None, got {progress!r}")
    for needed in (
        Capability.INPUT,
        Capability.FRAME_ADVANCE,
        Capability.READ_MEMORY,
        Capability.SAVE_STATES,
    ):
        adapter.capabilities.require(needed)
    first = control(adapter, opposed)
    if first is None:
        return None
    least = alive_least_of(first)
    buttons = adapter.capabilities.buttons
    start = adapter.save_state()

    def held_after(lead: int, button: Button | None) -> bool:
        adapter.load_state(start)
        adapter.set_buttons(())
        if button is None:
            adapter.advance_frames(lead + tap)
        else:
            if lead:
                adapter.advance_frames(lead)
            adapter.set_buttons((button,))
            adapter.advance_frames(tap)
            adapter.set_buttons(())
        seen = control(adapter, opposed, alive_least=least)
        return seen is not None and seen.held

    at = _Moments(adapter, opposed, least, tap, start)
    try:
        usable = tuple(lead for lead in chosen if held_after(lead, None))
        taps = {b.name: tuple(not held_after(lead, b) for lead in usable) for b in buttons}
        if moments:
            at.test(at.chain(usable, moments, seed), progress)
    except BaseException:
        with contextlib.suppress(GoblinError):
            adapter.set_buttons(())
            adapter.load_state(start)
            adapter.release_state(start)
        for state in list(at.made):
            with contextlib.suppress(GoblinError):
                at.let_go(state)
        raise
    adapter.load_state(start)
    adapter.release_state(start)
    adapter.set_buttons(())
    old = {b.name for b in buttons if usable and all(taps[b.name])}
    ends = at.ends()
    away = tuple(b.name for b in buttons if b.name in old or b.name in ends)
    if not moments:
        return AwayButtons(usable, tap, least, taps, away)
    return AwayButtons(
        usable,
        tap,
        least,
        taps,
        away,
        tuple(at.names),
        {b: tuple(m) for b, m in at.marks.items()},
        tuple(at.judged),
        ends,
        at.asked,
    )


class _Moments:
    """The test at moments of ``find_away_buttons`` (T-752a): the moments' states it made and
    has not let go yet, the asks of control, and what it found at each usable moment."""

    def __init__(
        self,
        adapter: EmulatorAdapter,
        opposed: Opposed,
        least: int,
        tap: int,
        start: StateHandle,
    ) -> None:
        self.adapter, self.opposed, self.least, self.tap, self.start = (
            adapter,
            opposed,
            least,
            tap,
            start,
        )
        self.buttons = adapter.capabilities.buttons
        self.made: list[StateHandle] = []
        self.asked = 0
        self.names: list[str] = []
        self.judged: list[bool] = []
        self.marks: dict[str, list[str]] = {b.name: [] for b in self.buttons}

    def held(self) -> bool:
        """Control asked (the first ask's least alive); None counts as not in control."""
        self.asked += 1
        seen = control(self.adapter, self.opposed, alive_least=self.least)
        return seen is not None and seen.held

    def back_within(self, late: int) -> bool:
        """Nothing held on from here: control in hand at a check every ``AWAY_CHECK`` frames to
        ``AWAY_WAIT`` (asked only from ``late`` frames on); no further once it is."""
        for done in range(AWAY_CHECK, AWAY_WAIT + 1, AWAY_CHECK):
            self.adapter.advance_frames(AWAY_CHECK)
            if done >= late and self.held():
                return True
        return False

    def saved(self) -> StateHandle:
        state = self.adapter.save_state()
        self.made.append(state)
        return state

    def let_go(self, state: StateHandle) -> None:
        self.made.remove(state)  # the adapter forgets it even when the emulator fails to
        self.adapter.release_state(state)

    def chain(
        self, usable: tuple[int, ...], moments: int, seed: int
    ) -> list[tuple[str, StateHandle]]:
        """Each usable lead's moment, then up to ``moments`` reached by play."""
        adapter = self.adapter
        found: list[tuple[str, StateHandle]] = []
        for lead in usable:
            adapter.load_state(self.start)
            adapter.set_buttons(())
            if lead:
                adapter.advance_frames(lead)
            found.append((f"lead {lead}", self.saved()))
        rng = random.Random(seed)
        last, played, restarts = self.start, 0, 0
        while played < moments and restarts < AWAY_RESTARTS:
            for _ in range(AWAY_TRIES):
                adapter.load_state(last)
                for _ in range(AWAY_STEP // AWAY_MOVE):
                    choice = rng.choice([None, *self.buttons])
                    adapter.set_buttons(() if choice is None else (choice,))
                    adapter.advance_frames(AWAY_MOVE)
                adapter.set_buttons(())
                if self.held():
                    played += 1
                    last = self.saved()
                    found.append((f"play {played}", last))
                    break
            else:
                last, restarts = self.start, restarts + 1
        return found

    def marks_at(self, state: StateHandle) -> tuple[bool, dict[str, str]] | None:
        """Whether the moment is judged and each button's mark there; None: not usable."""
        adapter, tap = self.adapter, self.tap
        adapter.load_state(state)
        adapter.set_buttons(())
        adapter.advance_frames(tap)
        if not self.held():
            return None
        judged = self.back_within(AWAY_LATE)
        row: dict[str, str] = {}
        for b in self.buttons:
            adapter.load_state(state)
            adapter.set_buttons((b,))
            adapter.advance_frames(tap)
            adapter.set_buttons(())
            if self.held():
                row[b.name] = IN_CONTROL
            else:
                row[b.name] = BACK if self.back_within(0) else STAYS_AWAY
        return judged, row

    def test(
        self, found: list[tuple[str, StateHandle]], progress: Callable[[str], object] | None
    ) -> None:
        """The taps at each moment, each moment's state let go once tested."""
        for k, (name, state) in enumerate(found, 1):
            if progress is not None:
                progress(f"moment {k} of {len(found)}")
            seen = self.marks_at(state)
            self.let_go(state)
            if seen is None:
                continue
            self.names.append(name)
            self.judged.append(seen[0])
            for b in self.buttons:
                self.marks[b.name].append(seen[1][b.name])

    def ends(self) -> tuple[str, ...]:
        """The buttons that stay away at 2 or more judged moments and at more than half."""
        count = sum(self.judged)
        out = []
        for b in self.buttons:
            k = sum(
                j and m == STAYS_AWAY for j, m in zip(self.judged, self.marks[b.name], strict=True)
            )
            if k >= 2 and 2 * k > count:
                out.append(b.name)
        return tuple(out)


def _named(finding: Finding | None, key: str) -> frozenset[str]:
    """The buttons a confirmed, not imported finding's supporting evidence lists under ``key``;
    none when it is missing, imported, not confirmed or damaged."""
    if finding is None or finding.imported or finding.confidence is not Confidence.CONFIRMED:
        return frozenset()
    for evidence in finding.evidence:
        named = evidence.details.get(key) if evidence.supports else None
        if isinstance(named, tuple) and all(isinstance(s, str) for s in named):
            return frozenset(named)
    return frozenset()


def stop_buttons(notebook: Notebook) -> frozenset[str]:
    """The buttons the lab itself confirmed stop the game, and those it confirmed take control
    away when tapped (T-748d4): every move leaves both out. None when it hasn't looked."""
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    return _named(notebook.get(STOP_BUTTONS), "stops") | _named(notebook.get(AWAY_BUTTONS), "away")


__all__ = [
    "AWAY_BUTTONS",
    "AWAY_CHECK",
    "AWAY_LATE",
    "AWAY_MOMENTS",
    "AWAY_MOVE",
    "AWAY_RESTARTS",
    "AWAY_STEP",
    "AWAY_TRIES",
    "AWAY_WAIT",
    "STOP_BUTTONS",
    "TAP_FRAMES",
    "TAP_LEADS",
    "AwayButtons",
    "StopButtons",
    "find_away_buttons",
    "find_stop_buttons",
    "stop_buttons",
]
