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
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from ai_goblin_gamer.adapters import EmulatorAdapter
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

    def claim(self) -> str:
        if not self.leads:
            return NOT_TESTED
        if not self.away:
            return "no button takes control away"
        n = len(self.leads)
        return "; ".join(
            f"{b} takes control away (right after a tap, at {n} of {n} moments)" for b in self.away
        )

    def to_finding(self) -> Finding:
        def said(seen: tuple[bool, ...]) -> str:
            return ", ".join("away" if s else "in control" for s in seen) or "not tried"

        # control was asked once at the start of play, at least once for a lead, and after
        # every tap (each at a usable lead)
        asked = 1 + max(1, len(self.leads)) + sum(len(seen) for seen in self.taps.values())
        evidence = Evidence(
            EvidenceKind.EXPERIMENT,
            f"from the start of play, at each lead of frames of nothing after which doing "
            f"nothing for {self.tap} frames more keeps control, each button held {self.tap} "
            f"frames and let go, control asked at once (least alive {self.alive_least}); "
            f"usable leads: {', '.join(map(str, self.leads)) or 'none'}; "
            + "; ".join(f"{b} {said(seen)}" for b, seen in self.taps.items()),
            trials=asked,
            details={
                "leads": self.leads,
                "tap": self.tap,
                "alive_least": self.alive_least,
                "taps": {b: tuple(seen) for b, seen in self.taps.items()},
                "away": self.away,
            },
        )
        return Finding(AWAY_BUTTONS, self.claim(), Confidence.CONFIRMED, (evidence,))


def _leads(value: object) -> tuple[int, ...]:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence) or not value:
        raise InvalidValueError(f"leads must be a non-empty sequence, got {value!r}")
    for lead in value:
        if isinstance(lead, bool) or not isinstance(lead, int) or lead < 0:
            raise InvalidValueError(f"each lead must be a whole number of 0 or more, got {lead!r}")
    return tuple(value)


def find_away_buttons(
    adapter: EmulatorAdapter,
    opposed: Opposed,
    *,
    leads: Sequence[int] = TAP_LEADS,
    tap: int = TAP_FRAMES,
) -> AwayButtons | None:
    """Find the buttons whose tap takes control away, from the current moment (the start of
    play; T-748d4). None, nothing played, when ``control`` has no usable sign.

    ``control`` is asked once; its ``alive_least_of`` is the least alive of every later ask.
    The game's state is saved. A lead is usable when, from that state, nothing held for
    ``lead + tap`` frames, the game is in control. At each usable lead each button (in the
    emulator's order) is tapped: the state loaded, nothing held for ``lead`` frames, the button
    held ``tap`` frames, no button held, control asked at once; away or not (None counts as
    away). A button takes control away when it is away at every usable lead, and one or more
    is usable. At the end the game is put back at the state, the state let go, no button held;
    on an error too, and the error raised. Nothing is written."""
    chosen = _leads(leads)
    _whole(tap, "tap")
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

    try:
        usable = tuple(lead for lead in chosen if held_after(lead, None))
        taps = {b.name: tuple(not held_after(lead, b) for lead in usable) for b in buttons}
    except BaseException:
        with contextlib.suppress(GoblinError):
            adapter.set_buttons(())
            adapter.load_state(start)
            adapter.release_state(start)
        raise
    adapter.load_state(start)
    adapter.release_state(start)
    adapter.set_buttons(())
    away = tuple(b.name for b in buttons if usable and all(taps[b.name]))
    return AwayButtons(usable, tap, least, taps, away)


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
    "STOP_BUTTONS",
    "TAP_FRAMES",
    "TAP_LEADS",
    "AwayButtons",
    "StopButtons",
    "find_away_buttons",
    "find_stop_buttons",
    "stop_buttons",
]
