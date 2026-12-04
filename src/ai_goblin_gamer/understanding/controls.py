"""Controls: what each button does from a given moment, found by experiment (DESIGN.md §3.2).

From one save state the lab plays: nothing, a tap of each button, and each button held. Every
variation is repeated, and each is compared with doing nothing. What differed between the
replays of doing nothing changed on its own (bytes that read differently each time, a picture
not drawn the same way twice): it is set aside, and the finding says so. Only effects that
repeat exactly outside that are kept; a variation that doesn't repeat is reported as such,
never guessed at.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.core import Button, Capability, Frame, GoblinError, InvalidValueError
from ai_goblin_gamer.observation.experiments import (
    Experiment,
    Noise,
    Trial,
    consistent,
    differences,
    noise,
)
from ai_goblin_gamer.observation.memory_changes import ByteChange, diff_memory
from ai_goblin_gamer.observation.screen_changes import diff_screens
from ai_goblin_gamer.understanding.candidates import Candidate
from ai_goblin_gamer.understanding.findings import Confidence, Evidence, EvidenceKind, Finding

DEFAULT_FRAMES = 30
DEFAULT_REPEATS = 2
INPUT_COPY = "input copy: "


class Press(Enum):
    TAP = "tapped"  # held for one frame, then released
    HOLD = "held"  # held for the whole trial


@dataclass(frozen=True, slots=True)
class ControlEffect:
    """What pressing one button did, compared with doing nothing from the same moment."""

    button: Button
    press: Press
    start: Frame
    state: str
    frames: int
    repeats: int
    repeatable: bool
    memory: tuple[ByteChange, ...]  # at the end; before = doing nothing, after = pressed
    touched: tuple[tuple[str, int], ...]  # (region, address) that differed at any frame
    screen_fraction: float  # how much of the final screen differs from doing nothing
    first_difference: int | None  # frames until memory first differed, None if never
    set_aside: tuple[tuple[str, int], ...] = ()  # (region, address) that changed on their own
    screen_set_aside: bool = False  # the picture changed on its own, so it wasn't used

    @property
    def did_something(self) -> bool:
        return self.first_difference is not None or self.screen_fraction > 0

    @property
    def subject(self) -> str:
        return f"button {self.button.name} {self.press.value}, from frame {self.start.number}"

    def claim(self) -> str:
        return self._claim() + self._set_aside_note()

    def _set_aside_note(self) -> str:
        notes = []
        if self.set_aside:
            count = len(self.set_aside)
            notes.append(
                f"{count} memory byte{'s' if count != 1 else ''} that changed on "
                f"{'their' if count != 1 else 'its'} own with nothing pressed "
                f"{'were' if count != 1 else 'was'} set aside"
            )
        if self.screen_set_aside:
            notes.append("the picture changed on its own with nothing pressed, so it was not used")
        return "" if not notes else " (" + "; ".join(notes) + ")"

    def _claim(self) -> str:
        if not self.repeatable:
            return "gave different results each time, so its effect is not known"
        if not self.did_something:
            return f"made no difference within {self.frames} frames"
        parts = []
        if self.touched:
            count = len(self.touched)
            parts.append(f"changed {count} memory byte{'s' if count != 1 else ''}")
            if not self.memory:
                parts.append("everything was back as if nothing was pressed by the end")
        if self.screen_fraction > 0:
            parts.append(f"changed {self.screen_fraction:.0%} of the final screen")
        when = (
            f", first after {self.first_difference} frame"
            f"{'s' if self.first_difference != 1 else ''}"
            if self.first_difference is not None
            else ""
        )
        return " and ".join(parts) + when

    def affected(self, candidates: Iterable[Candidate]) -> tuple[Candidate, ...]:
        """The candidate values this button moved."""
        touched = set(self.touched)
        return tuple(
            c
            for c in candidates
            if any((c.region, a) in touched for a in range(c.address, c.address + c.size))
        )

    def to_finding(self) -> Finding:
        evidence = Evidence(
            EvidenceKind.EXPERIMENT,
            f"from frame {self.start.number}, played {self.frames} frames with the button "
            f"{self.press.value} and with nothing pressed, {self.repeats} times each",
            frames=(self.start,),
            trials=self.repeats,
            state=self.state,
            supports=self.repeatable,
            details={
                "button": self.button.name,
                "press": self.press.value,
                "frames": self.frames,
                "screen_fraction": self.screen_fraction,
                "first_difference": self.first_difference,
                "touched": [[region, address] for region, address in self.touched],
                "memory": [
                    {"region": c.region, "address": c.address, "idle": c.before, "pressed": c.after}
                    for c in self.memory
                ],
                "set_aside": [[region, address] for region, address in self.set_aside],
                "screen_set_aside": self.screen_set_aside,
            },
        )
        confidence = Confidence.CONFIRMED if self.repeatable else Confidence.UNKNOWN
        return Finding(self.subject, f"it {self.claim()}", confidence, (evidence,))


def _kept(changes: Iterable[ByteChange], ignore: Noise) -> tuple[ByteChange, ...]:
    return tuple(c for c in changes if (c.region, c.address) not in ignore.addresses)


def _first_difference(idle: Trial, pressed: Trial, ignore: Noise) -> int | None:
    for index, (a, b) in enumerate(
        zip(idle.recording.records, pressed.recording.records, strict=True)
    ):
        if _kept(diff_memory(a.memory, b.memory), ignore):
            return index
    return None


def _touched(idle: Trial, pressed: Trial, ignore: Noise) -> tuple[tuple[str, int], ...]:
    found: set[tuple[str, int]] = set()
    for a, b in zip(idle.recording.records, pressed.recording.records, strict=True):
        for change in _kept(diff_memory(a.memory, b.memory), ignore):
            found.add((change.region, change.address))
    return tuple(sorted(found))


def _screen_fraction(idle: Trial, pressed: Trial, ignore: Noise) -> float:
    a, b = idle.end.screen, pressed.end.screen
    if ignore.screen or a is None or b is None or (a.width, a.height) != (b.width, b.height):
        return 0.0
    return diff_screens(a, b).fraction


def learn_controls(
    adapter: EmulatorAdapter,
    regions: Iterable[str] | None = None,
    *,
    frames: int = DEFAULT_FRAMES,
    repeats: int = DEFAULT_REPEATS,
    buttons: Iterable[Button] | None = None,
) -> tuple[ControlEffect, ...]:
    """Try every button from the current moment and report what each did.

    The game is put back where it started afterwards.
    """
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 1:
        raise InvalidValueError(f"frames must be a positive integer, got {frames!r}")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 2:
        raise InvalidValueError(f"repeats must be at least 2, got {repeats!r}")
    caps = adapter.capabilities
    caps.require(Capability.INPUT)
    chosen = caps.buttons if buttons is None else tuple(buttons)
    for button in chosen:
        if button not in caps.buttons:
            raise InvalidValueError(f"the emulator did not report a button {button!r}")
    # Only the final screen is compared, so capture it at the start and the end only.
    experiment = Experiment(adapter, regions, screen_every=frames, keep=False)
    try:
        effects = _try_buttons(experiment, chosen, frames, repeats)
    except BaseException:
        with contextlib.suppress(GoblinError):
            experiment.close()
        raise
    experiment.close()  # its start state is let go: only the game's moment is put back
    return effects


def _try_buttons(
    experiment: Experiment, chosen: tuple[Button, ...], frames: int, repeats: int
) -> tuple[ControlEffect, ...]:
    idle_trials = experiment.repeat([[]] * frames, repeats, "nothing pressed")
    idle = idle_trials[0]
    # What differed with nothing pressed changed on its own; only that is set aside.
    alone = noise(idle_trials)
    idle_repeats = consistent(idle_trials, alone)
    set_aside = tuple(sorted(alone.addresses))
    effects = []
    for button in chosen:
        for press in Press:
            steps = [[button]] + [[]] * (frames - 1) if press is Press.TAP else [[button]] * frames
            trials = experiment.repeat(steps, repeats, f"{button.name} {press.value}")
            repeatable = idle_repeats and consistent(trials, alone)
            pressed = trials[0]
            effects.append(
                ControlEffect(
                    button,
                    press,
                    idle.start.frame,
                    experiment.start.id,
                    frames,
                    repeats,
                    repeatable,
                    _kept(differences(idle, pressed), alone) if repeatable else (),
                    _touched(idle, pressed, alone) if repeatable else (),
                    _screen_fraction(idle, pressed, alone) if repeatable else 0.0,
                    _first_difference(idle, pressed, alone) if repeatable else None,
                    set_aside,
                    alone.screen,
                )
            )
    return tuple(effects)


def input_copies(effects: Iterable[ControlEffect]) -> tuple[tuple[str, int], ...]:
    """Bytes every button changed: a copy of the pad, not a game value.

    Needs at least two buttons with repeatable effects; one button's own effect can't tell a
    copy of the pad from what the button does.
    """
    touched: dict[str, set[tuple[str, int]]] = {}
    for effect in effects:
        if not isinstance(effect, ControlEffect):
            raise InvalidValueError(f"expected a ControlEffect, got {effect!r}")
        if effect.repeatable:
            touched.setdefault(effect.button.name, set()).update(effect.touched)
    if len(touched) < 2:
        return ()
    return tuple(sorted(set.intersection(*touched.values())))


@dataclass(frozen=True, slots=True)
class RegionChanges:
    """Where the buttons' changes lie in one memory area (T-706): a measurement, not a finding."""

    region: str
    shared: int  # addresses of this area that every button changed (``input_copies``)
    own: tuple[tuple[str, int], ...]  # (button, addresses only it changed of this area, not shared)
    set_aside: int  # addresses of this area that changed on their own (first effect's set_aside)


def changes_by_region(effects: Iterable[ControlEffect]) -> tuple[RegionChanges, ...]:
    """How many of the buttons' changes lie in each memory area, and how many every button shares.

    Only repeatable effects count, as in ``input_copies``. Buttons and areas are in the order first
    seen; an area no button's repeatable effect touched is left out.
    """
    chosen = tuple(effects)
    shared = set(input_copies(chosen))  # refuses anything that isn't a ControlEffect
    touched: dict[str, set[tuple[str, int]]] = {}
    regions: dict[str, None] = {}
    for effect in chosen:
        if effect.repeatable:
            touched.setdefault(effect.button.name, set()).update(effect.touched)
            for region, _ in effect.touched:
                regions.setdefault(region)
    set_aside = chosen[0].set_aside if chosen else ()
    return tuple(
        RegionChanges(
            region,
            sum(1 for r, _ in shared if r == region),
            tuple(
                (button, sum(1 for key in addresses - shared if key[0] == region))
                for button, addresses in touched.items()
            ),
            sum(1 for r, _ in set_aside if r == region),
        )
        for region in regions
    )


def input_copy_findings(effects: Iterable[ControlEffect]) -> tuple[Finding, ...]:
    """One finding per input copy, resting on the control experiments that showed it."""
    chosen = tuple(effects)
    copies = input_copies(chosen)
    if not copies:
        return ()
    buttons = sorted({e.button.name for e in chosen if e.repeatable})
    evidence = tuple(
        Evidence(
            EvidenceKind.EXPERIMENT,
            f"{e.button.name} {e.press.value} changed it, compared with doing nothing",
            frames=(e.start,),
            trials=e.repeats,
            state=e.state,
            details={"button": e.button.name, "press": e.press.value},
        )
        for e in chosen
        if e.repeatable
    )
    return tuple(
        Finding(
            f"{INPUT_COPY}{region} 0x{address:04X}",
            f"every button changes it ({', '.join(buttons)}), so it is a copy of the pad, "
            "not a game value",
            Confidence.CONFIRMED,
            evidence,
        )
        for region, address in copies
    )
