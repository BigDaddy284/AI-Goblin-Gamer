"""How play starts: from power-on to a moment where the buttons move the game (DESIGN.md §10).

Many games open on screens that only one button leaves, and values there sit at zero until
play sets them. The lab finds its own way in: at each moment it learns which buttons steer
the game (holding one ends somewhere different from tapping it, as a direction does in play
but a menu choice doesn't), tries each press that did something, and keeps the press after
which the most buttons steer. It stops when no press makes more buttons steer. It only
presses buttons.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.core import Button, Frame, GoblinError, InvalidValueError
from ai_goblin_gamer.understanding.controls import (
    ControlEffect,
    Press,
    input_copies,
    learn_controls,
)
from ai_goblin_gamer.understanding.findings import Confidence, Evidence, EvidenceKind, Finding

PLAY_START = "how play starts"


@dataclass(frozen=True, slots=True)
class StartPress:
    button: Button
    press: Press
    responsive_after: tuple[str, ...]  # buttons that steer the game after this press


@dataclass(frozen=True, slots=True)
class PlayStart:
    start: Frame  # where the search began
    responsive_before: tuple[str, ...]  # buttons that moved memory at the start
    presses: tuple[StartPress, ...]  # made for real, in order
    reached: Frame  # where the game was left
    frames: int  # frames each press was tried for
    settle: int  # frames of nothing after each press

    @property
    def responsive(self) -> tuple[str, ...]:
        return self.presses[-1].responsive_after if self.presses else self.responsive_before

    @property
    def found(self) -> bool:
        return bool(self.presses)

    def press_steps(self) -> tuple[tuple[tuple[Button, ...], ...], ...]:
        """Each press as the buttons held on each frame, pause after it included."""
        return tuple(
            tuple(tuple(step) for step in _press_steps(p.button, p.press, self.frames, self.settle))
            for p in self.presses
        )

    def steps(self) -> list[list[Button]]:
        """The buttons held on each frame from where the search began to the play moment."""
        return [list(step) for press in self.press_steps() for step in press]

    def describe(self) -> str:
        if not self.presses:
            if self.responsive_before:
                return (
                    f"no press made more buttons steer; {len(self.responsive_before)} already "
                    f"steer the game ({', '.join(self.responsive_before)})"
                )
            return "not found: no button press made any button steer the game"
        steps = ", then ".join(f"{p.button.name} {p.press.value}" for p in self.presses)
        return (
            f"{steps}: afterwards {len(self.responsive)} buttons steer the game "
            f"({', '.join(self.responsive)}), where {len(self.responsive_before)} did before"
        )

    @classmethod
    def from_finding(cls, finding: Finding) -> PlayStart | None:
        """The way in that a "how play starts" finding records, or None if it records none."""
        if not isinstance(finding, Finding) or finding.subject != PLAY_START:
            raise InvalidValueError(f"expected the '{PLAY_START}' finding, got {finding!r}")
        for evidence in finding.evidence:
            details = evidence.details
            if not evidence.supports or "presses" not in details or len(evidence.frames) != 2:
                continue
            try:
                presses = tuple(
                    StartPress(
                        Button(str(p["button"])),
                        Press(p["press"]),
                        tuple(str(b) for b in p["responsive_after"]),
                    )
                    for p in details["presses"]
                )
                start, reached = evidence.frames
                return cls(
                    start,
                    tuple(str(b) for b in details["responsive_before"]),
                    presses,
                    reached,
                    int(details["frames"]),
                    int(details["settle"]),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise InvalidValueError(f"a damaged '{PLAY_START}' finding: {exc}") from exc
        return None

    def to_finding(self) -> Finding:
        evidence = Evidence(
            EvidenceKind.EXPERIMENT,
            f"from frame {self.start.number}, tried every press that did something, each "
            f"followed by {self.settle} frames of nothing, and counted the buttons that steer "
            "the game afterwards: holding one ends somewhere different from tapping it (each "
            "from repeated trials against doing nothing)",
            frames=(self.start, self.reached),
            trials=2,
            supports=True,
            details={
                "presses": [
                    {
                        "button": p.button.name,
                        "press": p.press.value,
                        "responsive_after": list(p.responsive_after),
                    }
                    for p in self.presses
                ],
                "responsive_before": list(self.responsive_before),
                "frames": self.frames,
                "settle": self.settle,
            },
        )
        # Every count repeated exactly; when no way in was found that is a "not found".
        if self.presses:
            return Finding(PLAY_START, self.describe(), Confidence.CONFIRMED, (evidence,))
        return Finding(PLAY_START, self.describe(), Confidence.UNKNOWN, (evidence,))


def _by_button(effects: tuple[ControlEffect, ...]) -> dict[str, dict[Press, ControlEffect]]:
    table: dict[str, dict[Press, ControlEffect]] = {}
    for effect in effects:
        if effect.repeatable:
            table.setdefault(effect.button.name, {})[effect.press] = effect
    return table


def _common(effects: tuple[ControlEffect, ...]) -> set[tuple[str, int]]:
    """Bytes every button changes (a copy of the pad, say): they say nothing about the game."""
    return set(input_copies(effects))


def _active(effects: tuple[ControlEffect, ...]) -> tuple[str, ...]:
    """Buttons that change something the other buttons don't all change."""
    common = _common(effects)
    return tuple(
        sorted(
            name
            for name, presses in _by_button(effects).items()
            if any(set(e.touched) - common for e in presses.values())
        )
    )


def _responsive(effects: tuple[ControlEffect, ...]) -> tuple[str, ...]:
    """Buttons that steer the game: holding one ends somewhere different from tapping it.

    On a menu or an opening screen a button acts once when pressed, so holding it does no
    more than tapping it; in play, holding a direction keeps moving. Bytes every button
    changes are left out.
    """
    common = _common(effects)

    def end(effect: ControlEffect) -> set[tuple[str, int, int]]:
        return {
            (c.region, c.address, c.after)
            for c in effect.memory
            if (c.region, c.address) not in common
        }

    steering = []
    for name, presses in _by_button(effects).items():
        tap, hold = presses.get(Press.TAP), presses.get(Press.HOLD)
        if tap is not None and hold is not None and hold.touched and end(hold) != end(tap):
            steering.append(name)
    return tuple(sorted(steering))


def _press_steps(button: Button, press: Press, frames: int, settle: int) -> list[list[Button]]:
    pressed: list[list[Button]] = [[button]] + [[] for _ in range(frames - 1)]
    if press is Press.HOLD:
        pressed = [[button] for _ in range(frames)]
    return pressed + [[] for _ in range(settle)]


def _steps(effect: ControlEffect, frames: int, settle: int) -> list[list[Button]]:
    return _press_steps(effect.button, effect.press, frames, settle)


def _play(adapter: EmulatorAdapter, steps: list[list[Button]]) -> None:
    for buttons in steps:
        adapter.set_buttons(buttons)
        adapter.advance_frames(1)
    adapter.set_buttons([])


def _whole(value: object, name: str, least: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise InvalidValueError(f"{name} must be a whole number of at least {least}")


def reach_play(
    adapter: EmulatorAdapter, *, frames: int = 20, settle: int = 30, steps: int = 3
) -> PlayStart:
    """Press buttons until the most buttons steer the game; the game is left at that moment.

    A press that doesn't make more buttons respond may still lead somewhere new (another
    opening screen, answered by a different button), so it is followed too, up to ``steps``
    presses; at the end the game is put at the moment where the most buttons responded.
    """
    _whole(frames, "frames", 1)
    _whole(settle, "settle", 0)
    _whole(steps, "steps", 1)
    start = adapter.current_frame()
    effects = learn_controls(adapter, frames=frames)
    before = _responsive(effects)
    seen = {_active(effects)}
    presses: list[StartPress] = []
    moments = [adapter.save_state()]  # moments[i]: after the first i presses
    best_count, best_at = len(before), 0
    try:
        for _ in range(steps):
            current = presses[-1].responsive_after if presses else before
            choice = _next_press(adapter, effects, frames, settle, current, seen)
            if choice is None:
                break
            effect, after_effects, after = choice
            _play(adapter, _steps(effect, frames, settle))
            presses.append(StartPress(effect.button, effect.press, after))
            moments.append(adapter.save_state())
            seen.add(_active(after_effects))
            effects = after_effects
            if len(after) > best_count:
                best_count, best_at = len(after), len(presses)
        if best_at < len(presses):  # the last presses led nowhere better: go back
            adapter.load_state(moments[best_at])
            presses = presses[:best_at]
    finally:
        for handle in moments:
            with contextlib.suppress(GoblinError):
                adapter.release_state(handle)
    return PlayStart(start, before, tuple(presses), adapter.current_frame(), frames, settle)


def _next_press(
    adapter: EmulatorAdapter,
    effects: tuple[ControlEffect, ...],
    frames: int,
    settle: int,
    current: tuple[str, ...],
    seen: set[tuple[str, ...]],
) -> tuple[ControlEffect, tuple[ControlEffect, ...], tuple[str, ...]] | None:
    """The press after which the most buttons steer the game, if that is more than now;
    failing that, the press that leads to the largest set of active buttons not seen yet
    (another screen, answered by other buttons)."""
    more: tuple[ControlEffect, tuple[ControlEffect, ...], tuple[str, ...]] | None = None
    new: (
        tuple[ControlEffect, tuple[ControlEffect, ...], tuple[str, ...], tuple[str, ...]] | None
    ) = None
    here = adapter.save_state()
    try:
        for effect in effects:
            if not (effect.repeatable and effect.did_something):
                continue
            adapter.load_state(here)
            _play(adapter, _steps(effect, frames, settle))
            after_effects = learn_controls(adapter, frames=frames)
            after = _responsive(after_effects)
            active = _active(after_effects)
            if len(after) > len(current) and (more is None or len(after) > len(more[2])):
                more = (effect, after_effects, after)
            if active and active not in seen and (new is None or len(active) > len(new[3])):
                new = (effect, after_effects, after, active)
    finally:
        with contextlib.suppress(GoblinError):
            adapter.load_state(here)
        with contextlib.suppress(GoblinError):
            adapter.release_state(here)
    if more is not None:
        return more
    return None if new is None else new[:3]
