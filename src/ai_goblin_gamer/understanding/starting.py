"""How play starts: from power-on to a moment where the buttons move the game (DESIGN.md §10).

Many games open on screens that only one button leaves, and values there sit at zero until
play sets them. The lab finds its own way in: at each moment it learns which buttons move
memory (leaving out bytes every button changes, such as a copy of the pad), tries each press
that did something, and keeps the press after which the most buttons
move memory. It stops when no press makes more buttons respond. It only presses buttons.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.core import Button, Frame, GoblinError, InvalidValueError
from ai_goblin_gamer.understanding.controls import ControlEffect, Press, learn_controls
from ai_goblin_gamer.understanding.findings import Confidence, Evidence, EvidenceKind, Finding

PLAY_START = "how play starts"


@dataclass(frozen=True, slots=True)
class StartPress:
    button: Button
    press: Press
    responsive_after: tuple[str, ...]  # buttons that move memory after this press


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

    def describe(self) -> str:
        if not self.presses:
            if self.responsive_before:
                return (
                    f"no press made more buttons respond; {len(self.responsive_before)} already "
                    f"move memory ({', '.join(self.responsive_before)})"
                )
            return "not found: no button press made any button move memory"
        steps = ", then ".join(f"{p.button.name} {p.press.value}" for p in self.presses)
        return (
            f"{steps}: afterwards {len(self.responsive)} buttons move memory "
            f"({', '.join(self.responsive)}), where {len(self.responsive_before)} did before"
        )

    def to_finding(self) -> Finding:
        evidence = Evidence(
            EvidenceKind.EXPERIMENT,
            f"from frame {self.start.number}, tried every press that did something, each "
            f"followed by {self.settle} frames of nothing, and counted the buttons that move "
            "memory afterwards (each count from repeated trials against doing nothing)",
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


def _responsive(effects: tuple[ControlEffect, ...]) -> tuple[str, ...]:
    """Buttons that move the game. Many games keep a copy of the pad in memory, which every
    button changes wherever the game is; bytes that every button changes are left out, so a
    button counts only if it changes something the others don't all change."""
    kept = [e for e in effects if e.repeatable]
    by_button: dict[str, set[tuple[str, int]]] = {}
    for effect in kept:
        by_button.setdefault(effect.button.name, set()).update(effect.touched)
    common: set[tuple[str, int]] = set()
    if len(by_button) >= 2:
        common = set.intersection(*by_button.values())
    return tuple(sorted(name for name, touched in by_button.items() if touched - common))


def _steps(effect: ControlEffect, frames: int, settle: int) -> list[list[Button]]:
    pressed = [[effect.button]] + [[]] * (frames - 1)
    if effect.press is Press.HOLD:
        pressed = [[effect.button]] * frames
    return pressed + [[]] * settle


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
    """Press buttons until the most buttons move memory; the game is left at that moment.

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
    seen = {before}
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
            seen.add(after)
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
    """The press after which the most buttons move memory, if that is more than now; failing
    that, the press that leads to the largest set of responsive buttons not seen yet."""
    more = None
    new = None
    here = adapter.save_state()
    try:
        for effect in effects:
            if not (effect.repeatable and effect.did_something):
                continue
            adapter.load_state(here)
            _play(adapter, _steps(effect, frames, settle))
            after_effects = learn_controls(adapter, frames=frames)
            after = _responsive(after_effects)
            if len(after) > len(current) and (more is None or len(after) > len(more[2])):
                more = (effect, after_effects, after)
            if after and after not in seen and (new is None or len(after) > len(new[2])):
                new = (effect, after_effects, after)
    finally:
        with contextlib.suppress(GoblinError):
            adapter.load_state(here)
        with contextlib.suppress(GoblinError):
            adapter.release_state(here)
    return more if more is not None else new
