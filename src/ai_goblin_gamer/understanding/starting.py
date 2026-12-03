"""How play starts: from power-on to a moment where the buttons move the game (DESIGN.md §10).

Many games open on screens that only one button leaves, and values there sit at zero until
play sets them. The lab finds its own way in: at each moment it learns which buttons steer
the game (holding one ends somewhere different from tapping it, as a direction does in play
but a menu choice doesn't), tries each press that did something, and keeps the press after
which the most buttons steer. It stops when no press makes more buttons steer. It only
presses buttons.

A real game also has moments that take no input at all (the console starting, a fade between
screens). When no button changes anything the others don't, the lab plays nothing for a
while and looks again, and the wait becomes part of the way in. A press that leads to the
same moment as doing nothing, or as an earlier press, is not looked at twice.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
from dataclasses import dataclass

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle
from ai_goblin_gamer.core import Button, Frame, GoblinError, InvalidValueError
from ai_goblin_gamer.understanding.controls import (
    ControlEffect,
    Press,
    input_copies,
    learn_controls,
)
from ai_goblin_gamer.understanding.findings import Confidence, Evidence, EvidenceKind, Finding

LOG = logging.getLogger(__name__)

PLAY_START = "how play starts"


@dataclass(frozen=True, slots=True)
class StartPress:
    button: Button
    press: Press
    responsive_after: tuple[str, ...]  # buttons that steer the game after this press
    rested: int = 0  # more frames of nothing after its settle, until a button answered


@dataclass(frozen=True, slots=True)
class PlayStart:
    start: Frame  # where the search began
    responsive_before: tuple[str, ...]  # buttons that moved memory at the start
    presses: tuple[StartPress, ...]  # made for real, in order
    reached: Frame  # where the game was left
    frames: int  # frames each press was tried for
    settle: int  # frames of nothing after each press
    waited: int = 0  # frames of nothing at the start, until a button answered

    @property
    def responsive(self) -> tuple[str, ...]:
        return self.presses[-1].responsive_after if self.presses else self.responsive_before

    @property
    def found(self) -> bool:
        return bool(self.presses)

    def press_steps(self) -> tuple[tuple[tuple[Button, ...], ...], ...]:
        """Each press as the buttons held on each frame, pause after it included."""
        nothing: tuple[tuple[Button, ...], ...] = tuple(() for _ in range(self.waited))
        presses = tuple(
            tuple(
                tuple(step)
                for step in _press_steps(p.button, p.press, self.frames, self.settle + p.rested)
            )
            for p in self.presses
        )
        return (nothing, *presses) if self.waited else presses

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
        if self.waited:
            steps = f"{self.waited} frames of nothing, then {steps}"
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
                        int(p.get("rested", 0)),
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
                    int(details.get("waited", 0)),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise InvalidValueError(f"a damaged '{PLAY_START}' finding: {exc}") from exc
        return None

    def again(self, kept: Finding) -> Finding:
        """The finding ``kept`` from an earlier session with this session's check added: the
        way was followed again and still leads to play (``retrace_play``). A check added on an
        earlier start is replaced, so the trail doesn't grow with every start."""
        if PlayStart.from_finding(kept) != self:
            raise InvalidValueError("that finding records another way into play")
        check = Evidence(
            EvidenceKind.EXPERIMENT,
            f"followed again from frame {self.start.number} in a later session: it ends at "
            f"frame {self.reached.number} as before, and the same {len(self.responsive)} "
            f"buttons steer the game there ({', '.join(self.responsive)}), each from repeated "
            "trials against doing nothing",
            frames=(self.start, self.reached),
            trials=2,
            details={"retraced": True},
        )
        earlier = tuple(e for e in kept.evidence if not e.details.get("retraced"))
        return Finding(PLAY_START, kept.claim, kept.confidence, (*earlier, check), kept.judgements)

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
                        **({"rested": p.rested} if p.rested else {}),
                    }
                    for p in self.presses
                ],
                "responsive_before": list(self.responsive_before),
                "frames": self.frames,
                "settle": self.settle,
                **({"waited": self.waited} if self.waited else {}),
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


def _answers(effects: tuple[ControlEffect, ...]) -> bool:
    """Does any button change something here that the other buttons don't all change?"""
    return bool(_active(effects))


def _learn_once_answering(
    adapter: EmulatorAdapter, frames: int, wait: int, patience: int
) -> tuple[tuple[ControlEffect, ...], int]:
    """The controls at the first moment a button answers, and the frames of nothing played to
    get there (the game is left there). If none answers within ``patience`` frames, the
    controls where the waiting stopped."""
    waited = 0
    while True:
        effects = learn_controls(adapter, frames=frames)
        if _answers(effects) or waited + wait > patience:
            return effects, waited
        LOG.info(
            "Reaching play: no button does anything at frame %d; playing %d frames of nothing",
            adapter.current_frame().number,
            wait,
        )
        _play(adapter, [[] for _ in range(wait)])
        waited += wait


def _moment(adapter: EmulatorAdapter, aside: frozenset[tuple[str, int]]) -> str:
    """A fingerprint of the memory the game can change, apart from what changes on its own:
    two presses that end with the same one have led to the same moment."""
    digest = hashlib.sha256()
    for region in adapter.capabilities.regions:
        if not region.writable:
            continue
        data = bytearray(adapter.read_memory(region.name, 0, region.size))
        for name, address in aside:
            if name == region.name:
                data[address] = 0
        digest.update(region.name.encode())
        digest.update(data)
    return digest.hexdigest()


def retrace_play(adapter: EmulatorAdapter, way: PlayStart) -> bool:
    """Follow a way into play found before, from where the game is, and check that it still
    leads there: it ends at the frame it ended at then, and the same buttons steer the game.

    True: the game is left at that moment, as ``reach_play`` leaves it. False: the game is put
    back where it was. A way with no presses, or one found from another frame than the game is
    at, is not tried at all.
    """
    if not isinstance(way, PlayStart):
        raise InvalidValueError(f"expected a PlayStart, got {way!r}")
    if not way.found or adapter.current_frame() != way.start:
        return False
    began = adapter.save_state()
    try:
        _play(adapter, way.steps())
        if adapter.current_frame() == way.reached:
            effects = learn_controls(adapter, frames=way.frames)
            adapter.set_buttons([])  # the trials end with the last button held
            if _responsive(effects) == way.responsive:
                return True
        adapter.load_state(began)
        return False
    finally:
        adapter.release_state(began)


def reach_play(
    adapter: EmulatorAdapter,
    *,
    frames: int = 20,
    settle: int = 30,
    steps: int = 6,
    wait: int = 120,
    patience: int = 1800,
) -> PlayStart:
    """Press buttons until the most buttons steer the game; the game is left at that moment.

    A press that doesn't make more buttons respond may still lead somewhere new (another
    opening screen, whether a different button answers it or the same one), so it is followed
    too, up to ``steps`` presses; at the end the game is put at the moment where the most
    buttons responded.
    Where no button answers, ``wait`` frames of nothing are played at a time, for up to
    ``patience`` frames.
    """
    _whole(frames, "frames", 1)
    _whole(settle, "settle", 0)
    _whole(steps, "steps", 1)
    _whole(wait, "wait", 1)
    _whole(patience, "patience", 0)
    start = adapter.current_frame()
    began = adapter.save_state()
    presses: list[StartPress] = []
    moments: list[StateHandle] = []  # moments[i]: after the first i presses
    try:
        effects, waited = _learn_once_answering(adapter, frames, wait, patience)
        if not _answers(effects):  # nothing ever answered: the wait led nowhere
            adapter.load_state(began)
            waited = 0
        before = _responsive(effects)
        LOG.info(
            "Reaching play: at frame %d, after %d frames of nothing, these buttons do "
            "something: %s; these steer: %s",
            adapter.current_frame().number,
            waited,
            ", ".join(_active(effects)) or "none",
            ", ".join(before) or "none",
        )
        first_active = _active(effects)
        seen = {first_active}
        moments.append(adapter.save_state())
        best_count, best_at = len(before), 0
        for _ in range(steps):
            current = presses[-1].responsive_after if presses else before
            choice = _next_press(adapter, effects, frames, settle, current, seen, wait, patience)
            if choice is None:
                break
            effect, after_effects, after, rested = choice
            _play(adapter, _steps(effect, frames, settle + rested))
            presses.append(StartPress(effect.button, effect.press, after, rested))
            LOG.info(
                "Reaching play: pressed %s (%s), then %d frames of nothing; now at frame %d "
                "these steer: %s",
                effect.button.name,
                effect.press.value,
                settle + rested,
                adapter.current_frame().number,
                ", ".join(after) or "none",
            )
            moments.append(adapter.save_state())
            seen.add(_active(after_effects))
            effects = after_effects
            if len(after) > best_count:
                best_count, best_at = len(after), len(presses)
        tried = tuple(presses)
        if best_at < len(presses):  # the last presses led nowhere better: go back
            adapter.load_state(moments[best_at])
            presses = presses[:best_at]
        if best_count == 0:
            LOG.info(
                "Reaching play: no moment was found where a button steers the game, after %s "
                "(%s); back at frame %d, where these buttons do something: %s",
                "1 press" if len(tried) == 1 else f"{len(tried)} presses",
                ", ".join(f"{p.button.name} {p.press.value}" for p in tried) or "none",
                adapter.current_frame().number,
                ", ".join(first_active) or "none",
            )
    finally:
        for handle in (began, *moments):
            with contextlib.suppress(GoblinError):
                adapter.release_state(handle)
    return PlayStart(start, before, tuple(presses), adapter.current_frame(), frames, settle, waited)


def _next_press(
    adapter: EmulatorAdapter,
    effects: tuple[ControlEffect, ...],
    frames: int,
    settle: int,
    current: tuple[str, ...],
    seen: set[tuple[str, ...]],
    wait: int,
    patience: int,
) -> tuple[ControlEffect, tuple[ControlEffect, ...], tuple[str, ...], int] | None:
    """The press after which the most buttons steer the game, if that is more than now;
    failing that, the press that leads to the largest set of active buttons not seen yet
    (another screen, answered by other buttons); failing that, while no button steers yet, the
    press that leads somewhere of its own and changes the most there (another screen that the
    same buttons answer: a press that leaves a screen changes more than one that moves a
    choice on it). With it, the frames of nothing played after its settle until a button
    answered.

    A press that leads to the same moment as doing nothing, or as a press already looked at,
    is not looked at again."""
    more: tuple[ControlEffect, tuple[ControlEffect, ...], tuple[str, ...], int] | None = None
    new: tuple[ControlEffect, tuple[ControlEffect, ...], tuple[str, ...], int] | None = None
    rank: tuple[int, int] | None = None  # of ``new``: how many unseen buttons, how much change
    aside = frozenset(effects[0].set_aside) if effects else frozenset()
    here = adapter.save_state()
    try:
        _play(adapter, [[] for _ in range(frames + settle)])
        led = {_moment(adapter, aside)}  # where doing nothing leads
        for effect in effects:
            if not (effect.repeatable and effect.did_something):
                continue
            adapter.load_state(here)
            _play(adapter, _steps(effect, frames, settle))
            moment = _moment(adapter, aside)
            if moment in led:
                continue
            led.add(moment)
            after_effects, rested = _learn_once_answering(adapter, frames, wait, patience)
            after = _responsive(after_effects)
            active = _active(after_effects)
            LOG.info(
                "Reaching play: tried %s (%s): after %d more frames of nothing, these do "
                "something: %s; these steer: %s",
                effect.button.name,
                effect.press.value,
                rested,
                ", ".join(active) or "none",
                ", ".join(after) or "none",
            )
            if len(after) > len(current) and (more is None or len(after) > len(more[2])):
                more = (effect, after_effects, after, rested)
            unseen = active not in seen
            if not active or not (unseen or not current):
                continue  # in play, another moment with the same buttons is just play
            ranked = (len(active) if unseen else 0, len(effect.touched))
            if rank is None or ranked > rank:
                new, rank = (effect, after_effects, after, rested), ranked
    finally:
        with contextlib.suppress(GoblinError):
            adapter.load_state(here)
        with contextlib.suppress(GoblinError):
            adapter.release_state(here)
    return more if more is not None else new
