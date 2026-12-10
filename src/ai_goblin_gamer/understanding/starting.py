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

Steering alone is not play: on a title menu a held direction can keep moving a cursor too
(T-724). A moment shows play when one held button raises a byte that another held button
lowers, each against doing nothing from the same moment, as a character's position moves.
When the moment the search would end at doesn't show that, the lab goes on looking, within a
bound: from each moment it reached, each press followed by a longer wait (a game may take a
while to leave its title screen), and longer waits alone. Each new moment this reaches, by a
press or by waiting, is looked from in its turn (T-748a: a game may need a press, a wait and
another press after its first screens); a moment where no button steers is waited through
first. Where the controls almost show the sign (a value one held button raises and another
lowers, but not for long), the moment is looked at again a little later, for a while: a
character may move only at some moments. It ends at the best moment it saw
(one that shows play first, then the most buttons steering, then the fewest presses) and says
whether it found the sign.

A cursor can pass that test too: a held direction moves it once, or again at a slow repeat
(T-736 Part F). So a byte counts as the sign only when, replayed frame by frame from the
moment, it keeps moving the button's way while each of its two buttons is held: at no fewer
than ``MIN_MOVES`` different frames of the hold, as a position does in play.

The hand-over (T-751a, CLAUDE.md §6): the user brings the game to the moment the lab is to
start from and hands it over; the lab never learns menus. ``hand_over`` looks for the sign of
play at that moment, and when none shows, at up to ``HAND_LOOKS`` moments ``NEAR_STEP``
frames of nothing apart (a life just lost, say). It presses nothing to get anywhere: its
``PlayStart`` has no presses and is marked ``handed_over``.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
from collections.abc import Iterable
from dataclasses import dataclass, replace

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
EXTRA_FRAMES = 30_000  # the most frames the further search plays to reach moments (T-724)
LONG_SETTLE = 300  # frames of nothing after a press in the further search, and each wait alone
NEAR_STEP = 50  # frames of nothing between looks again at a near miss of the sign (T-748a)
MIN_MOVES = 4  # frames of a hold at which a byte of the sign must move the button's way (T-736)
HAND_LOOKS = 7  # moments looked at from a hand-over, NEAR_STEP frames of nothing apart (T-751a)

# (region, address, the button whose hold raises it, the button whose hold lowers it)
Opposed = tuple[tuple[str, int, str, str], ...]


@dataclass(frozen=True, slots=True)
class StartPress:
    button: Button
    press: Press
    responsive_after: tuple[str, ...]  # buttons that steer the game after this press
    # more frames of nothing after its settle: until a button answered, or the further
    # search's longer wait (T-724)
    rested: int = 0


@dataclass(frozen=True, slots=True)
class PlayStart:
    start: Frame  # where the search began
    responsive_before: tuple[str, ...]  # buttons that moved memory at the start
    presses: tuple[StartPress, ...]  # made for real, in order
    reached: Frame  # where the game was left
    frames: int  # frames each press was tried for
    settle: int  # frames of nothing after each press
    waited: int = 0  # frames of nothing at the start, until a button answered
    opposed: Opposed = ()  # at the moment the way ends: see ``opposed`` (T-724)
    # the user handed the game over at ``start``: no way in was searched for (T-751a)
    handed_over: bool = False

    @property
    def responsive(self) -> tuple[str, ...]:
        return self.presses[-1].responsive_after if self.presses else self.responsive_before

    @property
    def shows_play(self) -> bool:
        """Does the moment the way ends at show play: a held button raises a value another
        lowers?"""
        return bool(self.opposed)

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
        if self.handed_over:
            said = f"handed over by the user at frame {self.start.number}"
            if self.waited:
                said += f", then {self.waited} frames of nothing"
            return said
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
                    tuple(
                        (str(region), int(address), str(up), str(down))
                        for region, address, up, down in details.get("opposed", ())
                    ),
                    bool(details.get("handed_over", False)),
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

    def to_finding(self, *, looks: int = HAND_LOOKS, step: int = NEAR_STEP) -> Finding:
        """The "how play starts" finding. ``looks`` and ``step`` are only for a hand-over:
        the moments ``hand_over`` looked at and the frames of nothing between them (the ones
        it was called with), said in the finding and kept in its details."""
        if self.handed_over:
            return self._handed_finding(looks, step)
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
                "opposed": [list(place) for place in self.opposed],
            },
        )
        claim = self.describe()
        if self.opposed:
            _, _, up, down = self.opposed[0]
            claim += f"; there a held button raises a value another lowers ({up} up, {down} down)"
        else:
            claim += (
                "; not sure: no moment was found where one held button raises a value another "
                "lowers; the lab stopped at the moment where most buttons steer"
            )
        # Every count repeated exactly; when no way in was found that is a "not found", and
        # without the sign of play it is not sure.
        if not self.presses:
            return Finding(PLAY_START, claim, Confidence.UNKNOWN, (evidence,))
        if self.opposed:
            return Finding(PLAY_START, claim, Confidence.CONFIRMED, (evidence,))
        return Finding(PLAY_START, claim, Confidence.MEDIUM, (evidence,))

    def _handed_finding(self, looks: int, step: int) -> Finding:
        _whole(looks, "looks", 1)
        _whole(step, "step", 1)
        over = (looks - 1) * step
        evidence = Evidence(
            EvidenceKind.EXPERIMENT,
            f"at frame {self.start.number}, where the user handed the game over, and at up to "
            f"{looks} moments {step} frames of nothing apart ({over} frames), learned the "
            "controls (each button tapped and held, from repeated trials against doing "
            "nothing) and kept each value one held button raises and another lowers that keeps "
            "moving while each is held; the looking stopped at the first moment that showed one",
            frames=(self.start, self.reached),
            trials=2,
            supports=True,
            details={
                "presses": [],
                "responsive_before": list(self.responsive_before),
                "frames": self.frames,
                "settle": self.settle,
                **({"waited": self.waited} if self.waited else {}),
                "opposed": [list(place) for place in self.opposed],
                "handed_over": True,
                "looks": looks,
                "step": step,
            },
        )
        claim = self.describe()
        if self.opposed:
            _, _, up, down = self.opposed[0]
            claim += f"; there a held button raises a value another lowers ({up} up, {down} down)"
            return Finding(PLAY_START, claim, Confidence.CONFIRMED, (evidence,))
        claim += (
            f"; not sure the lab steers anything there: at {looks} moments over {over} frames "
            "no held button raises a value another lowers and keeps it moving"
        )
        return Finding(PLAY_START, claim, Confidence.UNKNOWN, (evidence,))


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


def _step(before: int, after: int) -> int:
    """A byte's change as a signed step modulo 256: from 0 to 216 is 40 down, not 216 up."""
    return (after - before + 128) % 256 - 128


SMALL_FALL = 16  # the most a value may go down between two readings and still be spent (T-746)


def small_fall(step: int) -> bool:
    """A signed step (``_step``, or the same modulo a value's size) that is a small fall: at
    least 1 and at most ``SMALL_FALL`` down (T-746). Something spent goes down by small steps;
    a jump (0 to 181 reads as 75 down; a number of four bytes falling by millions) is no fall
    of something spent."""
    return -SMALL_FALL <= step <= -1


def opposed(effects: Iterable[ControlEffect]) -> Opposed:
    """Each byte that one held button raises and another held button lowers, compared with
    doing nothing from the same moment, as a character's position moves in play (T-724).

    A byte's change is read as a signed step modulo 256, so a byte that wraps around is read
    the right way. A byte counts for a button only when that button steers that very byte:
    held, it ends at a different value of it than tapped (a position keeps moving while a
    direction is held; a menu choice moves once per press, however long it is held). Only
    effects that repeated count; bytes every button changes (a copy of the pad) and bytes that
    changed on their own are left out. Each as (region, address, raising button, lowering
    button), sorted.
    """
    effects = tuple(effects)
    common = _common(effects)  # refuses anything but control effects
    aside = {place for effect in effects for place in effect.set_aside}
    tapped = {
        (effect.button.name, change.region, change.address): change.after
        for effect in effects
        if effect.press is Press.TAP and effect.repeatable
        for change in effect.memory
    }
    up: dict[tuple[str, int], set[str]] = {}
    down: dict[tuple[str, int], set[str]] = {}
    for effect in effects:
        if effect.press is not Press.HOLD or not effect.repeatable:
            continue
        for change in effect.memory:
            place = (change.region, change.address)
            if place in common or place in aside:
                continue
            # A tap that left the byte as doing nothing does ends at the idle value.
            if tapped.get((effect.button.name, *place), change.before) == change.after:
                continue  # held, it does no more to this byte than tapped: it doesn't steer it
            step = _step(change.before, change.after)
            if step > 0:
                up.setdefault(place, set()).add(effect.button.name)
            elif step < 0:
                down.setdefault(place, set()).add(effect.button.name)
    return tuple(
        sorted(
            (region, address, raising, lowering)
            for region, address in up.keys() & down.keys()
            for raising in up[region, address]
            for lowering in down[region, address]
            if raising != lowering
        )
    )


READ_SPAN = 4096  # the most bytes one read covers when a hold watches many places (T-741)


def _spans(addresses: Iterable[int]) -> list[tuple[int, int]]:
    """Sorted addresses of one region as reads: (first address, bytes), each from its lowest to
    its highest address and none over ``READ_SPAN`` bytes."""
    spans: list[tuple[int, int]] = []
    for address in sorted(set(addresses)):
        if spans and address - spans[-1][0] < READ_SPAN:
            spans[-1] = (spans[-1][0], address - spans[-1][0] + 1)
        else:
            spans.append((address, 1))
    return spans


def _read_places(
    adapter: EmulatorAdapter, reads: list[tuple[str, int, int]], at: list[tuple[int, int]]
) -> list[int]:
    """One read for each of ``reads`` (region, first address, bytes), then the byte at each of
    ``at`` (which read, how far into it)."""
    data = [adapter.read_memory(region, first, size) for region, first, size in reads]
    return [data[read][offset] for read, offset in at]


def _hold_moves(
    adapter: EmulatorAdapter, button: Button, frames: int, places: list[tuple[str, int]]
) -> dict[tuple[str, int], tuple[int, int]]:
    """Hold ``button`` for ``frames`` frames from where the game is, reading every one of
    ``places`` each frame (one read per span of a region, ``_spans``), and count for each the
    frames at which it moved up and the frames at which it moved down (a signed step modulo
    256). The game is left where the hold ended (T-741)."""
    by_region: dict[str, list[int]] = {}
    for region, address in places:
        by_region.setdefault(region, []).append(address)
    reads = [
        (region, first, size)
        for region in sorted(by_region)
        for first, size in _spans(by_region[region])
    ]
    where = {
        (region, address): (i, address - first)
        for i, (region, first, size) in enumerate(reads)
        for address in range(first, first + size)
    }
    at = [where[place] for place in places]
    last = _read_places(adapter, reads, at)
    ups = [0] * len(places)
    downs = [0] * len(places)
    for _ in range(frames):
        adapter.set_buttons([button])
        adapter.advance_frames(1)
        now = _read_places(adapter, reads, at)
        for i, (before, after) in enumerate(zip(last, now, strict=True)):
            step = _step(before, after)
            if step > 0:
                ups[i] += 1
            elif step < 0:
                downs[i] += 1
        last = now
    adapter.set_buttons([])
    return {place: (ups[i], downs[i]) for i, place in enumerate(places)}


def moving(
    adapter: EmulatorAdapter, places: Opposed, frames: int, *, least: int | None = None
) -> Opposed:
    """Of ``places`` (``opposed``'s bytes at the moment the game is at), those that keep moving
    while held (T-736 Part F): replaying each of its two holds for ``frames`` frames from this
    moment, the byte moves the button's way (up under the raising button, down under the
    lowering one) at no fewer than ``least`` different frames of each. A position does that
    while its direction is held; a cursor that moves once per press, or at a slow repeat,
    doesn't. ``least`` None: ``MIN_MOVES``. The game is put back exactly after each hold;
    nothing is written.

    Each button is held once for all the places it raises or lowers (T-741): during its hold
    every such byte is read each frame, and its moves up and down are counted from that one
    hold. A button is held when a place first needs it, in the order of ``places``, as when
    each place was replayed alone."""
    _whole(frames, "frames", 1)
    if least is None:
        least = MIN_MOVES
    _whole(least, "least", 1)
    if not places:
        return ()
    buttons = {button.name: button for button in adapter.capabilities.buttons}
    counted: dict[str, dict[tuple[str, int], tuple[int, int]]] = {}
    kept = []
    back = adapter.save_state()
    try:
        for place in places:
            region, address, up, down = place
            enough = True
            for name, way in ((up, 1), (down, -1)):
                if name not in counted:
                    if name not in buttons:
                        raise InvalidValueError(f"the emulator did not report a button {name!r}")
                    watched = sorted({(r, a) for r, a, u, d in places if name in (u, d)})
                    counted[name] = _hold_moves(adapter, buttons[name], frames, watched)
                    adapter.load_state(back)
                ups, downs = counted[name][region, address]
                if (ups if way > 0 else downs) < least:
                    enough = False
                    break
            if enough:
                kept.append(place)
    except BaseException:
        with contextlib.suppress(GoblinError):
            adapter.set_buttons([])
            adapter.load_state(back)
        raise
    finally:
        with contextlib.suppress(GoblinError):
            adapter.release_state(back)
    return tuple(kept)


def _said(places: Opposed) -> str:
    """At most three opposed bytes, with their buttons, for a log line."""
    return ", ".join(
        f"{region} 0x{address:04X} ({up} up, {down} down)"
        for region, address, up, down in places[:3]
    ) + (f" and {len(places) - 3} more" if len(places) > 3 else "")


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
    leads there: it ends at the frame it ended at then, the same buttons steer the game, and
    the moment shows play (a held button raises a value another lowers, T-724). A kept way
    found before T-724 holds no such sign: it is followed only if the moment shows play all the
    same, and one that ended where play was not found is searched for again.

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
            if _responsive(effects) == way.responsive and moving(
                adapter, opposed(effects), way.frames
            ):
                return True
        adapter.load_state(began)
        return False
    finally:
        adapter.release_state(began)


def hand_over(
    adapter: EmulatorAdapter,
    *,
    frames: int = 20,
    looks: int = HAND_LOOKS,
    step: int = NEAR_STEP,
) -> PlayStart:
    """The sign of play at the moment the user handed the game over (T-751a).

    At the moment the game is at, and then after each further ``step`` frames of nothing, up
    to ``looks`` moments in all: the controls are learned there (``frames`` frames each try),
    and the bytes one held button raises and another lowers (``opposed``) that keep moving
    while held (``moving``) are its sign. The first moment that shows a sign is kept: the game
    is left there. When none does, the game is put back at the moment of the call and the
    ``PlayStart`` has no sign. No button is left held, every state taken is let go (on an
    error too) and nothing is written.
    """
    _whole(frames, "frames", 1)
    _whole(looks, "looks", 1)
    _whole(step, "step", 1)
    start = adapter.current_frame()
    states: list[StateHandle] = []
    try:
        handed = adapter.save_state()
        states.append(handed)
        first: tuple[str, ...] | None = None
        sign: Opposed = ()
        waited = 0
        for look in range(looks):
            here = adapter.save_state()
            states.append(here)
            effects = learn_controls(adapter, frames=frames)
            adapter.set_buttons([])
            adapter.load_state(here)
            sign = moving(adapter, opposed(effects), frames)
            adapter.load_state(here)
            states.remove(here)
            adapter.release_state(here)
            responsive = _responsive(effects)
            if first is None:
                first = responsive
            if sign:
                LOG.info(
                    "Hand-over: the sign of play at frame %d: %s",
                    adapter.current_frame().number,
                    _said(sign),
                )
                return PlayStart(
                    start,
                    responsive,
                    (),
                    adapter.current_frame(),
                    frames,
                    0,
                    waited,
                    sign,
                    True,
                )
            if look == looks - 1:
                break
            _play(adapter, [[] for _ in range(step)])
            waited += step
        adapter.load_state(handed)
        LOG.info(
            "Hand-over: no sign of play at %d moments from frame %d; the game is put back there",
            looks,
            start.number,
        )
        return PlayStart(start, first or (), (), start, frames, 0, 0, (), True)
    except BaseException:
        with contextlib.suppress(GoblinError):
            adapter.set_buttons([])
        raise
    finally:
        for state in states:
            with contextlib.suppress(GoblinError):
                adapter.release_state(state)


@dataclass(frozen=True, slots=True)
class _Reached:
    """A moment the search reached, the way to it, what it showed, and a save state of it."""

    waited: int
    before: tuple[str, ...]
    presses: tuple[StartPress, ...]
    opposed: Opposed
    state: StateHandle

    @property
    def steering(self) -> tuple[str, ...]:
        return self.presses[-1].responsive_after if self.presses else self.before

    @property
    def rank(self) -> tuple[bool, int, int]:
        """Shows play first, then the most buttons steering, then the fewest presses."""
        return bool(self.opposed), len(self.steering), -len(self.presses)


def reach_play(
    adapter: EmulatorAdapter,
    *,
    frames: int = 20,
    settle: int = 30,
    steps: int = 6,
    wait: int = 120,
    patience: int = 1800,
    extra: int = EXTRA_FRAMES,
    long_settle: int = LONG_SETTLE,
) -> PlayStart:
    """Press buttons until the game shows play, or failing that the most buttons steer it; the
    game is left at that moment.

    A press that doesn't make more buttons respond may still lead somewhere new (another
    opening screen, whether a different button answers it or the same one), so it is followed
    too, up to ``steps`` presses; at the end the game is put at the best moment seen: one that
    shows play (a held button raises a value another lowers, ``opposed``) first, then the
    most buttons steering, then the fewest presses.
    Where no button answers, ``wait`` frames of nothing are played at a time, for up to
    ``patience`` frames.

    When that moment doesn't show play, the lab looks further (T-724), from each moment it
    reached in order (the start, then after each press): each press that did something there
    followed by ``long_settle`` frames of nothing, then ``long_settle`` frames of nothing at a
    time for up to ``patience`` frames, judging each moment it hasn't seen yet, until one
    shows play or the next would take the frames played this way past ``extra``. Each moment
    judged that wasn't seen before is looked from in the same way after those (T-748a), with
    the whole way to it kept: a press is followed past ``frames + settle`` only when it leads
    somewhere doing nothing, an earlier press or a moment seen before doesn't; a moment reached
    by waiting is looked from by presses only; and one where no button steers is waited
    through at once, up to ``patience``, and the moment where a button steers is looked from
    instead. (The trials that judge a moment are not counted in ``extra``:
    they are always the same few, and the game is put back after them.)
    """
    _whole(frames, "frames", 1)
    _whole(settle, "settle", 0)
    _whole(steps, "steps", 1)
    _whole(wait, "wait", 1)
    _whole(patience, "patience", 0)
    _whole(extra, "extra", 0)
    _whole(long_settle, "long_settle", 1)
    if long_settle <= settle:
        raise InvalidValueError(
            f"long_settle must be longer than settle ({settle}), got {long_settle}"
        )
    bounds = _Bounds(frames, settle, steps, wait, patience, extra, long_settle)
    start = adapter.current_frame()
    began = adapter.save_state()
    moments: list[StateHandle] = []  # moments[i]: after the first i presses
    learned: list[tuple[ControlEffect, ...]] = []  # learned[i]: the controls at moments[i]
    made: list[StateHandle] = []  # moments the further search kept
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
        moments.append(adapter.save_state())
        learned.append(effects)
        tried = _press_on(adapter, effects, before, moments, learned, bounds)
        reached = [
            _Reached(waited, before, tried[:i], signs, moments[i])
            for i, signs in enumerate(_keep_moving(adapter, moments, learned, frames))
        ]
        best = reached[0]
        for moment in reached[1:]:
            if moment.rank > best.rank:
                best = moment
        if best.opposed:
            if best is not reached[-1]:  # the last presses led nowhere better: go back
                adapter.load_state(best.state)
        else:
            best = _look_further(
                adapter, list(zip(reached, learned, strict=True)), best, bounds, made
            )
        if not best.steering:
            LOG.info(
                "Reaching play: no moment was found where a button steers the game, after %s "
                "(%s); back at frame %d, where these buttons do something: %s",
                "1 press" if len(tried) == 1 else f"{len(tried)} presses",
                ", ".join(f"{p.button.name} {p.press.value}" for p in tried) or "none",
                adapter.current_frame().number,
                ", ".join(first_active) or "none",
            )
    finally:
        for handle in (began, *moments, *made):
            with contextlib.suppress(GoblinError):
                adapter.release_state(handle)
    return PlayStart(
        start,
        best.before,
        best.presses,
        adapter.current_frame(),
        frames,
        settle,
        best.waited,
        best.opposed,
    )


def _keep_moving(
    adapter: EmulatorAdapter,
    moments: list[StateHandle],
    learned: list[tuple[ControlEffect, ...]],
    frames: int,
) -> list[Opposed]:
    """The sign of play at each moment (``learned[i]`` the controls at ``moments[i]``): the
    bytes of ``opposed`` that keep moving while held (``moving``), replayed from that moment.
    The game is left at the last moment, as it was."""
    signs: list[Opposed] = []
    last = len(moments) - 1
    away = False  # the game is at another moment than the last
    for i, (moment, effects) in enumerate(zip(moments, learned, strict=True)):
        places = opposed(effects)
        if not places:
            signs.append(())
            continue
        if i < last or away:
            adapter.load_state(moment)
            away = i < last
        signs.append(moving(adapter, places, frames))
    if away:
        adapter.load_state(moments[last])
    return signs


@dataclass(frozen=True, slots=True)
class _Bounds:
    """The settings of the search (see ``reach_play``)."""

    frames: int
    settle: int
    steps: int
    wait: int
    patience: int
    extra: int
    long_settle: int


def _press_on(
    adapter: EmulatorAdapter,
    effects: tuple[ControlEffect, ...],
    before: tuple[str, ...],
    moments: list[StateHandle],
    learned: list[tuple[ControlEffect, ...]],
    bounds: _Bounds,
) -> tuple[StartPress, ...]:
    """Press on from the first moment, up to ``bounds.steps`` presses (see ``reach_play``):
    the presses made. The moment after each and the controls there are added to ``moments``
    and ``learned``; the game is left after the last."""
    presses: list[StartPress] = []
    seen = {_active(effects)}
    for _ in range(bounds.steps):
        current = presses[-1].responsive_after if presses else before
        choice = _next_press(
            adapter,
            effects,
            bounds.frames,
            bounds.settle,
            current,
            seen,
            bounds.wait,
            bounds.patience,
        )
        if choice is None:
            break
        effect, after_effects, after, rested = choice
        _play(adapter, _steps(effect, bounds.frames, bounds.settle + rested))
        presses.append(StartPress(effect.button, effect.press, after, rested))
        LOG.info(
            "Reaching play: pressed %s (%s), then %d frames of nothing; now at frame %d "
            "these steer: %s",
            effect.button.name,
            effect.press.value,
            bounds.settle + rested,
            adapter.current_frame().number,
            ", ".join(after) or "none",
        )
        moments.append(adapter.save_state())
        learned.append(after_effects)
        seen.add(_active(after_effects))
        effects = after_effects
    return tuple(presses)


def _look_further(
    adapter: EmulatorAdapter,
    sources: list[tuple[_Reached, tuple[ControlEffect, ...]]],
    best: _Reached,
    bounds: _Bounds,
    made: list[StateHandle],
) -> _Reached:
    """The further search (see ``reach_play``): the best moment seen, where the game is left.
    The save states it keeps are added to ``made``, for the caller to let go."""
    further = _Further(adapter, sources, best, bounds)
    try:
        further.run()
    finally:
        made.extend(further.made)
    best = further.best
    adapter.load_state(best.state)
    if not best.opposed:
        LOG.info(
            "Reaching play: no moment was found where a held button raises a value another "
            "lowers, after %d frames of looking further; back at frame %d, where these steer: %s",
            further.played,
            adapter.current_frame().number,
            ", ".join(best.steering) or "none",
        )
    return best


# A moment judged by the further search: the way to it (with a save state of it), the
# controls learned there, and its frame.
_Judged = tuple[_Reached, tuple[ControlEffect, ...], int]


class _Further:
    """The further search for a moment that shows play, from each moment reached (see
    ``reach_play``). ``queue`` holds the moments to look from, in turn: first those the first
    search reached, then each new moment judged here where a button steers (T-748a), each
    with the way to it, the controls learned there, its frame and whether it was reached by
    waiting. ``best`` is the best moment seen, by the same order; ``played`` the frames played
    to reach the moments judged; ``cut`` the presses not followed past ``frames + settle``
    (they led where doing nothing or an earlier press led, or to a moment already seen); the
    save states it makes are in ``made``, for the caller to let go."""

    def __init__(
        self,
        adapter: EmulatorAdapter,
        sources: list[tuple[_Reached, tuple[ControlEffect, ...]]],
        best: _Reached,
        bounds: _Bounds,
    ) -> None:
        self.adapter, self.sources, self.best, self.bounds = adapter, sources, best, bounds
        first = sources[0][1]
        self.aside = frozenset(first[0].set_aside) if first else frozenset()
        self.known: set[str] = set()
        self.queue: list[tuple[_Reached, tuple[ControlEffect, ...], int, bool]] = []
        self.made: list[StateHandle] = []
        self.played = 0
        self.cut = 0

    def run(self) -> None:
        adapter, bounds = self.adapter, self.bounds
        for moment, effects in self.sources:
            adapter.load_state(moment.state)
            self.known.add(_moment(adapter, self.aside))
            self.queue.append((moment, effects, adapter.current_frame().number, False))
        LOG.info(
            "Reaching play: no moment so far shows play (a held button that raises a value "
            "another lowers); looking further from %d moment%s, with %d frames of nothing after "
            "each press, for up to %d frames",
            len(self.sources),
            "" if len(self.sources) == 1 else "s",
            bounds.long_settle,
            bounds.extra,
        )
        turn = 0
        while turn < len(self.queue):  # the queue grows as new moments are judged
            source, effects, at_source, waited = self.queue[turn]
            turn += 1
            if self._from(source, effects, at_source, waited=waited):
                return

    def _from(
        self,
        source: _Reached,
        effects: tuple[ControlEffect, ...],
        at_source: int,
        *,
        waited: bool,
    ) -> bool:
        """Look from one moment: True when a moment shows play or the frames are spent. Each
        press is looked at after ``frames + settle`` first, and followed by the rest of
        ``long_settle`` only when it leads somewhere new (T-748a plan change 1a); waits alone
        only from a moment not itself reached by waiting (1b)."""
        if self._presses(source, effects, at_source):
            return True
        return not waited and self._waits(source, at_source)

    def _presses(
        self, source: _Reached, effects: tuple[ControlEffect, ...], at_source: int
    ) -> bool:
        """Each press that did something from ``source`` (see ``_from``)."""
        adapter, bounds = self.adapter, self.bounds
        short = bounds.frames + bounds.settle
        presses = [e for e in effects if e.repeatable and e.did_something]
        led: set[str] = set()  # where doing nothing and each press followed led, short
        if presses:
            if self.played + short > bounds.extra:
                return True
            adapter.load_state(source.state)
            _play(adapter, [[] for _ in range(short)])
            self.played += short
            led.add(_moment(adapter, self.aside))
        for effect in presses:
            if self.played + short > bounds.extra:
                return True
            adapter.load_state(source.state)
            _play(adapter, _steps(effect, bounds.frames, bounds.settle))
            self.played += short
            moment = _moment(adapter, self.aside)
            if moment in led or moment in self.known:
                self.cut += 1
                continue
            led.add(moment)
            rest = bounds.long_settle - bounds.settle
            if self.played + rest > bounds.extra:
                return True
            _play(adapter, [[] for _ in range(rest)])
            self.played += rest
            if self._take(self._judge(source, at_source, effect, 0), waited=False):
                return True
        return False

    def _waits(self, source: _Reached, at_source: int) -> bool:
        """Waits alone from ``source``, up to ``patience`` (see ``_from``)."""
        adapter, bounds = self.adapter, self.bounds
        adapter.load_state(source.state)
        rest = 0
        while rest + bounds.long_settle <= bounds.patience:
            if self.played + bounds.long_settle > bounds.extra:
                return True
            _play(adapter, [[] for _ in range(bounds.long_settle)])
            self.played += bounds.long_settle
            rest += bounds.long_settle
            mark = adapter.save_state()  # judging may move the game on (``_again``, ``_through``)
            try:
                if self._take(self._judge(source, at_source, None, rest), waited=True):
                    return True
                adapter.load_state(mark)  # the next wait goes on from here
            finally:
                adapter.release_state(mark)
        return False

    def _take(self, judged: _Judged | None, *, waited: bool) -> bool:
        """What follows a moment judged (None: one seen before, nothing): True when it shows
        play (the search ends) or the frames are spent. One where no button steers is waited
        through at once (T-748a plan change 1c); otherwise it is queued."""
        if judged is None:
            return False
        if judged[0].opposed:
            return True
        if not judged[0].steering:
            return self._through(judged, waited=waited)
        self._queue(judged, waited=waited)
        return False

    def _through(self, judged: _Judged, *, waited: bool) -> bool:
        """Wait from a moment where no button steers, ``long_settle`` frames at a time for up
        to ``patience``, judging each moment, until one where a button steers (queued) or one
        that shows play (the search ends); when the patience runs out, or the wait leads to a
        moment seen before, the last moment judged is queued. True when the search ends or the
        frames are spent."""
        adapter, bounds = self.adapter, self.bounds
        base, _, at_base = judged
        last = judged
        rest = 0
        while rest + bounds.long_settle <= bounds.patience:
            if self.played + bounds.long_settle > bounds.extra:
                return True
            _play(adapter, [[] for _ in range(bounds.long_settle)])
            self.played += bounds.long_settle
            rest += bounds.long_settle
            # Only a moment where no button steers is waited on from, and there nothing is
            # looked at again (``_again`` needs a held button that raises a value another
            # lowers), so the game is still where this wait left it.
            now = self._judge(base, at_base, None, rest)
            if now is None:  # seen before: waiting leads nowhere new from here
                break
            last, waited = now, True
            if now[0].opposed:
                return True
            if now[0].steering:
                break
        self._queue(last, waited=waited)
        return False

    def _queue(self, judged: _Judged, *, waited: bool) -> None:
        moment, effects, at = judged
        self.queue.append((moment, effects, at, waited))
        LOG.info("Reaching play: a new moment to look from: frame %d", at)

    def _judge(
        self, source: _Reached, at_source: int, effect: ControlEffect | None, rest: int
    ) -> _Judged | None:
        """Judge the moment the game is at, reached from ``source`` (at frame ``at_source``)
        by a press (``effect``) and its wait, or by ``rest`` frames of nothing: the way to it,
        the controls there and its frame; None for a moment already seen, which is not judged
        again. A near miss is looked at again (``_again``): the moment judged is then the one
        where the sign answered, or the last one looked at, with the waits in its way."""
        adapter, bounds = self.adapter, self.bounds
        here = _moment(adapter, self.aside)
        if here in self.known:
            return None
        self.known.add(here)
        at = adapter.current_frame().number
        effects = learn_controls(adapter, frames=bounds.frames)
        adapter.set_buttons([])  # the trials end with the last button held
        after, signs = _responsive(effects), moving(adapter, opposed(effects), bounds.frames)
        if effect is not None:
            how = (
                f"pressed {effect.button.name} ({effect.press.value}), then "
                f"{bounds.long_settle} frames of nothing"
            )
        else:
            how = f"{rest} frames of nothing"
        LOG.info(
            "Reaching play: looked further from frame %d: %s; at frame %d these steer: %s; %s",
            at_source,
            how,
            at,
            ", ".join(after) or "none",
            f"it shows play: {_said(signs)}"
            if signs
            else "no held button raises a value another lowers there",
        )
        looked = 0
        if not signs and opposed(effects):
            looked, again = self._again()
            at = adapter.current_frame().number
            if again is not None:
                effects, signs = again
                after = _responsive(effects)
        if effect is not None:
            rested = bounds.long_settle - bounds.settle + looked
            press = StartPress(effect.button, effect.press, after, rested)
            way = (source.waited, source.before, (*source.presses, press))
        elif source.presses:
            last = source.presses[-1]
            longer = replace(last, responsive_after=after, rested=last.rested + rest + looked)
            way = (source.waited, source.before, (*source.presses[:-1], longer))
        else:
            way = (source.waited + rest + looked, after, ())
        candidate = _Reached(*way, signs, adapter.save_state())
        self.made.append(candidate.state)
        if candidate.rank > self.best.rank:
            self.best = candidate
        return candidate, effects, at

    def _again(self) -> tuple[int, tuple[tuple[ControlEffect, ...], Opposed] | None]:
        """A near miss (a value one held button raises and another lowers, but not for long
        enough to pass ``moving``) looked at again (T-748a plan change 2d): ``NEAR_STEP``
        frames of nothing at a time, for up to ``patience`` frames, counted in ``extra``,
        until the sign answers. Each moment passed is a known moment. The frames waited, and
        the controls and sign where it answered (None if it didn't); the game is left at the
        last moment looked at."""
        adapter, bounds = self.adapter, self.bounds
        looked = 0
        while looked + NEAR_STEP <= bounds.patience:
            if self.played + NEAR_STEP > bounds.extra:
                break
            _play(adapter, [[] for _ in range(NEAR_STEP)])
            self.played += NEAR_STEP
            looked += NEAR_STEP
            self.known.add(_moment(adapter, self.aside))
            effects = learn_controls(adapter, frames=bounds.frames)
            adapter.set_buttons([])  # the trials end with the last button held
            signs = moving(adapter, opposed(effects), bounds.frames)
            LOG.info(
                "Reaching play: looked again %d frames later (frame %d): these steer: %s; %s",
                looked,
                adapter.current_frame().number,
                ", ".join(_responsive(effects)) or "none",
                f"it shows play: {_said(signs)}"
                if signs
                else "no held button raises a value another lowers there",
            )
            if signs:
                return looked, (effects, signs)
        return looked, None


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
