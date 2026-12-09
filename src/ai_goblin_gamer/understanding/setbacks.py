"""The long play's record: what the setback finder rests on (T-748d1).

From the moment the game is at (the caller has reached play), the lab plays on for a long
while with moves chosen at random, asks ``control`` (T-748b2) at regular checks and reads every
memory area there, gets itself back into play when control stays away (``back_into_play``,
T-748c), and hands back the record (``long_play``, a ``PlayRecord``):

- the checks: every ``LONG_CHECK`` play frames, with no button held, whether the game is in
  control and a snapshot of every memory area the emulator offers (``Check``); when control has
  been away at ``LONG_LOST`` checks in a row the way back is asked, and a second check is taken
  at the same play frame;
- the stretches without control between two checks in control (``Stretch``), each with a save
  state of the game at the last check in control before it and one from ``KEPT_BACK`` checks in
  control earlier, for the proof that is to come (T-748d3).

Every ``MOVE_FRAMES`` play frames the next move is drawn from the caller's moves with one
``random.Random(seed)`` for the whole play, and held until the next move or check. The frames
``control`` and the way back play are not play frames: ``control`` puts the game back, and the
way back's frames are its own. Nothing is written; no button is left held; every save state the
play took and the record does not hold is let go, on an error too. Nothing in the app calls it
yet; it reads no fact of any game.
"""

from __future__ import annotations

import contextlib
import logging
import random
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle
from ai_goblin_gamer.core import Button, GoblinError, InvalidValueError
from ai_goblin_gamer.understanding.playing import alive_least_of, back_into_play, control
from ai_goblin_gamer.understanding.starting import Opposed

LOG = logging.getLogger(__name__)

LONG_FRAMES = 60_000  # play frames of a long play
LONG_CHECK = 100  # play frames between two checks
LONG_LOST = 12  # checks away in a row before the way back is asked
MOVE_FRAMES = 8  # play frames each move is held for
KEPT_BACK = 3  # checks in control before a stretch's own that its earlier state is from


@dataclass(frozen=True)
class Check:
    """One check of a long play: the play frames played so far, whether the game was in control
    (``held``), and every memory area the emulator offers, read whole, in the order it lists
    them."""

    frame: int
    held: bool
    memory: Mapping[str, bytes]


@dataclass(frozen=True)
class Stretch:
    """Checks without control between two checks in control: ``before`` and ``after`` are the
    indexes in the record's checks of those two; ``pressed``, the way back had to press;
    ``waited``, the frames the way back waited (0 when it wasn't asked); ``state``, the game at
    ``before``; ``earlier``, the game at the check in control ``KEPT_BACK`` checks in control
    before that one, or the earliest still kept."""

    before: int
    after: int
    pressed: bool
    waited: int
    state: StateHandle
    earlier: StateHandle


@dataclass(frozen=True)
class PlayRecord:
    """What a long play saw: its checks and stretches, the play frames played, the least alive
    it asked of control, and whether it stopped because nothing got back into play. It holds
    its stretches' save states until ``release``."""

    checks: tuple[Check, ...]
    stretches: tuple[Stretch, ...]
    frames: int
    alive_least: int
    not_back: bool
    _released: list[bool] = field(default_factory=list, compare=False, repr=False)

    def states(self) -> tuple[StateHandle, ...]:
        """Every save state the record holds, each once."""
        return tuple(
            dict.fromkeys(s for stretch in self.stretches for s in (stretch.state, stretch.earlier))
        )

    def release(self, adapter: EmulatorAdapter) -> None:
        """Let go of every save state the record holds (once; a second call does nothing)."""
        if self._released:
            return
        self._released.append(True)
        _let_go(adapter, self.states())


def _let_go(adapter: EmulatorAdapter, states: Sequence[StateHandle]) -> None:
    """Release each state; every one is tried, and the first error is raised after."""
    failed: BaseException | None = None
    for state in states:
        try:
            adapter.release_state(state)
        except GoblinError as error:
            failed = failed or error
    if failed is not None:
        raise failed


def _moves(adapter: EmulatorAdapter, moves: object) -> tuple[tuple[Button, ...], ...]:
    if isinstance(moves, (str, bytes)) or not isinstance(moves, Sequence) or not moves:
        raise InvalidValueError(f"moves must be a non-empty sequence of button sets, got {moves!r}")
    known = adapter.capabilities.buttons
    found = []
    for move in moves:
        if isinstance(move, (str, bytes)) or not isinstance(move, Sequence):
            raise InvalidValueError(f"a move must be a sequence of buttons, got {move!r}")
        for button in move:
            if not isinstance(button, Button):
                raise InvalidValueError(f"expected a Button, got {button!r}")
            if button not in known:
                raise InvalidValueError(f"the emulator did not report a button {button.name!r}")
        found.append(tuple(move))
    return tuple(found)


def _whole(value: object, name: str, least: int | None) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or (least is not None and value < least)
    ):
        at_least = "" if least is None else f" of at least {least}"
        raise InvalidValueError(f"{name} must be a whole number{at_least}, got {value!r}")
    return value


def _read(adapter: EmulatorAdapter) -> Mapping[str, bytes]:
    return MappingProxyType(
        {r.name: adapter.read_memory(r.name, 0, r.size) for r in adapter.capabilities.regions}
    )


def long_play(
    adapter: EmulatorAdapter,
    opposed: Opposed,
    moves: Sequence[Sequence[Button]],
    *,
    frames: int = LONG_FRAMES,
    seed: int = 0,
) -> PlayRecord | None:
    """Play on from the moment the game is at with moves chosen at random, and record it
    (T-748d1).

    ``moves``: a non-empty sequence of button sets, each of buttons the emulator has;
    ``frames``: the play frames to play (a whole number, 1 or more); ``seed``: a whole number.
    First ``control`` at the moment: None (no usable sign): None, nothing played; else the
    least alive asked at every check is ``alive_least_of`` it. Then, with ``k`` the play
    frames so far, until ``k`` reaches ``frames``: at each multiple of ``MOVE_FRAMES`` the next
    move is drawn (one ``random.Random(seed)`` for the whole play); at each multiple of
    ``LONG_CHECK``, with no button held, ``control`` is asked and every area read (a ``Check``).
    In control: an open stretch is closed with it as ``after``, and the game's state is saved
    as the newest of the last ``KEPT_BACK + 1`` kept (an older one no stretch holds is let go).
    Away: a stretch is opened when none is and a check in control came before (``before`` that
    check, its state and the oldest kept); at ``LONG_LOST`` checks away in a row
    ``back_into_play`` is asked and a second check taken at the same play frame: back, the
    stretch is closed with it (``pressed`` when the way-in search pressed something, ``waited``
    the way back's) and its state kept as for any check in control; not back, ``not_back`` and
    the play stops. Then the move is held for the frames up to the next move or check (or the
    end) in one advance. A stretch still open at the end is dropped. Every state the record
    does not hold is let go; no button is left held; nothing is written. On an error every
    state taken is let go, no button held, and the error raised.
    """
    chosen = _moves(adapter, moves)
    _whole(frames, "frames", 1)
    _whole(seed, "seed", None)
    start = control(adapter, opposed)
    if start is None:
        return None
    least = alive_least_of(start)
    play = _Play(adapter, opposed, least)
    try:
        record = play.run(chosen, frames, seed)
    except BaseException:
        with contextlib.suppress(GoblinError):
            adapter.set_buttons(())
        with contextlib.suppress(GoblinError):
            _let_go(adapter, play.taken())
        raise
    LOG.info(
        "The long play: %d frames, %d checks (%d in control), %d stretches, "
        "the game wanted a press at %d",
        record.frames,
        len(record.checks),
        sum(1 for c in record.checks if c.held),
        len(record.stretches),
        sum(1 for s in record.stretches if s.pressed),
    )
    return record


class _Play:
    """One long play under way: its checks and stretches so far, the states of the last
    ``KEPT_BACK + 1`` checks in control, the stretch open (its ``before``, state and earlier
    state), the last check in control and the checks away in a row."""

    def __init__(self, adapter: EmulatorAdapter, opposed: Opposed, least: int) -> None:
        self.adapter, self.opposed, self.least = adapter, opposed, least
        self.checks: list[Check] = []
        self.stretches: list[Stretch] = []
        self.kept: deque[StateHandle] = deque()
        self.opened: tuple[int, StateHandle, StateHandle] | None = None
        self.last_held: int | None = None
        self.away = 0

    def taken(self) -> list[StateHandle]:
        """Every state the play holds, each once."""
        held = [s for stretch in self.stretches for s in (stretch.state, stretch.earlier)]
        opened = list(self.opened[1:]) if self.opened is not None else []
        return list(dict.fromkeys(held + opened + list(self.kept)))

    def _held_by_stretch(self, state: StateHandle) -> bool:
        if self.opened is not None and state in self.opened[1:]:
            return True
        return any(state in (s.state, s.earlier) for s in self.stretches)

    def _in_control(self, pressed: bool, waited: int) -> None:
        """The last check is in control: close the open stretch with it, keep its state."""
        index = len(self.checks) - 1
        if self.opened is not None:
            before, state, earlier = self.opened
            self.stretches.append(Stretch(before, index, pressed, waited, state, earlier))
            self.opened = None
        self.last_held, self.away = index, 0
        self.kept.append(self.adapter.save_state())
        if len(self.kept) > KEPT_BACK + 1:
            oldest = self.kept.popleft()
            if not self._held_by_stretch(oldest):
                self.adapter.release_state(oldest)

    def _check(self, k: int) -> bool:
        """A check at play frame ``k``; False when the play must stop (nothing got back)."""
        adapter = self.adapter
        adapter.set_buttons(())
        now = control(adapter, self.opposed, alive_least=self.least)
        self.checks.append(Check(k, now is not None and now.held, _read(adapter)))
        if self.checks[-1].held:
            self._in_control(False, 0)
            return True
        if self.opened is None and self.last_held is not None:
            self.opened = (self.last_held, self.kept[-1], self.kept[0])
        self.away += 1
        if self.away < LONG_LOST:
            return True
        way = back_into_play(adapter, self.opposed, alive_least=self.least)
        back = way is not None and way.back
        self.checks.append(Check(k, back, _read(adapter)))
        if way is None or not back:
            return False
        self._in_control(way.way is not None and bool(way.way.presses), way.waited)
        return True

    def run(self, moves: tuple[tuple[Button, ...], ...], frames: int, seed: int) -> PlayRecord:
        adapter = self.adapter
        rng = random.Random(seed)
        move: tuple[Button, ...] = ()
        not_back = False
        k = 0
        while k < frames:
            if k % MOVE_FRAMES == 0:
                move = rng.choice(moves)
            if k % LONG_CHECK == 0 and not self._check(k):
                not_back = True
                break
            adapter.set_buttons(move)
            step = min((k // MOVE_FRAMES + 1) * MOVE_FRAMES, (k // LONG_CHECK + 1) * LONG_CHECK)
            step = min(step, frames) - k
            adapter.advance_frames(step)
            k += step
        adapter.set_buttons(())
        self.opened = None  # a stretch still open at the end is dropped
        record = PlayRecord(tuple(self.checks), tuple(self.stretches), k, self.least, not_back)
        keep = set(record.states())
        _let_go(adapter, [s for s in self.kept if s not in keep])
        self.kept.clear()
        return record
