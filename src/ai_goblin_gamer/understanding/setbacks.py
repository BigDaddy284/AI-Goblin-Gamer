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

From a record, ``candidates`` (T-748d2) reads the values that behave like a count of setbacks:
a byte that fell a little (from 1 to ``SMALL_FALL``) across two or more stretches, hardly ever
changed while the lab was in control (across steps in control at most a tenth of its changes
across stretches, ``IN_CONTROL_SHARE``), and shows a staircase: of the stretches it changed
across, two in a row were small falls and the value after the first is the value before the
second. No play and no emulator: a reading of the record. Nothing about lives is assumed; a
game with no such value gives none.
"""

from __future__ import annotations

import contextlib
import logging
import random
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
import numpy.typing as npt

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle
from ai_goblin_gamer.core import Button, GoblinError, InvalidValueError
from ai_goblin_gamer.understanding.playing import alive_least_of, back_into_play, control
from ai_goblin_gamer.understanding.starting import SMALL_FALL, Opposed

LOG = logging.getLogger(__name__)

LONG_FRAMES = 60_000  # play frames of a long play
LONG_CHECK = 100  # play frames between two checks
LONG_LOST = 12  # checks away in a row before the way back is asked
MOVE_FRAMES = 8  # play frames each move is held for
KEPT_BACK = 3  # checks in control before a stretch's own that its earlier state is from
IN_CONTROL_SHARE = (1, 10)  # changes in control at most this share of changes across stretches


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


@dataclass(frozen=True)
class Candidate:
    """A value that behaves like a count of setbacks in a long play's record (T-748d2): the
    byte at ``address`` of ``region``; ``falls``, ``rises`` and ``big_falls``, the stretches it
    fell a little across, rose across and fell more than ``SMALL_FALL`` across; ``in_control``,
    the steps in control across which it changed; ``fell_at``, the indexes in the record's
    stretches of its small falls, in order; ``lowest`` and ``highest`` over all the checks."""

    region: str
    address: int
    falls: int
    rises: int
    big_falls: int
    in_control: int
    fell_at: tuple[int, ...]
    lowest: int
    highest: int


def _areas(record: PlayRecord) -> tuple[tuple[str, int], ...]:
    """The areas of the record's checks, in the first check's order; every check must have the
    same areas of the same sizes, and every stretch's checks must be in the record."""
    first = record.checks[0].memory
    areas = tuple((name, len(data)) for name, data in first.items())
    for check in record.checks:
        if tuple((name, len(data)) for name, data in check.memory.items()) != areas:
            raise InvalidValueError("every check of a record must hold the same memory areas")
    for stretch in record.stretches:
        for index in (stretch.before, stretch.after):
            if isinstance(index, bool) or not isinstance(index, int):
                raise InvalidValueError(f"a stretch's check must be a whole number: {index!r}")
            if not 0 <= index < len(record.checks):
                raise InvalidValueError(f"a stretch's check {index} is not in the record")
    return areas


def _staircase(
    befores: npt.NDArray[np.int16], afters: npt.NDArray[np.int16], small: npt.NDArray[np.bool_]
) -> npt.NDArray[np.bool_]:
    """For each byte: of the stretches it changed across, two in a row were small falls and the
    value after the first is the value before the second."""
    found = np.zeros(befores.shape[1], dtype=bool)
    last_small = np.zeros(befores.shape[1], dtype=bool)  # its last change was a small fall
    last_after = np.zeros(befores.shape[1], dtype=np.int16)  # the value after its last change
    for before, after, fell in zip(befores, afters, small, strict=True):
        changed = before != after
        found |= fell & last_small & (last_after == before)
        last_small = np.where(changed, fell, last_small)
        last_after = np.where(changed, after, last_after)
    return found


def candidates(record: PlayRecord) -> tuple[Candidate, ...]:
    """The values in a long play's record that behave like a count of setbacks (T-748d2).

    For every byte of every area in the checks' memory: ``in_control``, the steps in control
    (two checks next to each other in the record, both in control) across which it differs;
    across each stretch, its value at the ``after`` check minus its value at the ``before``
    check (a plain difference, no wrap): from -1 down to -``SMALL_FALL`` a small fall, above 0
    a rise, below -``SMALL_FALL`` a big fall. A candidate fell a little across 2 or more
    stretches, changed in control at most ``IN_CONTROL_SHARE`` of its changes across stretches,
    and shows a staircase (``_staircase``). Most falls first, then fewest changes in control,
    then the areas in the record's order, then the address. Not a ``PlayRecord``:
    ``InvalidValueError``.
    """
    if not isinstance(record, PlayRecord):
        raise InvalidValueError(f"expected a PlayRecord, got {record!r}")
    if not record.checks or not record.stretches:
        return ()
    areas = _areas(record)
    held = np.array([check.held for check in record.checks], dtype=bool)
    steps = held[:-1] & held[1:]
    before_at = np.array([s.before for s in record.stretches], dtype=np.intp)
    after_at = np.array([s.after for s in record.stretches], dtype=np.intp)
    share, whole = IN_CONTROL_SHARE
    found: list[tuple[int, Candidate]] = []
    for order, (name, size) in enumerate(areas):
        if size == 0:
            continue
        values = np.stack(
            [np.frombuffer(c.memory[name], dtype=np.uint8) for c in record.checks]
        ).astype(np.int16)
        in_control = (values[1:] != values[:-1])[steps].sum(axis=0)
        befores, afters = values[before_at], values[after_at]
        change = afters - befores
        small = (change < 0) & (change >= -SMALL_FALL)
        falls = small.sum(axis=0)
        rises = (change > 0).sum(axis=0)
        big_falls = (change < -SMALL_FALL).sum(axis=0)
        kept = (falls >= 2) & (in_control * whole <= (falls + rises + big_falls) * share)
        kept &= _staircase(befores, afters, small)
        lowest, highest = values.min(axis=0), values.max(axis=0)
        for address in np.flatnonzero(kept).tolist():
            found.append(
                (
                    order,
                    Candidate(
                        region=name,
                        address=address,
                        falls=int(falls[address]),
                        rises=int(rises[address]),
                        big_falls=int(big_falls[address]),
                        in_control=int(in_control[address]),
                        fell_at=tuple(np.flatnonzero(small[:, address]).tolist()),
                        lowest=int(lowest[address]),
                        highest=int(highest[address]),
                    ),
                )
            )
    found.sort(key=lambda item: (-item[1].falls, item[1].in_control, item[0], item[1].address))
    return tuple(candidate for _, candidate in found)
