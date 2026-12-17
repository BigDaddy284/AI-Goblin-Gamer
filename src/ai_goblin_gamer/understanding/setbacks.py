"""The long play's record: what the setback finder rests on (T-748d1).

From the moment the game is at (the caller has reached play), the lab plays on for a long
while with moves chosen at random, asks ``control`` (T-748b2) at regular checks and reads the
memory areas it watches there, gets itself back into play when control stays away
(``back_into_play``, T-748c), and hands back the record (``long_play``, a ``PlayRecord``):

- the checks: every ``LONG_CHECK`` play frames, with no button held, whether the game is in
  control and a snapshot of the memory (``Check``); when control has
  been away at ``LONG_LOST`` checks in a row the way back is asked, and a second check is taken
  at the same play frame; the areas are those the lab watches (the writable ones, in the
  emulator's order; all of them when none is writable), and an area whose bytes are the same as
  at the check before is kept as the same object, so an area that doesn't change is held once
  for the whole play (T-748d4b);
- the stretches without control between two checks in control (``Stretch``), each with a save
  state of the game at the last check in control before it and one from ``KEPT_BACK`` checks in
  control earlier, for the proof that is to come (T-748d3).

From the user's starting point (T-751b, the hand-over: ``start`` given), the play never presses
its way back: when control has stayed away ``LONG_LOST`` checks it waits (``BACK_CHECK`` frames
of nothing at a time, up to ``BACK_PATIENCE``); when control does not come back the go has
ended: the memory is read once more (a check not in control, before anything else is done), the
open stretch is closed there as one that ended a go (``ended``), and the game is put back at the
starting point, where the play goes on.

Every ``MOVE_FRAMES`` play frames the next move is drawn from the caller's moves with one
``random.Random(seed)`` for the whole play, and held until the next move or check; but while
the last check was away no button is held until the next check in control (a check by the way
back counts; T-748d3), the move still drawn at every multiple of ``MOVE_FRAMES``. The frames
``control`` and the way back play are not play frames: ``control`` puts the game back, and the
way back's frames are its own. Nothing is written; no button is left held; every save state the
play took and the record does not hold is let go, on an error too. Nothing in the app calls it
yet; it reads no fact of any game.

From a record, ``candidates`` (T-748d2) reads the values that behave like a count of setbacks.
A setback is a moment the lab loses control and the game gives it back by itself; a stretch
the lab had to press its way back at is the end of a go, and what changes across it may be the
presses' doing (T-748d7). So a candidate is a byte that fell a little (from 1 to
``SMALL_FALL``) across two or more stretches that ended by itself, hardly ever changed
otherwise (its changes while the lab was in control and its rises and big falls across
stretches that ended by itself, together, at most a tenth of its small falls and its changes
across pressed stretches together, ``IN_CONTROL_SHARE``), and shows a staircase: of the
stretches it changed across, two in a row were small falls and the value after the first is
the value before the second. No play and no emulator: a reading of the record. Its cost goes
by what changes: for each area only the addresses whose byte differs at some check from the
first check's are put in a table (T-748d4b). Nothing about lives is assumed; a game with no
such value gives none.

A candidate is believed only after an experiment, ``prove`` (T-748d3), the proof by avoiding:
from the save state before a stretch it fell across, the lab finds, step by step with save
states, a way that keeps control past the end of that stretch with the value the same along
it. Each step is ``PROOF_STEP`` play frames; its tries, from the state reached so far, are
nothing, each one-button move, then ``PROOF_RANDOM`` random moves, until one keeps control with
the value the same, whose state is the next step's start. Avoided so at ``PROOF_PLACES`` of the
first ``PROOF_STRETCHES`` stretches it fell at: ``PROVED``; the value falling in control more
than ``IN_CONTROL_SHARE`` as often as it holds: ``REFUTED``; else ``NOT_SHOWN``. Nothing is
written.
"""

from __future__ import annotations

import contextlib
import enum
import logging
import random
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
import numpy.typing as npt

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle
from ai_goblin_gamer.core import Button, GoblinError, InvalidValueError
from ai_goblin_gamer.understanding.findings import Confidence, Evidence, EvidenceKind, Finding
from ai_goblin_gamer.understanding.notebook import Notebook
from ai_goblin_gamer.understanding.playing import (
    BACK_CHECK,
    BACK_PATIENCE,
    WayBack,
    _ways,
    alive_least_of,
    back_into_play,
    control,
    usable_sign,
)
from ai_goblin_gamer.understanding.starting import SMALL_FALL, Opposed, PlayStart

LOG = logging.getLogger(__name__)

LONG_FRAMES = 60_000  # play frames of a long play
LONG_CHECK = 100  # play frames between two checks
LONG_LOST = 12  # checks away in a row before the way back is asked
MOVE_FRAMES = 8  # play frames each move is held for
KEPT_BACK = 3  # checks in control before a stretch's own that its earlier state is from
IN_CONTROL_SHARE = (1, 10)  # changes in control at most this share of changes across stretches
PROOF_STRETCHES = 6  # the first stretches a candidate fell at that the proof tries
PROOF_PLACES = 2  # stretches the setback must be avoided at
PROOF_STEP = 100  # play frames of one step of the way round a setback
PROOF_RANDOM = 12  # random tries of a step, after nothing and each one-button move
LONG_TOLD = 50  # checks between two progress reports of a long play (T-748d5)
SETBACK = "the value that goes down at a setback"
FIND_ROUNDS = (60_000, 300_000)  # the play frames of the finder's rounds, in turn (T-748d5)
FIND_TRIED = 4  # the first candidates of a round the finder tries to prove


@dataclass(frozen=True)
class Check:
    """One check of a long play: the play frames played so far, whether the game was in control
    (``held``), and the memory areas the lab watches, read whole: the writable ones, in the
    order the emulator lists them, or all of them when none is writable. An area whose bytes are
    the same as at the check before is that check's very object (T-748d4b)."""

    frame: int
    held: bool
    memory: Mapping[str, bytes]


@dataclass(frozen=True)
class Stretch:
    """Checks without control between two checks in control: ``before`` and ``after`` are the
    indexes in the record's checks of those two; ``pressed``, the way back had to press;
    ``waited``, the frames the way back waited (0 when it wasn't asked); ``state``, the game at
    ``before``; ``earlier``, the game at the check in control ``KEPT_BACK`` checks in control
    before that one, or the earliest still kept; ``ended``, the go ended there (T-751b): control
    stayed away and waiting did not bring it back, ``after`` is a check not in control read
    before the game was put back at the play's start, and nothing was pressed."""

    before: int
    after: int
    pressed: bool
    waited: int
    state: StateHandle
    earlier: StateHandle
    ended: bool = False


@dataclass(frozen=True)
class PlayRecord:
    """What a long play saw: its checks and stretches, the play frames played, the least alive
    it asked of control, whether it stopped because nothing got back into play, and the ways
    back it kept at the end, the one used last first (T-748d4c). It holds its stretches' save
    states until ``release``. A play from a starting point (T-751b) marks the stretches that
    ended a go (``Stretch.ended``) and never holds the starting point itself; its ``not_back``
    says the game was not in control even at the starting point."""

    checks: tuple[Check, ...]
    stretches: tuple[Stretch, ...]
    frames: int
    alive_least: int
    not_back: bool
    ways: tuple[PlayStart, ...] = ()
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


def _watched(adapter: EmulatorAdapter) -> tuple[tuple[str, int], ...]:
    """The areas the lab watches (T-748d4b): the writable ones, in the emulator's order; all of
    them when none is writable (the rule the player's observation and step 2 already use)."""
    regions = adapter.capabilities.regions
    chosen = [r for r in regions if r.writable] or list(regions)
    return tuple((r.name, r.size) for r in chosen)


def _read(adapter: EmulatorAdapter, before: Mapping[str, bytes] | None) -> Mapping[str, bytes]:
    """Every watched area read whole; an area whose bytes are the same as at the check
    ``before`` is kept as that check's very object (the new copy dropped), so an area that
    doesn't change is held once for the whole play (T-748d4b)."""
    memory: dict[str, bytes] = {}
    for name, size in _watched(adapter):
        data = adapter.read_memory(name, 0, size)
        was = before.get(name) if before is not None else None
        memory[name] = was if was is not None and was == data else data
    return MappingProxyType(memory)


def long_play(
    adapter: EmulatorAdapter,
    opposed: Opposed,
    moves: Sequence[Sequence[Button]],
    *,
    frames: int = LONG_FRAMES,
    seed: int = 0,
    ways: Sequence[PlayStart] = (),
    progress: Callable[[int, int], object] | None = None,
    start: StateHandle | None = None,
) -> PlayRecord | None:
    """Play on from the moment the game is at with moves chosen at random, and record it
    (T-748d1).

    ``moves``: a non-empty sequence of button sets, each of buttons the emulator has;
    ``frames``: the play frames to play (a whole number, 1 or more); ``seed``: a whole number.
    First ``control`` at the moment: None (no usable sign): None, nothing played; else the
    least alive asked at every check is ``alive_least_of`` it. Then, with ``k`` the play
    frames so far, until ``k`` reaches ``frames``: at each multiple of ``MOVE_FRAMES`` the next
    move is drawn (one ``random.Random(seed)`` for the whole play); at each multiple of
    ``LONG_CHECK``, with no button held, ``control`` is asked and every watched area read (a
    ``Check``; an area unchanged since the check before is that check's very object).
    In control: an open stretch is closed with it as ``after``, and the game's state is saved
    as the newest of the last ``KEPT_BACK + 1`` kept (an older one no stretch holds is let go).
    Away: a stretch is opened when none is and a check in control came before (``before`` that
    check, its state and the oldest kept); at ``LONG_LOST`` checks away in a row
    ``back_into_play`` is asked and a second check taken at the same play frame: back, the
    stretch is closed with it (``pressed`` when the way back pressed something, followed or
    searched; ``waited`` the way back's) and its state kept as for any check in control; not
    back, ``not_back`` and the play stops. The play keeps its own list of ways back, first a copy
    of ``ways`` (each a ``PlayStart``), and hands it to every ``back_into_play``; each time one
    gets back with a way that has a press, that way is moved (followed) or put (searched) to the
    front; the record's ``ways`` is the list at the end (T-748d4c). Then the move is held for
    the frames up to the next move or check (or the end) in one advance; while the last check
    was away no button is held instead, until the next check in control (a check by the way
    back counts), and the move is drawn all the same, so the draws at each play frame are
    unchanged (T-748d3). ``progress``, when given, is told the play frames so far and the
    stretches closed so far each time the record's checks reach a multiple of ``LONG_TOLD``
    (not at the first check), and once at the end; it changes nothing of the play (T-748d5).

    ``start`` (T-751b), the user's starting point: ``ways`` must then be empty, and ``start`` a
    ``StateHandle`` (else ``InvalidValueError``, nothing played). At ``LONG_LOST`` checks away
    in a row, in place of ``back_into_play``: ``BACK_CHECK`` frames of nothing at a time, with
    ``control`` after each, while fewer than ``BACK_PATIENCE`` have been played; nothing is
    pressed. Control back: a second check at the same play frame (in control) and the stretch
    closed as for any other (``pressed`` False, ``waited`` the frames waited). Not back: the go
    has ended: a check at the same play frame, not in control, its memory read before anything
    else is done; the open stretch closed with it as ``after`` (``ended`` True, ``pressed``
    False, ``waited`` the frames waited); every kept state no stretch holds let go and the kept
    list emptied; ``start`` loaded, ``control`` asked and a further check taken at the same play
    frame: in control, its state kept as for any check in control and the play goes on with no
    stretch open; not in control, ``not_back`` and the play stops. ``start`` itself is never
    let go by the play.

    A stretch still open at the end is
    dropped. Every state the record does not hold is let go; no button is left held; nothing
    is written. On an error every state taken is let go, no button held, and the error raised.
    """
    chosen = _moves(adapter, moves)
    _whole(frames, "frames", 1)
    _whole(seed, "seed", None)
    kept = _ways(ways)
    if progress is not None and not callable(progress):
        raise InvalidValueError(f"progress must be a function or None, got {progress!r}")
    if start is not None:
        if not isinstance(start, StateHandle):
            raise InvalidValueError(f"start must be a save state or None, got {start!r}")
        if kept:
            raise InvalidValueError("a play from a starting point takes no ways back")
    first = control(adapter, opposed)
    if first is None:
        return None
    least = alive_least_of(first)
    play = _Play(adapter, opposed, least, kept, progress, start)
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
        "the game wanted a press at %d, %d ended a go",
        record.frames,
        len(record.checks),
        sum(1 for c in record.checks if c.held),
        len(record.stretches),
        sum(1 for s in record.stretches if s.pressed),
        sum(1 for s in record.stretches if s.ended),
    )
    return record


class _Play:
    """One long play under way: its checks and stretches so far, the states of the last
    ``KEPT_BACK + 1`` checks in control, the stretch open (its ``before``, state and earlier
    state), the last check in control, the checks away in a row and the ways back kept, the one
    used last first; ``start``, the starting point a go's end puts the game back at (T-751b),
    never let go here."""

    def __init__(
        self,
        adapter: EmulatorAdapter,
        opposed: Opposed,
        least: int,
        ways: tuple[PlayStart, ...] = (),
        progress: Callable[[int, int], object] | None = None,
        start: StateHandle | None = None,
    ) -> None:
        self.adapter, self.opposed, self.least = adapter, opposed, least
        self.start = start
        self.progress = progress
        self.told = 0  # the multiples of LONG_TOLD the checks have reached and been told
        self.ways: list[PlayStart] = list(ways)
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

    def _memory(self) -> Mapping[str, bytes]:
        """The watched areas now, sharing the objects of the check before where unchanged."""
        return _read(self.adapter, self.checks[-1].memory if self.checks else None)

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

    def _keep(self, way: WayBack) -> None:
        """A way back that got back with a press goes to the front of the kept ways: moved
        when it was followed (it is in the list), put when it was searched (new)."""
        if way.way is None or not way.way.presses:
            return
        if way.followed:
            for i, known in enumerate(self.ways):
                if known is way.way:
                    del self.ways[i]
                    break
        self.ways.insert(0, way.way)

    def _check(self, k: int) -> bool:
        """A check at play frame ``k``; False when the play must stop (nothing got back)."""
        adapter = self.adapter
        adapter.set_buttons(())
        now = control(adapter, self.opposed, alive_least=self.least)
        self.checks.append(Check(k, now is not None and now.held, self._memory()))
        if self.checks[-1].held:
            self._in_control(False, 0)
            return True
        if self.opened is None and self.last_held is not None:
            self.opened = (self.last_held, self.kept[-1], self.kept[0])
        self.away += 1
        if self.away < LONG_LOST:
            return True
        if self.start is not None:
            return self._wait_or_restart(k)
        way = back_into_play(adapter, self.opposed, alive_least=self.least, ways=self.ways)
        back = way is not None and way.back
        self.checks.append(Check(k, back, self._memory()))
        if way is None or not back:
            return False
        self._keep(way)
        self._in_control(way.way is not None and bool(way.way.presses), way.waited)
        return True

    def _wait_or_restart(self, k: int) -> bool:
        """From a starting point (T-751b): wait for control with nothing pressed; when it does
        not come back the go has ended: read it, close the stretch as ended, put the game back
        at the start. False when the play must stop (not in control even there)."""
        adapter, start = self.adapter, self.start
        assert start is not None
        waited = 0
        while waited < BACK_PATIENCE:
            adapter.set_buttons(())
            adapter.advance_frames(BACK_CHECK)
            waited += BACK_CHECK
            now = control(adapter, self.opposed, alive_least=self.least)
            if now is not None and now.held:
                self.checks.append(Check(k, True, self._memory()))
                self._in_control(False, waited)
                return True
        # the go's end: read before the game is put back, nothing pressed across it
        self.checks.append(Check(k, False, self._memory()))
        if self.opened is not None:
            before, state, earlier = self.opened
            index = len(self.checks) - 1
            self.stretches.append(Stretch(before, index, False, waited, state, earlier, ended=True))
            self.opened = None
        loose = [s for s in self.kept if not self._held_by_stretch(s)]
        self.kept.clear()
        _let_go(adapter, loose)
        self.last_held = None
        adapter.load_state(start)
        adapter.set_buttons(())
        now = control(adapter, self.opposed, alive_least=self.least)
        self.checks.append(Check(k, now is not None and now.held, self._memory()))
        if not self.checks[-1].held:
            return False
        self._in_control(False, 0)
        return True

    def _tell(self, k: int) -> None:
        """Tell ``progress`` the play frames and stretches so far when the checks have reached
        a new multiple of ``LONG_TOLD``."""
        reached = len(self.checks) // LONG_TOLD
        if self.progress is not None and reached > self.told:
            self.told = reached
            self.progress(k, len(self.stretches))

    def run(self, moves: tuple[tuple[Button, ...], ...], frames: int, seed: int) -> PlayRecord:
        adapter = self.adapter
        rng = random.Random(seed)
        move: tuple[Button, ...] = ()
        not_back = False
        k = 0
        while k < frames:
            if k % MOVE_FRAMES == 0:
                move = rng.choice(moves)
            if k % LONG_CHECK == 0:
                if not self._check(k):
                    not_back = True
                    break
                self._tell(k)
            adapter.set_buttons(move if self.away == 0 else ())
            step = min((k // MOVE_FRAMES + 1) * MOVE_FRAMES, (k // LONG_CHECK + 1) * LONG_CHECK)
            step = min(step, frames) - k
            adapter.advance_frames(step)
            k += step
        adapter.set_buttons(())
        self.opened = None  # a stretch still open at the end is dropped
        if self.progress is not None:
            self.progress(k, len(self.stretches))
        record = PlayRecord(
            tuple(self.checks), tuple(self.stretches), k, self.least, not_back, tuple(self.ways)
        )
        keep = set(record.states())
        _let_go(adapter, [s for s in self.kept if s not in keep])
        self.kept.clear()
        return record


@dataclass(frozen=True)
class Candidate:
    """A value that behaves like a count of setbacks in a long play's record (T-748d2): the
    byte at ``address`` of ``region``; ``falls``, the stretches that ended by itself it fell a
    little across (T-748d7); ``rises`` and ``big_falls``, the stretches of any kind it rose
    across and fell more than ``SMALL_FALL`` across; ``in_control``, the steps in control
    across which it changed; ``fell_at``, the indexes in the record's stretches of its small
    falls, in order (never a stretch the lab pressed its way back at); ``lowest`` and
    ``highest`` over all the checks. From a starting point (T-751b) ``falls`` counts the small
    falls across stretches that ended a go too, ``ended_falls`` those alone, and ``fell_at``
    holds only the falls across stretches control came back from (the only ones the proof
    tries). ``fell_from`` (T-751d): the highest value it had at the check before a small fall
    across a stretch control came back from by itself (neither pressed nor ended); 0 when it
    had none. ``fell_in_control`` (T-754a): the steps in control across which it fell by 1 to
    ``SMALL_FALL`` (a setback that came without the lab seeing control lost); they are counted in
    ``in_control`` too."""

    region: str
    address: int
    falls: int
    rises: int
    big_falls: int
    in_control: int
    fell_at: tuple[int, ...]
    lowest: int
    highest: int
    ended_falls: int = 0
    fell_from: int = 0
    fell_in_control: int = 0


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
    befores: npt.NDArray[np.int16],
    afters: npt.NDArray[np.int16],
    small: npt.NDArray[np.bool_],
    ended: Sequence[bool] | None = None,
) -> npt.NDArray[np.bool_]:
    """For each byte: of the stretches it changed across, two in a row were small falls and the
    value after the first is the value before the second. After a stretch that ended a go
    (``ended``, T-751b) the chain is cut for every byte: a fall in the next go does not carry on
    a fall of the go before; the ended stretch's own small fall can still complete a chain."""
    cuts = [False] * len(befores) if ended is None else list(ended)
    found = np.zeros(befores.shape[1], dtype=bool)
    last_small = np.zeros(befores.shape[1], dtype=bool)  # its last change was a small fall
    last_after = np.zeros(befores.shape[1], dtype=np.int16)  # the value after its last change
    for before, after, fell, cut in zip(befores, afters, small, cuts, strict=True):
        changed = before != after
        found |= fell & last_small & (last_after == before)
        last_small = np.where(changed, fell, last_small)
        last_after = np.where(changed, after, last_after)
        if cut:  # a new go starts: no staircase runs on from the go before
            last_small = np.zeros(befores.shape[1], dtype=bool)
    return found


def _wrapped_and_reset(
    befores: npt.NDArray[np.int16],
    afters: npt.NDArray[np.int16],
    start: npt.NDArray[np.int16],
) -> npt.NDArray[np.int16]:
    """Each byte's change from ``befores`` to ``afters`` (T-754c): ``afters`` minus ``befores``,
    except that 0 then 255 is a change of -1 (the count wrapped as its last one went), and a
    change that is not then a fall of 1 to ``SMALL_FALL`` and lands on the byte's value at the
    record's first check (``start``) is no change (the game set it again for a new go)."""
    change = np.where((befores == 0) & (afters == 255), np.int16(-1), afters - befores)
    small = (change < 0) & (change >= -SMALL_FALL)
    reset = (change != 0) & ~small & (afters == start[None, :])
    return np.where(reset, np.int16(0), change).astype(np.int16)


def _changing(record: PlayRecord, name: str, size: int) -> npt.NDArray[np.intp]:
    """The addresses of an area whose byte at some check differs from the first check's, in
    order, found check by check without a table of the whole area (T-748d4b): a check holding
    the very same object as the first, or as the check compared just before it, is passed over
    at once."""
    first_data = record.checks[0].memory[name]
    first = np.frombuffer(first_data, dtype=np.uint8)
    differs = np.zeros(size, dtype=bool)
    last: object = first_data
    for check in record.checks[1:]:
        data = check.memory[name]
        if data is first_data or data is last:
            continue
        last = data
        differs |= np.frombuffer(data, dtype=np.uint8) != first
    return np.flatnonzero(differs)


def _first_areas(first: object) -> frozenset[str]:
    if isinstance(first, (str, bytes)) or not isinstance(first, Sequence):
        raise InvalidValueError(f"first must be a sequence of area names, got {first!r}")
    for name in first:
        if not isinstance(name, str):
            raise InvalidValueError(f"an area's name must be text, got {name!r}")
    return frozenset(first)


def candidates(record: PlayRecord, first: Sequence[str] = ()) -> tuple[Candidate, ...]:
    """The values in a long play's record that behave like a count of setbacks (T-748d2).

    For every byte of every area in the checks' memory: ``in_control``, the steps in control (two
    checks next to each other in the record, both in control) across which it differs; across each
    stretch, its value at the ``after`` check minus its value at the ``before`` check (a plain
    difference, but for T-754c's wrap and setting-again below): above 0 a rise, below
    -``SMALL_FALL`` a big fall (``rises`` and ``big_falls`` count every stretch); from -1 down to
    -``SMALL_FALL`` across a stretch that ended by itself (its ``pressed`` False: the game gave
    control back with no press) a small fall (T-748d7). A stretch the lab had to press its way back
    at is the end of a go, and what changes across it may be the presses' doing: a change of any
    size there is never a small fall. A candidate fell a little across 2 or more stretches; its
    changes in control and its rises and big falls across stretches that ended by itself, together,
    are at most ``IN_CONTROL_SHARE`` of its small falls and its changes across pressed stretches
    together; and it shows a staircase (``_staircase``, given the small falls so defined, so a small
    change across a pressed stretch breaks one).

    T-754a: ``fell_in_control`` counts the steps in control across which a byte fell by 1 to
    ``SMALL_FALL`` (a setback that came without the lab seeing control lost). When there are no
    more of them than its small falls across stretches (``falls``), they are not held against it:
    the changes held against it are its other changes in control, with its rises and big falls
    across stretches as above; when there are more, every change in control is held against it
    as before. ``in_control`` still counts every change in control, and so does the order.

    T-754c: a count that wraps as its last one goes and is set again for a new go. Across a
    stretch, and between two checks both in control, a byte that is 0 at the earlier check and
    255 at the later changed by -1 (a small fall, and between two checks in control one of
    ``fell_in_control`` and of ``in_control``); and a change that is not, after that, a small
    fall and whose later value is the byte's value at the record's first check is no change at
    all: not a rise, not a big fall, not a change in control, not a change across a pressed
    stretch. ``rises``, ``big_falls``, ``in_control``, ``fell_in_control``, ``falls``,
    ``ended_falls``, ``fell_at`` and ``fell_from`` are counted after both rules, and the
    staircase is given the small falls so defined; ``lowest``, ``highest``, ``fell_from``'s value
    and the staircase's values are the plain values (a setting-again still ends a run of falls).

    A stretch that ended a go (``ended``, T-751b: control stayed away, nothing was pressed, the
    game was put back at the start after it) counts its small falls (``ended_falls`` those
    alone; ``fell_at`` never holds them); a rise or big fall across it is the game clearing its
    values as the go ends and is on neither side of the share; after it the staircase is cut.
    A record with no such stretch gives what it gave before. ``fell_from`` is the highest value
    at the ``before`` check of a small fall across a stretch control came back from (T-751d): a
    fall at a go's end, a fall across a pressed stretch and a value reached only by a rise
    don't count. Most falls first, then fewest
    changes in control, then a candidate in an area named in ``first`` before one that is not
    (T-752b: the areas the sign of play is in), then the areas in the record's order, then the
    address; ``first`` empty, or naming no area of the record: the order before T-752b. Not a
    ``PlayRecord``, or ``first`` not a sequence of area names: ``InvalidValueError``.
    """
    if not isinstance(record, PlayRecord):
        raise InvalidValueError(f"expected a PlayRecord, got {record!r}")
    preferred = _first_areas(first)
    if not record.checks or not record.stretches:
        return ()
    areas = _areas(record)
    held = np.array([check.held for check in record.checks], dtype=bool)
    steps = held[:-1] & held[1:]
    before_at = np.array([s.before for s in record.stretches], dtype=np.intp)
    after_at = np.array([s.after for s in record.stretches], dtype=np.intp)
    # a stretch ended by itself when the way back did not have to press (T-748d7)
    by_itself = np.array([not s.pressed for s in record.stretches], dtype=bool)[:, None]
    # a go ended there (T-751b): nothing pressed, the game put back at the start after it
    ended_list = [bool(s.ended) for s in record.stretches]
    ended = np.array(ended_list, dtype=bool)[:, None]
    came_back = by_itself & ~ended  # control came back by itself
    share, whole = IN_CONTROL_SHARE
    found: list[tuple[int, Candidate]] = []
    for order, (name, size) in enumerate(areas):
        if size == 0:
            continue
        addresses = _changing(record, name, size)
        if addresses.size == 0:
            continue  # a byte that never changes has no fall: no candidate
        values = np.stack(
            [np.frombuffer(c.memory[name], dtype=np.uint8)[addresses] for c in record.checks]
        ).astype(np.int16)
        start = values[0]  # each byte's value at the record's first check (T-754c)
        step_change = _wrapped_and_reset(values[:-1][steps], values[1:][steps], start)
        in_control = (step_change != 0).sum(axis=0)
        # the small falls in control (T-754a): a setback the lab did not see control lost at
        small_in = ((step_change < 0) & (step_change >= -SMALL_FALL)).sum(axis=0)
        befores, afters = values[before_at], values[after_at]
        change = _wrapped_and_reset(befores, afters, start)
        small = (change < 0) & (change >= -SMALL_FALL) & by_itself
        falls = small.sum(axis=0)
        ended_falls = (small & ended).sum(axis=0)
        back_falls = small & came_back  # the only ones the proof tries
        # the highest value before a small fall control came back from (T-751d)
        fell_from = np.where(back_falls, befores, 0).max(axis=0)
        rises = (change > 0).sum(axis=0)
        big_falls = (change < -SMALL_FALL).sum(axis=0)
        other = (((change > 0) | (change < -SMALL_FALL)) & came_back).sum(axis=0)
        new_go = ((change != 0) & ~by_itself).sum(axis=0)
        # no more small falls in control than small falls across stretches: not held against
        against = np.where(small_in <= falls, in_control - small_in, in_control) + other
        kept = (falls >= 2) & (against * whole <= (falls + new_go) * share)
        kept &= _staircase(befores, afters, small, ended_list)
        lowest, highest = values.min(axis=0), values.max(axis=0)
        for column in np.flatnonzero(kept).tolist():
            address = int(addresses[column])
            found.append(
                (
                    order,
                    Candidate(
                        region=name,
                        address=address,
                        falls=int(falls[column]),
                        rises=int(rises[column]),
                        big_falls=int(big_falls[column]),
                        in_control=int(in_control[column]),
                        fell_at=tuple(np.flatnonzero(back_falls[:, column]).tolist()),
                        lowest=int(lowest[column]),
                        highest=int(highest[column]),
                        ended_falls=int(ended_falls[column]),
                        fell_from=int(fell_from[column]),
                        fell_in_control=int(small_in[column]),
                    ),
                )
            )
    found.sort(
        key=lambda item: (
            -item[1].falls,
            item[1].in_control,
            item[1].region not in preferred,
            item[0],
            item[1].address,
        )
    )
    return tuple(candidate for _, candidate in found)


class ProofVerdict(enum.Enum):
    """What the proof by avoiding showed (T-748d3)."""

    PROVED = "proved"
    REFUTED = "refuted"
    NOT_SHOWN = "not shown"


@dataclass(frozen=True)
class Proof:
    """The proof by avoiding of one candidate (T-748d3): the verdict; ``places``, the indexes in
    the record's stretches of those avoided at, in order; the tally of its tries: ``kept_same``
    (in control, the value the same), ``kept_fell`` (in control, lower), ``kept_rose`` (in
    control, higher), ``lost`` (not in control); ``frames``, the play frames of its tries
    (``tries * PROOF_STEP``)."""

    verdict: ProofVerdict
    places: tuple[int, ...]
    tries: int
    kept_same: int
    kept_fell: int
    kept_rose: int
    lost: int
    frames: int


def _proof_inputs(record: object, candidate: object) -> tuple[PlayRecord, Candidate]:
    if not isinstance(record, PlayRecord):
        raise InvalidValueError(f"expected a PlayRecord, got {record!r}")
    if not record.checks:
        raise InvalidValueError("the record holds no check")
    if not isinstance(candidate, Candidate):
        raise InvalidValueError(f"expected a setback Candidate, got {candidate!r}")
    area = record.checks[0].memory.get(candidate.region)
    if area is None:
        raise InvalidValueError(f"the record's checks hold no area {candidate.region!r}")
    address = candidate.address
    if isinstance(address, bool) or not isinstance(address, int) or not 0 <= address < len(area):
        raise InvalidValueError(f"the address {address!r} is not inside {candidate.region!r}")
    if not isinstance(candidate.fell_at, tuple):
        raise InvalidValueError(f"fell_at must be a tuple, got {candidate.fell_at!r}")
    for index in candidate.fell_at:
        if isinstance(index, bool) or not isinstance(index, int):
            raise InvalidValueError(f"a stretch's index must be a whole number: {index!r}")
        if not 0 <= index < len(record.stretches):
            raise InvalidValueError(f"the record has no stretch {index}")
    return record, candidate


def prove(
    adapter: EmulatorAdapter,
    opposed: Opposed,
    record: PlayRecord,
    candidate: Candidate,
    moves: Sequence[Sequence[Button]],
    *,
    seed: int = 0,
) -> Proof:
    """The proof by avoiding (T-748d3): a candidate is believed only when, from the save state
    before a stretch it fell across, a way is found step by step that keeps control past the
    end of that stretch with the value the same along it, at ``PROOF_PLACES`` stretches.

    Refused before anything is played (``InvalidValueError``): ``record`` not a ``PlayRecord``
    with one check or more; ``candidate`` not a ``Candidate`` whose area is in the record's
    checks, whose address is inside it and whose ``fell_at`` are indexes of the record's
    stretches; ``moves`` as ``long_play`` checks them; ``seed`` not a whole number.

    One ``random.Random(seed)`` for the whole proof. The fixed tries: nothing, then each move of
    ``moves`` that is exactly one button, in ``moves``' order. For each of the first
    ``PROOF_STRETCHES`` of ``candidate.fell_at`` in order, two starts in turn: the stretch's
    ``state`` (its check is ``before``), then its ``earlier`` (its check the oldest of the last
    ``KEPT_BACK + 1`` checks in control at or before ``before``). A start's window is the play
    frames from its check to the stretch's ``after`` check, and ``PROOF_STEP`` more; its steps,
    the window divided by ``PROOF_STEP``. A step: tries in order (the fixed tries, then
    ``PROOF_RANDOM`` random tries) from the state reached so far (first the start). A try: that
    state loaded, the candidate's byte read, ``PROOF_STEP`` frames played with the buttons set
    at every multiple of ``MOVE_FRAMES`` (a fixed try its buttons each time, a random try
    ``rng.choice(moves)`` each time), then no button held, ``control`` asked with the record's
    ``alive_least``, and the byte read again. Not in control (None too): ``lost``; in control
    and lower: ``kept_fell``; higher: ``kept_rose``; the same: ``kept_same``, the game's state
    saved as the state reached and the step done. A step no try did: the start is not avoided;
    the next start. Every step done: the stretch is avoided, its index joins ``places`` and its
    second start is not tried. The proof stops at ``PROOF_PLACES`` places or when the stretches
    are used up.

    ``REFUTED`` when ``kept_fell`` is more than ``IN_CONTROL_SHARE`` of ``kept_same``; else
    ``PROVED`` with ``PROOF_PLACES`` places; else ``NOT_SHOWN``. Every state the proof saved is
    let go when its start is done with, on an error too; the record's states are not let go
    here. At the end no button is held, the game left where the last try left it. Nothing is
    written. On an error: no button held, the proof's states let go, the error raised.
    """
    record, candidate = _proof_inputs(record, candidate)
    chosen = _moves(adapter, moves)
    _whole(seed, "seed", None)
    proof = _Proof(adapter, opposed, record, candidate, chosen, seed)
    try:
        found = proof.run()
    except BaseException:
        with contextlib.suppress(GoblinError):
            adapter.set_buttons(())
        raise
    LOG.info(
        "The proof by avoiding of %s 0x%04X: %s at stretches %s; %d tries "
        "(%d kept the same, %d fell, %d rose, %d lost), %d frames",
        candidate.region,
        candidate.address,
        found.verdict.name,
        list(found.places),
        found.tries,
        found.kept_same,
        found.kept_fell,
        found.kept_rose,
        found.lost,
        found.frames,
    )
    return found


class _Proof:
    """One proof by avoiding under way: its generator, fixed tries, places and tally."""

    def __init__(
        self,
        adapter: EmulatorAdapter,
        opposed: Opposed,
        record: PlayRecord,
        candidate: Candidate,
        moves: tuple[tuple[Button, ...], ...],
        seed: int,
    ) -> None:
        self.adapter, self.opposed, self.record = adapter, opposed, record
        self.candidate, self.moves = candidate, moves
        self.rng = random.Random(seed)
        self.fixed: tuple[tuple[Button, ...], ...] = ((), *(m for m in moves if len(m) == 1))
        self.places: list[int] = []
        self.tries = self.kept_same = self.kept_fell = self.kept_rose = self.lost = 0

    def _byte(self) -> int:
        return self.adapter.read_memory(self.candidate.region, self.candidate.address, 1)[0]

    def _try(self, at: StateHandle, fixed: tuple[Button, ...] | None) -> StateHandle | None:
        """One try from ``at``: the state reached when it kept control with the value the
        same, else None."""
        adapter = self.adapter
        adapter.load_state(at)
        was = self._byte()
        for k in range(0, PROOF_STEP, MOVE_FRAMES):
            adapter.set_buttons(fixed if fixed is not None else self.rng.choice(self.moves))
            adapter.advance_frames(min(MOVE_FRAMES, PROOF_STEP - k))
        adapter.set_buttons(())
        now = control(adapter, self.opposed, alive_least=self.record.alive_least)
        change = self._byte() - was
        self.tries += 1
        if now is None or not now.held:
            self.lost += 1
        elif change < 0:
            self.kept_fell += 1
        elif change > 0:
            self.kept_rose += 1
        else:
            self.kept_same += 1
            return adapter.save_state()
        return None

    def _start(self, state: StateHandle, steps: int) -> bool:
        """Whether every step of a start was done; the states saved are let go after."""
        saved: list[StateHandle] = []
        at = state
        done = True
        try:
            for _ in range(steps):
                for t in range(len(self.fixed) + PROOF_RANDOM):
                    reached = self._try(at, self.fixed[t] if t < len(self.fixed) else None)
                    if reached is not None:
                        saved.append(reached)
                        at = reached
                        break
                else:
                    done = False
                    break
        except BaseException:
            with contextlib.suppress(GoblinError):
                _let_go(self.adapter, saved)
            raise
        _let_go(self.adapter, saved)
        return done

    def run(self) -> Proof:
        record = self.record
        held = [i for i, check in enumerate(record.checks) if check.held]
        for index in self.candidate.fell_at[:PROOF_STRETCHES]:
            stretch = record.stretches[index]
            last = [i for i in held if i <= stretch.before][-(KEPT_BACK + 1) :]
            oldest = last[0] if last else stretch.before
            end = record.checks[stretch.after].frame + PROOF_STEP
            for state, first in ((stretch.state, stretch.before), (stretch.earlier, oldest)):
                window = end - record.checks[first].frame
                if self._start(state, window // PROOF_STEP):
                    self.places.append(index)
                    break
            if len(self.places) >= PROOF_PLACES:
                break
        self.adapter.set_buttons(())
        share, whole = IN_CONTROL_SHARE
        if self.kept_fell * whole > self.kept_same * share:
            verdict = ProofVerdict.REFUTED
        elif len(self.places) >= PROOF_PLACES:
            verdict = ProofVerdict.PROVED
        else:
            verdict = ProofVerdict.NOT_SHOWN
        return Proof(
            verdict=verdict,
            places=tuple(self.places),
            tries=self.tries,
            kept_same=self.kept_same,
            kept_fell=self.kept_fell,
            kept_rose=self.kept_rose,
            lost=self.lost,
            frames=self.tries * PROOF_STEP,
        )


@dataclass(frozen=True)
class Round:
    """One round of the setback finder (T-748d5): the play frames asked for (``frames``) and
    its ``seed``; of its long play, the record's frames (``played``), checks, stretches, the
    stretches the way back had to press at (``by_press``) and whether it stopped because
    nothing got back (``not_back``); its candidates (all, in order) and the proofs of the first
    of them, in order, as far as they were tried; ``ended``, the stretches of its long play
    that ended a go (T-751b). Of its long play (T-751d): ``first_end``, the first stretch that
    ended a go (the play frame of the check before it, the play frame of the check at its end,
    the number of stretches before it that control came back from by itself), None when no go
    ended; ``go_ends``, the play frame of every go's end check, in order. ``also`` (T-752b):
    the candidates tied with the one proved (``_tied``) that were proved too, in order; every
    proof made, theirs after its own, is in ``proofs``."""

    frames: int
    seed: int
    played: int
    checks: int
    stretches: int
    by_press: int
    not_back: bool
    candidates: tuple[Candidate, ...]
    proofs: tuple[Proof, ...]
    ended: int = 0
    first_end: tuple[int, int, int] | None = None
    go_ends: tuple[int, ...] = ()
    also: tuple[Candidate, ...] = ()


def _tied(one: Candidate, other: Candidate) -> bool:
    """Two candidates fell at exactly the same setbacks (T-752b): their ``falls``,
    ``ended_falls``, ``in_control`` and ``fell_at`` are equal (a count and a copy the game keeps
    of it)."""
    return (one.falls, one.ended_falls, one.in_control, one.fell_at) == (
        other.falls,
        other.ended_falls,
        other.in_control,
        other.fell_at,
    )


def _goes(record: PlayRecord) -> tuple[tuple[int, int, int] | None, tuple[int, ...]]:
    """Of a long play's record (T-751d): the first stretch that ended a go (the play frame of
    the check before it, of the check at its end, and the stretches before it that control came
    back from by itself, neither pressed nor ended), None when none did; and the play frame of
    every go's end check, in order."""
    checks = record.checks
    go_ends = tuple(checks[s.after].frame for s in record.stretches if s.ended)
    back = 0
    for stretch in record.stretches:
        if stretch.ended:
            return (checks[stretch.before].frame, checks[stretch.after].frame, back), go_ends
        if not stretch.pressed:
            back += 1
    return None, go_ends


def _named(candidate: Candidate) -> str:
    return f"{candidate.region} 0x{candidate.address:04X}"


@dataclass(frozen=True)
class Search:
    """What the setback finder did and found (T-748d5): its rounds, in order."""

    rounds: tuple[Round, ...]

    @property
    def found(self) -> tuple[Candidate, Proof] | None:
        """The candidate and proof of the last round's first ``PROVED`` proof (its proofs stop
        there but for those of the candidates tied with it, T-752b), None when there is none."""
        if not self.rounds:
            return None
        last = self.rounds[-1]
        for index, proof in enumerate(last.proofs):
            if proof.verdict is ProofVerdict.PROVED:
                return last.candidates[index], proof
        return None

    def claim(self) -> str:
        """The finding's claim: the value proved, or "not found" and why; when the last round's
        long play stopped because nothing got the lab back into play, the claim says so too
        (T-748d6)."""
        found = self.found
        if found is not None:
            candidate, proof = found
            last = self.rounds[-1]
            if last.ended:  # from a starting point, some goes ended (T-751b)
                return (
                    f"{_named(candidate)} goes down at a setback: in a long play of "
                    f"{last.played:,} frames it fell at "
                    f"{candidate.falls - candidate.ended_falls:,} of the "
                    f"{last.stretches - last.by_press - last.ended:,} times the game gave control "
                    f"back by itself and at {candidate.ended_falls:,} of the {last.ended:,} "
                    f"times a go ended, and changed {candidate.in_control:,} times while in "
                    f"control; avoiding the setback at {len(proof.places):,} of them kept it "
                    "the same"
                )
            return (
                f"{_named(candidate)} goes down at a setback: in a long play of "
                f"{last.played:,} frames it fell at {candidate.falls:,} of the "
                f"{last.stretches - last.by_press:,} times the game gave control back by "
                f"itself and changed "
                f"{candidate.in_control:,} times while in control; avoiding the setback at "
                f"{len(proof.places):,} of them kept it the same"
            )
        ending = self.rounds[-1] if self.rounds else None
        stopped = (
            f"; the long play stopped after {ending.played:,} frames: nothing got the lab back "
            "into play"
            if ending is not None and ending.not_back
            else ""
        )
        return f"not found: {self._why()}{stopped}"

    def _why(self) -> str:
        if not self.rounds:
            return "no long play was played"
        last = self.rounds[-1]
        if last.stretches == 0:
            return f"the lab never lost control in {last.played:,} frames of play"
        if not last.candidates and last.ended:  # T-751b
            came_back = last.stretches - last.by_press - last.ended
            return (
                f"no value fell at two or more of the {came_back + last.ended:,} times the lab "
                f"lost control ({came_back:,} times the game gave control back by itself, "
                f"{last.ended:,} times a go ended) in {last.played:,} frames of play"
            )
        if not last.candidates:
            return (
                f"no value fell at two or more of the {last.stretches - last.by_press:,} times "
                f"the game gave control back by itself in {last.played:,} frames of play"
            )
        count = len(last.candidates)
        why = (
            f"{count:,} value{'s' * (count != 1)} fell when the lab lost control, but avoiding "
            "the setback did not show which one counts them"
        )
        refuted = [
            _named(candidate)
            for candidate, proof in zip(last.candidates, last.proofs, strict=False)
            if proof.verdict is ProofVerdict.REFUTED
        ]
        return "; ".join(
            [why, *(f"{name} also fell while the lab kept control" for name in refuted)]
        )

    def to_finding(self) -> Finding:
        """The finding, subject ``SETBACK``: confirmed with a recorded play's evidence and the
        proof's experiment when found; else "not found", unknown, with a round's evidence for
        each round."""
        found = self.found
        if found is not None:
            return self._found_finding(*found)
        evidence = tuple(_round_evidence(number, r) for number, r in enumerate(self.rounds, 1))
        if not evidence:  # a search always has a round; kept honest all the same
            raise InvalidValueError("a setback search with no round has nothing to show")
        return Finding(SETBACK, self.claim(), Confidence.UNKNOWN, evidence)

    def _found_finding(self, candidate: Candidate, proof: Proof) -> Finding:
        last = self.rounds[-1]
        named = _named(candidate)
        also = (
            "; proved the same way and tied with it: " + ", ".join(_named(c) for c in last.also)
            if last.also
            else ""
        )
        played = Evidence(
            EvidenceKind.RECORDING,
            f"a long play of {last.played:,} frames with the lab's own moves (seed {last.seed}): "
            f"{last.checks:,} checks, {last.stretches:,} times control was lost "
            f"({last.by_press:,} needing a press to get back); {named} fell a little at "
            f"{candidate.falls:,} of them, rose at {candidate.rises:,}, fell more at "
            f"{candidate.big_falls:,}, and changed {candidate.in_control:,} times while in "
            f"control (from {candidate.lowest} to {candidate.highest})" + also,
            details={
                "named": named,
                "region": candidate.region,
                "address": candidate.address,
                "size": 1,
                "min": candidate.lowest,
                "max": candidate.highest,
                "falls": candidate.falls,
                "rises": candidate.rises,
                "big_falls": candidate.big_falls,
                "in_control": candidate.in_control,
                "frames": last.played,
                "checks": last.checks,
                "stretches": last.stretches,
                "by_press": last.by_press,
                # T-751d: what the no-setback cheat is made and tested from
                "seed": last.seed,
                "fell_from": candidate.fell_from,
                "ended": last.ended,
                "first_end": last.first_end,
                "go_ends": last.go_ends,
                # T-752b: the values tied with it, proved too, each a no-setback cheat to try
                "also": tuple(
                    {
                        "named": _named(c),
                        "region": c.region,
                        "address": c.address,
                        "fell_from": c.fell_from,
                    }
                    for c in last.also
                ),
            },
        )
        tried = Evidence(
            EvidenceKind.EXPERIMENT,
            f"from the save state before the times it fell, a way kept step by step with save "
            f"states that kept control with {named} the same, at "
            f"{len(proof.places):,} of them (times {', '.join(map(str, proof.places))}): "
            f"{proof.tries:,} tries ({proof.kept_same:,} kept it the same, "
            f"{proof.kept_fell:,} lower, {proof.kept_rose:,} higher, {proof.lost:,} lost "
            f"control), {proof.frames:,} frames",
            trials=proof.tries,
            details={
                "places": proof.places,
                "tries": proof.tries,
                "kept_same": proof.kept_same,
                "kept_fell": proof.kept_fell,
                "kept_rose": proof.kept_rose,
                "lost": proof.lost,
                "frames": proof.frames,
            },
        )
        return Finding(SETBACK, self.claim(), Confidence.CONFIRMED, (played, tried))


def _round_evidence(number: int, played: Round) -> Evidence:
    """A round of a search that found nothing, as evidence against any value (T-748d5)."""
    proofs = [
        {
            "named": _named(candidate),
            "verdict": proof.verdict.name,
            "places": proof.places,
            "tries": proof.tries,
            "kept_same": proof.kept_same,
            "kept_fell": proof.kept_fell,
            "kept_rose": proof.kept_rose,
            "lost": proof.lost,
            "frames": proof.frames,
        }
        for candidate, proof in zip(played.candidates, played.proofs, strict=False)
    ]
    said = "; ".join(
        f"{p['named']} {str(p['verdict']).lower().replace('_', ' ')} in {p['tries']:,} tries"
        for p in proofs
    )
    return Evidence(
        EvidenceKind.RECORDING,
        f"long play {number}: {played.played:,} of {played.frames:,} frames (seed "
        f"{played.seed}), {played.checks:,} checks, {played.stretches:,} times control was lost "
        f"({played.by_press:,} needing a press to get back)"
        + (", stopped: nothing got back into play" if played.not_back else "")
        + f"; {len(played.candidates):,} value(s) fell at two or more of them"
        + (f"; proofs: {said}" if said else ""),
        supports=False,
        details={
            "frames": played.frames,
            "seed": played.seed,
            "played": played.played,
            "checks": played.checks,
            "stretches": played.stretches,
            "by_press": played.by_press,
            "not_back": played.not_back,
            "candidates": [
                {"named": _named(c), "falls": c.falls, "rises": c.rises} for c in played.candidates
            ],
            "proofs": proofs,
        },
    )


def _rounds(value: object) -> tuple[int, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or not value:
        raise InvalidValueError(f"rounds must be a non-empty sequence of frames, got {value!r}")
    return tuple(_whole(frames, "each round's frames", 1) for frames in value)


def find_setback(
    adapter: EmulatorAdapter,
    opposed: Opposed,
    moves: Sequence[Sequence[Button]],
    *,
    rounds: Sequence[int] = FIND_ROUNDS,
    seed: int = 0,
    progress: Callable[[str], object] | None = None,
    restart: bool = False,
) -> Search | None:
    """Find the value that goes down at a setback (T-748d5), from the moment the game is at
    (the start of play).

    Refused before anything is played (``InvalidValueError``): ``rounds`` not a non-empty
    sequence of whole numbers of 1 or more; ``moves`` and ``seed`` as ``long_play`` checks them;
    ``progress`` neither a function nor None. The game's state is saved. Round ``i``: the state
    loaded, no button held, ``long_play`` for ``rounds[i]`` frames with ``seed + i``, handed the
    ways back the round before ended with (none for the first); None (no usable sign): None is
    returned. Then ``candidates`` of its record, given the areas of the usable sign's places
    (each once, in the sign's order: T-752b), and ``prove`` (with ``seed``) of each of the
    first ``FIND_TRIED`` in order, until one is ``PROVED``: then every candidate after it among
    those first ``FIND_TRIED`` that is tied with it (``_tied``) is proved the same way, in order
    (``Round.also``, those ``PROVED``; T-752b), and no further candidate and no further round.
    The record is let go after its proofs, on an error too. At the end, however it ends, the
    state is loaded and let go and no button is held. Nothing is written.

    ``progress``, when given, is told before each play "long play K of N: F frames", from the
    play's own progress "long play K of N: D of F frames, control lost T times", and before
    each proof "proving REGION 0xADDR (fell at A of S times control was lost)".

    ``restart`` (T-751b; True or False, else ``InvalidValueError``): True when the moment is
    the user's starting point: every round's ``long_play`` is given ``start=`` the state saved
    here and no ways back, so a go's end puts the game back there (no press); each round counts
    the stretches that ended a go (``Round.ended``). The proof is unchanged.
    """
    chosen = _moves(adapter, moves)
    frames = _rounds(rounds)
    _whole(seed, "seed", None)
    if progress is not None and not callable(progress):
        raise InvalidValueError(f"progress must be a function or None, got {progress!r}")
    if not isinstance(restart, bool):
        raise InvalidValueError(f"restart must be True or False, got {restart!r}")
    tell: Callable[[str], object] = progress if progress is not None else (lambda _: None)
    start = adapter.save_state()
    try:
        search = _search(adapter, opposed, chosen, frames, seed, start, tell, restart)
    except BaseException:
        with contextlib.suppress(GoblinError):
            adapter.set_buttons(())
        with contextlib.suppress(GoblinError):
            adapter.load_state(start)
        with contextlib.suppress(GoblinError):
            adapter.release_state(start)
        raise
    adapter.load_state(start)
    adapter.release_state(start)
    adapter.set_buttons(())
    return search


def _search(
    adapter: EmulatorAdapter,
    opposed: Opposed,
    moves: tuple[tuple[Button, ...], ...],
    frames: tuple[int, ...],
    seed: int,
    start: StateHandle,
    tell: Callable[[str], object],
    restart: bool = False,
) -> Search | None:
    done: list[Round] = []
    ways: tuple[PlayStart, ...] = ()
    total = len(frames)
    for i, asked in enumerate(frames):
        number = i + 1
        adapter.load_state(start)
        adapter.set_buttons(())
        tell(f"long play {number:,} of {total:,}: {asked:,} frames")

        def told(played: int, lost: int, number: int = number, asked: int = asked) -> None:
            tell(
                f"long play {number:,} of {total:,}: {played:,} of {asked:,} frames, "
                f"control lost {lost:,} times"
            )

        record = long_play(
            adapter,
            opposed,
            moves,
            frames=asked,
            seed=seed + i,
            ways=() if restart else ways,
            progress=told,
            start=start if restart else None,
        )
        if record is None:
            return None
        try:
            first_end, go_ends = _goes(record)
            # the areas the sign of play is in, each once, in the sign's order (T-752b)
            areas = tuple(dict.fromkeys(place[0] for place in usable_sign(adapter, opposed)))
            found = candidates(record, areas)
            proofs, also = _prove_first(adapter, opposed, record, found, moves, seed, tell)
        finally:
            record.release(adapter)
        ways = record.ways
        done.append(
            Round(
                frames=asked,
                seed=seed + i,
                played=record.frames,
                checks=len(record.checks),
                stretches=len(record.stretches),
                by_press=sum(1 for s in record.stretches if s.pressed),
                not_back=record.not_back,
                candidates=found,
                proofs=tuple(proofs),
                ended=sum(1 for s in record.stretches if s.ended),
                first_end=first_end,
                go_ends=go_ends,
                also=also,
            )
        )
        if any(proof.verdict is ProofVerdict.PROVED for proof in proofs):
            break
    return Search(tuple(done))


def _prove_first(
    adapter: EmulatorAdapter,
    opposed: Opposed,
    record: PlayRecord,
    found: tuple[Candidate, ...],
    moves: tuple[tuple[Button, ...], ...],
    seed: int,
    tell: Callable[[str], object],
) -> tuple[tuple[Proof, ...], tuple[Candidate, ...]]:
    """The proofs of a round's first ``FIND_TRIED`` candidates, in order, until one is
    ``PROVED``; then those of the candidates after it among them that are tied with it, in order
    (T-752b). Every proof made, and the tied candidates proved."""
    tried = found[:FIND_TRIED]
    proofs: list[Proof] = []
    also: list[Candidate] = []

    def proving(candidate: Candidate) -> Proof:
        tell(
            f"proving {_named(candidate)} (fell at {candidate.falls:,} of "
            f"{len(record.stretches):,} times control was lost)"
        )
        proofs.append(prove(adapter, opposed, record, candidate, moves, seed=seed))
        return proofs[-1]

    for index, candidate in enumerate(tried):
        if proving(candidate).verdict is ProofVerdict.PROVED:
            for other in tried[index + 1 :]:
                if _tied(candidate, other) and proving(other).verdict is ProofVerdict.PROVED:
                    also.append(other)
            break
    return tuple(proofs), tuple(also)


def setback_place(notebook: Notebook) -> tuple[str, Mapping[str, Any]] | None:
    """The value that goes down at a setback and its place (its region, address, size and the
    rest of its recorded play's details), from the lab's own confirmed ``SETBACK`` finding;
    None when it is missing, imported, not confirmed or damaged (for T-748d6)."""
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    finding = notebook.get(SETBACK)
    if finding is None or finding.imported or finding.confidence is not Confidence.CONFIRMED:
        return None
    for evidence in finding.evidence:
        if not evidence.supports or evidence.kind is not EvidenceKind.RECORDING:
            continue
        details = evidence.details
        named, region, address, size = (
            details.get(k) for k in ("named", "region", "address", "size")
        )
        if (
            isinstance(named, str)
            and isinstance(region, str)
            and isinstance(address, int)
            and not isinstance(address, bool)
            and isinstance(size, int)
            and not isinstance(size, bool)
        ):
            return named, details
    return None
