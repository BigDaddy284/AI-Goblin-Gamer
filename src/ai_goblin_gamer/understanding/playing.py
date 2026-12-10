"""Is the game still being played? (T-736)

The lab already found, on its way into play, the sign that play goes on: a held button raises
a byte that another held button lowers, as a character's position moves (T-724, the "how play
starts" finding's ``opposed``). At a game over, a title screen or any other moment where the
pad steers nothing, no byte answers the two buttons that way. So ``in_play`` tries each of
those bytes from the current moment, puts the game back exactly, and says whether at least one
still answers. It writes nothing and touches the game only through the adapter.

The sign is recorded on the way into play, before the memory areas that only show others are
left out (A-030), so it may name bytes of an area the connected emulator no longer offers.
Only its bytes in the areas still offered are read (``usable_sign``, T-739); a view's bytes are
copies of the area it shows, whose own bytes are in the sign already when they moved. Nothing is
translated or guessed: with no byte left, whether the game is in play can't be judged.

``in_play`` says whether at least one byte of the sign answers. ``control`` (T-748b, plan
change 1; T-748b2) asks afresh at the moment whether the pad steers something steadily while the
game goes on by itself. From the same moment it holds nothing, then each button of the sign,
reading every memory area the sign's places are in after each frame. Two opposed buttons of the
sign, each held, must push some byte of those areas apart at ``MIN_MOVES`` frames or more (the
gap between the two holds, as T-748b). Not only the sign's own bytes: in a second kind of scene
other bytes may hold the position. A character that can go only one way (against a wall) is
still steered. A choice that moves once per press, the pad's own state (a fixed difference) and
the game moving something by itself the same under both holds are not control. "Alive" is how
many bytes of those areas change while nothing is held: in play the game goes on by itself,
and a screen where the pad only scrolls a picture hardly does. So control also asks that alive
is at least ``alive_least``; the lab takes a quarter of alive at the start of play
(``ALIVE_SHARE``, ``alive_least_of``).

``back_into_play`` (T-748c) gets the game back into play by itself when control has stayed
away: some games go on by themselves, so it first plays ``BACK_CHECK`` frames of nothing at a
time, up to ``BACK_PATIENCE``, asking ``control`` after each; if control is still away it runs
the way-in search (``reach_play``) from the moment the game is at, then asks ``control`` once
more. Every ``control`` it asks is handed the same ``alive_least`` (T-748b2). It writes nothing
and leaves no button held.

A way back that worked is remembered by its caller and handed back as ``ways`` (T-748d4c): after
the wait, and before the search, each kept way that has a press is followed from a saved state
(its steps, then ``control``); the first that gets the lab back is the way back, and the search
runs only when none does.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import groupby

import numpy as np
import numpy.typing as npt

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.core import Button, GoblinError, InvalidValueError
from ai_goblin_gamer.understanding.findings import Finding
from ai_goblin_gamer.understanding.notebook import Notebook
from ai_goblin_gamer.understanding.starting import (
    MIN_MOVES,
    PLAY_START,
    Opposed,
    PlayStart,
    _step,
    reach_play,
)

LOG = logging.getLogger(__name__)

PLAY_FRAMES = 20  # frames each button is held for, as in the control experiments
BACK_CHECK = 300  # frames of nothing between two looks at control while waiting (T-748c)
BACK_PATIENCE = 1800  # the most frames of nothing played before the way-in search (T-748c)
ALIVE_SHARE = (1, 4)  # in control, alive is at least this share of alive at the start (T-748b2)


def play_sign(notebook: Notebook) -> Opposed:
    """The opposed bytes the "how play starts" finding records; empty when it is missing or
    records none."""
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    finding = notebook.get(PLAY_START)
    if not isinstance(finding, Finding):
        return ()
    way = PlayStart.from_finding(finding)
    return () if way is None else way.opposed


def _places(opposed: Opposed) -> Opposed:
    places = tuple(opposed)
    for place in places:
        if (
            not isinstance(place, tuple)
            or len(place) != 4
            or not isinstance(place[0], str)
            or isinstance(place[1], bool)
            or not isinstance(place[1], int)
            or not isinstance(place[2], str)
            or not isinstance(place[3], str)
        ):
            raise InvalidValueError(
                f"an opposed byte is (region, address, up, down), got {place!r}"
            )
    return places


def usable_sign(adapter: EmulatorAdapter, opposed: Opposed) -> Opposed:
    """The opposed bytes whose memory area the connected emulator still offers (its
    ``capabilities.regions``: an area left out as a view is not among them), in order (T-739).
    Nothing is read."""
    places = _places(opposed)
    if not places:
        return ()
    offered = {region.name for region in adapter.capabilities.regions}
    return tuple(place for place in places if place[0] in offered)


def _hold(
    adapter: EmulatorAdapter, button: str, frames: int, region: str, address: int
) -> list[int]:
    """The byte after each of ``frames`` frames with ``button`` held."""
    adapter.set_buttons((Button(button),))
    reads = []
    for _ in range(frames):
        adapter.advance_frames(1)
        reads.append(adapter.read_memory(region, address, 1)[0])
    return reads


def in_play(
    adapter: EmulatorAdapter, opposed: Opposed, *, frames: int = PLAY_FRAMES
) -> bool | None:
    """Whether the game is in play at the current moment (see the module's docstring).

    For each opposed byte (region, address, raising button, lowering button) in order: from
    the current moment, hold the raising button ``frames`` frames, reading the byte after each
    frame; from the same moment, hold the lowering button the same way. In play when, for at
    least one byte, at some frame the read under the raising hold is above the read under the
    lowering hold at that frame (a signed step modulo 256, so a byte that wraps around is read
    the right way): compared frame by frame, a character put back at its start part-way
    through a hold still shows play in the frames before (T-736's plan change). Only the bytes
    in areas the emulator still offers are read (``usable_sign``, T-739). None when none is
    left (``opposed`` empty, or all of it in areas left out): then it can't be judged. The
    game is put back at the moment it was called at, no button held.
    """
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 1:
        raise InvalidValueError(f"frames must be a whole number of at least 1, got {frames!r}")
    places = usable_sign(adapter, opposed)
    if not places:
        return None
    back = adapter.save_state()
    try:
        found = False
        for region, address, raising, lowering in places:
            up = _hold(adapter, raising, frames, region, address)
            adapter.load_state(back)
            down = _hold(adapter, lowering, frames, region, address)
            adapter.load_state(back)
            if any(_step(lowered, raised) > 0 for raised, lowered in zip(up, down, strict=True)):
                found = True
                break
    except BaseException:
        with contextlib.suppress(GoblinError):
            adapter.set_buttons(())
            adapter.load_state(back)
            adapter.release_state(back)
        raise
    adapter.set_buttons(())
    adapter.release_state(back)
    return found


def _count(value: object, name: str, least: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise InvalidValueError(f"{name} must be a whole number of at least {least}, got {value!r}")
    return value


@dataclass(frozen=True)
class Control:
    """Whether the pad steers something steadily at a moment while the game goes on by itself
    (T-748b, plan change 1; T-748b2): of ``frames`` frames, the most ``moves`` at which two
    opposed buttons of the sign pushed some byte's gap one way; ``alive``, the bytes that
    changed while nothing was held; and
    ``alive_least``, the least alive asked. ``held`` when the moves are at least ``MIN_MOVES``
    (or every frame, when there are fewer frames than that) and alive is at least
    ``alive_least``."""

    moves: int
    frames: int
    alive: int
    alive_least: int = 0

    def __post_init__(self) -> None:
        _count(self.frames, "frames", 1)
        _count(self.moves, "moves", 0)
        _count(self.alive, "alive", 0)
        _count(self.alive_least, "alive_least", 0)
        if self.moves > self.frames:
            raise InvalidValueError(
                f"moves ({self.moves}) can't be more than the {self.frames} frames"
            )

    @property
    def held(self) -> bool:
        """Whether the game is in control: some byte was pushed apart at ``MIN_MOVES`` frames,
        and the game went on by itself at ``alive_least`` bytes or more."""
        return self.moves >= min(MIN_MOVES, self.frames) and self.alive >= self.alive_least


def alive_least_of(control: Control) -> int:
    """The least alive for in control from a ``Control`` taken at the start of play: its
    ``alive`` times ``ALIVE_SHARE``, rounded up (T-748b2)."""
    if not isinstance(control, Control):
        raise InvalidValueError(f"expected a Control, got {control!r}")
    share, whole = ALIVE_SHARE
    return -(-control.alive * share // whole)


def _hold_areas(
    adapter: EmulatorAdapter, button: str | None, frames: int, areas: list[tuple[str, int]]
) -> npt.NDArray[np.int16]:
    """Hold ``button`` (None: nothing) for ``frames`` frames from where the game is, reading
    each of ``areas`` (name, size) whole after each frame (one read an area): a row of the
    areas' bytes, one after the other, for each frame. The game is left where the hold ended,
    the button still held (as ``in_play``'s holds: the next hold sets its own, and ``control``
    lets go at the end, so the emulator is asked no more than ``in_play`` asked it)."""
    adapter.set_buttons(() if button is None else (Button(button),))
    rows = []
    for _ in range(frames):
        adapter.advance_frames(1)
        rows.append(b"".join(adapter.read_memory(name, 0, size) for name, size in areas))
    return np.frombuffer(b"".join(rows), dtype=np.uint8).reshape(frames, -1).astype(np.int16)


def _most_moves(one: npt.NDArray[np.int16], other: npt.NDArray[np.int16]) -> int:
    """For each byte, the gap between two holds' reads at each frame (modulo 256), and from one
    frame to the next (from a gap of 0 before the first) whether it grew or shrank, by the
    signed step modulo 256 (``_step``); the byte's moves are the larger count. The most of any
    byte."""
    gaps = (one - other) % 256
    before = np.vstack([np.zeros((1, gaps.shape[1]), dtype=np.int16), gaps[:-1]])
    steps = (gaps - before + 128) % 256 - 128
    grew = (steps > 0).sum(axis=0)
    shrank = (steps < 0).sum(axis=0)
    return int(max(np.max(grew), np.max(shrank))) if grew.size else 0


def control(
    adapter: EmulatorAdapter,
    opposed: Opposed,
    *,
    frames: int = PLAY_FRAMES,
    alive_least: int = 0,
) -> Control | None:
    """Whether the pad steers something steadily at the current moment while the game goes on
    by itself (T-748b, plan change 1; T-748b2 with its plan change 1).

    The usable places as ``in_play`` takes them (``usable_sign``); None when none is left. Asked
    afresh at the moment, not of the sign's own bytes alone (a second kind of scene may hold
    the position in other bytes). First nothing is held for ``frames`` frames from the current
    moment; then each different button the places name (in order of first appearance, raising
    before lowering) is held once for ``frames`` frames from the same moment; every memory area
    the places are in is read whole after each frame, and the game is put back after each hold.
    ``alive``: the bytes of those areas whose read at some frame of the hold of nothing differs
    from their read at its first frame (the hold of nothing is used for this only). For each
    different pair of buttons a place opposes (whichever raises) and each byte, the gap between
    the two buttons' holds is followed frame by frame (``_most_moves``, T-748b's rule);
    ``moves`` is the most over all pairs and bytes. ``alive_least`` (0 or more) is the least
    alive asked for in control. The game is left at the moment it was called at, no button
    held, the save state let go; on an error it is put back the same way and the error raised.
    Nothing is written.
    """
    _count(frames, "frames", 1)
    _count(alive_least, "alive_least", 0)
    places = usable_sign(adapter, opposed)
    if not places:
        return None
    buttons = list(dict.fromkeys(name for _, _, up, down in places for name in (up, down)))
    pairs = list(dict.fromkeys(frozenset((up, down)) for _, _, up, down in places))
    areas = [
        (name, adapter.capabilities.region(name).size)
        for name in dict.fromkeys(region for region, _, _, _ in places)
    ]
    back = adapter.save_state()
    try:
        nothing = _hold_areas(adapter, None, frames, areas)
        adapter.load_state(back)
        reads: dict[str, npt.NDArray[np.int16]] = {}
        for name in buttons:
            reads[name] = _hold_areas(adapter, name, frames, areas)
            adapter.load_state(back)
        alive = int(np.count_nonzero((nothing != nothing[0]).any(axis=0)))
        moves = 0
        for pair in pairs:
            one, other = sorted(pair)  # two buttons: a place never opposes a button to itself
            moves = max(moves, _most_moves(reads[one], reads[other]))
    except BaseException:
        with contextlib.suppress(GoblinError):
            adapter.set_buttons(())
            adapter.load_state(back)
            adapter.release_state(back)
        raise
    adapter.set_buttons(())
    adapter.release_state(back)
    return Control(moves, frames, alive, alive_least)


@dataclass(frozen=True)
class WayBack:
    """What ``back_into_play`` did (T-748c): whether control is back; the frames of nothing
    played before control came back by itself or before the search began; and what the way-in
    search found from that moment (None when it wasn't run), or the kept way that was followed;
    ``followed``, True only when a way handed in as ``ways`` was followed and got the lab back
    (T-748d4c)."""

    back: bool
    waited: int
    way: PlayStart | None
    followed: bool = False


def _ways(ways: object) -> tuple[PlayStart, ...]:
    """The kept ways back, each a ``PlayStart`` (T-748d4c)."""
    if isinstance(ways, (str, bytes)) or not isinstance(ways, Sequence):
        raise InvalidValueError(f"ways must be a sequence of PlayStart, got {ways!r}")
    for way in ways:
        if not isinstance(way, PlayStart):
            raise InvalidValueError(f"a way back must be a PlayStart, got {way!r}")
    return tuple(ways)


def _follow(adapter: EmulatorAdapter, way: PlayStart, opposed: Opposed, alive_least: int) -> bool:
    """Follow ``way`` from where the game is (T-748d4c): the state saved; the way's steps
    played (frames in a row with the same buttons in one advance), no button held, then
    ``control``. In control: the state let go, True. Not: the state loaded and let go, False.
    On an error the state is let go, no button held, and the error raised."""
    began = adapter.save_state()
    try:
        for buttons, run in groupby(tuple(step) for step in way.steps()):
            adapter.set_buttons(buttons)
            adapter.advance_frames(sum(1 for _ in run))
        adapter.set_buttons(())
        now = control(adapter, opposed, alive_least=alive_least)
        held = now is not None and now.held
        if not held:
            adapter.load_state(began)
    except BaseException:
        with contextlib.suppress(GoblinError):
            adapter.set_buttons(())
        with contextlib.suppress(GoblinError):
            adapter.release_state(began)
        raise
    adapter.release_state(began)
    return held


def back_into_play(
    adapter: EmulatorAdapter,
    opposed: Opposed,
    *,
    alive_least: int = 0,
    check: int = BACK_CHECK,
    patience: int = BACK_PATIENCE,
    ways: Sequence[PlayStart] = (),
) -> WayBack | None:
    """Get back into play from where the game is, when control has stayed away (T-748c).

    ``control`` is asked at the current moment: None (no usable sign): None, nothing played.
    In control: back, nothing played. Else, while fewer than ``patience`` frames of nothing
    have been played: ``check`` frames of nothing, then ``control`` again; in control: back,
    with the frames waited. Still away: each way of ``ways`` (each a ``PlayStart``, checked
    before anything is played) that has a press, in order, is followed from a saved state (its
    steps, frames in a row with the same buttons in one advance, then no button held and
    ``control``): in control, the state let go and back with that way, ``followed`` True; not,
    the state loaded and let go, and the next way (T-748d4c). No way got back: the way-in search
    (``reach_play``, its own bounds) from the moment the game is at, then ``control`` once more;
    the game is left where the search left it. Every ``control`` is asked with ``alive_least``
    (a whole number, 0 or more; T-748b2). Nothing is written; no button is left held, on an
    error too.
    """
    _count(alive_least, "alive_least", 0)
    _count(check, "check", 1)
    _count(patience, "patience", 1)
    kept = _ways(ways)
    try:
        now = control(adapter, opposed, alive_least=alive_least)
        if now is None:
            return None
        if now.held:
            LOG.info("Back into play: control came back by itself after 0 frames")
            return WayBack(True, 0, None)
        waited = 0
        while waited < patience:
            adapter.set_buttons(())
            adapter.advance_frames(check)
            waited += check
            now = control(adapter, opposed, alive_least=alive_least)
            if now is not None and now.held:
                LOG.info("Back into play: control came back by itself after %d frames", waited)
                return WayBack(True, waited, None)
        for known in kept:
            if not known.presses:
                continue
            if _follow(adapter, known, opposed, alive_least):
                LOG.info(
                    "Back into play: after %d frames of nothing followed a way kept from before "
                    "(%d button(s), %d frames): control is back",
                    waited,
                    len(known.presses),
                    len(known.steps()),
                )
                return WayBack(True, waited, known, followed=True)
        adapter.set_buttons(())
        way = reach_play(adapter)
        adapter.set_buttons(())
        now = control(adapter, opposed, alive_least=alive_least)
        back = now is not None and now.held
    except BaseException:
        with contextlib.suppress(GoblinError):
            adapter.set_buttons(())
        raise
    LOG.info(
        "Back into play: after %d frames of nothing the way-in search pressed %d button(s): "
        "control is %s",
        waited,
        len(way.presses),
        "back" if back else "still away",
    )
    return WayBack(back, waited, way)
