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

``in_play`` says whether at least one byte of the sign answers. ``control`` (T-748b) says how
many do: in steady play nearly all of the sign answers, while a screen that waits for a choice
may keep a few of its bytes answering for good, and a jump or a hit leaves few or none answering
for a moment. The game is in control when at least four fifths of the sign answer
(``CONTROL_SHARE``), each byte judged by ``in_play``'s rule, each button held once.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.core import Button, GoblinError, InvalidValueError
from ai_goblin_gamer.understanding.findings import Finding
from ai_goblin_gamer.understanding.notebook import Notebook
from ai_goblin_gamer.understanding.starting import (
    PLAY_START,
    Opposed,
    PlayStart,
    _read_places,
    _spans,
    _step,
)

PLAY_FRAMES = 20  # frames each button is held for, as in the control experiments
CONTROL_SHARE = (4, 5)  # in control when at least this share of the sign answers (T-748b)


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
    """How much of the sign of play answers at a moment (T-748b): ``answering`` of its ``of``
    places. ``held`` when at least ``CONTROL_SHARE`` of them do."""

    answering: int
    of: int

    def __post_init__(self) -> None:
        _count(self.of, "of", 1)
        _count(self.answering, "answering", 0)
        if self.answering > self.of:
            raise InvalidValueError(
                f"answering ({self.answering}) can't be more than the sign's {self.of} places"
            )

    @property
    def held(self) -> bool:
        """Whether the game is in control: at least four fifths of the sign answer."""
        part, whole = CONTROL_SHARE
        return self.answering * whole >= self.of * part


def _hold_reads(
    adapter: EmulatorAdapter, button: str, frames: int, places: list[tuple[str, int]]
) -> dict[tuple[str, int], list[int]]:
    """Hold ``button`` for ``frames`` frames from where the game is, reading every one of
    ``places`` after each frame (one read per span of a region, as ``moving`` does since
    T-741): each place's reads, in order. The game is left where the hold ended."""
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
    seen: list[list[int]] = [[] for _ in places]
    adapter.set_buttons((Button(button),))
    for _ in range(frames):
        adapter.advance_frames(1)
        for i, byte in enumerate(_read_places(adapter, reads, at)):
            seen[i].append(byte)
    return {place: seen[i] for i, place in enumerate(places)}


def control(
    adapter: EmulatorAdapter, opposed: Opposed, *, frames: int = PLAY_FRAMES
) -> Control | None:
    """How much of the sign of play answers at the current moment (T-748b).

    The usable places as ``in_play`` takes them (``usable_sign``); None when none is left.
    From the current moment each different button of those places is held once for ``frames``
    frames, every place it raises or lowers read after each frame, the game put back after each
    hold. A place (region, address, raising button, lowering button) answers by ``in_play``'s
    rule: at some frame its read under its raising button's hold is above its read under its
    lowering button's hold at that frame (a signed step modulo 256). The game is left at the
    moment it was called at, no button held, the save state let go; on an error it is put back
    the same way and the error raised. Nothing is written.
    """
    _count(frames, "frames", 1)
    places = usable_sign(adapter, opposed)
    if not places:
        return None
    buttons: list[str] = []
    for _, _, raising, lowering in places:
        for name in (raising, lowering):
            if name not in buttons:
                buttons.append(name)
    back = adapter.save_state()
    try:
        reads: dict[str, dict[tuple[str, int], list[int]]] = {}
        for name in buttons:
            watched = sorted({(r, a) for r, a, u, d in places if name in (u, d)})
            reads[name] = _hold_reads(adapter, name, frames, watched)
            adapter.load_state(back)
        answering = sum(
            1
            for region, address, raising, lowering in places
            if any(
                _step(lowered, raised) > 0
                for raised, lowered in zip(
                    reads[raising][region, address], reads[lowering][region, address], strict=True
                )
            )
        )
    except BaseException:
        with contextlib.suppress(GoblinError):
            adapter.set_buttons(())
            adapter.load_state(back)
            adapter.release_state(back)
        raise
    adapter.set_buttons(())
    adapter.release_state(back)
    return Control(answering, len(places))
