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
"""

from __future__ import annotations

import contextlib

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.core import Button, GoblinError, InvalidValueError
from ai_goblin_gamer.understanding.findings import Finding
from ai_goblin_gamer.understanding.notebook import Notebook
from ai_goblin_gamer.understanding.starting import PLAY_START, Opposed, PlayStart, _step

PLAY_FRAMES = 20  # frames each button is held for, as in the control experiments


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
