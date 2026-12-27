"""How far the view of a game moved between two screens (T-802), as the picture itself shows it.

It is worked out here, below the understanding that uses it, so that a copy of the game that
runs as a program of its own (``nes_engine``) can do it on its own processor time (T-816)."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from ai_goblin_gamer.core import InvalidValueError

if TYPE_CHECKING:
    from ai_goblin_gamer.adapters.base import ScreenImage

__all__ = ["Grey", "camera_shift", "grey", "grey_of"]

Grey = npt.NDArray[np.float32]

# The picture is cut into ROWS x COLS blocks and each says how far it moved. Much of a picture
# stays put while the view moves (a score panel, the figures the view follows), so the two
# answers are not weighed alike (T-804): the view moved by what BLOCKS_LEAST blocks or more
# agree on, if no fewer than say it rested; it rested if enough blocks say so and no two
# agree that it moved; otherwise the picture can't tell.
ROWS, COLS = 3, 4
BLOCK_LEAST = 8  # a block narrower or lower than this can say nothing
FLAT = 12.0  # nor can one whose shades vary less than this
SURE = 0.18  # the least a block's best match may be worth (1 is a perfect match)
BLOCKS_LEAST = 4  # so many blocks must have something to say, and so many must agree
_SHADE = np.array([1.0, 2.0, 4.0], dtype=np.float32)  # red, green, blue: no two colours alike


def grey(screen: ScreenImage) -> Grey:
    """The screen as one shade a pixel, (height, width), with no two colours the same shade."""
    return grey_of(screen.width, screen.height, screen.pixels)


def grey_of(width: int, height: int, pixels: bytes) -> Grey:
    rgb = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 3)
    shades: Grey = rgb @ _SHADE
    return shades


def camera_shift(before: Grey, after: Grey) -> tuple[int, int] | None:
    """How far the view moved from one screen to the next, (right, down) in pixels: the move
    enough blocks of the picture agree on, or (0, 0) where all but stray blocks say it
    rested. None when the picture can't tell: it is plain, the two screens show different
    places, or some of it moved and as much or more of it stayed put."""
    if before.shape != after.shape:
        raise InvalidValueError("two screens of different sizes can't be compared")
    height, width = before.shape
    votes: Counter[tuple[int, int]] = Counter()
    telling = 0
    for row in range(ROWS):
        top, bottom = (height * row) // ROWS, (height * (row + 1)) // ROWS
        for col in range(COLS):
            left, right = (width * col) // COLS, (width * (col + 1)) // COLS
            if bottom - top < BLOCK_LEAST or right - left < BLOCK_LEAST:
                continue
            was, now = before[top:bottom, left:right], after[top:bottom, left:right]
            if was.std() < FLAT or now.std() < FLAT:
                continue
            telling += 1
            match = np.fft.rfft2(was - was.mean()) * np.conj(np.fft.rfft2(now - now.mean()))
            match /= np.abs(match) + 1e-3
            fit = np.fft.irfft2(match, s=was.shape)
            down, across = divmod(int(np.argmax(fit)), right - left)
            if fit[down, across] < SURE:
                continue
            if down > (bottom - top) // 2:
                down -= bottom - top
            if across > (right - left) // 2:
                across -= right - left
            votes[(across, down)] += 1
    if telling < BLOCKS_LEAST or not votes:
        return None
    rested = votes.pop((0, 0), 0)
    moves = votes.most_common(2)
    agreeing = moves[0][1] if moves else 0
    alone = len(moves) < 2 or moves[1][1] < agreeing  # no other move is said as often
    if agreeing >= BLOCKS_LEAST and agreeing >= rested and alone:
        return moves[0][0]
    if rested >= max(BLOCKS_LEAST, (telling + 1) // 2) and agreeing < 2:
        return (0, 0)
    return None
