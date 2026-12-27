"""The small picture practice looks at: the screen made SIDE by SIDE, in colour.

It is made here, below the player, so that a copy of the game that runs as a program of its
own (``nes_engine``) can make it on its own processor time (T-816)."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

__all__ = ["SIDE", "Small", "make_small"]

SIDE = 84
Small = npt.NDArray[np.uint8]


def _edges(size: int) -> npt.NDArray[np.intp]:
    return (np.arange(SIDE + 1) * size) // SIDE


def make_small(width: int, height: int, pixels: bytes) -> Small:
    """The screen as a (3, SIDE, SIDE) picture: red, green and blue, each small square the
    mean of the part of the screen it covers (a screen smaller than that is stretched). Grey
    before T-784, which made some colours one shade: the user's video showed the lab jumping
    for ground it could not see."""
    rgb = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 3)
    colour = rgb.transpose(2, 0, 1).astype(np.float64)
    for axis, size in ((1, height), (2, width)):
        edges = _edges(size)
        if size < SIDE:
            colour = np.take(colour, edges[:-1], axis=axis)
            continue
        counts = np.diff(edges).reshape((-1, 1) if axis == 1 else (1, -1))
        colour = np.add.reduceat(colour, edges[:-1], axis=axis) / counts
    small: Small = np.rint(colour).astype(np.uint8)
    return small
