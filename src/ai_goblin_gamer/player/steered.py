"""Which bytes of the memory say where the player is (T-843), found by trying: the same moment is
played on with each direction held. A byte that goes one way with Left and the other with Right,
a little at a time, says where the player is from side to side; one that leaves its course as a
button is pressed, a little at a time, how high.

They only tell kinds of moments apart, so that the search on a graphics card keeps some of every
kind; nothing is paid by them and nothing is said of them. Nothing here knows any game."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = ["FRAMES", "steered"]

FRAMES = 32  # that each direction is held for
STEP = 8  # the most that a place changes by in one frame
LEAST = 8  # and the least that it must change by in all
_STACK = slice(0x100, 0x200)

Memory = npt.NDArray[np.uint8]


def _apart(one: Memory, other: Memory) -> npt.NDArray[np.int16]:
    """How far apart each byte is in the two, the shorter way round."""
    return np.asarray((one.astype(np.int16) - other + 128) % 256 - 128, np.int16)


def _smooth(seen: Memory) -> npt.NDArray[Any]:
    """(..., bytes): whether each never changed by more than STEP in a frame."""
    steps = np.abs(_apart(seen[..., 1:, :], seen[..., :-1, :]))
    return np.asarray((steps <= STEP).all(axis=-2))


def steered(still: Memory, left: Memory, right: Memory, others: Memory) -> tuple[int, ...]:
    """The byte for each of the two ways, where there is one. Each is (moments, frames, bytes),
    ``others`` (buttons, moments, frames, bytes): the memory after each frame, with nothing
    held, Left, Right, and each other button."""
    found: list[int] = []

    def best(marks: npt.NDArray[Any], far: npt.NDArray[Any]) -> None:
        marks = marks.sum(axis=0).astype(float)
        marks[_STACK] = 0
        marks[found] = 0
        if marks.max(initial=0) >= max(1, len(still) / 3):
            # of those that did it as often, the one that went furthest
            found.append(int(np.argmax(marks + far.mean(axis=0) / 1000)))

    to_left, to_right = _apart(left[:, -1], still[:, -1]), _apart(right[:, -1], still[:, -1])
    sideways = _smooth(left) & _smooth(right) & _smooth(still)
    opposite = (np.sign(to_left) * np.sign(to_right) < 0) & (
        np.abs(to_right.astype(int) - to_left) >= LEAST
    )
    best(sideways & opposite, np.abs(to_right.astype(int) - to_left))
    leaves = np.abs(_apart(others, still[None])).max(axis=2)
    up = (_smooth(others) & (leaves >= LEAST)).any(axis=0) & _smooth(still)
    # what goes with Left or Right is no height
    up &= (np.abs(to_left) < LEAST) & (np.abs(to_right) < LEAST)
    best(up, leaves.max(axis=0))
    return tuple(found)
