"""Ground the lab finds by itself (T-802): which byte of a game's memory counts how far the
view has moved.

Most value maps say where a game keeps its score and lives and nothing about how far along
the game is. A game that scrolls counts its own view somewhere in its memory, and the picture
shows the view moving. So the lab watches both: ``camera_shift`` says how far the view moved
between two screens, and a ``GroundFinder`` looks for the byte whose count keeps step with
that: it moves when the picture moves, by as much, and rests when the picture rests. What it
finds is "found by the lab", never "from a value map", and carries what was seen
(``GroundCount``). Nothing here knows any game, and nothing is written to one.

A game whose picture never rests (the view moves by itself) or never moves has no such byte
to find: the finder then says nothing rather than guess."""

from __future__ import annotations

import threading
from collections import Counter
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ai_goblin_gamer.adapters import ScreenImage
from ai_goblin_gamer.core import InvalidValueError

__all__ = [
    "LAG",
    "LEAST_STEPS",
    "WAYS",
    "Grey",
    "GroundCount",
    "GroundFinder",
    "GroundPath",
    "camera_shift",
    "grey",
]

Grey = npt.NDArray[np.float32]

# The picture is cut into ROWS x COLS blocks and each says how far it moved; the view moved
# by what most of them agree on. A strip that stays put, or a figure walking across, is
# outvoted.
ROWS, COLS = 3, 4
BLOCK_LEAST = 8  # a block narrower or lower than this can say nothing
FLAT = 12.0  # nor can one whose shades vary less than this
SURE = 0.18  # the least a block's best match may be worth (1 is a perfect match)
BLOCKS_LEAST = 4  # so many blocks must have something to say, and so many must agree
_SHADE = np.array([1.0, 2.0, 4.0], dtype=np.float32)  # red, green, blue: no two colours alike

WAYS = ("from side to side", "up and down")  # the two ways a view moves, as they are said
LAG = 8  # a game counts a move a frame or two before its picture shows it
WINDOW = 64  # the byte's count and the picture's travel are laid side by side afresh this often
LEAST_STEPS = 60  # steps the picture moved on, and steps it rested on, before anything is said
SHARE = 0.9  # of the moving steps the byte kept step on, and of the still ones it rested on
CHANGED = 0.5  # of the moving steps the byte itself changed on
# A view that only creeps is followed as well by a count within one tile as by the whole
# count. Of the bytes within NEAR_BEST of the best, the one that took the widest spread of
# values is the whole count.
NEAR_BEST = 0.05


def grey(screen: ScreenImage) -> Grey:
    """The screen as one shade a pixel, (height, width), with no two colours the same shade."""
    rgb = np.frombuffer(screen.pixels, dtype=np.uint8).reshape(screen.height, screen.width, 3)
    shades: Grey = rgb @ _SHADE
    return shades


def camera_shift(before: Grey, after: Grey) -> tuple[int, int] | None:
    """How far the view moved from one screen to the next, (right, down) in pixels: the move
    most blocks of the picture agree on. None when the picture can't tell (it is plain, or the
    two screens show different places)."""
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
    move, agreeing = votes.most_common(1)[0]
    return move if agreeing >= max(BLOCKS_LEAST, (telling + 1) // 2) else None


@dataclass(frozen=True)
class GroundCount:
    """A byte of main memory the lab found counting the view's place, with what it saw: of the
    ``moving`` steps the picture moved on, the byte kept step on ``agreed``; of the ``still``
    steps it rested on, the byte rested on ``rested``. ``sign`` is 1 where the byte grows as
    the view goes right (or down), -1 where it counts the other way."""

    address: int
    sign: int
    moving: int
    agreed: int
    still: int
    rested: int

    @property
    def evidence(self) -> str:
        return (
            f"memory 0x{self.address:04X} kept step with the picture on {self.agreed:,} of "
            f"{self.moving:,} moving steps and rested on {self.rested:,} of {self.still:,} "
            "still ones"
        )


class GroundFinder:
    """What every copy of one game has seen, added up. Each copy watches through its own
    ``path``; ``counters`` says which byte counts the view's place from side to side, and
    which up and down, once enough has been seen."""

    def __init__(self, size: int) -> None:
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise InvalidValueError("the finder needs the size of the game's main memory")
        self.size = size
        self._lock = threading.Lock()
        self._moving = [0, 0]  # along x, along y
        self._still = [0, 0]
        self._agreed = np.zeros((2, 2, size), dtype=np.int64)  # axis, sign (+, -), byte
        self._changed = np.zeros((2, size), dtype=np.int64)
        self._rested = np.zeros((2, size), dtype=np.int64)
        self._low = np.full(size, 255, dtype=np.uint8)  # the least and the most each byte held
        self._high = np.zeros(size, dtype=np.uint8)
        self._watched = 0

    @property
    def watched(self) -> int:
        """How many steps have been watched, by every copy together."""
        return self._watched

    def path(self) -> GroundPath:
        """A watcher for one copy of the game."""
        return GroundPath(self)

    def _add(
        self,
        held: npt.NDArray[np.uint8],
        seen: list[tuple[int, npt.NDArray[np.bool_] | None, npt.NDArray[np.bool_]]],
    ) -> None:
        with self._lock:
            self._watched += 1
            np.minimum(self._low, held, out=self._low)
            np.maximum(self._high, held, out=self._high)
            for axis, in_step, other in seen:
                if in_step is None:
                    self._still[axis] += 1
                    self._rested[axis] += other
                else:
                    self._moving[axis] += 1
                    self._agreed[axis] += in_step
                    self._changed[axis] += other

    def counters(self) -> tuple[GroundCount | None, GroundCount | None]:
        """The byte that counts the view's place from side to side, and the one for up and
        down; None for a way nothing is sure of yet."""
        with self._lock:
            moving, still = tuple(self._moving), tuple(self._still)
            agreed, changed, rested = (
                self._agreed.copy(),
                self._changed.copy(),
                self._rested.copy(),
            )
            spread = self._high.astype(np.int64) - self._low
        return (
            _best(moving[0], still[0], agreed[0], changed[0], rested[0], spread),
            _best(moving[1], still[1], agreed[1], changed[1], rested[1], spread),
        )


def _best(
    moving: int,
    still: int,
    agreed: npt.NDArray[np.int64],
    changed: npt.NDArray[np.int64],
    rested: npt.NDArray[np.int64],
    spread: npt.NDArray[np.int64],
) -> GroundCount | None:
    if moving < LEAST_STEPS or still < LEAST_STEPS:
        return None
    fit = (changed >= CHANGED * moving) & (rested >= SHARE * still)
    good = (agreed >= SHARE * moving) & fit[None, :]
    if not good.any():
        return None
    worth = np.where(good, agreed / moving + rested[None, :] / still, -1.0)
    near = good & (worth >= worth.max() - NEAR_BEST)
    reach = np.where(near, spread[None, :], -1)
    way, address = np.unravel_index(int(np.argmax(reach)), reach.shape)  # the first of the best
    return GroundCount(
        int(address),
        (1, -1)[int(way)],
        moving,
        int(agreed[way, address]),
        still,
        int(rested[address]),
    )


class GroundPath:
    """One copy's watching. Each step it is told how far the picture moved and given the
    memory before and after; it keeps, for every byte, how far the byte's count and the
    picture's travel have come apart since the two were last laid side by side."""

    def __init__(self, finder: GroundFinder) -> None:
        self._finder = finder
        self._apart = np.zeros((2, 2, finder.size), dtype=np.int64)  # axis, sign, byte
        self._since = 0

    def begin(self) -> None:
        """A new try began, or the picture could not tell how far it moved: the count and the
        travel start side by side again."""
        self._apart[:] = 0
        self._since = 0

    def watch(self, shift: tuple[int, int], before: bytes, now: bytes) -> None:
        """One step: the view moved by ``shift`` (right, down) as the memory went from
        ``before`` to ``now``."""
        size = self._finder.size
        if len(before) != size or len(now) != size:
            raise InvalidValueError(f"the finder watches a memory of {size} bytes")
        held = np.frombuffer(now, dtype=np.uint8)
        delta = (held - np.frombuffer(before, dtype=np.uint8).astype(np.int64) + 128) % 256 - 128
        self._since += 1
        if self._since > WINDOW:
            self.begin()
            self._since = 1
        seen: list[tuple[int, npt.NDArray[np.bool_] | None, npt.NDArray[np.bool_]]] = []
        for axis in (0, 1):
            moved = int(shift[axis])
            self._apart[axis, 0] += delta - moved
            self._apart[axis, 1] += delta + moved
            if moved == 0:
                seen.append((axis, None, delta == 0))
            else:
                seen.append((axis, np.abs(self._apart[axis]) <= LAG, delta != 0))
        self._finder._add(held, seen)
