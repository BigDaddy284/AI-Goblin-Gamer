"""What changed on screen, where, and how much (no game knowledge, pixels only)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ai_goblin_gamer.adapters import ScreenImage
from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.observation.recording import Recording

Box = tuple[int, int, int, int]  # x, y, width, height
FRACTIONS_AT_ONCE = 64  # pairs of screens compared in one go by ``ScreenChanges.fractions``


def screen_array(image: ScreenImage) -> npt.NDArray[np.uint8]:
    """The screen as a (height, width, 3) array."""
    return np.frombuffer(image.pixels, dtype=np.uint8).reshape(image.height, image.width, 3)


def _check_tolerance(tolerance: int) -> int:
    if isinstance(tolerance, bool) or not isinstance(tolerance, int) or not 0 <= tolerance < 255:
        raise InvalidValueError(f"tolerance must be an integer 0-254, got {tolerance!r}")
    return tolerance


def _changed_mask(
    a: npt.NDArray[np.uint8], b: npt.NDArray[np.uint8], tolerance: int
) -> npt.NDArray[np.bool_]:
    difference = np.abs(a.astype(np.int16) - b.astype(np.int16))
    mask: npt.NDArray[np.bool_] = np.any(difference > tolerance, axis=2)
    return mask


def _box(mask: npt.NDArray[np.bool_]) -> Box | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = int(np.min(xs)), int(np.max(xs)), int(np.min(ys)), int(np.max(ys))
    return x0, y0, x1 - x0 + 1, y1 - y0 + 1


@dataclass(frozen=True, slots=True)
class ScreenDiff:
    changed: int
    total: int
    box: Box | None

    @property
    def fraction(self) -> float:
        return self.changed / self.total


def diff_screens(a: ScreenImage, b: ScreenImage, tolerance: int = 0) -> ScreenDiff:
    """How two screens differ. A pixel changed if any channel moved by more than ``tolerance``."""
    _check_tolerance(tolerance)
    if (a.width, a.height) != (b.width, b.height):
        raise InvalidValueError(
            f"screens differ in size: {a.width}x{a.height} vs {b.width}x{b.height}"
        )
    mask = _changed_mask(screen_array(a), screen_array(b), tolerance)
    return ScreenDiff(int(mask.sum()), a.width * a.height, _box(mask))


class ScreenChanges:
    """Change analysis over the screens of a recording, pairing consecutive captured screens."""

    def __init__(self, recording: Recording, tolerance: int = 0) -> None:
        self.tolerance = _check_tolerance(tolerance)
        records = recording.records  # one copy, not one for each screen (T-736, step 3's speed)
        self.indices = tuple(i for i, r in enumerate(records) if r.screen is not None)
        self._screens = [records[i].screen for i in self.indices]

    @property
    def pairs(self) -> int:
        return max(0, len(self._screens) - 1)

    def _pair(self, k: int) -> tuple[ScreenImage, ScreenImage]:
        a, b = self._screens[k], self._screens[k + 1]
        assert a is not None
        assert b is not None
        return a, b

    def _same_size(self, k: int) -> bool:
        a, b = self._pair(k)
        return (a.width, a.height) == (b.width, b.height)

    def fractions(self) -> tuple[float, ...]:
        """Changed fraction for each consecutive pair (1.0 when the screen size changed)."""
        # diff_screens' fraction for each pair, without the box it also finds, worked out for
        # a run of up to FRACTIONS_AT_ONCE pairs of one size at a time (pairs of one size in a
        # row are screens of one size): the same changed pixels counted, divided by the same
        # total (T-736, step 3's speed).
        out: list[float] = []
        k = 0
        while k < self.pairs:
            if not self._same_size(k):
                out.append(1.0)
                k += 1
                continue
            end = k + 1
            while end < self.pairs and end - k < FRACTIONS_AT_ONCE and self._same_size(end):
                end += 1
            run = [self._pair(i)[0] for i in range(k, end)] + [self._pair(end - 1)[1]]
            wide = np.stack([screen_array(screen) for screen in run]).astype(np.int16)
            changed = np.any(np.abs(wide[1:] - wide[:-1]) > self.tolerance, axis=3)
            total = run[0].width * run[0].height
            out.extend(int(n) / total for n in changed.sum(axis=(1, 2)))
            k = end
        return tuple(out)

    def scene_cuts(self, threshold: float = 0.5) -> tuple[int, ...]:
        """Record indices where at least ``threshold`` of the screen changed since the last one."""
        if (
            not isinstance(threshold, int | float)
            or isinstance(threshold, bool)
            or not 0 < threshold <= 1
        ):
            raise InvalidValueError(f"threshold must be in (0, 1], got {threshold!r}")
        return tuple(
            self.indices[k + 1]
            for k, fraction in enumerate(self.fractions())
            if fraction >= threshold
        )

    def static_mask(self) -> npt.NDArray[np.bool_]:
        """Pixels that never changed across all captured screens (all must share one size)."""
        if not self._screens:
            raise InvalidValueError("the recording has no screens")
        first = self._screens[0]
        assert first is not None
        if any(
            s is not None and (s.width, s.height) != (first.width, first.height)
            for s in self._screens
        ):
            raise InvalidValueError("screen size changed during the recording")
        static = np.ones((first.height, first.width), dtype=bool)
        for k in range(self.pairs):
            a, b = self._pair(k)
            static &= ~_changed_mask(screen_array(a), screen_array(b), self.tolerance)
        return static

    def motion_box(self) -> Box | None:
        """The box covering every pixel that ever changed, or None if nothing moved."""
        return _box(~self.static_mask())
