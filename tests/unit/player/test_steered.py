"""T-843: which bytes say where the player is, by trying. Made-up memories only."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from ai_goblin_gamer.player.steered import FRAMES, steered

Memory = npt.NDArray[np.uint8]
X, Y, CLOCK, NOISE, VIEW, STACK = 0x20, 0x21, 0x22, 0x23, 0x24, 0x120
MOMENTS = 4
T = np.arange(1, FRAMES + 1)


def _memory() -> Memory:
    seen = np.zeros((MOMENTS, FRAMES, 512), np.uint8)
    seen[:, :, X], seen[:, :, Y] = 250, 100  # near a byte's end: it goes round
    seen[:, :, CLOCK] = T
    seen[:, :, NOISE] = np.random.default_rng(2).integers(0, 256, (MOMENTS, FRAMES))
    return seen


def _held(address: int, step: Memory | npt.NDArray[np.int64], moments: int = MOMENTS) -> Memory:
    seen = _memory()
    seen[:moments, :, address] = (seen[:moments, :, address].astype(int) + step) % 256
    return seen


JUMP = -np.minimum(T, FRAMES - T)  # up and down again


def test_the_byte_that_goes_with_the_pad_and_the_one_that_jumps() -> None:
    others = np.stack([_memory(), _held(Y, JUMP)])
    assert steered(_memory(), _held(X, -T), _held(X, T), others) == (X, Y)


def test_no_byte_no_answer() -> None:
    still = _memory()
    assert steered(still, still, still, still[None]) == ()


def test_one_that_goes_the_same_way_with_both_is_no_place() -> None:
    assert steered(_memory(), _held(X, T), _held(X, T), _memory()[None]) == ()


def test_one_that_leaps_or_barely_moves_is_no_place() -> None:
    leaps = np.where(T > 9, 60, 0)
    assert steered(_memory(), _held(X, -leaps), _held(X, leaps), _memory()[None]) == ()
    little = np.minimum(T, 3)
    assert steered(_memory(), _held(X, -little), _held(X, little), _memory()[None]) == ()


def test_the_stack_is_no_place() -> None:
    assert steered(_memory(), _held(STACK, -T), _held(STACK, T), _memory()[None]) == ()


def test_one_moment_in_four_is_too_few() -> None:
    assert steered(_memory(), _held(X, -T, 1), _held(X, T, 1), _memory()[None]) == ()
    assert steered(_memory(), _held(X, -T, 2), _held(X, T, 2), _memory()[None]) == (X,)


def test_of_two_that_go_as_often_the_one_that_goes_furthest() -> None:
    left, right = _held(X, -2 * T), _held(X, 2 * T)
    left[:, :, VIEW], right[:, :, VIEW] = 100 - T, 100 + T
    still = _memory()
    still[:, :, VIEW] = 100
    others = _memory()
    others[:, :, VIEW] = 100
    assert steered(still, left, right, others[None])[0] == X
