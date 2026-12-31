"""T-842: a moment of EmuHawk's engine as the card takes it. Made-up moments only."""

from __future__ import annotations

import numpy as np
import pytest
from stand_in import kept, waiting

from ai_goblin_gamer.adapters.swift.hand import BOARDS, hand_over
from ai_goblin_gamer.adapters.swift.swarm import RAM_SIZE, state_type
from ai_goblin_gamer.core import AdapterError

RAM = bytes(np.random.default_rng(3).integers(0, 256, RAM_SIZE, np.uint8))


def _state(mapper: int, board: bytes, tail: bytes = b"") -> bytes:
    assert len(board) == BOARDS[mapper]
    head = bytearray(156)
    head[8:15] = 0x34, 0x92, 0xF1, 0xA5, 7, 8, 9  # pc, s, p, a, x, y
    head[16], head[17] = 0x90, 0x1E
    return bytes(head) + board + RAM + tail


def test_the_registers_and_the_memory_go_over() -> None:
    made = hand_over(_state(0, b""), RAM, 0, state_type(0, 8))
    assert [int(made[n]) for n in ("pc", "s", "p", "a", "x", "y")] == [
        *(0x9234, 0xF1, 0xA5, 7, 8, 9)
    ]
    assert (int(made["ctrl"]), int(made["mask"]), int(made["nmi"])) == (0x90, 0x1E, 1)
    assert made["ram"].tobytes() == RAM


def test_board_1_in_the_cards_order_and_the_cartridges_own_memory() -> None:
    own = bytes(range(256)) * 32
    board = bytes([0x1E, 2, 3, 5, 4, 0x10])  # control, two of characters, program, count, shift
    kind = state_type(8192, 8)
    made = hand_over(_state(1, board, b"between" + own), RAM, 1, kind)
    assert made["b"].tolist() == [0x10, 4, 0x1E, 2, 3, 5, 0, 0]
    assert made["wram"].tobytes() == own


@pytest.mark.parametrize(("protect", "now"), [(0, 0x80), (0xC0, 0xC0)])
def test_board_4_in_the_cards_order(protect: int, now: int) -> None:
    banks = bytes([1, 3, 4, 5, 6, 7, 8, 9])
    board = banks + bytes([0x46, 1, protect, 17, 33, 1, 0])
    made = hand_over(_state(4, board), RAM, 4, state_type(0, 16))
    assert made["b"].tolist() == [0x46, 1, now, 33, 1, 0, 17, 0, 0, 2, *banks[2:]]


def test_a_board_it_does_not_know_and_memory_that_is_not_there_are_refused() -> None:
    kind = state_type(0, 8)
    with pytest.raises(AdapterError, match="board 2"):
        hand_over(_state(0, b""), RAM, 2, kind)
    with pytest.raises(AdapterError, match="another way"):
        hand_over(_state(0, b""), RAM[::-1], 0, kind)
    with pytest.raises(AdapterError, match="another way"):
        hand_over(_state(0, b""), RAM[:100], 0, kind)
    with pytest.raises(AdapterError, match="another way"):
        hand_over(b"", RAM, 0, kind)


def test_the_tests_kept_moment_is_their_waiting_one() -> None:
    made, meant = hand_over(*kept(at_16=5), 0, state_type(0, 8)), waiting(at_16=5)[0]
    for name in ("pc", "s", "p", "a", "x", "y", "ctrl", "mask", "nmi", "ram"):
        assert np.array_equal(made[name], meant[name]), name
