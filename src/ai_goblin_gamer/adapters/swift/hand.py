"""A moment kept by EmuHawk's NES engine, as the card's machine takes it (T-842).

The engine lays a moment out the same way for every game: the processor's registers, the
picture chip's, the board's, the console's memory, and at the end the cartridge's own memory.
Whether it is right is not taken on trust: the memory must be found where it is said to be, and
the lab compares the card with the engine, frame by frame, before it goes by it.
"""

from __future__ import annotations

import struct
from typing import Any

import numpy as np

from ai_goblin_gamer.adapters.swift.swarm import RAM_SIZE
from ai_goblin_gamer.core import AdapterError

__all__ = ["BOARDS", "hand_over"]

_CPU, _PICTURE, _BOARD = 8, 16, 156  # where the registers of each begin
BOARDS = {0: 0, 1: 6, 4: 15}  # which boards, and how many bytes the engine keeps for them


def _board(mapper: int, kept: bytes, size: int) -> bytes:
    """The board's registers in the order of ratnes/machine.h, from the engine's."""
    if mapper == 1:
        control, chars, chars_too, program, count, shift = kept
        return bytes([shift, count, control, chars, chars_too, program, 0, 0])
    if mapper == 4:
        banks, select, mirror, protect = kept[:8], kept[8], kept[9], kept[10]
        counter, latch, on = kept[11:14]
        # The engine leaves the cartridge's memory on where the game never says anything of it.
        now = bytes([select, mirror, protect or 0x80, latch, on, 0, counter, 0])
        return now + bytes([banks[0] & 0xFE, banks[1] & 0xFE]) + banks[2:]
    return bytes(size)


def hand_over(state: bytes, memory: bytes, mapper: int, kind: np.dtype[Any]) -> Any:
    """``state``: the engine's, kept between two frames; ``memory``: the console's then;
    ``kind``: ``Swarm.state``."""
    if mapper not in BOARDS:
        raise AdapterError(f"moments of board {mapper} can't go to the card")
    at = _BOARD + BOARDS[mapper]
    if len(memory) != RAM_SIZE or state[at : at + RAM_SIZE] != memory:
        raise AdapterError("the engine keeps its moments another way than the lab knows")
    machine = np.zeros((), kind)
    pc, s, p, a, x, y = struct.unpack_from("<HBBBBB", state, _CPU)
    for name, value in (("pc", pc), ("s", s), ("p", p), ("a", a), ("x", x), ("y", y)):
        machine[name] = value
    machine["ram"] = np.frombuffer(memory, np.uint8)
    machine["ctrl"], machine["mask"] = state[_PICTURE], state[_PICTURE + 1]
    machine["nmi"] = state[_PICTURE] >> 7
    machine["quiet"] = 1
    board = _board(mapper, state[_BOARD:at], machine["b"].size)
    machine["b"] = np.frombuffer(board, np.uint8)
    if "wram" in (kind.names or ()):
        size = machine["wram"].size
        machine["wram"] = np.frombuffer(state[-size:], np.uint8)
    return machine
