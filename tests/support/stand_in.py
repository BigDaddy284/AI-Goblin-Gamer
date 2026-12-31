"""A stand-in for a graphics card (T-843), and the tests' own cartridge on it.

The card is reached through OpenCL, and any device of that plays the same: here it is the
processor (PoCL on Linux, Intel's runtime on Windows, both from ``.[dev]``)."""

from __future__ import annotations

import os
import struct
import sys
from typing import Any

import numpy as np
import pytest
from cartridge import cartridge_bytes

from ai_goblin_gamer.adapters.swift.swarm import any_device, ask_type, state_type, way_type

RIGHT, LEFT, A = 0x80, 0x40, 0x01


# On GitHub they always run: with no stand-in there they fail rather than be passed over.
needs_opencl = pytest.mark.skipif(
    any_device() is None and "CI" not in os.environ,
    reason="no OpenCL device here (they come with .[dev])",
)
# The card's own program, on the stand-in.
COMMAND = [
    sys.executable,
    "-c",
    "from ai_goblin_gamer.adapters.swift.program import main; main(stand_in=True)",
]

__all__ = [
    "COMMAND",
    "LEFT",
    "RIGHT",
    "A",
    "any_device",
    "ask",
    "cartridge_bytes",
    "kept",
    "needs_opencl",
    "waiting",
    "way",
]


def waiting(count: int = 1, **memory: int) -> Any:
    """The tests' cartridge as it waits for the next frame, ``count`` times: ``at_16=5`` puts 5
    into byte 16 of its memory."""
    held = np.zeros(count, state_type(0, 8))
    held["pc"], held["s"], held["p"], held["ctrl"], held["nmi"] = 0x8038, 0xFF, 0x24, 0x80, 1
    held["mask"] = 0x1E  # as if it showed a picture
    for name, value in memory.items():
        held["ram"][:, int(name.removeprefix("at_"))] = value
    return held


def ask(**said: Any) -> Any:
    """What a search is asked to go by; nothing pays unless it is said."""
    asked = np.zeros((), ask_type)
    asked["hold"], asked["pads"] = 4, 1
    asked["count_at"], asked["foe_at"] = -1, -1
    asked["count_sign"] = 1
    asked["furthest_step"], asked["place_ground"], asked["place_sure"] = 64, 16, 60
    asked["settled"], asked["care"], asked["place_worth"] = 3, 1, 1000
    asked["health_worth"], asked["foe_worth"], asked["level"] = 150, 150, 5
    asked["points_most"], asked["stretch"], asked["next_foe"] = 5, 0, 64
    for name, value in said.items():
        asked[name] = value
    return asked


def way(count: int = 1, **said: Any) -> Any:
    ways = np.zeros(count, way_type)
    ways["share"], ways["health"], ways["foe_at"] = 1, 1, -1e9
    for name, value in said.items():
        ways[name] = value
    return ways


def kept(**memory: int) -> tuple[bytes, bytes]:
    """The same moment as ``waiting``'s, laid out as EmuHawk's engine keeps one."""
    ram = waiting(1, **memory)["ram"][0].tobytes()
    head = bytearray(b"\xee" * 156)
    struct.pack_into("<HBBBBB", head, 8, 0x8038, 0xFF, 0x24, 0, 0, 0)
    head[16:18] = 0x80, 0x1E
    return bytes(head) + ram + b"\xee" * 64, ram
