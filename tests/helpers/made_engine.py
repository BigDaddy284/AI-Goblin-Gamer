"""A made-up engine for the tests of practice without EmuHawk (T-816): a view that slides over
a made-up picture, behind the functions of EmuHawk's NES engine. No game's facts. Run as a
program it serves the app as a practice copy's program does; the "library's" name says what
goes wrong with it."""

from __future__ import annotations

import os
import struct
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import zstandard

from ai_goblin_gamer.adapters.nes_engine import (
    BUTTONS,
    HEIGHT,
    PICTURES,
    RAM_SIZE,
    WIDTH,
    main,
)
from ai_goblin_gamer.core import AdapterError

GAME = b"a made-up game"
AT, CLOCK, LIVES = 0x10, 0x11, 0x20
START = 100
PLAIN = (40, 40 + 4 * (PICTURES + 4))  # frames the picture says nothing in, of "plain"
WALL = np.random.default_rng(816).integers(0, 256, (HEIGHT // 8, 4096 // 8, 3), np.uint8)
WALL = WALL.repeat(8, axis=0).repeat(8, axis=1)
COMMAND = [sys.executable, str(Path(__file__).resolve())]


class MadeEngine:
    """Right and Left slide the view 2 a frame; B costs a life."""

    def __init__(self, library: Path, game: bytes) -> None:
        self.kind = library.name
        if game != GAME:
            raise AdapterError("Unsupported mapper")
        if self.kind == "prints":
            os.write(1, b"[engine] a line on the standard output\n")
            print("another", flush=True)
        self.at, self.clock, self.lives = START, 0, 3

    def frames(self, held: int, count: int) -> None:
        if self.kind == "hangs" and self.clock > 3:
            time.sleep(60)
        if self.kind == "dies" and self.clock > 3:
            os._exit(3)
        for _ in range(count):
            self.clock += 1
            self.at += 2 * (bool(held & BUTTONS["P1 Right"]) - bool(held & BUTTONS["P1 Left"]))
            self.at = max(0, min(3000, self.at))
        if held & BUTTONS["P1 B"]:
            self.lives = max(0, self.lives - 1)

    def picture(self) -> bytes:
        if self.kind == "plain" and PLAIN[0] <= self.clock < PLAIN[1]:
            return b"\x40" * (WIDTH * HEIGHT * 3)
        return bytes(WALL[:, self.at : self.at + WIDTH].tobytes())

    def ram(self) -> bytes:
        memory = bytearray(RAM_SIZE)
        memory[AT], memory[CLOCK], memory[LIVES] = self.at % 256, self.clock % 256, self.lives
        return bytes(memory)

    def save(self) -> bytes:
        return struct.pack("<III", self.at, self.clock, self.lives)

    def load(self, state: bytes) -> None:
        self.at, self.clock, self.lives = struct.unpack("<III", state)


def start_file(
    path: Path, at: int = START, clock: int = 50, lives: int = 3, *, packed: bool = True
) -> Path:
    """A moment kept the way EmuHawk keeps one: a zip whose Core part is a length and the
    engine's state, with more behind it, packed once more (``packed``) by the later ones."""
    state = struct.pack("<III", at, clock, lives)
    with zipfile.ZipFile(path, "w") as kept:
        kept.writestr("BizState 1.0", "2")
        core = struct.pack("<I", len(state)) + state + b"\0" * 9
        if packed:
            kept.writestr("Core.bin.zst", zstandard.ZstdCompressor().compress(core))
        else:
            kept.writestr("Core.bin", core)
        kept.writestr("Input Log.txt", "nothing")
    return path


if __name__ == "__main__":
    sys.exit(main(MadeEngine))
