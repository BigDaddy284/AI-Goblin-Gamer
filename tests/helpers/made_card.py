"""A made-up graphics card (T-845) for the made-up corridor (``spike_game``): it plays the game
the same as the copies do, or not, as a test wants."""

from __future__ import annotations

import struct
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from spike_game import DOOR_EVERY, SPIKE_EVERY, Spikes

from ai_goblin_gamer.adapters import StateHandle
from ai_goblin_gamer.adapters.nes_engine import BUTTONS, RAM_SIZE
from ai_goblin_gamer.adapters.swift.program import Kept
from ai_goblin_gamer.adapters.swift.swarm import Found
from ai_goblin_gamer.core import (
    AdapterError,
    Button,
    Capabilities,
    Capability,
    Frame,
    MemoryRegion,
)

RIGHT, UP, A = BUTTONS["P1 Right"], BUTTONS["P1 Up"], BUTTONS["P1 A"]


class EngineSpikes(Spikes):
    """The corridor, with a console's memory and moments laid out as the engine's copies do."""

    def __init__(self) -> None:
        super().__init__()
        self.ram.extend(bytes(RAM_SIZE - len(self.ram)))

    def _do_connect(self) -> Capabilities:
        known = super()._do_connect()
        assert Capability.SAVE_STATES in known.supported
        regions = (MemoryRegion("RAM", RAM_SIZE, False),)
        return Capabilities(known.supported, regions, known.buttons)

    def _do_give_state(self, handle: StateHandle) -> tuple[bytes, Frame]:
        ram, frame = super()._do_give_state(handle)
        return struct.pack("<I", len(ram)) + ram + b"a picture", frame

    def _do_take_state(self, contents: bytes, frame: Frame) -> StateHandle:
        return super()._do_take_state(contents[4 : 4 + RAM_SIZE], frame)

    def _do_load_state_file(self, path: Path) -> None:
        data = path.read_bytes()
        self.ram[:], self.frame = data[:RAM_SIZE], int.from_bytes(data[RAM_SIZE:], "little")


class MadeCard:
    def __init__(
        self, *, other: int | None = None, broken: str = "", useless: bool = False
    ) -> None:
        self.closed, self.stopped, self.ended = False, False, 0
        self.other = other  # a byte that comes out another way here
        self.broken, self.useless = broken, useless  # which question it falls over at
        self.asked: list[str] = []
        self.depths: list[int] = []
        self.seconds: list[float] = []
        self.rests: list[float] = []
        self.left: list[float] = []  # told so in the middle of something
        self.shown: list[int] = []  # how many moments, each time it was shown some
        self.go_on = threading.Event()
        self.go_on.set()
        self.hangs = ""  # the question it never answers until it is ended

    def _is_asked(self, what: str) -> None:
        self.asked.append(what)
        if what == self.broken:
            raise AdapterError("the driver fell over")
        if what == self.hangs:
            ended = self.ended
            while self.ended == ended:
                time.sleep(0.005)
            raise AdapterError("the card's program stopped")

    def open(self, game: Path) -> str:
        self._is_asked("open")
        return "a made-up card"

    def convert(self, held: Sequence[Kept], pads: Any) -> float:
        self._is_asked("convert")
        self.shown.append(len(held))
        return 1.0

    def _play(self, kept: Kept, presses: Any) -> np.ndarray[Any, Any]:
        game = Spikes()
        game.ram = bytearray(kept[1])
        out = np.zeros((len(presses), RAM_SIZE), np.uint8)
        for frame, held in enumerate(presses):
            game.held = frozenset(Button(name) for name, bit in BUTTONS.items() if held & bit)
            game._do_advance_frames(1)
            out[frame] = np.frombuffer(bytes(game.ram), np.uint8)
        if self.other is not None:
            out[:, self.other] ^= 1
        return out

    def show(self, held: Sequence[Kept], pads: Any) -> tuple[Any, Any]:
        self._is_asked("show")
        seen = np.stack([self._play(k, p) for k, p in zip(held, pads, strict=True)])
        return np.full(len(held), pads.shape[1]), seen

    def ends(self, held: Sequence[Kept], pads: Any, frames: Any) -> tuple[Any, Any]:
        self._is_asked("ends")
        seen = np.stack([self._play(k, p) for k, p in zip(held, pads, strict=True)])
        return np.full(len(held), pads.shape[1]), seen[np.arange(len(held)), frames - 1]

    def beam(  # noqa: PLR0913
        self, ask: Any, pads: Any, held: Sequence[Kept], ways: Any, *, seconds: float,
        depth: int, beyond: int, most: int, rest: float,
    ) -> list[Found]:  # fmt: skip
        """Straight on, over every spike and through every door."""
        self._is_asked("beam")
        self.depths.append(depth)
        self.seconds.append(seconds)
        self.rests.append(rest)
        assert self.go_on.wait(30)
        press = {int(bits): move for move, bits in enumerate(pads)}
        found = []
        for begin, kept in enumerate(held):
            x, moves = int.from_bytes(kept[1][0x10:0x12], "little"), []
            for _ in range(depth):
                if self.useless:
                    moves.append(press[RIGHT])  # into every spike
                    continue
                if x % DOOR_EVERY == DOOR_EVERY - 2:
                    moves.append(press[UP])
                    x += 2
                    continue
                moves.append(press[RIGHT | A])
                x = min(x + 8, x - x % DOOR_EVERY + DOOR_EVERY - 2)
            found.append(Found(begin, tuple(moves), 0.0, 0.0, 0))
        return found[:most]

    def pace(self) -> tuple[float, float]:
        return 1_234_000.0, 2_345_000.0

    def leave(self, rest: float) -> None:
        self.left.append(rest)

    def stop(self) -> None:
        self.stopped = True

    def end(self) -> None:
        self.ended += 1

    def close(self) -> None:
        self.closed = True
        self.end()


__all__ = ["SPIKE_EVERY", "EngineSpikes", "MadeCard"]
