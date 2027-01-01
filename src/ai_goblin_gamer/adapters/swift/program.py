"""The graphics card's own small program (T-844): the card is asked from there, so that a driver
that falls over takes only that program with it, and the app goes on as it would without a card.

``serve`` is the program's side and ``CardProgram`` the app's. They speak over the program's
standard input and output, one question at a time; nothing else is connected to. The moments go
over as the emulator's engine keeps them.
"""

from __future__ import annotations

import contextlib
import os
import pickle
import queue
import struct
import subprocess
import sys
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, BinaryIO, Protocol

import numpy as np

from ai_goblin_gamer.adapters.nes_engine import game_file
from ai_goblin_gamer.adapters.swift.cartridge import read
from ai_goblin_gamer.adapters.swift.hand import hand_over
from ai_goblin_gamer.adapters.swift.swarm import (
    Found,
    Swarm,
    any_device,
    best_device,
    opencl,
    whole_text,
)
from ai_goblin_gamer.core import AdapterError

__all__ = ["FLAG", "Card", "CardProgram", "Kept", "card_line", "main", "program", "serve"]

FLAG = "--card-search"
_HEAD = struct.Struct("<Q")
_PIPE = 1 << 20
_MOST = 1 << 31  # no question or answer is near as long: it was something else that was said

Kept = tuple[bytes, bytes]  # a moment: the engine's state of it, and the console's memory
Array = Any


class Card(Protocol):
    """What the lab asks of a card with a game on it. Any of it may raise an ``AdapterError``."""

    def open(self, game: Path) -> str:
        """The card's name, once it has the game."""

    def convert(self, held: Sequence[Kept], pads: Array) -> float:
        """Convert the program by what it does from there; the share of it that is converted."""

    def show(self, held: Sequence[Kept], pads: Array) -> tuple[Array, Array]:
        """How many frames could be played, and the memory after each."""

    def ends(self, held: Sequence[Kept], pads: Array, frames: Array) -> tuple[Array, Array]:
        """The same, with the memory only after so many frames of each."""

    def beam(  # noqa: PLR0913
        self,
        ask: Array,
        pads: Array,
        held: Sequence[Kept],
        ways: Array,
        *,
        seconds: float,
        depth: int,
        beyond: int,
        most: int,
        rest: float,
    ) -> list[Found]: ...

    def pace(self) -> tuple[float, float]:
        """The game's frames it plays in a second, as last seen: all in all, and by the card
        alone, without the picking between its turns."""

    def stop(self) -> None:
        """Let go of the question that is being answered: it is answered with nothing."""

    def leave(self, rest: float) -> None:
        """Leave the card to others for this share of the time, from now on in the look that it
        is at."""

    def end(self) -> None:
        """Let go of the card, whatever it is doing; ``open`` begins anew."""

    def close(self) -> None:
        """The same, for good."""


class _Served:
    """The program's side of each question."""

    def __init__(self, stand_in: bool, stopped: Callable[[], bool]) -> None:
        self._stand_in, self._stopped = stand_in, stopped
        self._swarm: Swarm | None = None
        self._board = 0

    def hello(self) -> str:
        opencl()  # whether it is in this copy
        whole_text()
        card = any_device() if self._stand_in else best_device()
        return "" if card is None else str(card.name).strip()

    def open(self, game: Path) -> str:
        cartridge = read(game_file(Path(game)))
        if self._stand_in:  # a processor has no desktop to draw meanwhile
            self._swarm = Swarm(cartridge, any_device(), at_once=0.5)
        else:
            self._swarm = Swarm(cartridge)
        self._board = cartridge.mapper
        return self._swarm.name

    def _held(self, held: Sequence[Kept]) -> tuple[Swarm, Array]:
        if self._swarm is None:
            raise AdapterError("no game is on the card")
        kind = self._swarm.state
        return self._swarm, np.array([hand_over(*kept, self._board, kind) for kept in held], kind)

    def convert(self, held: Sequence[Kept], pads: Array) -> float:
        swarm, states = self._held(held)
        swarm.convert(states, pads)
        return swarm.converted

    def show(self, held: Sequence[Kept], pads: Array) -> tuple[Array, Array]:
        swarm, states = self._held(held)
        return swarm.show(states, pads)

    def ends(self, held: Sequence[Kept], pads: Array, frames: Array) -> tuple[Array, Array]:
        swarm, states = self._held(held)
        return swarm.ends(states, pads, frames)

    def beam(
        self, ask: Array, pads: Array, held: Sequence[Kept], ways: Array, **how: Any
    ) -> list[Found]:
        swarm, states = self._held(held)
        return swarm.beam(ask, pads, states, ways, stop=self._stopped, **how)

    def leave(self, rest: float) -> None:
        if self._swarm is not None:
            self._swarm.leave(rest)

    def pace(self) -> tuple[float, float]:
        swarm = self._swarm
        return (0.0, 0.0) if swarm is None else (float(swarm.speed), float(swarm.alone))


def _send(where: BinaryIO, what: object) -> None:
    said = pickle.dumps(what, protocol=pickle.HIGHEST_PROTOCOL)
    where.write(_HEAD.pack(len(said)) + said)
    where.flush()


def _hear(where: BinaryIO) -> Any:
    head = where.read(_HEAD.size)
    if len(head) != _HEAD.size:
        raise EOFError
    size = _HEAD.unpack(head)[0]
    said = where.read(size) if size < _MOST else b""
    if len(said) != size:
        raise EOFError
    return pickle.loads(said)


def serve(asks: BinaryIO, answers: BinaryIO, *, stand_in: bool = False) -> None:
    """Answer questions until there are no more."""
    waiting: queue.Queue[tuple[str, tuple[Any, ...], dict[str, Any]] | None] = queue.Queue()
    stop = threading.Event()

    def listen() -> None:
        with contextlib.suppress(EOFError, OSError, ValueError):
            while True:
                name, given, how = _hear(asks)
                if name == "stop":
                    stop.set()
                elif name == "leave":  # as it works: it is no question, and has no answer
                    served.leave(*given)
                else:
                    stop.clear()
                    waiting.put((name, given, how))
        stop.set()
        waiting.put(None)

    served = _Served(stand_in, stop.is_set)
    threading.Thread(target=listen, name="card questions", daemon=True).start()
    while (asked := waiting.get()) is not None:
        name, given, how = asked
        try:
            if name not in ("hello", "open", "convert", "show", "ends", "beam", "pace"):
                raise AdapterError(f"unknown question {name!r}")
            said = (True, getattr(served, name)(*given, **how))
        except Exception as exc:  # whatever it is, the app is told and goes on without a card
            said = (False, str(exc) or repr(exc))
        _send(answers, said)


def main(*, stand_in: bool = False) -> int:
    sys.stdout.flush()
    with os.fdopen(os.dup(1), "wb") as answers, contextlib.suppress(OSError, KeyboardInterrupt):
        nowhere = os.open(os.devnull, os.O_WRONLY)  # drivers print on the standard output too
        os.dup2(nowhere, 1)
        os.close(nowhere)
        serve(sys.stdin.buffer, answers, stand_in=stand_in)
    return 0


def program() -> list[str]:
    """What starts it: this app itself, asked for that part of it."""
    if getattr(sys, "frozen", False):  # the Windows build
        return [sys.executable, FLAG]
    return [sys.executable, "-m", "ai_goblin_gamer", FLAG]


class CardProgram:
    """The app's side: ``Card``, for one thread at a time but for ``stop`` and ``close``."""

    def __init__(
        self,
        *,
        command: Sequence[str] | None = None,
        starter: Callable[..., Any] = subprocess.Popen,
        options: dict[str, Any] | None = None,
    ) -> None:
        self._command = list(command) if command is not None else program()
        self._starter, self._options = starter, dict(options or {})
        self._program: Any = None
        self._closed = False
        self._writing = threading.Lock()

    def _start(self) -> None:
        self.end()
        given = {**os.environ, "OPENBLAS_NUM_THREADS": "1"}
        try:
            self._program = self._starter(
                self._command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=_PIPE,
                env=given,
                **self._options,
            )
        except OSError as exc:
            raise AdapterError(f"the card's program could not be started: {exc}") from exc
        if self._closed:
            self.close()

    def _ask(self, name: str, *given: Any, **how: Any) -> Any:
        program = self._program
        if program is None:
            raise AdapterError("the card's program is not running")
        try:
            with self._writing:
                _send(program.stdin, (name, given, how))
            well, said = _hear(program.stdout)
        except (EOFError, OSError, ValueError, pickle.UnpicklingError) as exc:
            if self._program is program:  # and not one begun since
                self.end()
            raise AdapterError("the card's program stopped") from exc
        if not well:
            raise AdapterError(str(said))
        return said

    def hello(self) -> str:
        """The graphics card's name; nothing where there is none."""
        self._start()
        return str(self._ask("hello"))

    def open(self, game: Path) -> str:
        self._start()
        return str(self._ask("open", game))

    def convert(self, held: Sequence[Kept], pads: Array) -> float:
        return float(self._ask("convert", list(held), pads))

    def show(self, held: Sequence[Kept], pads: Array) -> tuple[Array, Array]:
        played, seen = self._ask("show", list(held), pads)
        return played, seen

    def ends(self, held: Sequence[Kept], pads: Array, frames: Array) -> tuple[Array, Array]:
        played, seen = self._ask("ends", list(held), pads, frames)
        return played, seen

    def beam(
        self, ask: Array, pads: Array, held: Sequence[Kept], ways: Array, **how: Any
    ) -> list[Found]:
        found: list[Found] = self._ask("beam", ask, pads, list(held), ways, **how)
        return found

    def pace(self) -> tuple[float, float]:
        whole, alone = self._ask("pace")
        return whole, alone

    def stop(self) -> None:
        self._tell("stop")

    def leave(self, rest: float) -> None:
        self._tell("leave", rest)

    def _tell(self, name: str, *given: Any) -> None:
        """What has no answer, whatever it is busy with."""
        program = self._program
        if program is not None:
            with contextlib.suppress(OSError, ValueError), self._writing:
                _send(program.stdin, (name, given, {}))

    def close(self) -> None:
        self._closed = True
        self.end()

    def end(self) -> None:
        program, self._program = self._program, None
        if program is None:
            return
        with contextlib.suppress(OSError):
            program.kill()
        try:
            program.wait(timeout=5)
        except Exception:  # stuck in its driver: its pipes may be held by who waits for it
            return
        for pipe in (program.stdin, program.stdout):
            with contextlib.suppress(OSError, ValueError):
                pipe.close()


def card_line(command: Sequence[str] | None = None, *, most: float = 60.0) -> str:
    """Start the card's program and hear from it, with no game: what it says of the card. An
    ``AdapterError`` says what is wrong with this copy of the app (``--self-check``)."""
    card = CardProgram(command=command)
    late = threading.Timer(most, card.close)  # a driver may never answer
    late.start()
    try:
        name = card.hello()
    finally:
        late.cancel()
        card.close()
    return f"{name} can help the search" if name else "no graphics card for it: it does without"
