"""A practice copy on EmuHawk's NES engine, from the app's side (T-816).

``EngineAdapter`` starts the copy's own small program (``nes_engine``) and talks to it over
its standard input and output. It offers what practice needs and no more: no memory writes,
no speed, no power-on. A copy whose program ends, says something else than an answer, or does
not answer in time is an ``AdapterError``, and its program is ended.
"""

from __future__ import annotations

import contextlib
import os
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ai_goblin_gamer.adapters.base import ScreenImage, SharesStates, StateHandle
from ai_goblin_gamer.adapters.nes_engine import BUTTONS, HEIGHT, RAM_SIZE, WIDTH
from ai_goblin_gamer.adapters.pc_speed import full_speed
from ai_goblin_gamer.adapters.small import SIDE
from ai_goblin_gamer.core import (
    AdapterError,
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
)

__all__ = ["FLAG", "EngineAdapter", "EngineScreen", "program", "try_program"]

FLAG = "--practice-engine"
RAM = "RAM"
SYSTEM = "NES"
SUPPORTED = frozenset(
    {
        Capability.READ_MEMORY,
        Capability.SCREEN,
        Capability.INPUT,
        Capability.FRAME_ADVANCE,
        Capability.SAVE_STATES,
        Capability.STATE_FILES,
    }
)
_HEAD = struct.Struct("<cI")
_SMALL = 3 * SIDE * SIDE
_SHOWN = 4 + RAM_SIZE + _SMALL
_BIG = WIDTH * HEIGHT * 3
_MOST = 1 << 20  # bytes of an answer: anything longer is not one
_PIPE = 1 << 16  # bytes read at once: a whole answer to a step

Starter = Callable[..., Any]


def program() -> list[str]:
    """What starts a practice copy's program: this app itself, asked for that part of it."""
    if getattr(sys, "frozen", False):  # the Windows build
        return [sys.executable, FLAG]
    return [sys.executable, "-m", "ai_goblin_gamer", FLAG]


def try_program(command: Sequence[str] | None = None) -> None:
    """Start a practice copy's program and hear from it, with no game: an ``AdapterError``
    says why that can't be done (``--self-check``)."""
    copy = EngineAdapter(Path(), Path(), command=command)
    try:
        copy._start()
        copy._ask(b"H")
    finally:
        copy.close()


class EngineScreen(ScreenImage):
    """A copy's picture, which stays with the copy's program until somebody looks at it. The
    program keeps its latest few; looking at one it no longer has is an ``AdapterError``. Once
    looked at it is kept here."""

    __slots__ = ("_copy", "_number", "_program", "_seen")
    _copy: EngineAdapter
    _program: Any  # the one that made it: a copy started again knows nothing of it
    _number: int
    _seen: bytes | None

    def __init__(self, copy: EngineAdapter, number: int, small: Any) -> None:
        for name, value in (
            ("width", WIDTH),
            ("height", HEIGHT),
            ("small", small),
            ("_copy", copy),
            ("_program", copy._program),
            ("_number", number),
            ("_seen", None),
        ):
            object.__setattr__(self, name, value)

    def _ask(self, what: bytes, more: bytes) -> bytes:
        if self._copy._program is not self._program:
            raise AdapterError("the picture is gone with the practice copy it came from")
        return self._copy._ask(what, more)

    @property
    def pixels(self) -> bytes:
        seen = self._seen
        if seen is None:
            seen = self._ask(b"G", struct.pack("<I", self._number))
            if len(seen) != _BIG:
                raise AdapterError("the practice engine gave a wrong answer")
            object.__setattr__(self, "_seen", seen)
        return seen

    def moved_since(self, before: ScreenImage) -> tuple[int, int] | None:
        """Worked out by the copy's program, on its own processor time, where it has both."""
        if (
            not isinstance(before, EngineScreen)
            or before._program is not self._program
            or before._seen is not None
        ):
            return super().moved_since(before)
        said = self._ask(b"V", struct.pack("<II", before._number, self._number))
        if len(said) not in (0, 8):
            raise AdapterError("the practice engine gave a wrong answer")
        if not said:
            return None
        right, down = struct.unpack("<ii", said)
        return right, down

    def __repr__(self) -> str:  # fetches nothing
        return f"EngineScreen({self.width}, {self.height}, number {self._number})"

    def __reduce__(self) -> tuple[Any, ...]:
        return ScreenImage, (self.width, self.height, self.pixels, self.small)

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, ScreenImage):
            return NotImplemented
        sizes = (self.width, self.height) == (other.width, other.height)
        return sizes and self.pixels == other.pixels

    def __hash__(self) -> int:
        return hash((self.width, self.height, self.pixels))


class EngineAdapter(SharesStates):
    def __init__(
        self,
        library: Path,
        game: Path,
        *,
        command: Sequence[str] | None = None,
        reply_timeout: float = 30.0,
        starter: Starter = subprocess.Popen,
        options: dict[str, Any] | None = None,
        quicken: Callable[[int], object] = full_speed,
    ) -> None:
        super().__init__()
        self._library, self._path = library, game
        self._command = list(command) if command is not None else program()
        self._timeout = float(reply_timeout)
        self._starter, self._options = starter, dict(options or {})
        self._quicken = quicken
        self._program: Any = None
        self.failed = False  # whether anything went wrong since it was connected
        self._asking = threading.Lock()
        self._since: float | None = None  # when the request being answered was sent
        self._over = threading.Event()
        self._game: GameId | None = None
        self._frame = 0
        self._held = 0
        self._ram = bytes(RAM_SIZE)
        self._screen: ScreenImage = ScreenImage(1, 1, bytes(3))
        self._states: dict[str, tuple[int, int]] = {}  # a handle's number there, its frame

    # --- the program ----------------------------------------------------------------------

    def _start(self) -> None:
        # One thread of arithmetic each: twelve copies with one a core would be in the way.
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
            raise AdapterError(f"the practice engine could not be started: {exc}") from exc
        with contextlib.suppress(Exception):  # slower without it, but it practises (T-819)
            self._quicken(self._program.pid)
        self._over = over = threading.Event()
        watch = threading.Thread(
            target=self._watch, args=(self._program, over), name="engine watch", daemon=True
        )
        watch.start()

    def _watch(self, program: Any, over: threading.Event) -> None:
        """End a program that has not answered in time: whoever waits for it then hears that
        there is no more to read."""
        while not over.wait(min(1.0, self._timeout / 4)):
            since = self._since
            if since is not None and time.monotonic() - since > self._timeout:
                with contextlib.suppress(OSError):
                    program.kill()
                return

    def close(self) -> None:
        """End the copy's program. Safe to call at any time, also twice."""
        self._over.set()
        program, self._program = self._program, None
        if program is None:
            return
        with contextlib.suppress(OSError):
            program.kill()
        for pipe in (program.stdin, program.stdout):
            with contextlib.suppress(OSError, ValueError):
                pipe.close()
        with contextlib.suppress(Exception):
            program.wait(timeout=5)

    def _ask(self, what: bytes, more: bytes = b"") -> bytes:
        try:
            return self._answer(what, more)
        except AdapterError:
            self.failed = True
            raise

    def _answer(self, what: bytes, more: bytes) -> bytes:
        with self._asking:
            program = self._program
            if program is None:
                raise AdapterError("the practice engine is not running")
            self._since = time.monotonic()
            try:
                program.stdin.write(_HEAD.pack(what, len(more)) + more)
                program.stdin.flush()
                head = program.stdout.read(_HEAD.size)
                sign, size = _HEAD.unpack(head) if len(head) == _HEAD.size else (b"", 0)
                if sign not in (b"+", b"-") or size > _MOST:
                    raise AdapterError("the practice engine stopped answering")
                said: bytes = program.stdout.read(size)
                if len(said) != size:
                    raise AdapterError("the practice engine stopped answering")
            except (OSError, ValueError) as exc:
                self.close()
                raise AdapterError(f"the practice engine stopped: {exc}") from exc
            except AdapterError:
                self.close()
                raise
            finally:
                self._since = None
        if sign == b"-":
            raise AdapterError(said.decode("utf-8", "replace"))
        return said

    def _see(self, said: bytes) -> ScreenImage:
        """Take in the memory and the picture an answer brought."""
        if len(said) != _SHOWN:
            self.close()
            raise AdapterError("the practice engine gave a wrong answer")
        self._ram = said[4 : 4 + RAM_SIZE]
        small = np.frombuffer(said, np.uint8, _SMALL, 4 + RAM_SIZE).reshape(3, SIDE, SIDE)
        number = struct.unpack_from("<I", said)[0]
        self._screen = EngineScreen(self, number, small)
        return self._screen

    # --- the adapter's operations ---------------------------------------------------------

    def _do_connect(self) -> Capabilities:
        self.close()
        self.failed = False
        self._start()
        try:
            paths = f"{self._library}\0{self._path}".encode()
            said = self._ask(b"O", paths)
            if len(said) != 24 or struct.unpack_from("<HH", said, 20) != (WIDTH, HEIGHT):
                raise AdapterError("the practice engine gave a wrong answer")
            self._game = GameId(SYSTEM, "sha1", said[:20].hex())
            self._states.clear()
            self._frame = self._held = 0
            self._do_advance_frames(1)  # there is a picture from the first moment
        except AdapterError:
            self.close()
            raise
        regions = (MemoryRegion(RAM, RAM_SIZE, writable=False),)
        return Capabilities(SUPPORTED, regions, tuple(Button(name) for name in BUTTONS))

    def _do_disconnect(self) -> None:
        self.close()

    def _do_game_id(self) -> GameId:
        assert self._game is not None  # set on connecting
        return self._game

    def _do_current_frame(self) -> Frame:
        return Frame(self._frame)

    def _do_advance_frames(self, count: int) -> None:
        while count > 0:
            some = min(count, 255)
            self._see(self._ask(b"P", bytes((self._held, some))))
            self._frame += some
            count -= some

    def _do_set_speed(self, percent: int) -> None:  # pragma: no cover - not reported
        raise AdapterError("the practice engine runs as fast as it can; it has no speed")

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return self._ram[address : address + length]

    def _do_write_memory(
        self, region: str, address: int, data: bytes
    ) -> None:  # pragma: no cover - not reported
        raise AdapterError("nothing is written to a practice copy's memory")

    def _do_screen(self) -> ScreenImage:
        return self._screen

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self._held = sum(BUTTONS[button.name] for button in pressed)

    def _do_save_state(self) -> StateHandle:
        number = struct.unpack("<I", self._ask(b"S"))[0]
        handle = StateHandle(f"engine-{number}")
        self._states[handle.id] = (number, self._frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        kept = self._states.get(handle.id)
        if kept is None:
            raise InvalidValueError(f"the practice engine holds no save state {handle.id!r}")
        self._see(self._ask(b"L", struct.pack("<I", kept[0])))
        self._frame = kept[1]

    def _do_release_state(self, handle: StateHandle) -> None:
        kept = self._states.pop(handle.id, None)
        if kept is None:
            raise InvalidValueError(f"the practice engine holds no save state {handle.id!r}")
        self._ask(b"F", struct.pack("<I", kept[0]))

    def _do_give_state(self, handle: StateHandle) -> tuple[bytes, Frame]:
        number, frame = self._states[handle.id]
        return self._ask(b"X", struct.pack("<I", number)), Frame(frame)

    def _do_take_state(self, contents: bytes, frame: Frame) -> StateHandle:
        number = struct.unpack("<I", self._ask(b"I", contents))[0]
        handle = StateHandle(f"engine-{number}")
        self._states[handle.id] = (number, frame.number)
        return handle

    def _do_load_state_file(self, path: Path) -> None:
        self._see(self._ask(b"M", str(path).encode("utf-8")))

    def _do_save_state_file(self, path: Path) -> None:
        raise AdapterError("a starting point is saved by EmuHawk, not by a practice copy")
