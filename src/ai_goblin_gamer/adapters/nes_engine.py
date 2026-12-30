"""EmuHawk's NES engine without EmuHawk (T-816): a practice copy's own small program.

EmuHawk keeps the engine it plays most NES games with as a library beside it
(``dll/libquicknes``). ``QuickNes`` calls that library, and ``serve`` answers the app's
requests for one copy of the game over the program's standard input and output
(``adapters/engine.py`` is the app's side). The game is played exactly as EmuHawk plays it;
nothing is ever written to its memory, and no connection of any kind is made.

A request is one letter, the length of what follows (4 bytes, little-endian) and that; a reply
is ``+`` or ``-`` (what follows says what went wrong), its length and its contents.

====  ===============================  ==========================================
``O``  the library's and the game's     the game file's hash and the picture's size
       path, a zero byte between them
``H``  nothing                          nothing: the program is there and works
``P``  the buttons held, the frames     the picture's number, the memory, the small picture
``S``  nothing                          the number of the state kept
``L``  the number of a state            as ``P``
``F``  the number of a state            nothing
``M``  the path of a starting point     as ``P``
``G``  a picture's number               the picture itself, packed RGB
``V``  two pictures' numbers            how far the view moved from the one to the other,
                                        right and down; nothing if the pictures can't tell
====  ===============================  ==========================================

The big picture is sent only when somebody looks: twelve copies' would keep the app busy with
nothing else. The latest ``PICTURES`` are kept for that.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import itertools
import os
import struct
import sys
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, BinaryIO, Protocol

import numpy as np
import zstandard

from ai_goblin_gamer.adapters.shift import camera_shift, grey_of
from ai_goblin_gamer.adapters.small import make_small
from ai_goblin_gamer.core import AdapterError

__all__ = [
    "BUTTONS",
    "HEIGHT",
    "RAM_SIZE",
    "WIDTH",
    "Engine",
    "QuickNes",
    "game_file",
    "library_beside",
    "main",
    "serve",
    "start_point",
]

WIDTH, HEIGHT = 256, 224  # as EmuHawk shows it: eight rows cut off above and below
CUT = 8
RAM_SIZE = 2048
SAMPLE_RATE = 44_100
SPRITES = 8  # a line, as on the console and in EmuHawk's own settings
PAD = 1  # the library's number for an ordinary controller
FREE_BITS = 0xFFFFFF00  # what a controller gives after its eight buttons
BUTTONS = {
    "P1 A": 1,
    "P1 B": 2,
    "P1 Select": 4,
    "P1 Start": 8,
    "P1 Up": 16,
    "P1 Down": 32,
    "P1 Left": 64,
    "P1 Right": 128,
}
LIBRARIES = ("libquicknes.dll", "libquicknes.so")
PICTURES = 8  # the latest pictures a copy keeps
STATE_MOST = 1 << 24  # bytes: a state longer than this is no state
_HEAD = struct.Struct("<cI")
_PACKED = b"\x28\xb5\x2f\xfd"  # how anything zstandard packed begins


def library_beside(exe: Path) -> Path | None:
    """EmuHawk's NES library, in the folder of its program; None if there is none."""
    ours = LIBRARIES[0] if sys.platform == "win32" else LIBRARIES[1]
    path = exe.parent / "dll" / ours
    return path if path.is_file() else None


def start_point(path: Path) -> bytes:
    """The engine's own state from a moment EmuHawk kept as a file: a zip whose ``Core`` part
    is a length and the state, packed once more by EmuHawk 2.9 and later. It is handed to the
    engine as it is, and never looked into."""
    try:
        with zipfile.ZipFile(path) as kept:
            core = kept.read(next(n for n in kept.namelist() if n.split(".")[0] == "Core"))
        if core.startswith(_PACKED):
            core = zstandard.ZstdDecompressor().decompressobj().decompress(core)
    except (
        OSError,
        zipfile.BadZipFile,
        StopIteration,
        RuntimeError,
        zstandard.ZstdError,
    ) as exc:
        raise AdapterError(f"the starting point can't be used by the engine ({exc!r})") from exc
    size = struct.unpack_from("<I", core)[0] if len(core) >= 4 else 0
    if not 0 < size <= min(STATE_MOST, len(core) - 4):
        raise AdapterError("the starting point is not one of this engine's")
    return core[4 : 4 + size]


def game_file(path: Path) -> bytes:
    """The game file's contents, for the engine; out of its zip if it is kept in one."""
    if path.suffix.lower() != ".zip":
        return path.read_bytes()
    with zipfile.ZipFile(path) as kept:
        games = [name for name in kept.namelist() if name.lower().endswith(".nes")]
        if len(games) != 1:
            raise AdapterError(f"the zip holds {len(games)} NES games, not one")
        return kept.read(games[0])


class Engine(Protocol):
    """What ``serve`` asks of an engine with a game in it."""

    def frames(self, held: int, count: int) -> None: ...
    def picture(self) -> bytes:
        """The latest frame's, WIDTH by HEIGHT, packed RGB."""

    def ram(self) -> bytes: ...
    def save(self) -> bytes: ...
    def load(self, state: bytes) -> None: ...


class QuickNes:
    """The library, with one game in it."""

    def __init__(self, library: Path, game: bytes) -> None:
        try:
            self._lib = lib = ctypes.CDLL(str(library))
            self._declare(lib)
        except (OSError, AttributeError) as exc:
            raise AdapterError(f"EmuHawk's NES engine can't be used: {exc}") from exc
        self._game = ctypes.c_void_p(lib.qn_new())
        if not self._game:
            raise AdapterError("EmuHawk's NES engine would not start")
        self._ok(lib.qn_loadines(self._game, game, len(game)))
        self._ok(lib.qn_set_sample_rate(self._game, SAMPLE_RATE))
        lib.qn_set_sprite_limit(self._game, SPRITES)
        shades = np.ctypeslib.as_array(
            ctypes.cast(lib.qn_get_default_colors(), ctypes.POINTER(ctypes.c_uint8)), (512, 3)
        ).astype(np.uint32)
        self._colours = (shades[:, 0] << 16 | shades[:, 1] << 8 | shades[:, 2]).astype(np.uint32)
        self._drawn = np.zeros((HEIGHT, WIDTH), np.uint32)
        self._sound = np.zeros(8192, np.int16)
        self._ram_at = self._find_ram()
        size = ctypes.c_int()
        self._ok(lib.qn_state_size(self._game, ctypes.byref(size)))
        self._state_size = size.value

    @staticmethod
    def _declare(lib: Any) -> None:
        at, whole, text = ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p
        byte, word = ctypes.c_uint8, ctypes.c_uint32
        shape: dict[str, tuple[Any, list[Any]]] = {
            "qn_new": (at, []),
            "qn_loadines": (text, [at, ctypes.c_char_p, whole]),
            "qn_set_sample_rate": (text, [at, whole]),
            "qn_set_sprite_limit": (None, [at, whole]),
            "qn_get_default_colors": (at, []),
            "qn_emulate_frame": (text, [at, word, word, byte, byte, word]),
            "qn_read_audio": (whole, [at, at, whole]),
            "qn_blit": (None, [at, at, at, whole, whole, whole, whole]),
            "qn_state_size": (text, [at, at]),
            "qn_state_save": (text, [at, at, whole]),
            "qn_state_load": (text, [at, ctypes.c_char_p, whole]),
            "qn_get_memory_area": (ctypes.c_bool, [at, whole, at, at, at, at]),
        }
        for name, (gives, takes) in shape.items():
            function = getattr(lib, name)
            function.restype, function.argtypes = gives, takes

    @staticmethod
    def _ok(problem: bytes | None) -> None:
        """The library's functions give what went wrong, or nothing."""
        if problem:
            raise AdapterError(f"EmuHawk's NES engine: {problem.decode('ascii', 'replace')}")

    def _find_ram(self) -> int:
        for which in range(16):
            at, size = ctypes.c_void_p(), ctypes.c_int()
            writable, name = ctypes.c_bool(), ctypes.c_char_p()
            if not self._lib.qn_get_memory_area(
                self._game,
                which,
                ctypes.byref(at),
                ctypes.byref(size),
                ctypes.byref(writable),
                ctypes.byref(name),
            ):
                continue
            if name.value == b"RAM" and size.value == RAM_SIZE and at.value:
                return at.value
        raise AdapterError("EmuHawk's NES engine doesn't show the console's memory")

    def frames(self, held: int, count: int) -> None:
        for _ in range(count):
            self._ok(self._lib.qn_emulate_frame(self._game, FREE_BITS | held, 0, 0, 0, PAD))
            self._lib.qn_read_audio(self._game, self._sound.ctypes.data, self._sound.size)

    def picture(self) -> bytes:
        self._lib.qn_blit(
            self._game, self._drawn.ctypes.data, self._colours.ctypes.data, 0, CUT, 0, CUT
        )
        shades = self._drawn.view(np.uint8).reshape(HEIGHT, WIDTH, 4)
        return shades[:, :, 2::-1].tobytes()

    def ram(self) -> bytes:
        return ctypes.string_at(self._ram_at, RAM_SIZE)

    def save(self) -> bytes:
        kept = ctypes.create_string_buffer(self._state_size)
        self._ok(self._lib.qn_state_save(self._game, kept, self._state_size))
        return kept.raw

    def load(self, state: bytes) -> None:
        if len(state) != self._state_size:
            raise AdapterError("the state is not one of this engine's")
        self._ok(self._lib.qn_state_load(self._game, state, len(state)))


Open = Callable[[Path, bytes], Engine]


class _Copy:
    """One copy of the game, and the states kept of it."""

    def __init__(self, make: Open) -> None:
        self._make = make
        self._engine: Engine | None = None
        self._states: dict[int, tuple[bytes, bytes]] = {}
        self._numbers = itertools.count(1)
        self._shown = b""
        self._pictures: dict[int, bytes] = {}  # the latest, by their numbers
        self._shows = itertools.count(1)

    def answer(self, asked: bytes, what: bytes) -> bytes:
        does = {
            b"H": self._hello,
            b"O": self._open,
            b"P": self._play,
            b"S": self._save,
            b"L": self._load,
            b"F": self._forget,
            b"M": self._begin,
            b"G": self._give,
            b"V": self._view,
            b"X": self._pass,
            b"I": self._take,
        }.get(asked)
        if does is None:
            raise AdapterError(f"unknown request {asked!r}")
        return does(what)

    def _hello(self, what: bytes) -> bytes:
        return b""

    def _open(self, what: bytes) -> bytes:
        library, _, game = what.partition(b"\0")
        contents = game_file(Path(game.decode("utf-8")))
        self._engine = self._make(Path(library.decode("utf-8")), contents)
        return hashlib.sha1(contents).digest() + struct.pack("<HH", WIDTH, HEIGHT)

    def _opened(self) -> Engine:
        if self._engine is None:
            raise AdapterError("no game is open")
        return self._engine

    def _play(self, what: bytes) -> bytes:
        engine = self._opened()
        held, count = what
        engine.frames(held, count)
        self._shown = engine.picture()
        return self._now(engine)

    def _save(self, what: bytes) -> bytes:
        number, state = next(self._numbers), self._opened().save()
        self._states[number] = (state, self._shown)
        return struct.pack("<I", number)

    def _load(self, what: bytes) -> bytes:
        engine = self._opened()
        state, self._shown = self._states[struct.unpack("<I", what)[0]]
        engine.load(state)
        return self._now(engine)

    def _forget(self, what: bytes) -> bytes:
        del self._states[struct.unpack("<I", what)[0]]
        return b""

    def _pass(self, what: bytes) -> bytes:
        """A kept state whole, with the picture it was kept at, for another copy (T-824)."""
        state, shown = self._states[struct.unpack("<I", what)[0]]
        return struct.pack("<I", len(state)) + state + shown

    def _take(self, what: bytes) -> bytes:
        """Keep a state another copy passed on."""
        size = struct.unpack_from("<I", what)[0] if len(what) >= 4 else 0
        state, shown = what[4 : 4 + size], what[4 + size :]
        if not state or len(shown) != WIDTH * HEIGHT * 3:
            raise AdapterError("the state is not a whole one")
        number = next(self._numbers)
        self._states[number] = (state, shown)
        return struct.pack("<I", number)

    def _begin(self, what: bytes) -> bytes:
        engine, state = self._opened(), start_point(Path(what.decode("utf-8")))
        # The state holds no picture: the next frame's stands for it.
        engine.load(state)
        engine.frames(0, 1)
        self._shown = engine.picture()
        engine.load(state)
        return self._now(engine)

    def _give(self, what: bytes) -> bytes:
        return self._picture(struct.unpack("<I", what)[0])

    def _view(self, what: bytes) -> bytes:
        before, after = (
            grey_of(WIDTH, HEIGHT, self._picture(number)) for number in struct.unpack("<II", what)
        )
        shift = camera_shift(before, after)
        return b"" if shift is None else struct.pack("<ii", *shift)

    def _now(self, engine: Engine) -> bytes:
        small = make_small(WIDTH, HEIGHT, self._shown)
        number = next(self._shows)
        self._pictures[number] = self._shown
        self._pictures.pop(number - PICTURES, None)
        return struct.pack("<I", number) + engine.ram() + small.tobytes()

    def _picture(self, number: int) -> bytes:
        if number not in self._pictures:
            raise AdapterError("the picture is no longer kept")
        return self._pictures[number]


def serve(asks: BinaryIO, answers: BinaryIO, make: Open = QuickNes) -> None:
    """Answer requests until there are no more (the app let go of the copy, or is gone)."""
    copy = _Copy(make)
    while len(head := asks.read(_HEAD.size)) == _HEAD.size:
        asked, size = _HEAD.unpack(head)
        what = asks.read(size)
        if len(what) != size:
            return
        try:
            said, sign = copy.answer(asked, what), b"+"
        except Exception as exc:  # whatever it is, the app is told and decides
            said, sign = (str(exc) or repr(exc)).encode("utf-8"), b"-"
        answers.write(_HEAD.pack(sign, len(said)) + said)  # in one, to be read in one
        answers.flush()


def main(make: Open = QuickNes) -> int:
    """The practice copy's program. The engine prints on the standard output as it opens a
    game, so the answers get a way out of their own first."""
    sys.stdout.flush()
    with (
        os.fdopen(os.dup(1), "wb") as answers,
        contextlib.suppress(BrokenPipeError, KeyboardInterrupt),
    ):
        nowhere = os.open(os.devnull, os.O_WRONLY)
        os.dup2(nowhere, 1)
        os.close(nowhere)
        serve(sys.stdin.buffer, answers, make)
    return 0
