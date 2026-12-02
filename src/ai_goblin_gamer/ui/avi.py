"""Show-mode video files (T-620a; A-022). No Qt here.

Motion JPEG in AVI: each frame is a JPEG picture, one after another, with an index at the end.
The lab writes it by itself, so recording needs nothing installed beyond the window's toolkit,
and the players people already have can open it. An AVI file of this kind must stay under about
1 GB, so a long recording goes on in a new part (``name-2.avi``, ``name-3.avi``...).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import BinaryIO, Self

from ai_goblin_gamer.core import InvalidValueError

PART_LIMIT = 1_000_000_000  # bytes: well under the 2 GB an AVI 1.0 file may hold
MOST_PIXELS = 16384  # widest or tallest frame
MOST_FPS = 120
JPEG_START = b"\xff\xd8"
JPEG_END = b"\xff\xd9"
FRAME_ID = b"00dc"  # stream 0, compressed video
KEYFRAME = 0x10
HAS_INDEX = 0x10
_AVIH = struct.Struct("<10I16x")  # 56 bytes
_STRH = struct.Struct("<4s4sI2H8I4h")  # 56 bytes
_STRF = struct.Struct("<I2i2H4s5I")  # 40 bytes, a BITMAPINFOHEADER
_INDEX = struct.Struct("<4s3I")
_HEADERS = 12 + 8 + 4 + (8 + _AVIH.size) + 8 + 4 + (8 + _STRH.size) + (8 + _STRF.size)
_MOVI = _HEADERS + 8  # where "movi" itself is: index offsets count from here
_FIRST_FRAME = _MOVI + 4


def _whole(value: object, name: str, least: int, most: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not least <= value <= most:
        raise InvalidValueError(f"{name} must be a whole number from {least} to {most}")
    return value


def _padded(size: int) -> int:
    return size + (size & 1)


def is_jpeg(data: object) -> bool:
    return isinstance(data, bytes) and data.startswith(JPEG_START) and data.endswith(JPEG_END)


_SOF = frozenset({0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF})


def jpeg_size(data: bytes) -> tuple[int, int] | None:
    """A JPEG picture's width and height, from its frame header; None if it has none."""
    if not is_jpeg(data):
        return None
    at = 2
    while at + 4 <= len(data) and data[at] == 0xFF:
        marker = data[at + 1]
        if marker == 0xFF:  # a fill byte before the marker
            at += 1
            continue
        if marker in (0xD9, 0xDA):  # the end, or the picture data: no frame header before it
            return None
        length = int.from_bytes(data[at + 2 : at + 4], "big")
        if marker in _SOF:
            if length < 7 or at + 9 > len(data):
                return None
            height = int.from_bytes(data[at + 5 : at + 7], "big")
            width = int.from_bytes(data[at + 7 : at + 9], "big")
            return width, height
        at += 2 + length
    return None


def _part_path(first: Path, number: int) -> Path:
    return first if number == 1 else first.with_name(f"{first.stem}-{number}{first.suffix}")


class AviWriter:
    """Writes frames (JPEG pictures, all the same size) to a Motion JPEG AVI file, in parts."""

    def __init__(
        self, path: Path, width: int, height: int, fps: int, *, part_limit: int = PART_LIMIT
    ) -> None:
        if not isinstance(path, Path):
            raise InvalidValueError(f"expected a file Path, got {path!r}")
        self.width = _whole(width, "width", 1, MOST_PIXELS)
        self.height = _whole(height, "height", 1, MOST_PIXELS)
        self.fps = _whole(fps, "fps", 1, MOST_FPS)
        self.part_limit = _whole(part_limit, "part_limit", _FIRST_FRAME + 64, PART_LIMIT)
        if not path.parent.is_dir():
            raise InvalidValueError(f"there is no folder {path.parent}")
        if path.exists():
            raise InvalidValueError(f"{path} is already there; a recording never writes over")
        self._first = path
        self.paths: list[Path] = []
        self.frames = 0  # in every part
        self._file: BinaryIO | None = None
        self._index: list[tuple[int, int]] = []  # each frame in this part: offset, size
        self._largest = 0
        self.closed = False
        self._begin(path)

    # --- parts ---------------------------------------------------------------------------------

    def _begin(self, path: Path) -> None:
        self._index = []
        self._largest = 0
        start = self._headers() + b"LIST" + struct.pack("<I", 4) + b"movi"
        self._file = path.open("xb")  # never over another file
        self.paths.append(path)
        self._file.write(start)

    def _headers(self) -> bytes:
        count, largest = len(self._index), self._largest
        per_second = largest * self.fps
        avih = _AVIH.pack(
            1_000_000 // self.fps,
            per_second,
            0,
            HAS_INDEX,
            count,
            0,
            1,
            largest,
            self.width,
            self.height,
        )
        strh = _STRH.pack(
            b"vids",
            b"MJPG",
            0,
            0,
            0,
            0,
            1,
            self.fps,
            0,
            count,
            largest,
            0xFFFFFFFF,
            0,
            0,
            0,
            self.width,
            self.height,
        )
        strf = _STRF.pack(
            _STRF.size,
            self.width,
            self.height,
            1,
            24,
            b"MJPG",
            self.width * self.height * 3,
            0,
            0,
            0,
            0,
        )
        strl = b"strl" + b"strh" + _pack_size(strh) + strh + b"strf" + _pack_size(strf) + strf
        hdrl = b"hdrl" + b"avih" + _pack_size(avih) + avih + b"LIST" + _pack_size(strl) + strl
        return b"RIFF" + struct.pack("<I", 0) + b"AVI " + b"LIST" + _pack_size(hdrl) + hdrl

    def _end(self) -> None:
        file = self._file
        assert file is not None
        movi_end = file.tell()
        index = b"".join(_INDEX.pack(FRAME_ID, KEYFRAME, at, size) for at, size in self._index)
        file.write(b"idx1" + _pack_size(index) + index)
        total = file.tell()
        file.seek(0)
        file.write(self._headers())
        file.seek(4)
        file.write(struct.pack("<I", total - 8))
        file.seek(_HEADERS + 4)
        file.write(struct.pack("<I", movi_end - _MOVI))
        file.close()
        self._file = None

    # --- frames --------------------------------------------------------------------------------

    def add(self, jpeg: bytes) -> None:
        """Append one frame: a JPEG picture of the writer's size."""
        if self.closed:
            raise InvalidValueError("the video is closed; nothing more can be added")
        if not is_jpeg(jpeg):
            raise InvalidValueError("a frame must be a JPEG picture")
        size = jpeg_size(jpeg)
        if size != (self.width, self.height):
            raise InvalidValueError(
                f"a frame must be {self.width}x{self.height}; this one is "
                + ("of no size it says" if size is None else f"{size[0]}x{size[1]}")
            )
        chunk = 8 + _padded(len(jpeg))
        if _FIRST_FRAME + chunk + _INDEX.size + 8 > self.part_limit:
            raise InvalidValueError(f"a frame of {len(jpeg)} bytes can't fit in a part")
        file = self._file
        assert file is not None
        index_after = 8 + _INDEX.size * (len(self._index) + 1)
        if file.tell() + chunk + index_after > self.part_limit:  # the next part, then
            self._end()
            self._begin(self._next_part())
            file = self._file
            assert file is not None
        at = file.tell() - _MOVI
        file.write(FRAME_ID + struct.pack("<I", len(jpeg)) + jpeg + b"\0" * (len(jpeg) & 1))
        self._index.append((at, len(jpeg)))
        self._largest = max(self._largest, len(jpeg))
        self.frames += 1

    def _next_part(self) -> Path:
        number = len(self.paths) + 1
        while _part_path(self._first, number).exists():
            number += 1  # never over another file
        return _part_path(self._first, number)

    def close(self) -> None:
        """Finish the file: counts, sizes and the index written in. Closing again does nothing."""
        if self.closed:
            return
        self.closed = True
        if self._file is not None:
            self._end()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self.close()  # finished however recording ended


def _pack_size(data: bytes) -> bytes:
    return struct.pack("<I", len(data))


# --- reading back ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AviFile:
    width: int
    height: int
    fps: int
    frames: tuple[bytes, ...]


def _bad(why: str) -> InvalidValueError:
    return InvalidValueError(f"not a Motion JPEG AVI file this lab wrote: {why}")


def read_avi(path: Path) -> AviFile:
    """Read back a file ``AviWriter`` wrote, checking every size, count and index entry."""
    if not isinstance(path, Path):
        raise InvalidValueError(f"expected a file Path, got {path!r}")
    data = path.read_bytes()
    width, height, fps, count, largest = _read_headers(data)
    frames, places, at = _read_frames(data)
    _check_index(data, places, at)
    if len(frames) != count or max((len(f) for f in frames), default=0) != largest:
        raise _bad("the header's frame count or largest frame is wrong")
    if not all(jpeg_size(f) == (width, height) for f in frames):
        raise _bad("a frame isn't a JPEG picture of the file's size")
    return AviFile(width, height, fps, tuple(frames))


def _read_headers(data: bytes) -> tuple[int, int, int, int, int]:
    """The size, rate, frame count and largest frame, once the headers agree."""
    if len(data) < _FIRST_FRAME + 8 or data[:4] != b"RIFF" or data[8:12] != b"AVI ":
        raise _bad("no AVI header")
    if struct.unpack_from("<I", data, 4)[0] != len(data) - 8:
        raise _bad("the file's size is wrong")
    avih = _AVIH.unpack_from(data, 32)
    strh = _STRH.unpack_from(data, 32 + _AVIH.size + 20)
    strf = _STRF.unpack_from(data, 32 + _AVIH.size + 20 + _STRH.size + 8)
    width, height, count = avih[8], avih[9], avih[4]
    if strh[:2] != (b"vids", b"MJPG") or strf[5] != b"MJPG":
        raise _bad("the stream isn't Motion JPEG")
    if (strf[1], strf[2], strh[-2], strh[-1]) != (width, height, width, height):
        raise _bad("the frame size doesn't agree")
    if strh[9] != count or strh[7] < 1 or strh[6] != 1 or avih[0] != 1_000_000 // strh[7]:
        raise _bad("the frame count or rate doesn't agree")
    if data[_MOVI - 8 : _MOVI - 4] != b"LIST" or data[_MOVI : _MOVI + 4] != b"movi":
        raise _bad("no frames list")
    return width, height, strh[7], count, avih[7]


def _read_frames(data: bytes) -> tuple[list[bytes], list[tuple[int, int]], int]:
    """Each frame, where it is (from "movi", and its size), and where the frames list ends."""
    movi_end = _MOVI + struct.unpack_from("<I", data, _MOVI - 4)[0]
    frames: list[bytes] = []
    places: list[tuple[int, int]] = []
    at = _FIRST_FRAME
    while at < movi_end:
        if data[at : at + 4] != FRAME_ID:
            raise _bad(f"no frame at byte {at}")
        size = struct.unpack_from("<I", data, at + 4)[0]
        frames.append(data[at + 8 : at + 8 + size])
        places.append((at - _MOVI, size))
        at += 8 + _padded(size)
    if at != movi_end:
        raise _bad("the frames list's size is wrong")
    return frames, places, at


def _check_index(data: bytes, places: list[tuple[int, int]], at: int) -> None:
    if data[at : at + 4] != b"idx1":
        raise _bad("there is no index")
    size = struct.unpack_from("<I", data, at + 4)[0]
    if at + 8 + size != len(data) or size != _INDEX.size * len(places):
        raise _bad("the index doesn't list every frame")
    for n, (offset, length) in enumerate(places):
        entry = _INDEX.unpack_from(data, at + 8 + n * _INDEX.size)
        if entry != (FRAME_ID, KEYFRAME, offset, length):
            raise _bad(f"index entry {n} doesn't point at its frame")
