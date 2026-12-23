from __future__ import annotations

import random
import struct
import subprocess
import sys
import zlib

import pytest
from png_encode import SIGNATURE, encode_png

from ai_goblin_gamer.adapters.bizhawk import FrameReader
from ai_goblin_gamer.adapters.png import decode_png, png_end
from ai_goblin_gamer.core import AdapterError


def image(width: int, height: int, seed: int = 0) -> bytes:
    rng = random.Random(seed)
    return bytes(rng.randrange(256) for _ in range(width * height * 3))


@pytest.mark.parametrize("alpha", [False, True])
@pytest.mark.parametrize("filters", [[0], [1], [2], [3], [4], [0, 1, 2, 3, 4]])
@pytest.mark.parametrize(("width", "height"), [(1, 1), (7, 5), (32, 3)])
def test_round_trip(alpha: bool, filters: list[int], width: int, height: int) -> None:
    rgb = image(width, height, width * height)
    png = encode_png(width, height, rgb, alpha=alpha, filters=filters)
    assert decode_png(png) == (width, height, rgb)


def test_multiple_idat_chunks() -> None:
    rgb = image(40, 30)
    png = encode_png(40, 30, rgb, filters=[4, 1], idat_parts=5)
    assert png.count(b"IDAT") >= 5
    assert decode_png(png) == (40, 30, rgb)


def _with_header(depth: int, colour: int, interlace: int) -> bytes:
    png = bytearray(encode_png(2, 2, image(2, 2)))
    header = struct.pack(">IIBBBBB", 2, 2, depth, colour, 0, 0, interlace)
    png[16:29] = header
    png[29:33] = struct.pack(">I", zlib.crc32(b"IHDR" + header))
    return bytes(png)


@pytest.mark.parametrize(
    ("depth", "colour", "interlace"), [(16, 2, 0), (8, 3, 0), (8, 0, 0), (8, 2, 1)]
)
def test_unsupported_variants(depth: int, colour: int, interlace: int) -> None:
    with pytest.raises(AdapterError, match="unsupported"):
        decode_png(_with_header(depth, colour, interlace))


def test_corrupt_data() -> None:
    good = encode_png(4, 4, image(4, 4))
    with pytest.raises(AdapterError, match="not a PNG"):
        decode_png(b"BM" + good[2:])
    flipped = bytearray(good)
    flipped[40] ^= 0xFF
    with pytest.raises(AdapterError):
        decode_png(bytes(flipped))
    with pytest.raises(AdapterError, match=r"truncated|missing"):
        decode_png(good[:-15])
    wrong_size = bytearray(good)
    header = struct.pack(">IIBBBBB", 5, 4, 8, 2, 0, 0, 0)
    wrong_size[16:29] = header
    wrong_size[29:33] = struct.pack(">I", zlib.crc32(b"IHDR" + header))
    with pytest.raises(AdapterError, match="wrong length"):
        decode_png(bytes(wrong_size))


def test_png_end() -> None:
    png = encode_png(3, 3, image(3, 3))
    assert png_end(png) == len(png)
    assert png_end(png + b"tail") == len(png)
    assert png_end(png[:-1]) is None
    assert png_end(SIGNATURE[:3]) is None
    with pytest.raises(AdapterError):
        png_end(b"GIF89a")


@pytest.mark.parametrize("prefixed", [True, False])
def test_reader_binary_byte_by_byte(prefixed: bool) -> None:
    png = encode_png(5, 2, image(5, 2))
    stream = (str(len(png)).encode() + b" " + png if prefixed else png) + b"R2 OK 7\n"
    reader = FrameReader()
    got = None
    for i in range(len(stream)):
        reader.feed(stream[i : i + 1])
        if got is None:
            got = reader.next_binary()
    assert got == png
    assert reader.next_message() == "R2 OK 7"


def test_reader_rejects_bad_binary() -> None:
    reader = FrameReader()
    reader.feed(b"GIF89a....")
    with pytest.raises(AdapterError):
        reader.next_binary()
    reader = FrameReader()
    reader.feed(b"1234567890123456")
    with pytest.raises(AdapterError):
        reader.next_binary()


def test_a_game_sized_picture_is_not_unpicked_byte_by_byte_in_python(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The user's PC, 20 December 2026: twelve practice copies gave about 80 frames a second
    each where one alone gave 250. Every picture was unpicked a byte at a time in Python, one
    copy at a time. A picture with every kind of row must come out the same without that."""
    import ai_goblin_gamer.adapters.png as module  # noqa: PLC0415

    width, height = 256, 240
    rgb = image(width, height, 7)
    for alpha in (False, True):
        png = encode_png(width, height, rgb, alpha=alpha, filters=[0, 1, 2, 3, 4])
        slow = decode_png(png)

        def never(*_args: object) -> None:
            raise AssertionError("the slow way was used")

        with monkeypatch.context() as patch:
            patch.setattr(module, "_unfilter_row", never)
            assert decode_png(png) == slow == (width, height, rgb)


def test_see_through_pixels_keep_their_colours() -> None:
    width, height = 9, 4
    rgb = image(width, height, 3)
    body = bytearray(encode_png(width, height, rgb, alpha=True, filters=[0]))
    # rebuild the picture data with alpha 0 and 128 instead of 255
    rows = b""
    for y in range(height):
        row = bytearray(width * 4)
        line = rgb[y * width * 3 : (y + 1) * width * 3]
        row[0::4], row[1::4], row[2::4] = line[0::3], line[1::3], line[2::3]
        row[3::4] = bytes([0, 128] * width)[:width]
        rows += b"\x00" + bytes(row)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png = (
        SIGNATURE
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )
    del body
    assert decode_png(png) == (width, height, rgb)


FIRST_USE = """
import sys, threading
import PySide6.QtGui
from ai_goblin_gamer.adapters.png import decode_png

picture = bytes.fromhex(sys.stdin.read())
together = threading.Barrier(12)
got = []

def read():
    together.wait()
    got.append(decode_png(picture)[:2])

sys.setswitchinterval(1e-6)
threads = [threading.Thread(target=read) for _ in range(12)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
assert got == [(64, 48)] * 12, got
"""


def test_many_threads_may_read_their_first_picture_at_the_same_moment() -> None:
    # T-799: Qt's Python library makes its picture type ready when it is first used, and
    # ended the whole program if several threads did that at once (37 of 40 times here).
    picture = encode_png(64, 48, image(64, 48))
    for _ in range(4):
        done = subprocess.run(
            [sys.executable, "-c", FIRST_USE],
            input=picture.hex(),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert done.returncode == 0, done.stderr[-600:]
