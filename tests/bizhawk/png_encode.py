"""A PNG encoder for tests: forces chosen row filters so the decoder sees every kind."""

from __future__ import annotations

import struct
import zlib

SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _chunk(kind: bytes, body: bytes) -> bytes:
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def encode_png(  # noqa: PLR0913
    width: int,
    height: int,
    rgb: bytes,
    *,
    alpha: bool = False,
    filters: list[int] | None = None,
    idat_parts: int = 1,
) -> bytes:
    channels = 4 if alpha else 3
    rows = []
    for y in range(height):
        row = bytearray(rgb[y * width * 3 : (y + 1) * width * 3])
        if alpha:
            rgba = bytearray(width * 4)
            rgba[0::4], rgba[1::4], rgba[2::4] = row[0::3], row[1::3], row[2::3]
            rgba[3::4] = bytes([255]) * width
            row = rgba
        rows.append(row)
    raw = bytearray()
    for y, row in enumerate(rows):
        kind = filters[y % len(filters)] if filters else 0
        prev = rows[y - 1] if y else bytearray(len(row))
        out = bytearray(len(row))
        for i, value in enumerate(row):
            left = row[i - channels] if i >= channels else 0
            up = prev[i]
            up_left = prev[i - channels] if i >= channels else 0
            predictor = (0, left, up, (left + up) >> 1, _paeth(left, up, up_left))[kind]
            out[i] = (value - predictor) & 0xFF
        raw += bytes([kind]) + out
    data = zlib.compress(bytes(raw))
    size = max(1, len(data) // idat_parts + 1)
    idats = b"".join(_chunk(b"IDAT", data[i : i + size]) for i in range(0, len(data), size))
    header = struct.pack(">IIBBBBB", width, height, 8, 6 if alpha else 2, 0, 0, 0)
    return SIGNATURE + _chunk(b"IHDR", header) + idats + _chunk(b"IEND", b"")
