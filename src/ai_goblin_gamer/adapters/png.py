"""A small PNG decoder for emulator screenshots (standard library only).

Supports what emulators produce: 8-bit RGB or RGBA, not interlaced. Output is packed RGB.
"""

from __future__ import annotations

import struct
import zlib

from ai_goblin_gamer.core import AdapterError

SIGNATURE = b"\x89PNG\r\n\x1a\n"
_CHANNELS = {2: 3, 6: 4}  # colour type -> bytes per pixel at 8 bits


def png_end(data: bytes | bytearray) -> int | None:
    """Length of the complete PNG at the start of ``data``, or None if it is not complete yet.

    Raises ``AdapterError`` if the data cannot be a PNG.
    """
    if len(data) < len(SIGNATURE):
        if not SIGNATURE.startswith(bytes(data)):
            raise AdapterError("screenshot is not a PNG image")
        return None
    if bytes(data[:8]) != SIGNATURE:
        raise AdapterError("screenshot is not a PNG image")
    position = 8
    while position + 8 <= len(data):
        length = int.from_bytes(data[position : position + 4], "big")
        kind = bytes(data[position + 4 : position + 8])
        end = position + 12 + length
        if end > len(data):
            return None
        if kind == b"IEND":
            return end
        position = end
    return None


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def _read_chunks(data: bytes) -> tuple[tuple[int, ...], bytes]:
    """Check every chunk's CRC; return the IHDR fields and the joined IDAT data."""
    if data[:8] != SIGNATURE:
        raise AdapterError("screenshot is not a PNG image")
    position = 8
    header: tuple[int, ...] | None = None
    compressed = bytearray()
    while position < len(data):
        if position + 8 > len(data):
            raise AdapterError("PNG is truncated")
        (length,) = struct.unpack(">I", data[position : position + 4])
        chunk_type = data[position + 4 : position + 8]
        body = data[position + 8 : position + 8 + length]
        crc_bytes = data[position + 8 + length : position + 12 + length]
        if len(body) != length or len(crc_bytes) != 4:
            raise AdapterError("PNG is truncated")
        if zlib.crc32(chunk_type + body) != struct.unpack(">I", crc_bytes)[0]:
            raise AdapterError(f"PNG chunk {chunk_type!r} is corrupt (bad CRC)")
        if chunk_type == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif chunk_type == b"IDAT":
            compressed += body
        elif chunk_type == b"IEND":
            if header is None:
                break
            return header, bytes(compressed)
        position += 12 + length
    raise AdapterError("PNG is missing its header or end")


def _unfilter_row(row: bytearray, previous: bytearray, filter_type: int, channels: int) -> None:
    stride = len(row)
    if filter_type == 0:
        return
    if filter_type == 1:
        for i in range(channels, stride):
            row[i] = (row[i] + row[i - channels]) & 0xFF
    elif filter_type == 2:
        for i in range(stride):
            row[i] = (row[i] + previous[i]) & 0xFF
    elif filter_type == 3:
        for i in range(stride):
            left = row[i - channels] if i >= channels else 0
            row[i] = (row[i] + ((left + previous[i]) >> 1)) & 0xFF
    elif filter_type == 4:
        for i in range(stride):
            left = row[i - channels] if i >= channels else 0
            upper_left = previous[i - channels] if i >= channels else 0
            row[i] = (row[i] + _paeth(left, previous[i], upper_left)) & 0xFF
    else:
        raise AdapterError(f"PNG row has unknown filter {filter_type}")


def decode_png(data: bytes) -> tuple[int, int, bytes]:
    """Decode a PNG into (width, height, packed RGB bytes)."""
    header, compressed = _read_chunks(data)
    width, height, depth, colour, _compression, _filter, interlace = header
    if depth != 8 or colour not in _CHANNELS or interlace != 0:
        raise AdapterError(
            f"unsupported PNG (bit depth {depth}, colour type {colour}, interlace {interlace})"
        )
    if width == 0 or height == 0:
        raise AdapterError("PNG has no pixels")
    channels = _CHANNELS[colour]
    stride = width * channels
    try:
        raw = zlib.decompress(compressed)
    except zlib.error as exc:
        raise AdapterError(f"PNG image data is corrupt: {exc}") from None
    if len(raw) != height * (stride + 1):
        raise AdapterError("PNG image data has the wrong length")

    out = bytearray(width * height * 3)
    previous = bytearray(stride)
    for y in range(height):
        start = y * (stride + 1)
        row = bytearray(raw[start + 1 : start + 1 + stride])
        _unfilter_row(row, previous, raw[start], channels)
        line = slice(y * width * 3, (y + 1) * width * 3)
        if channels == 3:
            out[line] = row
        else:
            rgb = bytearray(width * 3)
            rgb[0::3], rgb[1::3], rgb[2::3] = row[0::4], row[1::4], row[2::4]
            out[line] = rgb
        previous = row
    return width, height, bytes(out)
