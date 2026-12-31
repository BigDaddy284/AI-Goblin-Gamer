"""What an NES game file says of its cartridge (T-842): the sizes and the board, and the program
as it is. Used only to convert the program for the graphics card; the file is not changed and
nothing of it is kept."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from ai_goblin_gamer.core import AdapterError

__all__ = ["Cartridge", "read"]

PRG_UNIT, CHR_UNIT = 0x4000, 0x2000
_HEADER, _TRAINER = 16, 512


@dataclass(frozen=True)
class Cartridge:
    """The names are those that ``ratnes/lift.py`` asks for."""

    mapper: int
    submapper: int
    mirroring: str  # vertical, horizontal or four
    region: str  # ntsc or something else
    prg_ram: int
    prg_nvram: int
    prg: bytes = field(repr=False)
    chr: bytes = field(repr=False)
    sha256: str = ""


def _ram(shift: int) -> int:
    return 64 << shift if shift else 0


def _rom(low: int, high: int, unit: int) -> int:
    if high == 15:  # a power of two times 1, 3, 5 or 7
        return int((1 << (low >> 2)) * ((low & 3) * 2 + 1))
    return (high << 8 | low) * unit


def read(contents: bytes) -> Cartridge:
    """The cartridge in a game file (iNES, or its second edition)."""
    head = contents[:_HEADER]
    if len(head) < _HEADER or head[:4] != b"NES\x1a":
        raise AdapterError("this is not an NES game file")
    battery = bool(head[6] & 2)
    if head[7] & 0x0C == 8:
        mapper, submapper = head[6] >> 4 | head[7] & 0xF0 | (head[8] & 15) << 8, head[8] >> 4
        region = "ntsc" if head[12] & 3 in (0, 2) else "other"
        ram, kept = _ram(head[10] & 15), _ram(head[10] >> 4)
        prg_size = _rom(head[4], head[9] & 15, PRG_UNIT)
        chr_size = _rom(head[5], head[9] >> 4, CHR_UNIT)
    else:
        # Old tools wrote text over the header's end: only half of the board's number counts then.
        clean = not head[7] & 0x0C and not any(head[12:])
        mapper, submapper = head[6] >> 4 | (head[7] & 0xF0 if clean else 0), 0
        region = "other" if clean and head[9] & 1 else "ntsc"
        size = (head[8] or 1) * 0x2000 if clean else 0x2000
        ram, kept = (0, size) if battery else (size, 0)
        prg_size, chr_size = head[4] * PRG_UNIT, head[5] * CHR_UNIT
    at = _HEADER + (_TRAINER if head[6] & 4 else 0)
    prg, chars = contents[at : at + prg_size], contents[at + prg_size : at + prg_size + chr_size]
    if not prg or len(prg) != prg_size or len(chars) != chr_size:
        raise AdapterError("the game file is shorter than it says")
    return Cartridge(
        mapper=mapper,
        submapper=submapper,
        mirroring="four" if head[6] & 8 else "vertical" if head[6] & 1 else "horizontal",
        region=region,
        prg_ram=ram,
        prg_nvram=kept,
        prg=prg,
        chr=chars,
        sha256=hashlib.sha256(prg + chars).hexdigest(),
    )
