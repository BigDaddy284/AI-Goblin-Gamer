"""A tiny NES cartridge of our own for the headless adapter's tests (T-747).

Nothing of any game: a program written for these tests, hand-assembled below (6502 machine
code, each instruction's bytes beside its mnemonic), on mapper 0 (NROM, 16 KiB of program,
8 KiB of blank pattern tables). It turns the screen off, clears the console's RAM, waits two
vertical blanks and switches the frame interrupt on. Every frame after that, in the
interrupt, it reads player 1's pad and:

- adds 1 to ``FRAMES`` (a byte that counts frames);
- adds 1 to ``POSITION`` while Right is held and takes 1 from it while Left is held (so the
  lab's sign of play, one button raising a byte another lowers, exists);
- adds 1 to ``A_PRESSES`` while A is held.

The tests write it to a file in a temporary folder with ``write_cartridge``. ``jammed_bytes``
is a second one whose processor stops at once, on an instruction it doesn't know.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

# The headless tests run wherever the emulator package is installed; elsewhere they are
# skipped with this reason (genuinely inapplicable there: T-747, recorded in the tracker).
NO_PACKAGE = "the headless emulator package is not installed"
HAS_PACKAGE = importlib.util.find_spec("cynes") is not None
needs_headless = pytest.mark.skipif(not HAS_PACKAGE, reason=NO_PACKAGE)

# The stable-retro tests (T-747b) run wherever stable-retro is installed, which is Linux only;
# elsewhere they are skipped with this reason (genuinely inapplicable on Windows: recorded in
# the tracker).
NO_RETRO = "stable-retro is not installed (Linux only)"
HAS_RETRO = importlib.util.find_spec("stable_retro") is not None
needs_retro = pytest.mark.skipif(not HAS_RETRO, reason=NO_RETRO)


def let_go_of_retro() -> None:
    """Disconnect the adapter holding stable-retro's one emulator in the process if it is
    still connected (a test that failed half-way), so that one failure doesn't make every
    later stable-retro test fail with "one game at a time". Run after each such test."""
    if not HAS_RETRO:
        return
    from ai_goblin_gamer.adapters import retro  # noqa: PLC0415

    holder = retro._holder() if retro._holder is not None else None
    if holder is not None and holder.is_connected:
        holder.disconnect()


# A board (mapper) of the same cartridge whose emulators map no cartridge RAM at 0x6000 (UxROM;
# with one 16 KiB bank the program is seen at 0x8000 and at 0xC000 as on mapper 0).
NO_CARTRIDGE_RAM_BOARD = 2

# The RAM addresses the program uses (the tests' own, nothing of any game).
POSITION = 0x10
FRAMES = 0x11
A_PRESSES = 0x12
PAD = 0x13  # the pad's eight bits as last read

PRG_SIZE = 16 * 1024
CHR_SIZE = 8 * 1024
PRG_BASE = 0x8000  # where the 16 KiB bank is seen first (it is mirrored at 0xC000)

RESET_AT = 0x8000
NMI_AT = 0x8040
IRQ_AT = 0x8076

# fmt: off
RESET = bytes([
    0x78,                    # 8000 SEI
    0xD8,                    # 8001 CLD
    0xA2, 0xFF,              # 8002 LDX #$FF
    0x9A,                    # 8004 TXS
    0xA9, 0x00,              # 8005 LDA #$00
    0x8D, 0x00, 0x20,        # 8007 STA $2000      frame interrupt off
    0x8D, 0x01, 0x20,        # 800A STA $2001      screen off
    0xA2, 0x00,              # 800D LDX #$00
    0x95, 0x00,              # 800F STA $00,X      clear the 2 KiB of RAM, a page at a time
    0x9D, 0x00, 0x01,        # 8011 STA $0100,X
    0x9D, 0x00, 0x02,        # 8014 STA $0200,X
    0x9D, 0x00, 0x03,        # 8017 STA $0300,X
    0x9D, 0x00, 0x04,        # 801A STA $0400,X
    0x9D, 0x00, 0x05,        # 801D STA $0500,X
    0x9D, 0x00, 0x06,        # 8020 STA $0600,X
    0x9D, 0x00, 0x07,        # 8023 STA $0700,X
    0xE8,                    # 8026 INX
    0xD0, 0xE6,              # 8027 BNE $800F
    0x2C, 0x02, 0x20,        # 8029 BIT $2002      wait for a vertical blank
    0x10, 0xFB,              # 802C BPL $8029
    0x2C, 0x02, 0x20,        # 802E BIT $2002      and another
    0x10, 0xFB,              # 8031 BPL $802E
    0xA9, 0x80,              # 8033 LDA #$80
    0x8D, 0x00, 0x20,        # 8035 STA $2000      frame interrupt on
    0x4C, 0x38, 0x80,        # 8038 JMP $8038      wait for it, for ever
])

NMI = bytes([
    0x48,                    # 8040 PHA
    0x8A,                    # 8041 TXA
    0x48,                    # 8042 PHA
    0xA9, 0x01,              # 8043 LDA #$01
    0x8D, 0x16, 0x40,        # 8045 STA $4016      latch the pad
    0xA9, 0x00,              # 8048 LDA #$00
    0x8D, 0x16, 0x40,        # 804A STA $4016
    0xA2, 0x08,              # 804D LDX #$08
    0xAD, 0x16, 0x40,        # 804F LDA $4016      eight bits: A, B, Select, Start,
    0x4A,                    # 8052 LSR A          Up, Down, Left, Right
    0x26, PAD,               # 8053 ROL PAD
    0xCA,                    # 8055 DEX
    0xD0, 0xF7,              # 8056 BNE $804F
    0xE6, FRAMES,            # 8058 INC FRAMES
    0xA5, PAD,               # 805A LDA PAD
    0x29, 0x01,              # 805C AND #$01       Right
    0xF0, 0x02,              # 805E BEQ $8062
    0xE6, POSITION,          # 8060 INC POSITION
    0xA5, PAD,               # 8062 LDA PAD
    0x29, 0x02,              # 8064 AND #$02       Left
    0xF0, 0x02,              # 8066 BEQ $806A
    0xC6, POSITION,          # 8068 DEC POSITION
    0xA5, PAD,               # 806A LDA PAD
    0x29, 0x80,              # 806C AND #$80       A
    0xF0, 0x02,              # 806E BEQ $8072
    0xE6, A_PRESSES,         # 8070 INC A_PRESSES
    0x68,                    # 8072 PLA
    0xAA,                    # 8073 TAX
    0x68,                    # 8074 PLA
    0x40,                    # 8075 RTI
])

IRQ = bytes([
    0x40,                    # 8076 RTI
])
# fmt: on


def _word(value: int) -> bytes:
    return bytes([value & 0xFF, value >> 8])


def cartridge_bytes() -> bytes:
    """The whole file: the 16-byte iNES header, the program bank, blank pattern tables."""
    header = b"NES\x1a" + bytes([1, 1, 0, 0]) + bytes(8)  # 1 x 16 KiB, 1 x 8 KiB, mapper 0
    prg = bytearray([0xFF] * PRG_SIZE)
    for at, code in ((RESET_AT, RESET), (NMI_AT, NMI), (IRQ_AT, IRQ)):
        offset = at - PRG_BASE
        assert prg[offset : offset + len(code)] == bytes([0xFF] * len(code)), "code overlaps"
        prg[offset : offset + len(code)] = code
    vectors = _word(NMI_AT) + _word(RESET_AT) + _word(IRQ_AT)  # at 0xFFFA, the bank's end
    prg[PRG_SIZE - len(vectors) :] = vectors
    return header + bytes(prg) + bytes(CHR_SIZE)


def write_cartridge(
    folder: Path, name: str = "cartridge.nes", *, jammed: bool = False, board: int = 0
) -> Path:
    """Write the cartridge (or the jammed one) into ``folder`` and give its path; ``board``
    is the mapper number its header names (0 unless said)."""
    path = Path(folder) / name
    whole = bytearray(jammed_bytes() if jammed else cartridge_bytes())
    whole[6] = (whole[6] & 0x0F) | ((board & 0x0F) << 4)  # the mapper's low four bits
    whole[7] = (whole[7] & 0x0F) | (board & 0xF0)  # and its high four
    path.write_bytes(bytes(whole))
    return path


def jammed_bytes() -> bytes:
    """A cartridge whose first instruction jams the processor (0x02 is no instruction)."""
    whole = bytearray(cartridge_bytes())
    whole[16 + RESET_AT - PRG_BASE] = 0x02
    return bytes(whole)
