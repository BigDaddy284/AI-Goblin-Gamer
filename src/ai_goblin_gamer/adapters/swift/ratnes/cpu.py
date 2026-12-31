"""The processor's 256 opcodes: the one table that the tools take their instructions from.

Everything follows from the grid below, which has the names and modes of crates/cpu/src/decode.rt, and
from four short rules for time. tests/test_kit.py compares the grid with that file and the times with
recorded bus traces of the chip. `python3 -m tools.kit header` writes the same table for C,
tools/kit/cpu6502.h.

An addressing mode is one of imp acc imm zp zpx zpy izx izy abs abx aby ind rel.

https://www.nesdev.org/wiki/CPU_unofficial_opcodes
https://www.nesdev.org/6502_cpu.txt
"""
from typing import NamedTuple

# Two columns of the grid's text for each opcode: the name, and the mode after the colon.
_GRID = """
BRK:imp ORA:izx JAM:imp SLO:izx NOP:zp  ORA:zp  ASL:zp  SLO:zp  PHP:imp ORA:imm ASL:acc ANC:imm NOP:abs ORA:abs ASL:abs SLO:abs
BPL:rel ORA:izy JAM:imp SLO:izy NOP:zpx ORA:zpx ASL:zpx SLO:zpx CLC:imp ORA:aby NOP:imp SLO:aby NOP:abx ORA:abx ASL:abx SLO:abx
JSR:abs AND:izx JAM:imp RLA:izx BIT:zp  AND:zp  ROL:zp  RLA:zp  PLP:imp AND:imm ROL:acc ANC:imm BIT:abs AND:abs ROL:abs RLA:abs
BMI:rel AND:izy JAM:imp RLA:izy NOP:zpx AND:zpx ROL:zpx RLA:zpx SEC:imp AND:aby NOP:imp RLA:aby NOP:abx AND:abx ROL:abx RLA:abx
RTI:imp EOR:izx JAM:imp SRE:izx NOP:zp  EOR:zp  LSR:zp  SRE:zp  PHA:imp EOR:imm LSR:acc ALR:imm JMP:abs EOR:abs LSR:abs SRE:abs
BVC:rel EOR:izy JAM:imp SRE:izy NOP:zpx EOR:zpx LSR:zpx SRE:zpx CLI:imp EOR:aby NOP:imp SRE:aby NOP:abx EOR:abx LSR:abx SRE:abx
RTS:imp ADC:izx JAM:imp RRA:izx NOP:zp  ADC:zp  ROR:zp  RRA:zp  PLA:imp ADC:imm ROR:acc ARR:imm JMP:ind ADC:abs ROR:abs RRA:abs
BVS:rel ADC:izy JAM:imp RRA:izy NOP:zpx ADC:zpx ROR:zpx RRA:zpx SEI:imp ADC:aby NOP:imp RRA:aby NOP:abx ADC:abx ROR:abx RRA:abx
NOP:imm STA:izx NOP:imm SAX:izx STY:zp  STA:zp  STX:zp  SAX:zp  DEY:imp NOP:imm TXA:imp ANE:imm STY:abs STA:abs STX:abs SAX:abs
BCC:rel STA:izy JAM:imp SHA:izy STY:zpx STA:zpx STX:zpy SAX:zpy TYA:imp STA:aby TXS:imp TAS:aby SHY:abx STA:abx SHX:aby SHA:aby
LDY:imm LDA:izx LDX:imm LAX:izx LDY:zp  LDA:zp  LDX:zp  LAX:zp  TAY:imp LDA:imm TAX:imp LXA:imm LDY:abs LDA:abs LDX:abs LAX:abs
BCS:rel LDA:izy JAM:imp LAX:izy LDY:zpx LDA:zpx LDX:zpy LAX:zpy CLV:imp LDA:aby TSX:imp LAS:aby LDY:abx LDA:abx LDX:aby LAX:aby
CPY:imm CMP:izx NOP:imm DCP:izx CPY:zp  CMP:zp  DEC:zp  DCP:zp  INY:imp CMP:imm DEX:imp SBX:imm CPY:abs CMP:abs DEC:abs DCP:abs
BNE:rel CMP:izy JAM:imp DCP:izy NOP:zpx CMP:zpx DEC:zpx DCP:zpx CLD:imp CMP:aby NOP:imp DCP:aby NOP:abx CMP:abx DEC:abx DCP:abx
CPX:imm SBC:izx NOP:imm ISC:izx CPX:zp  SBC:zp  INC:zp  ISC:zp  INX:imp SBC:imm NOP:imp SBC:imm CPX:abs SBC:abs INC:abs ISC:abs
BEQ:rel SBC:izy JAM:imp ISC:izy NOP:zpx SBC:zpx INC:zpx ISC:zpx SED:imp SBC:aby NOP:imp ISC:aby NOP:abx SBC:abx INC:abx ISC:abx
""".split()

LENGTH = {"imp": 1, "acc": 1, "imm": 2, "zp": 2, "zpx": 2, "zpy": 2, "izx": 2, "izy": 2, "rel": 2,
          "abs": 3, "abx": 3, "aby": 3, "ind": 3}

STORES = {"STA", "STX", "STY"}
MODIFY = {"ASL", "LSR", "ROL", "ROR", "INC", "DEC"}
BRANCHES = {"BPL": ("n", 0), "BMI": ("n", 1), "BVC": ("v", 0), "BVS": ("v", 1),
            "BCC": ("c", 0), "BCS": ("c", 1), "BNE": ("z", 0), "BEQ": ("z", 1)}
_ODD_STORES = {"SAX", "SHA", "SHX", "SHY", "TAS"}
_ODD_MODIFY = {"SLO", "RLA", "SRE", "RRA", "DCP", "ISC"}
_MEMORY = {"zp", "zpx", "zpy", "izx", "izy", "abs", "abx", "aby"}

# Cycles by what an instruction does with its operand's address. A read through abx, aby or izy takes
# one more if the index crosses a page; a write or a modification always takes that cycle.
_TIME = {"r": {"zp": 3, "zpx": 4, "zpy": 4, "abs": 4, "abx": 4, "aby": 4, "izx": 6, "izy": 5},
         "w": {"zp": 3, "zpx": 4, "zpy": 4, "abs": 4, "abx": 5, "aby": 5, "izx": 6, "izy": 6},
         "m": {"zp": 5, "zpx": 6, "zpy": 6, "abs": 6, "abx": 7, "aby": 7, "izx": 8, "izy": 8}}
_FLOW = {"BRK": 7, "RTI": 6, "RTS": 6, "JSR": 6, "PHA": 3, "PHP": 3, "PLA": 4, "PLP": 4, "JAM": 0}


class Op(NamedTuple):
    code: int
    name: str
    mode: str
    length: int      # bytes. BRK is 1, though RTI comes back to the second byte after it
    cycles: int      # without what a crossed page or a taken branch adds; 0 for JAM, which never ends
    cross: bool      # one more cycle if the index crosses a page
    access: str      # what it does at its operand's address: "r", "w", "m" (reads, then writes twice) or ""
    tail: int        # how many of its last cycles write. JSR and BRK write too, but not at the end: 0
    official: bool


def _op(code, name, mode):
    if mode == "imp" and name == "NOP":
        official = code == 0xEA
    else:
        official = code & 3 != 3 and name not in ("JAM", "SHX", "SHY") and name != "NOP"
    access = ""
    if mode in _MEMORY and name not in ("JMP", "JSR"):
        access = "w" if name in STORES | _ODD_STORES else "m" if name in MODIFY | _ODD_MODIFY else "r"
    if name in _FLOW:
        cycles = _FLOW[name]
    elif name == "JMP":
        cycles = 5 if mode == "ind" else 3
    else:
        cycles = _TIME[access][mode] if access else 2
    tail = {"w": 1, "m": 2}.get(access, 1 if name in ("PHA", "PHP") else 0)
    cross = access == "r" and mode in ("abx", "aby", "izy")
    return Op(code, name, mode, LENGTH[mode], cycles, cross, access, tail, official)


OPS = tuple(_op(i, *cell.split(":")) for i, cell in enumerate(_GRID))
assert len(OPS) == 256 and sum(o.official for o in OPS) == 151

FORMAT = {"imm": "#$%02X", "zp": "$%02X", "zpx": "$%02X,X", "zpy": "$%02X,Y", "izx": "($%02X,X)", "izy": "($%02X),Y",
          "abs": "$%04X", "abx": "$%04X,X", "aby": "$%04X,Y", "ind": "($%04X)", "rel": "$%04X", "acc": "A", "imp": ""}


def operand(op, pc, rest):
    """The operand that the bytes `rest` behind the opcode at `pc` stand for; a branch's is its target."""
    if op.length == 1:
        return None
    if op.length == 3:
        return rest[0] | rest[1] << 8
    if op.mode == "rel":
        return pc + 2 + (rest[0] - 256 if rest[0] > 127 else rest[0]) & 0xFFFF
    return rest[0]


def text(name, mode, value=None):
    """An instruction as an assembler writes it."""
    shape = FORMAT[mode]
    return (name + " " + (shape % value if "%" in shape else shape)).strip()


# For C: the modes that crates/cpu keeps apart by what the instruction does to the flow.
_SHAPES = {"JMP": {"abs": "JMP_ABS", "ind": "JMP_IND"}, "JSR": "JSR", "RTS": "RTS", "RTI": "RTI", "BRK": "BRK"}
_KINDS = """ORA AND EOR ADC SBC CMP CPX CPY BIT LDA LDX LDY STA STX STY ASL LSR ROL ROR INC DEC INX INY DEX DEY TAX TAY TSX
TXA TXS TYA CLC CLD CLI CLV SEC SED SEI NOP PHA PHP PLA PLP BPL BMI BVC BVS BCC BCS BNE BEQ JMP JSR RTS RTI BRK
JAM SLO RLA SRE RRA SAX LAX DCP ISC ANC ALR ARR SBX ANE LXA LAS SHA SHX SHY TAS""".split()
_AREAS = "IMP ACC IMM ZP ZPX ZPY ABS ABX ABY IZX IZY REL JMP_ABS JMP_IND JSR RTS RTI BRK".split()


def _lines(words, prefix):
    out, line = [], "   "
    for w in words:
        if len(line) + len(w) + len(prefix) > 98:
            out, line = out + [line], "   "
        line += " %s%s," % (prefix, w)
    return "\n".join(out + [line])


def header():
    """The table as a C header."""
    rows = []
    for o in OPS:
        shape = _SHAPES.get(o.name, o.mode.upper())
        shape = shape[o.mode] if isinstance(shape, dict) else shape
        rows.append("    X(0x%02X, %s, %s, %d, %d, %d, %s, %d, %d)" % (
            o.code, o.name, shape, o.length, o.cycles, o.cross, {"r": "READ", "w": "WRITE", "m": "MODIFY"}.get(o.access, "NONE"),
            o.tail, o.official))
    return """/* The processor's opcodes, written by `python3 -m tools.kit header` from tools/kit/cpu.py: don't edit.
 * That file says what the columns mean and where they come from. */
#ifndef KIT_CPU6502_H
#define KIT_CPU6502_H

typedef enum {
    AM_ILL = 0,
%s
} AddrMode;

typedef enum {
    OP_ILL = 0,
%s
} OpKind;

enum { ACCESS_NONE, ACCESS_READ, ACCESS_WRITE, ACCESS_MODIFY };

/* X(code, name, mode, length, cycles, one more if a page is crossed, access, writes at the end, official) */
#define KIT_OPS(X) \\
%s

#endif
""" % (_lines(_AREAS, "AM_"), _lines(_KINDS, "OP_"), " \\\n".join(rows))
