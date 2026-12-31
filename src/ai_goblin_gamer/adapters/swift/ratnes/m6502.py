"""The official opcodes for the translator, and the word that machine.h has for each (RT_INFO). Both come from the
table of tools/kit/cpu.py; the names of the modes and the branches are those of machine.h."""


from ai_goblin_gamer.adapters.swift.ratnes import cpu

_NAME = dict(imp='IMP', acc='ACC', imm='IMM', zp='ZP', zpx='ZX', zpy='ZY', izx='IX', izy='IY', abs='AB', abx='AX', aby='AY', rel='REL', ind='IND')
_ROW = {o.code: o for o in cpu.OPS if o.official}
MODES = {c: _NAME[o.mode] for c, o in _ROW.items()}
LEN = {_NAME[m]: n for m, n in cpu.LENGTH.items()}
CYC = [_ROW[c].cycles if c in _ROW else 0 for c in range(256)]
OPS = {c: 'BRANCH' if o.name in cpu.BRANCHES else 'JMPI' if o.mode == 'ind' else o.name for c, o in _ROW.items()}
LOADS = {'ORA', 'AND', 'EOR', 'ADC', 'SBC', 'CMP', 'CPX', 'CPY', 'BIT', 'LDA', 'LDX', 'LDY'}
STORES, RMW = cpu.STORES, cpu.MODIFY
# the order of the two enums in machine.h
_KIND = ['', 'ORA', 'AND', 'EOR', 'ADC', 'SBC', 'CMP', 'CPX', 'CPY', 'BIT', 'LDA', 'LDX', 'LDY', 'STA', 'STX', 'STY', 'ASL', 'ROL', 'LSR', 'ROR', 'INC', 'DEC',
         'TAX', 'TAY', 'TXA', 'TYA', 'TSX', 'TXS', 'INX', 'INY', 'DEX', 'DEY', 'CLC', 'SEC', 'CLI', 'SEI', 'CLV', 'CLD', 'SED', 'NOP',
         'PHA', 'PHP', 'PLA', 'PLP', 'BRANCH', 'JMP', 'JMPI', 'JSR', 'RTS', 'RTI', 'BRK']
_MODE = dict(IMP=0, ACC=0, REL=0, IND=0, IMM=1, ZP=2, ZX=3, ZY=4, AB=5, AX=6, AY=7, IX=8, IY=9)


def info(op):
    """RT_INFO's word: cycles, mode, what, reads, writes, page cycle, writes at the end, length."""
    if op not in _ROW: return 0
    o, what = _ROW[op], OPS[op]
    kind = 0 if what in ('JMP', 'JSR') else _MODE[MODES[op]]
    return (o.cycles | kind << 3 | _KIND.index(what) << 7 | (o.access in ('r', 'm')) << 13 | (o.access in ('w', 'm')) << 14
            | o.cross << 15 | o.tail << 16 | o.length << 18)


def table():
    return 'TABLE u32 RT_INFO[256] = {\n%s};\n' % ''.join('    %s,\n' % ', '.join('0x%05X' % info(o) for o in range(r, r + 8)) for r in range(0, 256, 8))
