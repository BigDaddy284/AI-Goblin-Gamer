"""Turns the parts of a program that a run has used into C for machine.h: blocks.inc.

The text is made of the macros of lifted.h, which has two sets of them: functions that jump to each other
for the processor, and the cases of one switch for the graphics card. Nothing depends on the list of
places being complete or right. At a place without a block, and wherever a block says LEAVE, the
interpreter goes on, and a block does what the interpreter does, to the cycle.

A block follows the program from its first instruction along the way that the run took most often,
through jumps, calls and returns, for at most `most` instructions. It ends with a write to the board,
so the banks are the same from its first instruction to its last. The output is made from the game, so
it stays out of the repository."""
import array, collections, re

from ai_goblin_gamer.adapters.swift.ratnes.lift import ALWAYS, COUNTED, LOOK, POLL, STIR
from ai_goblin_gamer.adapters.swift.ratnes.m6502 import CYC, LEN, LOADS, MODES, OPS, RMW, STORES

KIND = dict(OPS)
KIND[ALWAYS] = 'BRANCH'
STRAIGHT = dict(TAX='x = a; NZ(x);', TAY='y = a; NZ(y);', TXA='a = x; NZ(a);', TYA='a = y; NZ(a);', TSX='x = sp; NZ(x);', TXS='sp = x;',
                INX='x = (x + 1u) & 0xFFu; NZ(x);', INY='y = (y + 1u) & 0xFFu; NZ(y);', DEX='x = (x - 1u) & 0xFFu; NZ(x);', DEY='y = (y - 1u) & 0xFFu; NZ(y);',
                CLC='cf = 0;', SEC='cf = 1;', CLV='VF = 0;', SEI='ID |= FI;', CLD='ID &= ~(u32)FD;', SED='ID |= FD;', NOP='', PHA='PUSH(a);', PHP='PUSH(FLAGS | FB);', PLA='PULL(a); NZ(a);')
SHIFT = dict(ASL='cf = m >> 7; m = m << 1 & 0xFFu;', LSR='cf = m & 1u; m >>= 1;', ROL='m = m << 1 | cf; cf = m >> 8; m &= 0xFFu;', ROR='m |= cf << 8; cf = m & 1u; m >>= 1;',
             INC='m = (m + 1u) & 0xFFu;', DEC='m = (m - 1u) & 0xFFu;')
TAKEN = {0x10: '!(nz & 0x180u)', 0x30: '(nz & 0x180u)', 0x50: '!VF', 0x70: 'VF', 0x90: '!cf', 0xB0: 'cf', 0xD0: '(nz & 0xFFu)', 0xF0: '!(nz & 0xFFu)'}
MEETS = 32 # so many places in a frame, at most, where the lanes of a card wait for each other: more gain nothing
LOT = 32  # blocks that stay together when several compilers share the work: engine.c
SILENT = set(range(0x4000, 0x4010)) | {0x4011}  # writes that only the sound hears
LENGTHS = {0x4000, 0x4003, 0x4004, 0x4007, 0x4008, 0x400B, 0x400C, 0x400F}  # ... but for the length counters, which $4015 shows


class Translator:
    """seen: {(place, CPU address): times it ran}. once: each instruction stands in one block only, and a
    block ends where another one enters. The text is short, and a graphics card's lanes meet again there. plain: the
    text is for plain.h, where most writes to picture and sound do nothing."""

    def __init__(self, game, seen, most=40, once=False, plain=False):
        self.g, self.most, self.waits, self.once, self.plain = game, most, game.waits(), once, plain
        # A waiting loop as a whole is the interpreter's: it leaves out the turns that change nothing.
        self.idle = set()
        for p, mark in enumerate(self.waits):
            if mark in (LOOK, POLL) or mark in COUNTED.values():
                for (q, pc) in [at for at in seen if at[0] == p]:
                    op, mode, arg = game.decode(p)
                    head = arg if OPS[op] == 'JMP' else (pc + 2 + (arg ^ 0x80) - 0x80) & 0xFFFF
                    self.idle.update(range(p - (pc - head), p + LEN[mode]))
        self.count = collections.Counter(seen)
        self.ids, self.todo, self.text = {}, [], {}

    # -- where an address leads, seen from code at (place, address); None: only known when it runs

    def place(self, addr, p, pc):
        g, size = self.g, len(self.g.prg)
        if addr < 0x8000: return None
        if g.mapper in (0, 3): return (addr - 0x8000) % size
        if g.window == 0x8000: return p - p % 0x8000 + addr - 0x8000
        if g.mapper == 2 and addr >= 0xC000: return size - 0x4000 + addr - 0xC000
        if g.mapper == 4 and addr >= 0xE000: return size - 0x2000 + addr - 0xE000
        if (addr ^ pc) & (0x10000 - g.window) == 0: return p - p % g.window + addr % g.window
        return None

    def past(self, p, pc):
        """The next place where something is done, in a program that slice.h has changed."""
        if not self.g.sliced: return p, pc
        for _ in range(4096):
            d = self.g.decode(p) if p is not None else None
            if d is None: break
            if d[0] == ALWAYS: at = (pc + 2 + (d[2] ^ 0x80) - 0x80) & 0xFFFF; p, pc = self.place(at, p, pc), at
            elif d[0] == 0xEA and (p + 1) % self.g.window: p, pc = p + 1, pc + 1
            else: break
        return p, pc

    def go(self, addr, p, pc):
        q, addr = self.past(self.place(addr, p, pc), addr)
        if q is None: return 'GO(0x%04Xu);' % addr
        if self.g.decode(q) is None or not self.useful(q, addr): return 'LEAVE(0x%04Xu);' % addr
        return 'TO(%d);' % self.need(q, addr)

    def useful(self, p, pc):
        """Is there anything to translate at this place, or would the block give up at once?"""
        op, mode, arg = self.g.decode(p)
        if op == ALWAYS: return True
        what = OPS[op]
        return not (what in ('BRK', 'CLI', 'PLP', 'RTI') or p in self.idle or (what == 'JMP' and self.waits[p]))

    def board(self, d):
        """Is this a write to the board? The banks may be others afterwards."""
        return OPS.get(d[0]) in STORES and (d[1] == 'AB' and d[2] >= 0x8000 or d[1] in ('AX', 'AY') and 0x8000 <= d[2] <= 0xFF00) # past $FFFF comes RAM

    def silent(self, what, mode, arg): return what in STORES and mode == 'AB' and arg in SILENT and not (self.g.sound and arg in LENGTHS)

    def ends(self, d):
        """Does a card's block end behind this instruction? What comes next then has to be the start of another one."""
        op, mode, arg = d
        what = OPS[op]
        if self.board(d): return True
        if mode != 'AB' or not 0x2000 <= arg < 0x6000 or self.silent(what, mode, arg): return False
        if what not in STORES: return arg not in (0x4016, 0x4017) and not (self.plain and arg < 0x4000 and arg & 7 == 2)
        return not self.plain or arg in (0x4014, 0x4016) or arg >= 0x4018 or (arg < 0x4000 and arg & 7 == 0)

    def need(self, p, pc):
        if (p, pc) not in self.ids:
            self.ids[p, pc] = len(self.ids) + 1
            self.todo.append((p, pc))
        return self.ids[p, pc]

    def run(self):
        """Blocks for the places where the program's runs came from somewhere else, and for all they lead to."""
        after, comes = set(), set() # what follows an instruction, but for jumps: where something is done, and all
        for (p, pc) in self.count:
            d = self.g.decode(p)
            if d and KIND[d[0]] not in ('JMP', 'JMPI', 'RTS', 'JSR', 'BRANCH'): comes.add((p + LEN[d[1]], pc + LEN[d[1]]))
            if d and self.past(p, pc) == (p, pc) and self.useful(p, pc) and not self.board(d) and KIND[d[0]] not in ('JMP', 'JMPI', 'RTS', 'JSR', 'BRANCH'): after.add(self.past(p + LEN[d[1]], pc + LEN[d[1]]))
        self.heads = set()
        if self.once:
            for (p, pc) in self.count:
                op, mode, arg = self.g.decode(p) or (0xEA, 'IMP', 0)
                to = [arg] if KIND[op] in ('JMP', 'JSR') else [(pc + 2 + (arg ^ 0x80) - 0x80) & 0xFFFF] if KIND[op] == 'BRANCH' else []
                if KIND[op] == 'JSR': to.append(pc + 3)
                for t in to: self.heads.add(self.past(self.place(t, p, pc) if t != pc + 3 or (p + 3) % self.g.window else None, t))
                # behind what a card leaves to the interpreter or to its one place for writes: from there it goes on only where a block begins
                known = self.g.decode(p) and KIND[op] not in ('JMP', 'JMPI', 'RTS', 'JSR', 'BRANCH') and (p + LEN[mode]) % self.g.window
                if known and (not self.useful(p, pc) or self.ends((op, mode, arg))):
                    at = self.past(p + LEN[mode], pc + LEN[mode])
                    if at in self.count and self.g.decode(at[0]) and self.useful(*at): self.heads.add(at); self.need(*at)
        for at in sorted({self.past(*at) for at in self.count}):
            if at not in after and self.g.decode(at[0]) and self.useful(*at): self.need(*at)
        for at in sorted(self.count):
            to = self.past(*at)
            if to != at and at not in comes and self.g.decode(to[0]) and self.useful(*to): self.need(*to)
        while self.todo:
            at = self.todo.pop()
            self.text[at] = self.block(*at)

    # -- memory

    def byte_at(self, base, reg, p, pc):
        """An expression for the byte at base + reg where it is known what lies there, else None."""
        last, idx = base + (255 if reg else 0), ' + ' + reg if reg else ''
        if last < 0x800: return 'RAM(0x%03Xu%s)' % (base, idx)
        if last < 0x2000: return 'RAM((0x%04Xu%s) & 0x7FFu)' % (base, idx)
        if base >= 0x8000 and last < 0x10000:
            q, r = self.place(base, p, pc), self.place(last, p, pc)
            if q is None or r is None: return 'PRG_MAPPED(0x%04Xu%s)' % (base, idx)
            if not reg: return '0x%02Xu' % self.g.prg[q]
            if r == q + 255: return 'PRG(0x%05Xu%s)' % (q, idx)
            return 'PRG_MAPPED(0x%04Xu%s)' % (base, idx)
        return None

    # -- a block

    def block(self, p, pc):
        g, out, vis, calls = self.g, [], set(), []
        pend = 0           # cycles not yet added to t
        spent = [0]        # the most cycles from each check to the next
        def flush():
            nonlocal pend
            if pend: out.append('T(%du);' % pend); pend = 0
        def leave(at):
            flush(); out.append('LEAVE(0x%04Xu);' % at)
        def check(at):
            """After a register was used, something may be due sooner than it was."""
            out.append('CHECK(@%d@, 0x%04Xu);' % (len(spent), at)); spent.append(0)
        start, left = (p, pc), self.most
        while True:
            d = g.decode(p) if p is not None else None
            if p is None: flush(); out.append('GO(0x%04Xu);' % pc); break
            if d is None or ((p, pc) != start and not self.useful(p, pc)): leave(pc); break
            if (p, pc) in vis or left == 0 or ((p, pc) in self.heads and (p, pc) != start): flush(); out.append(self.go(pc, p, pc)); break
            op, mode, arg = d
            if op == ALWAYS: op, mode, arg = 0x4C, 'AB', (pc + 2 + (arg ^ 0x80) - 0x80) & 0xFFFF
            what, n, cost = OPS[op], LEN[mode], CYC[op]
            vis.add((p, pc))
            nxt, after = (pc + n) & 0xFFFF, p + n
            if what == 'NOP' and g.sliced:
                p, pc = None if g.mapper not in (0, 3) and after % g.window == 0 else after, nxt
                continue
            left -= 1
            if g.mapper not in (0, 3) and after % g.window == 0: after = None
            if what == 'BRANCH':
                to = (nxt + (arg ^ 0x80) - 0x80) & 0xFFFF
                extra = 2 if (to ^ nxt) & 0xFF00 else 1
                q = self.place(to, p, pc)
                spent[-1] += cost + extra
                out.append('INSTR;')
                pend += cost
                often = not self.once and q is not None and self.count[q, to] and self.count[after, nxt] * 2 < self.count[q, to] and (q, to) not in vis and self.useful(q, to) if after is not None else False
                if often:
                    out.append('UNLESS(%s) { T(%du); %s }' % (TAKEN[op], pend, self.go(nxt, p, pc)))
                    pend += extra
                    p, pc = q, to
                else:
                    out.append('WHEN(%s) { T(%du); %s }' % (TAKEN[op], pend + extra, self.go(to, p, pc)))
                    p, pc = after, nxt
                continue
            if what == 'JMP': spent[-1] += cost; out.append('INSTR;'); pend += cost; p, pc = self.place(arg, p, pc), arg; continue
            if what == 'JSR':
                spent[-1] += cost; out.append('INSTR;'); pend += cost
                back = pc + 2
                out.append('CALL(0x%02Xu, 0x%02Xu);' % (back >> 8, back & 255))
                if not self.once: calls.append((after, nxt))
                if after is not None and g.decode(after) and self.useful(after, nxt): self.need(after, nxt)
                p, pc = self.place(arg, p, pc), arg
                continue
            if what == 'RTS':
                spent[-1] += cost; out.append('INSTR;'); pend += cost
                if calls:
                    p, pc = calls.pop()
                    out.append('BACK_TO(0x%04Xu, %du);' % (pc, pend))
                    continue
                flush(); out.append('BACK;'); break
            if what == 'JMPI':
                lo, hi = self.byte_at(arg, None, p, pc), self.byte_at(arg & 0xFF00 | (arg + 1) & 0xFF, None, p, pc)
                if not (lo and hi): leave(pc); break
                spent[-1] += cost; out.append('INSTR;'); pend += cost; flush()
                out.append('ad = %s | %s << 8; GO(ad);' % (lo, hi)); break
            if what == 'RTI': leave(pc); break
            if what in STRAIGHT:
                spent[-1] += cost; pend += cost
                out.append('INSTR; ' + STRAIGHT[what])
                p, pc = after, nxt
                continue
            if mode == 'ACC':
                spent[-1] += cost; pend += cost
                out.append('INSTR; m = a; %s a = m; NZ(a);' % SHIFT[what])
                p, pc = after, nxt
                continue
            # memory
            reg = dict(ZX='x', ZY='y', AX='x', AY='y').get(mode)
            reads, writes = what in LOADS or what in RMW, what in STORES or what in RMW
            act = 'DO_%s;' % what if what in LOADS else SHIFT[what] + ' NZ(m);' if what in RMW else 'm = %s;' % what[2].lower()
            if mode == 'IMM': src = '0x%02Xu' % arg
            elif mode == 'ZP': src = 'RAM(0x%02Xu)' % arg
            elif mode in ('ZX', 'ZY'): src = 'RAM((0x%02Xu + %s) & 0xFFu)' % (arg, reg)
            elif mode in ('AB', 'AX', 'AY'): src = self.byte_at(arg, reg, p, pc)
            else: src = None
            crosses = reads and not writes and mode in ('AX', 'AY') and arg & 0xFF
            if src and not (writes and arg >= 0x8000):
                spent[-1] += cost + bool(crosses); pend += cost
                s = 'INSTR; '
                if crosses: s += 't += (0x%02Xu + %s) >> 8; ' % (arg & 0xFF, reg)
                if reads: s += 'm = %s; ' % src
                s += act
                if writes: s += ' WROTE(%s) %s = (u8)m;' % (src[4:-1], src) # src is RAM(...)
                out.append(s)
                p, pc = after, nxt
                continue
            if self.silent(what, mode, arg):
                spent[-1] += cost; pend += cost
                out.append('INSTR;')
                p, pc = after, nxt
                continue
            onto = self.board(d)
            if what in RMW and mode in ('AB', 'AX', 'AY') and arg >= 0x8000: leave(pc); break
            # through a pointer, or to a register
            flush()
            if mode == 'IX': where = 'by = ad = ZPW((0x%02Xu + x) & 0xFFu);' % arg
            elif mode == 'IY': where = 'by = ZPW(0x%02Xu); ad = (by + y) & 0xFFFFu;' % arg
            elif reg: where = 'by = 0x%04Xu; ad = (by + %s) & 0xFFFFu;' % (arg, reg)
            else: where = 'ad = 0x%04Xu;' % arg
            over = 'over = ((by ^ ad) & 0xFF00u) != 0u;' if reads and not writes and mode in ('IY', 'AX', 'AY') else 'over = 0;'
            kind = 'RMW' if what in RMW else 'READ' if reads else 'WRITE'
            spent[-1] += cost + 1
            how = '0x%04Xu, ' % pc + ('0x%04Xu, ' % nxt if kind == 'WRITE' else '') + '%du, %s' % (cost, act)
            if onto:
                out.append('%s WRITE_BOARD(%s);' % (where, how))
                to = self.past(after, nxt) if after is not None else (None, nxt)
                if to[0] is not None and g.decode(to[0]) and self.useful(*to): self.need(*to)
                break
            out.append('%s %s %s_%s(%s);' % (where, over, kind, 'IO' if mode == 'AB' else 'ANY', how))
            check(nxt)
            p, pc = after, nxt
        return out, spent

    def keep(self, share, lines, once=b''):
        """Leaves out all but the blocks where the runs spent `share` of their instructions, or the most of
        `lines` lines. The interpreter has the rest. With what replay --once has written, the first blocks are places where
        a card's lanes can wait for each other: RT_MEETS in machine.h."""
        ran = {}
        for at, (out, spent) in self.text.items(): ran[at] = self.count[at] * len(out)
        total, sofar, size, stay = sum(ran.values()), 0, 0, set()
        for at in sorted(ran, key=lambda at: (-ran[at], at)):
            if not ran[at] or sofar >= share * total or size >= lines: break
            stay.add(at); sofar += ran[at]; size += len(self.text[at][0])
        name = {i: at for at, i in self.ids.items()}
        first = self.meetings(once, stay)
        number = {at: i + 1 for i, at in enumerate(first + sorted(stay - set(first)))}
        self.meets = len(first)
        ahead = self.ahead(stay, name)
        def jump(at, m):
            to = name[int(m.group(1))]
            how = 'TO' if (at, to) in ahead and number[to] > self.meets else 'VIA'
            return '%s(%d);' % (how, number[to]) if to in number else 'LEAVE(0x%04Xu);' % to[1]
        self.text = {at: ([re.sub(r'\bTO\((\d+)\);', lambda m: jump(at, m), l) for l in self.text[at][0]], self.text[at][1]) for at in stay}
        self.ids = number
        return sofar / max(total, 1), size

    def ahead(self, blocks, name):
        """The jumps from block to block that a card can take at once. The others close a loop: they go through the one place where
        its lanes meet, so that none runs far ahead of the rest."""
        to = {at: [t for l in self.text[at][0] for t in (name[int(n)] for n in re.findall(r'\bTO\((\d+)\);', l)) if t in blocks] for at in blocks}
        ahead, state = set(), {}
        for first in sorted(blocks):
            if first in state: continue
            state[first], path = 1, [(first, iter(to[first]))]
            while path:
                at, rest = path[-1]
                t = next(rest, None)
                if t is None: state[at] = 2; path.pop(); continue
                if state.get(t) == 1: continue
                ahead.add((at, t))
                if t not in state: state[t] = 1; path.append((t, iter(to[t])))
        return ahead

    def meetings(self, once, blocks):
        """Blocks that at least half of the frames pass once and next to none more often, in their order, spread over the frame."""
        a, size = array.array('I', once), len(self.g.prg)
        if not a: return []
        if len(a) != 12 * size: raise ValueError('not for this game')
        most, places = max(a[0::3]), []
        for at in blocks:
            k = 3 * (at[0] + (at[1] >> 13 & 3) * size)
            n, more, where = a[k:k + 3]
            if 2 * n >= most and 1000 * more <= n: places.append((where, at))
        out, last = [], None
        for where, at in sorted(places):
            if last is None or where >= last + 1000 / MEETS: out.append(at); last = where
        return out

    # -- the file

    def write(self, f): # changed: to an open file
        order = sorted(self.ids, key=lambda at: self.ids[at])
        if True:
            f.write('/* made by translate.py from a ROM image: not for the repository */\n')
            f.write('#ifdef RT_DECLARE\n%s#else\n' % ''.join('DECLARE(%d)\n' % self.ids[at] for at in order))
            for k, at in enumerate(order):
                if k % LOT == 0: f.write('#endif\n' * (k > 0) + '#if RT_LOT(%d)\n' % (k // LOT))
                out, spent = self.text[at]
                body = '\n    '.join(out)
                for i, n in enumerate(spent): body = body.replace('@%d@' % i, '%du' % n)
                f.write('BLOCK(%d, 0x%04Xu, %du) /* %05X */\n    %s\nEND\n' % (self.ids[at], at[1], spent[0], at[0], body))
            f.write('#endif\n' * (1 + (len(order) > 0)))
        return len(order), sum(len(t[0]) for t in self.text.values())

    def index(self):
        """For each place: the block that begins there, and in bits 30 and 31 the slot of 8 KiB from which it is seen."""
        a = array.array('I', bytes(4 * len(self.g.prg)))
        best = {}
        ids = dict(self.ids)
        if self.g.sliced: # a return can come to a place where nothing is done any more
            for at in self.count:
                if self.past(*at) in self.ids: ids.setdefault(at, self.ids[self.past(*at)])
        for (p, pc), i in ids.items():
            if p not in best or self.count[p, pc] > self.count[p, best[p]]: best[p] = pc; a[p] = i | (pc >> 13 & 3) << 30
        return a.tobytes()


def seen_in(path, size):
    """The places in a file of replay --cover."""
    if isinstance(path, bytes): a = array.array('I', path)
    else:
        with open(path, 'rb') as f: a = array.array('I', f.read())
    if len(a) != 4 * size: raise ValueError('%s is not for this game' % path)
    return {(i % size, 0x8000 + (i // size) * 0x2000 + i % 0x2000): n for i, n in enumerate(a) if n}
