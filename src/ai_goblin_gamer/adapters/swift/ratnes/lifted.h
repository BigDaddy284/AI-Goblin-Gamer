/*
 * lifted.h: how translated code runs. Included by machine.h if RT_LIFTED is defined.
 *
 * blocks.inc (translate.py) holds the program in the macros below. A block does what the interpreter does,
 * to the cycle. It runs only while its instructions end before `lim`, the first cycle in which something
 * else can happen: the vertical blank, a dot to leave out, a byte for the sample channel. Everything rare
 * is left to the interpreter: LEAVE stores the registers and gives up at the start of an instruction.
 *
 * For the processor each block is a function, and one jumps to the next with a tail call, so that the
 * registers of the 6502 stay in registers. On a card (RT_CARD) they are the cases of one switch. The tests run that form on
 * a processor too.
 */
#ifndef ROUTE_LIFTED_H
#define ROUTE_LIFTED_H

/* The first cycle that a block must not run past. 0 after an error or at a sprite DMA. */
FN u32 rt_limit(const Ctx *c) {
    const u32 stop = quiet_until(c), ask = dmc_next(c->s), till = stop < ask ? stop : ask;
    if (c->err || c->s->oam || c->fork == 2u) return 0;
#if RT_IRQ
    if (!(c->r.id & FI)) { const u32 low = irq_from(c); return c->s->ack_to ? 0u : low < till ? low : till; }
#endif
    return till;
}

#ifdef RT_ENGINE /* all parts use the ones of part 0 */
#define LIFTED __attribute__((visibility("hidden"), noinline))
LIFTED u32 lifted_read(Ctx *c, u32 ad, u32 cyc);
LIFTED void lifted_write(Ctx *c, u32 ad, u32 m, u32 cyc);
#else
#define LIFTED SLOW
#endif
#if !defined RT_ENGINE || RT_PART == 0
LIFTED u32 lifted_read(Ctx *c, u32 ad, u32 cyc) { c->lines = (u8)(ad >> 8); return rt_read(c, ad, cyc); }
LIFTED void lifted_write(Ctx *c, u32 ad, u32 m, u32 cyc) {
#if RT_WRAM
    if (ad - 0x6000u < 0x2000u && rt_wram_open(c)) { WIDE_WRAM(ad); RT_WRAM_AT(c->s, ad) = (u8)m; return; }
#endif
    write_io(c, ad, m, cyc);
}
#endif

#ifdef RT_COUNT
#define INSTR c->inside++
#else
#define INSTR (void)0
#endif
#define RAM(e) ram[e]
#if RT_CARD
#define WROTE(e) MARK(low, high, e)
#else
#define WROTE(e)
#endif
/* Statements are plain braces, not do-while: in OpenCL C, LEAVE is a `break` and TO a `continue`. */
#if RT_CARD
/* rt_blocks has these as variables of its own. In `c` they would be in memory, since routines that aren't inlined get its address. */
#define HOME s
#define ROM rom
#define VF vf
#else
#define HOME c->s
#define ROM c->rom
#define VF c->vf
#endif
#define PRG(e) ROM->prg[e]
#define PRG_MAPPED(e) ROM->prg[rt_place(c, (e))]
#define ZPW(e) (ram[e] | (u32)ram[((e) + 1u) & 0xFFu] << 8)
#define NZ(v) nz = (v)
#define ID c->r.id
#define T(n) t += (n)
#define FLAGS ((nz & 0x180u ? 0x80u : 0u) | VF << 6 | FU | ID | (nz & 0xFFu ? 0u : FZ) | cf)
#define PUSH(v) { ram[0x100u | sp] = (u8)(v); sp = (sp - 1u) & 0xFFu; }
#define PULL(v) { sp = (sp + 1u) & 0xFFu; v = ram[0x100u | sp]; }
#define CALL(hi, lo) { ram[0x100u | sp] = hi; ram[0x100u | ((sp - 1u) & 0xFFu)] = lo; sp = (sp - 2u) & 0xFFu; }
#define POP_PC(ad) { ad = ram[0x100u | ((sp + 1u) & 0xFFu)] | (u32)ram[0x100u | ((sp + 2u) & 0xFFu)] << 8; sp = (sp + 2u) & 0xFFu; ad = (ad + 1u) & 0xFFFFu; }
#define BACK { POP_PC(ad); GO(ad); }
#define BACK_TO(pc, n) { POP_PC(ad); if (UNLIKELY(ad != (pc))) { T(n); GO(ad); } }
#define WHEN(e) if (e)
#define UNLESS(e) if (!(e))
#define CHECK(n, pc) if (UNLIKELY(t + (n) > lim)) LEAVE(pc)
#define ADDS(v) { const u32 v_ = (v); const u32 s_ = a + v_ + cf; VF = (~(a ^ v_) & (a ^ s_)) >> 7 & 1u; cf = s_ >> 8; a = s_ & 0xFFu; nz = a; }
#define DO_ORA a |= m; nz = a
#define DO_AND a &= m; nz = a
#define DO_EOR a ^= m; nz = a
#define DO_ADC ADDS(m)
#define DO_SBC ADDS(m ^ 0xFFu)
#define DO_CMP cf = a >= m; nz = (a - m) & 0xFFu
#define DO_CPX cf = x >= m; nz = (x - m) & 0xFFu
#define DO_CPY cf = y >= m; nz = (y - m) & 0xFFu
#define DO_BIT nz = (m & a) | (m & 0x80u) << 1; VF = m >> 6 & 1u
#define DO_LDA a = m; nz = m
#define DO_LDX x = m; nz = m
#define DO_LDY y = m; nz = m
/* Memory that isn't known when the block is made. */
/* An index may make the processor read twice: the interpreter knows how. */
#define TWICE(ad) ((ad) - 0x2000u < 0x4000u && (((ad) & 0xE007u) == 0x2002u || ((ad) & 0xE007u) == 0x2007u || (ad) - 0x4015u < 3u))
/* ... and where the first read is: without the carry into the high byte. */
#define FIRST(ad) ((by & 0xFF00u) | ((ad) & 0xFFu))
/* The cartridge's RAM, if it is there and switched on. */
#if RT_WRAM
#define WRAM_READ(ad) ((ad) - 0x6000u < 0x2000u && rt_wram_on(c))
#define WRAM_WRITE(ad) ((ad) - 0x6000u < 0x2000u && rt_wram_open(c))
#define WRAM(ad) RT_WRAM_AT(HOME, ad)
#define WRAM_SET(ad) { WIDE_WRAM(ad); WRAM(ad) = (u8)m; }
#else
#define WRAM_READ(ad) 0
#define WRAM_WRITE(ad) 0
#define WRAM(ad) HOME->ram[0] /* never used */
#define WRAM_SET(ad) {}
#endif
/* plain.h: what $2002 gives, and the writes that do next to nothing. They stay in the block. */
#if RT_PLAIN
#define STATUS_READ(ad) ((ad) < 0x4000u && ((ad) & 7u) == 2u)
#define STATUS { m = (u32)HOME->flag << 7 | (u32)HOME->turn << 6; HOME->flag = 0; HOME->turn ^= 1u; }
#define SMALL_WRITE(ad) ((ad) - 0x2000u < 0x2018u && (ad) != 0x4014u && (ad) != 0x4016u && !((ad) < 0x4000u && !((ad) & 7u) && HOME->flag))
#define SMALL(ad) { if ((ad) == 0x4017u) HOME->quiet = m >> 6 & 1u; else if ((ad) < 0x4000u) { if (!((ad) & 7u)) HOME->ctrl = (u8)m; if (((ad) & 7u) == 1u) HOME->mask = (u8)m; } }
#else
#define STATUS_READ(ad) 0
#define STATUS
#define SMALL_WRITE(ad) 0
#define SMALL(ad)
#endif
#if RT_CARD
/* On a graphics card each access to a register would bring a copy of the picture chip. So reads are the interpreter's, but
 * for the pads, which a program reads many times for each child, and writes have one place for all: RT_STORE. */
FN u32 lifted_pad(RtState *s, u32 ad) {
    const u32 bit = s->shift[ad & 1u] & 1u;
    s->shift[ad & 1u] = (u8)(s->shift[ad & 1u] >> 1 | 0x80u);
    return 0x40u | bit;
}
#define READ_REG(pc, n, act) { if (ad - 0x4016u > 1u || HOME->strobe) LEAVE(pc); INSTR; T(n); m = lifted_pad(HOME, ad); act }
#define READ_ANY(pc, n, act) { if (ad - 0x2000u < 0x6000u && !WRAM_READ(ad) && (ad - 0x4016u > 1u || over || HOME->strobe)) LEAVE(pc); INSTR; T((n) + over); \
    m = ad < 0x2000u ? (u32)ram[ad & 0x7FFu] : ad >= 0x8000u ? PRG_MAPPED(ad) : ad >= 0x6000u ? (u32)WRAM(ad) : lifted_pad(HOME, ad); act }
#if RT_STORE
#define STORE(pc, next, n, act) { INSTR; act T(n); over = (next); b = RT_STORE; continue; }
#else
#define STORE(pc, next, n, act) LEAVE(pc)
#endif
#define WRITE_REG(pc, next, n, act) STORE(pc, next, n, act)
#define WRITE_BOARD(pc, next, n, act) STORE(pc, next, n, act)
#define WRITE_ANY(pc, next, n, act) { if (ad >= 0x2000u && !WRAM_WRITE(ad)) { if (TWICE(FIRST(ad))) LEAVE(pc); STORE(pc, next, n, act) } INSTR; act T(n); \
    if (ad >= 0x2000u) WRAM_SET(ad) else { WROTE(ad) ram[ad & 0x7FFu] = (u8)m; } }
#else
/* After a register was used, `lim` may be another. */
#define READ_REG(pc, n, act) { INSTR; T(n); m = lifted_read(c, ad, t - 1u); if (ad < 0x6000u) lim = rt_limit(c); act }
#define READ_ANY(pc, n, act) { if (UNLIKELY(over && ad - 0x2000u < 0x6000u)) LEAVE(pc); INSTR; T((n) + over); \
    if (ad < 0x2000u) m = ram[ad & 0x7FFu]; else if (ad >= 0x8000u) m = PRG_MAPPED(ad); else if (WRAM_READ(ad)) m = WRAM(ad); \
    else { m = lifted_read(c, ad, t - 1u); lim = rt_limit(c); } act }
#define WRITE_REG(pc, next, n, act) { INSTR; act T(n); lifted_write(c, ad, m, t - 1u); if (ad < 0x6000u) lim = rt_limit(c); }
#define WRITE_BOARD(pc, next, n, act) { INSTR; act T(n); lifted_write(c, ad, m, t - 1u); lim = rt_limit(c); GO(next); }
#define WRITE_ANY(pc, next, n, act) { if (UNLIKELY(ad >= 0x8000u || TWICE(FIRST(ad)))) LEAVE(pc); INSTR; act T(n); \
    if (ad < 0x2000u) ram[ad & 0x7FFu] = (u8)m; else if (WRAM_WRITE(ad)) WRAM_SET(ad) else { lifted_write(c, ad, m, t - 1u); lim = rt_limit(c); } }
#endif
/* The address is known when this is compiled, so one of the branches stays. (No DO_ macro may have a comma outside of brackets.) */
#define READ_IO(pc, n, act) if (WRAM_READ(ad)) { INSTR; T(n); m = WRAM(ad); act } else if (STATUS_READ(ad)) { INSTR; T(n); STATUS act } else READ_REG(pc, n, act)
#define WRITE_IO(pc, next, n, act) if (WRAM_WRITE(ad)) { INSTR; act T(n); WRAM_SET(ad) } else if (SMALL_WRITE(ad)) { INSTR; act T(n); SMALL(ad) } else WRITE_REG(pc, next, n, act)
#define RMW_IO(pc, n, act) { if (!WRAM_WRITE(ad)) LEAVE(pc); INSTR; T(n); m = WRAM(ad); act WRAM_SET(ad) }
#define RMW_ANY(pc, n, act) { if (UNLIKELY(ad >= 0x2000u)) LEAVE(pc); INSTR; T(n); m = ram[ad & 0x7FFu]; act WROTE(ad) ram[ad & 0x7FFu] = (u8)m; }

/* blocks.inc asks for each lot of blocks whether it is wanted. */
#ifdef RT_ENGINE
#define RT_LOT(k) (RT_PARTS == 1 || (RT_PART && (k) % (RT_PARTS - 1) == RT_PART - 1))
#else
#define RT_LOT(k) 1
#endif

/* The block that begins at an address, or 0. rom->block: its number and the 8 KiB slot it was made for. */
FN u32 rt_block_at(const Ctx *c, u32 pc) {
    if (pc < 0x8000u) return 0;
    const u32 e = c->rom->block[rt_place(c, pc)];
    return (e >> 30) == (pc >> 13 & 3u) ? e & 0x3FFFFFFFu : 0u;
}

#if !RT_CARD
#ifdef RT_ENGINE
#define BLOCK_HOME __attribute__((visibility("hidden")))
#else
#define BLOCK_HOME static
#endif
#if defined(__clang__) && __has_attribute(preserve_none)
#define BLOCK_CALL __attribute__((preserve_none, noinline)) void
#define BLOCK_TYPE __attribute__((preserve_none)) void
#else
#define BLOCK_CALL __attribute__((noinline)) void
#define BLOCK_TYPE void
#endif
#define BLOCK_FN BLOCK_HOME BLOCK_CALL
#define BLOCK_ARGS Ctx *c, u8 *ram, u32 t, u32 lim, u32 a, u32 x, u32 y, u32 sp, u32 nz, u32 cf
#define BLOCK_PASS c, ram, t, lim, a, x, y, sp, nz, cf
typedef BLOCK_TYPE BlockFn(BLOCK_ARGS);
#if __has_attribute(musttail)
#define JUMP_ON __attribute__((musttail)) return
#else /* GCC before 15: its optimizer makes the same jumps of these calls, since all blocks are of one type */
#pragma GCC optimize ("optimize-sibling-calls")
#define JUMP_ON return
#endif

static BLOCK_CALL rt_leave(BLOCK_ARGS) {
    (void)ram; (void)lim;
    c->r.a = a; c->r.x = x; c->r.y = y; c->r.sp = sp; c->r.nz = nz; c->r.cf = cf; c->r.cyc = t;
}

#define DECLARE(n) BLOCK_FN b_##n(BLOCK_ARGS);
#define RT_DECLARE
#include "blocks.inc"
#undef RT_DECLARE
#undef DECLARE

#ifdef RT_ENGINE
extern BLOCK_HOME BlockFn *const RT_FN[];
#else
static BlockFn *const RT_FN[];
#endif
#define TO(n) JUMP_ON b_##n(BLOCK_PASS)
#define VIA(n) TO(n)
#define LEAVE(at) do { c->r.pc = (at); JUMP_ON rt_leave(BLOCK_PASS); } while (0)
#define GO(at) do { const u32 at_ = (at), n_ = rt_block_at(c, at_); if (UNLIKELY(!n_)) LEAVE(at_); JUMP_ON RT_FN[n_](BLOCK_PASS); } while (0)
#define BLOCK(n, pc, most) BLOCK_FN b_##n(BLOCK_ARGS) { u32 m = 0, ad = 0, by = 0, over = 0; (void)m; (void)ad; (void)by; (void)over; CHECK(most, pc);
#define END }
#include "blocks.inc"
#undef BLOCK
#undef END

#if !defined RT_ENGINE || RT_PART == 0
#define RT_DECLARE
#define DECLARE(n) b_##n,
#ifndef RT_ENGINE
static
#endif
BlockFn *const RT_FN[] = {rt_leave,
#include "blocks.inc"
};
#undef RT_DECLARE
#undef DECLARE
#endif

/* Runs translated code from r->pc if there is any. 1 if it ran. */
FN u32 rt_blocks(Ctx *c, RtState *s, Regs *r, u32 lim) {
    (void)s;
    const u32 n = rt_block_at(c, r->pc), from = r->cyc;
    if (!n) return 0;
    c->vf = r->vf; c->r.id = r->id; c->r.pc = r->pc;
    RT_FN[n](c, c->s->ram, r->cyc, lim, r->a, r->x, r->y, r->sp, r->nz, r->cf);
    const u32 vf = c->vf;
    *r = c->r;
    r->vf = vf;
    return r->cyc != from;
}
#else
#define TO(n) goto b_##n;
#define VIA(n) { b = (n); continue; }
#define LEAVE(at) { over = (at); b = 0; break; }
#define GO(at) { over = (at); b = rt_block_at(c, over); continue; }
#define BLOCK(n, pc, most) case n: b_##n: { CHECK(most, pc);
#define END break; }

#if RT_MEETS
#define WAITS(b) ((b) <= RT_MEETS && (b) > round && lim) /* with a limit of 0 the block leaves at once, as it has to */
#else
#define WAITS(b) 0
#endif

/* Runs translated code from r->pc if there is any, or from the block before which this lane has waited, up to the next one
 * before which it has to wait. 1 if it ran or waits. s is c->s, handed down from where it was made: only so does a compiler
 * know in which of a card's memories it is. `over` is where to go on after the last block. */
FN u32 rt_blocks(Ctx *c, RtState *s, Regs *r, u32 lim) {
#if RT_MEETS
    const u32 round = c->round, woke = c->at;
    u32 b = woke ? woke : rt_block_at(c, r->pc);
    c->at = 0;
#else
    u32 b = rt_block_at(c, r->pc);
#endif
    if (!b) return 0;
    const u32 from = r->cyc;
    u32 t = from, a = r->a, x = r->x, y = r->y, sp = r->sp, nz = r->nz, cf = r->cf, vf = r->vf, m, ad, by, over = r->pc, low = 0, high = 0;
    ROMQ RtRom *rom = c->rom;
    u8 *ram = s->ram;
    c->r.id = r->id;
    while (b && !WAITS(b)) {
        switch (b) {
#include "blocks.inc"
#if RT_STORE
        case RT_STORE: lifted_write(c, ad, m, t - 1u); lim = rt_limit(c); GO(over)
#endif
        default: b = 0; break;
        }
    }
    r->a = a; r->x = x; r->y = y; r->sp = sp; r->nz = nz; r->cf = cf; r->vf = vf; r->pc = over; r->cyc = t;
    c->dirty[0] |= low; c->dirty[1] |= high;
    r->id = c->r.id;
#if RT_MEETS
    c->at = b;
    if (b || woke) return 1; /* also if nothing ran since: what came before the wait may have to be looked at */
#endif
    return t != from;
}
#endif
#endif
