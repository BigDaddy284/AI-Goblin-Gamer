/*
 * machine.h: a console that steps from one vertical blank to the next, for searches. One source for
 * the processor (C) and the graphics card (OpenCL C 1.2).
 *
 * It follows tools/clocked: every CPU cycle is counted, the vertical blank flag, the NMI, sprite DMA and
 * the sample channel's DMA come in the cycle in which `ratnes` has them, and the picture is followed as
 * far as sprite 0 and the sprite overflow flag go. There is no sound and no picture to look at. What the
 * machine doesn't know it refuses with an error; it never guesses, but for the overflow flag in a line in
 * the middle of which the picture is switched on.
 * It is untrusted. A run that a search finds counts when `ratnes` has replayed it.
 *
 * The game's board is fixed when this file is compiled. lift.py writes these into spec.h:
 *   RT_MAPPER, RT_PRG and RT_CHR (bytes; RT_CHR 0: 8 KiB of character RAM), RT_MIRROR (1: vertical),
 *   RT_WRAM (bytes at 6000), RT_WRAM_LEFT_OUT (1: there are some, but this machine lacks them), RT_CONFLICTS (the
 *   board has bus conflicts), RT_RAM_CODE (code may run from RAM), RT_SLICED (below), and the tables RT_INFO and, if the game was translated, the blocks (lifted.h).
 *
 * https://www.nesdev.org/wiki/CPU_memory_map
 * https://www.nesdev.org/wiki/PPU_scrolling
 * https://www.nesdev.org/wiki/PPU_frame_timing
 * https://www.nesdev.org/wiki/PPU_OAM#Sprite_0_hits
 * https://www.nesdev.org/wiki/CPU_interrupts
 * https://www.nesdev.org/wiki/DMA
 * https://www.nesdev.org/wiki/APU_DMC
 */
#ifndef ROUTE_MACHINE_H
#define ROUTE_MACHINE_H

#ifdef __OPENCL_VERSION__
#define RT_CARD 1
typedef uchar u8;
typedef ushort u16;
typedef uint u32;
typedef int i32;
typedef ulong u64;
#define ROMQ __global const
#define TABLE __constant
#define FN static inline
#define SLOW static
#define UNLIKELY(e) (e)
#else
#include <stddef.h>
#include <stdint.h>
#include <string.h>
typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef int32_t i32;
typedef uint64_t u64;
#define ROMQ const
#define TABLE static const
#define FN static inline
#define SLOW static __attribute__((noinline))
#define UNLIKELY(e) __builtin_expect(!!(e), 0)
#endif

#include "spec.h"
#ifndef RT_CARD
#define RT_CARD 0 /* 1: translated code in the form for a graphics card */
#endif
#ifndef RT_PLAIN
#define RT_PLAIN 0 /* 1: the program alone, plain.h */
#endif
#ifdef RT_SLICE /* reduce.c, which tries changed programs */
#undef RT_SLICED
#define RT_SLICED 1
#endif
#ifndef RT_SLICED
#define RT_SLICED 0 /* 1: slice.h has changed the program. NOPs take no time, and opcode 0x80 is a branch that is always taken */
#endif
#ifndef RT_SOUND
#define RT_SOUND 0 /* 1: the program hears of the sound chip's counters, by $4015 or by their interrupts */
#endif
#define RT_MMC3 (RT_MAPPER == 4 && !RT_PLAIN) /* 1: with the board's counter, mmc3.h */
#define RT_IRQ ((RT_SOUND && !RT_PLAIN) || RT_MMC3) /* 1: something can pull the interrupt line */
#define RT_BOARD (RT_MAPPER == 4 ? 16 : 8) /* bytes of the board's registers */

#define RT_NEVER 0xFFFFFFFFu
#ifndef RT_PATH
#define RT_PATH 100000u /* instructions of a frame that replay.c looks at */
#endif
/* A graphics card runs 32 lanes with one program counter. A lane that takes one turn more than its neighbours in some loop of
 * the game would stay a block behind them to the end of the frame, and the card would do the work of both. So blocks 1 to
 * RT_MEETS are places that a frame passes once, in this order (translate.py), and in round r a lane waits before each of them
 * whose number is above r. The next round begins when all wait or are through. Nothing but the speed depends on that. */
#ifndef RT_MEETS
#define RT_MEETS 0
#endif
/* A block that writes to a register or to the board gives the write to one more case of the card's switch, this one. So the
 * code for it is there once, and the lanes stay in the switch. 0: such writes are the interpreter's. */
#ifndef RT_STORE
#define RT_STORE 0
#endif
#define RT_HAND (2048u + RT_WRAM + 13u + RT_BOARD) /* bytes that rt_hand_out writes */
#define RT_CHR_RAM (RT_CHR == 0)

typedef struct {
    u8 prg[RT_PRG];
    u8 chr[RT_CHR ? RT_CHR : 16];
    u8 wait[RT_PRG]; /* marks at jumps that close waiting loops: 1 one that looks at memory, RT_POLL one
                        * that also looks at $2002, RT_STIR one that stirs a number. From lift.py. */
#ifdef RT_LIFTED
    u32 block[RT_PRG]; /* translated blocks by place: rt_block_at in lifted.h */
#endif
} RtRom;
#define RT_STIR 255u
#define RT_LOOK 1u
#define RT_POLL 2u /* 3 to 6: also counts its turns with INX, DEX, INY or DEY and gives up at 0 */

#if RT_PLAIN
/* Plain bytes, and between two frames nothing else than what the program can see. */
typedef struct {
    u8 ram[2048];
#if RT_WRAM
    u8 wram[RT_WRAM];
#endif
    u32 cyc;
    u16 pc;
    u8 a, x, y, s, p;
    u8 ctrl, mask, flag, turn, oam, high, quiet, nmi; /* turn: what $2002 says next of sprite 0; high: its height */
    u8 strobe, shift[2];
    u8 b[RT_BOARD];
    u8 pad_[RT_BOARD == 16 ? 10 : 2];
} RtState;
#else
#if RT_MMC3
/* The board's interrupt: see mmc3.h. */
typedef struct {
    i32 watched;  /* the position in this picture up to which it was followed */
    i32 fell;     /* the dot in which address line 12 went low */
    i32 since;    /* the position at which rendering was switched on in this frame */
    u32 irq;      /* the first cycle in which the processor sees the interrupt, also ahead of time, or RT_NEVER */
    u8 high, row; /* address line 12; bit 12 of the chip's address, which is part of the scroll */
    u8 counter, latch, on, reload, held, pending; /* Mmc3 in ratnes: irq_counter and so on */
    u8 slots;     /* the tables of the sprites that line -1 fetches */
    u8 skipped;   /* this frame has left out a dot */
    u8 stale;     /* `irq` has to be looked for again */
    u8 pad_[5];
} Counter;
#endif
/* Plain bytes. Times are cycles or dots from the start of the frame that is about to be stepped, so
 * equal machines have equal bytes. The size is a multiple of 16. */
typedef struct {
    u8 ram[2048];
#if RT_WRAM
    u8 wram[RT_WRAM];
#endif
#if RT_CHR_RAM
    u8 chr[8192];
#endif
    u8 nt[2048];
    u8 sprites[256];
    u8 pal[32];
    u32 cyc;     /* the first cycle of the next instruction */
    u32 vbl;     /* the dot that sets the next vertical blank flag */
    u32 tick;    /* sample channel: the cycle of the timer's next tick */
    u32 request; /* ... the first cycle in which its DMA may stop the processor, or RT_NEVER */
    u32 starts;  /* ... until this cycle a sample that was just started waits like a first byte */
    u32 loaded;  /* ... the cycle in which a sample's first byte came */
    u32 stops;   /* ... until this cycle a sample that was just stopped may still stop the processor */
    u32 frame;   /* vertical blanks begun: 0, 1, then 2 or 3 by the frame's parity */
    i32 drawn;   /* the dot of this picture up to which it was followed: 0 is the start of line 0 */
    i32 reached; /* ... and the background's address, which stays behind when nothing is left to look at: catch_up() */
    i32 fetched; /* the last line in which sprites were looked up for the next one */
    i32 turned;  /* the last dot in which the program moved the chip's address while the picture was on */
    i32 lit;     /* the dot in which it switched the picture on, in this one */
    i32 looked;  /* the dot up to which the lines were looked at for one with too many sprites */
    u16 pc, left, length, period, begin, next, v, t;
    u16 v0, v1;  /* the address at the start of this line, and behind the tile `seam`, if the program has moved it in this line */
    u8 a, x, y, s, p;
    u8 ctrl, mask, flag, seen, nmi, oam;
    u8 bits, full, kind, rate;
    u8 strobe, shift[2];
    u8 fine, second, buffer, known, hit, past, oam_at, bus, sprite[4];
    u8 quiet;    /* bit 6 of the last write to $4017: no frame interrupt. Bit 1: its flag is up all the same, for $4015 only */
    u8 b[RT_BOARD]; /* the board's registers, see the boards below */
    u8 over;     /* the sprite overflow flag */
    u8 seam, done; /* that tile, or 255, and how many of its eight dots were over */
    u8 pad_[RT_BOARD == 16 ? 2 : 10];
#if RT_SOUND
    i32 beat;      /* frame counter: the cycle at whose end its sequence began */
    u32 heard;     /* ... its clocks at the ends of all cycles before this one are done */
    u32 frame_irq; /* the first cycle in which its flag is seen, or RT_NEVER */
    u32 dmc_irq;   /* ... and the sample channel's */
    u8 len[4], on, halt, five, last; /* length counters; bit for bit: switched on, halted; $4017's bit 7; Dmc::last_byte */
#endif
#if RT_MMC3
    Counter count;
#endif
#if RT_IRQ
    u32 ack_from, ack_to; /* the line was low from here to before there, and then let go */
#if !RT_SOUND
    u32 pad_irq[2];
#endif
#endif
} RtState;
#endif

#if RT_WRAM
#define RT_WRAM_AT(s, a) (s)->wram[(a) & (RT_WRAM - 1u)]
#endif

/* The machine as words, to move it about quickly. */
#define RT_WORDS (sizeof(RtState) / 16)
typedef char rt_size_check[sizeof(RtState) % 16 == 0 ? 1 : -1];

enum {
    RT_OK = 0,
    RT_BAD_OPCODE = 1, /* an opcode outside the official 151 */
    RT_PC_OPEN = 2,    /* the program counter left the memory that programs run from */
    RT_STUCK = 3,      /* no end of the frame */
    RT_UNMODELLED = 4, /* something that this machine leaves out */
    RT_NO_FORK = 5,    /* the pads matter from the start of this frame: see rt_choose */
    RT_FORKED = 6,     /* no error: the pads have just been latched */
    RT_LONG = 7        /* plain.h: the frame's work doesn't fit into a frame */
};

enum { FC = 1, FZ = 2, FI = 4, FD = 8, FB = 16, FU = 32, FV = 64, FN_ = 128 };

/* Dots: 341 a line, 262 lines, three to a cycle. The picture chip is LEAD dots ahead when the first
 * cycle begins (ratnes: clock::RELEASE_LEAD); the flag rises in dot 1 of line 241 and falls in dot 1 of
 * line 261, and an odd frame leaves out a dot at the end of line 261 if the picture is on. */
#define LINE 341u
#define FRAME_DOTS (262u * LINE)
#define LEAD 6u
#define FLAG_END (20u * LINE)
#define SKIP_AT (20u * LINE + 338u)
#define TOP (-21 * (i32)LINE) /* where vertical blank begins, counted from line 0 */
#define HIT_LATE 1            /* the pixel in column x comes in dot x + 1 */

/* The registers while the program runs. N is set if nz & 0x180, Z if the low byte of nz is 0. */
typedef struct { u32 a, x, y, sp, nz, cf, vf, id, pc, cyc; } Regs;
/* The last jump at a waiting loop: where, when, with which registers, and whether anything was written since. */
typedef struct { u32 at, cyc, r0, r1, wrote; } Turn;

typedef struct {
    ROMQ RtRom *rom;
    RtState *s;
    u32 map[4];  /* where the 8 KiB at 8000, A000, C000 and E000 stand in the image */
    u8 pad[2];
    u8 on;       /* the next vertical blank raises an NMI */
    u8 gone;     /* a read of $2002 has cleared the next flag, or kept it from rising */
    u32 cut;     /* the cycle in which the flag rises: `ratnes` ends its frame after it */
    u32 see;     /* the first cycle in which the processor can see its NMI: `cut` or one later */
    u32 nmi_at;  /* the cycle in which an NMI was seen already, or RT_NEVER */
    u8 lines;    /* what the data lines still hold when a read begins that nothing answers */
    i32 hit_dot; /* the dot of the last hit */
    i32 over_at; /* the dot after s->looked in which the overflow flag shows, or a later picture's; -1: to be looked for */
    u32 err;
    u32 err_at;
    u32 fork;    /* 1: stop after the pads are latched; 2: they were; 3: it has stopped there */
    u32 vf;      /* V while translated code runs */
#if RT_SOUND
    u8 held;     /* a sample's byte that came just before the read of this cycle: $4015 shows its bit 5 */
#endif
#if RT_MMC3
    u8 rows[240], rows_known, mixed; /* the tables of the sprites that each line fetches, if sprites have 16 rows; are there both? */
#endif
    Regs r;      /* the other registers when it stops */
#ifdef RT_LATE
    u32 late;    /* writes that came after the vertical blank had begun */
    u16 late_at[8];
    u8 late_old[8];
#endif
#if RT_CARD
    u32 dirty[2]; /* see MARK */
    u32 wide[3];  /* see WIDE */
#if RT_MEETS
    u32 round, at; /* see RT_MEETS; `at`: the block before which this lane waits, or 0 */
#endif
#endif
#ifdef RT_COUNT
    u64 instrs, inside; /* instructions, and how many of them ran in translated blocks */
#endif
#ifdef RT_TRACK
    u32 now, *wrote; /* [0x8000] the frame in which each byte of memory was written last */
    u8 *carried;     /* [0x8000] 1: a frame has read what an earlier one wrote */
#endif
#ifdef RT_SLICE
    void *log;   /* where slice.h writes down the steps, or 0 */
#endif
#if defined(RT_COVER) && defined(__OPENCL_VERSION__) /* added here: on a card too */
    __global u32 *path; /* the places of this frame one after another: path_n of them, up to RT_PATH */
    u32 path_n;
#elif defined(RT_COVER)
    u32 *cover;  /* [RT_PRG] times the instruction at this place was run */
    u32 *path;   /* the places of this frame one after another, if somebody wants them: path_n of them */
    size_t path_n;
#endif
} Ctx;

/* RT_TRACK: which bytes of memory a frame reads that an earlier frame has written. */
#ifdef RT_TRACK
#define RT_BYTE(ad) ((ad) < 0x2000u ? (ad) & 0x7FFu : (ad) & 0x7FFFu)
#define SAW(ad) do { const u32 at_ = RT_BYTE(ad); if (c->wrote[at_] != c->now) c->carried[at_] = 1; } while (0)
#define SET(ad) c->wrote[RT_BYTE(ad)] = c->now
#else
#define SAW(ad) (void)0
#if RT_CARD
/* Which lines of 32 bytes of the RAM have been written: layer.h puts back only those. The stack's always count as such. */
#define SET(ad) do { if ((ad) < 0x2000u) MARK(c->dirty[0], c->dirty[1], ad) } while (0)
#define MARK(low, high, ad) { const u32 ad_l = (ad), bit_l = 1u << (ad_l >> 5 & 31u); if (ad_l & 0x400u) high |= bit_l; else low |= bit_l; }
#else
#define SET(ad) (void)0
#endif
#endif
/* The same for the larger parts, by 32nds: the cartridge's RAM (0), its RAM for tiles (1), and the nametables (2), by 256 bytes. */
#if RT_CARD
#define WIDE(part, at, size) c->wide[part] |= 1u << ((at) / (size))
#else
#define WIDE(part, at, size) (void)0
#endif
#define WIDE_WRAM(ad) WIDE(0, (ad) & (RT_WRAM - 1u), RT_WRAM / 32u)

FN void rt_fail(Ctx *c, u32 e, u32 at) { if (!c->err) { c->err = e; c->err_at = at; } }

/* Dot d is done at master clock 4 + 4d, and a cycle has 12 master clocks. The processor sees the NMI
 * line as it is 7 clocks into a cycle, and a read of $2002 the flag as it is 2 clocks into it. */
FN u32 done_at(u32 dot) { return 4u + 4u * dot; }
FN u32 cycle_of(u32 dot, u32 at) { u32 m = done_at(dot); return m <= at ? 0u : (m - at + 11u) / 12u; }
FN u32 is_get(u32 cyc) { return cyc & 1u; } /* the phase is part of `cyc`: see rt_init */

#ifdef RT_ELSEWHERE /* what follows is compiled apart: see engine.c */
#define rt_context rt_context_
#define rt_begin rt_begin_
#define rt_choose rt_choose_
#define rt_go rt_go_
#define rt_frame rt_frame_
#define rt_init rt_init_
#define rt_hand_in rt_hand_in_
#define rt_hand_out rt_hand_out_
#endif
#if defined RT_ELSEWHERE || defined RT_ENGINE
#define RT_SHARED __attribute__((visibility("hidden")))
RT_SHARED void rt_context_(Ctx *c, const RtRom *rom, RtState *s, u32 pad1, u32 pad2);
RT_SHARED void rt_begin_(Ctx *c);
RT_SHARED void rt_choose_(Ctx *c, u32 pad1, u32 pad2);
RT_SHARED u32 rt_go_(Ctx *c);
RT_SHARED u32 rt_frame_(Ctx *c);
#if RT_PLAIN
RT_SHARED int rt_hand_in_(RtState *s, const u8 *from, size_t n);
#else
RT_SHARED void rt_hand_out_(const RtState *s, u8 *to);
RT_SHARED u32 rt_init_(Ctx *c, const RtRom *rom, RtState *s, const u8 *ram, u32 dot_offset, u32 get_first);
#endif
#endif

#ifndef RT_ELSEWHERE
/* ---- boards */

FN void rt_banks(Ctx *c) {
    const RtState *s = c->s;
#if RT_MAPPER == 0 || RT_MAPPER == 3
    (void)s;
    for (u32 i = 0; i < 4u; i++) c->map[i] = (i * 0x2000u) % RT_PRG;
#elif RT_MAPPER == 2 /* https://www.nesdev.org/wiki/UxROM: b[0] the bank at 8000 */
    const u32 low = (s->b[0] * 0x4000u) % RT_PRG;
    c->map[0] = low; c->map[1] = low + 0x2000u; c->map[2] = RT_PRG - 0x4000u; c->map[3] = RT_PRG - 0x2000u;
#elif RT_MAPPER == 7 || RT_MAPPER == 11 || RT_MAPPER == 34 || RT_MAPPER == 66 /* b[0] the 32 KiB bank */
    for (u32 i = 0; i < 4u; i++) c->map[i] = (s->b[0] * 0x8000u + i * 0x2000u) % RT_PRG;
#elif RT_MAPPER == 1
    /* https://www.nesdev.org/wiki/MMC1: b[0] shift, b[1] count, b[2] control, b[3] and b[4] CHR, b[5] PRG,
     * b[6] the cycles for which a further write is a neighbour of the last one. */
    const u32 outer = RT_PRG > 0x40000 ? (s->b[3] & 16u) * 0x4000u : 0u, size = RT_PRG > 0x40000 ? 0x40000u : (u32)RT_PRG;
    const u32 bank = s->b[5] & 15u, mode = s->b[2] >> 2 & 3u;
    u32 low, high;
    if (mode < 2u) { low = (bank & 14u) * 0x4000u; high = low + 0x4000u; }
    else if (mode == 2u) { low = 0; high = bank * 0x4000u; }
    else { low = bank * 0x4000u; high = size - 0x4000u; }
    low = outer + low % size; high = outer + high % size;
    c->map[0] = low; c->map[1] = low + 0x2000u; c->map[2] = high; c->map[3] = high + 0x2000u;
#elif RT_MAPPER == 4
    /* https://www.nesdev.org/wiki/MMC3: b[0] the byte at 8000, b[1] 1 for horizontal mirroring, b[2] the byte at A001,
     * b[8] to b[15] the bank registers R0 to R7. b[3] to b[6] are for plain.h, from `count` at the end of a frame. */
    const u32 swap = s->b[0] >> 5 & 2u;
    c->map[swap] = s->b[14] * 0x2000u % RT_PRG; c->map[1] = s->b[15] * 0x2000u % RT_PRG;
    c->map[swap ^ 2u] = RT_PRG - 0x4000u; c->map[3] = RT_PRG - 0x2000u;
#else
#error "this board is not supported"
#endif
}

#if RT_PLAIN
#ifdef RT_SLICE
static void slice_note(Ctx *c, const Regs *r, u32 place, u32 b0, u32 b1, u32 b2);
static void slice_pushed(Ctx *c);
#endif
#include "plain.h"
#else
/* The byte of video memory at a nametable address. 0: lower, 1: upper, 2: vertical, 3: horizontal. */
FN u32 rt_mirror(const RtState *s) {
#if RT_MAPPER == 7
    return s->b[1];
#elif RT_MAPPER == 1
    return s->b[2] & 3u;
#elif RT_MAPPER == 4
    return 2u + s->b[1];
#else
    (void)s;
    return RT_MIRROR ? 2u : 3u;
#endif
}
FN u32 rt_nt(const RtState *s, u32 a) {
    const u32 m = rt_mirror(s);
    return (a & 0x3FFu) | (m == 0u ? 0u : m == 1u ? 0x400u : m == 2u ? a & 0x400u : a >> 1 & 0x400u);
}

FN u32 rt_chr_at(const RtState *s, u32 a) {
#if RT_MAPPER == 1
    if (s->b[2] & 16u) return (a & 0x1000u ? s->b[4] : s->b[3]) * 0x1000u + (a & 0xFFFu);
    return (s->b[3] >> 1) * 0x2000u + a;
#elif RT_MAPPER == 3 || RT_MAPPER == 11 || RT_MAPPER == 66
    return s->b[2] * 0x2000u + a;
#elif RT_MAPPER == 4
    const u32 k = (a >> 10 & 7u) ^ (s->b[0] >> 5 & 4u);
    return (k < 4u ? (s->b[8u + (k >> 1)] & 0xFEu) | (k & 1u) : s->b[6u + k]) * 0x400u + (a & 0x3FFu);
#else
    (void)s;
    return a;
#endif
}
FN u8 rt_chr(const Ctx *c, u32 a) {
#if RT_CHR_RAM
    return c->s->chr[rt_chr_at(c->s, a) & 0x1FFFu];
#else
    return c->rom->chr[rt_chr_at(c->s, a) % RT_CHR];
#endif
}

/* ---- the picture chip's clock */

/* When the vertical blank begins, for the memory and for the processor. */
FN void plan(Ctx *c) {
    c->cut = cycle_of(c->s->vbl, 12u);
    c->see = cycle_of(c->s->vbl, 7u);
}

/* Does what the dots done by master clock `m` do, but for the vertical blank itself. */
FN void dots_to(Ctx *c, u32 m) {
    RtState *s = c->s;
    if (s->seen == 3u || !s->frame) return;
    const u32 base = s->vbl - FRAME_DOTS; /* where the last flag rose; it may lie before 0 */
    if (!(s->seen & 1u) && m >= done_at(base + FLAG_END)) { s->flag = 0; s->seen |= 1u; s->hit = s->over = 0; }
    if (!(s->seen & 2u) && m >= done_at(base + SKIP_AT)) {
        /* blank f belongs to picture f - 1, and the first picture is even */
#if RT_MMC3
        s->count.skipped = !(s->frame & 1u) && (s->mask & 0x18u);
        s->count.stale = 1;
#endif
        if (!(s->frame & 1u) && (s->mask & 0x18u)) s->vbl--;
        s->seen |= 2u;
        plan(c); /* a dot less moves the vertical blank */
    }
}

/* ---- the picture, as far as sprite 0 goes */

FN void next_column(RtState *s) { s->v = (u16)((s->v & 31u) == 31u ? (s->v & ~31u) ^ 0x400u : s->v + 1u); }
FN void next_row(RtState *s) {
    if ((s->v & 0x7000u) != 0x7000u) { s->v = (u16)(s->v + 0x1000u); return; }
    const u32 row = s->v >> 5 & 31u;
    s->v &= 0x0C1Fu;
    if (row == 29u) s->v ^= 0x800u;
    else s->v |= (u16)(((row + 1u) & 31u) << 5);
}

/* Which of the sprite's eight columns are not empty in line `line`, the leftmost in bit 7. */
FN u32 sprite_row(const Ctx *c, i32 line) {
    const RtState *s = c->s;
    const u32 tall = s->ctrl >> 5 & 1u, tile = s->sprite[1];
    u32 row = (u32)(line - 1 - s->sprite[0]), at;
    if (s->sprite[2] & 0x80u) row = (tall ? 15u : 7u) - row;
    if (tall) at = (tile & 1u) * 0x1000u + (tile & 0xFEu) * 16u + (row & 8u) * 2u + (row & 7u);
    else at = (s->ctrl >> 3 & 1u) * 0x1000u + tile * 16u + row;
    u32 b = rt_chr(c, at) | rt_chr(c, at + 8u);
    if (s->sprite[2] & 0x40u) { u32 r = 0; for (u32 i = 0; i < 8u; i++) r = r << 1 | (b >> i & 1u); b = r; }
    return b;
}

/* Where a line that began at address `v` takes its tile `n` from: two columns were fetched ahead. */
FN u32 column_of(u32 v, u32 n) {
    const u32 col = (v & 31u) + (v >> 5 & 32u) + 62u + n;
    return (v & 0x7BE0u) | (col & 31u) | (col & 32u) << 5;
}

/* Is there something of the background in column `x`? */
FN u32 background(const Ctx *c, u32 x) {
    const RtState *s = c->s;
    const u32 p = x + s->fine, n = p >> 3;
    const u32 old = column_of(s->v0, n), new = column_of(s->v1, n), table = (s->ctrl >> 4 & 1u) * 0x1000u;
    /* Of the half fetched tile, each byte's address has its lower part from one dot and its upper part from the next. */
    const u32 k = n < s->seam ? 8u : n > s->seam ? 0u : s->done;
    const u32 tile = s->nt[rt_nt(s, (k > 1u ? old : k ? (new & 0xF00u) | (old & 0xFFu) : new) & 0xFFFu)];
    const u32 at = table + tile * 16u;
    return ((rt_chr(c, at + ((k > 4u ? old : new) >> 12)) | rt_chr(c, at + 8u + ((k > 6u ? old : new) >> 12))) >> (7u - (p & 7u))) & 1u;
}

/* Sprite 0 in the dots after `from` up to `to` of a line. */
FN void sprite_line(Ctx *c, i32 line, i32 from, i32 to) {
    RtState *s = c->s;
    if ((s->mask & 0x18u) != 0x18u || s->fetched != line - 1) return;
    const u32 row = sprite_row(c, line);
    if (!row) return;
    for (i32 i = 0; i < 8; i++) {
        const i32 x = s->sprite[3] + i, dot = x + HIT_LATE;
        if (x >= 255) return;
        if (dot <= from || dot > to || !(row >> (7 - i) & 1u) || (x < 8 && (s->mask & 6u) != 6u)) continue;
        if (background(c, (u32)x)) { s->hit = s->past = 1; c->hit_dot = line * (i32)LINE + dot; return; }
    }
}

/* What the dots after `from` up to `end` of a line do to the address of the background. */
FN void turn(RtState *s, i32 line, i32 from, i32 end) {
#define PASSES(dot) (from < (dot) && end >= (dot))
    if (end < 257) for (i32 d = (from / 8 + 1) * 8; d <= end; d += 8) next_column(s); /* dot 257 sets the column again */
    if (PASSES(256)) { next_row(s); s->fetched = line; }
    if (PASSES(257)) s->v = (u16)((s->v & 0x7BE0u) | (s->t & 0x041Fu));
    if (line < 0 && end >= 280 && from < 304) {
        s->v = (u16)((s->v & 0x041Fu) | (s->t & 0x7BE0u));
        if (from < 257 && end >= 304) s->known = 1; /* all of it */
    }
    if (PASSES(328)) next_column(s);
    if (PASSES(336)) next_column(s);
#undef PASSES
}

/* What `n` whole lines from `line` on do to it, if it stands in one of the 30 rows of a screen: the row counts on, 240 lines to a
 * screen, and 32 columns come back to the same one. */
FN void whole_lines(RtState *s, i32 line, i32 n) {
    u32 y = (s->v >> 5 & 31u) * 8u + (s->v >> 12) + (u32)n, high = s->v & 0x800u;
    if (y >= 240u) { y -= 240u; high ^= 0x800u; }
    s->v = (u16)(high | (y & 7u) << 12 | (y >> 3) << 5 | (s->t & 0x041Fu));
    next_column(s);
    next_column(s);
    s->fetched = line + n - 1;
}

/* Takes the background's address along to where the picture is. Until something changes that the address goes by, or
 * is asked for, that can wait. */
SLOW void catch_up(RtState *s) {
    const i32 to = s->drawn < 240 * (i32)LINE ? s->drawn : 240 * (i32)LINE;
    if (s->reached < -(i32)LINE) s->reached = -(i32)LINE;
    while (s->reached < to) {
        const i32 line = (s->reached + (i32)LINE) / (i32)LINE - 1, start = line * (i32)LINE, n = (to - start) / (i32)LINE;
        if (n && line >= 0 && s->reached == start && (s->v >> 5 & 31u) < 30u) {
            whole_lines(s, line, n);
            s->reached = start + n * (i32)LINE;
            continue;
        }
        const i32 end = to - start < (i32)LINE ? to - start : (i32)LINE;
        turn(s, line, s->reached - start, end);
        s->reached = start + end;
    }
    s->reached = s->drawn;
}

/* Follows the picture up to dot `to`, counted from the start of line 0. */
SLOW void draw_to(Ctx *c, i32 to) {
    RtState *s = c->s;
    if (to <= s->drawn) return;
    if (!(s->mask & 0x18u) || to <= -(i32)LINE) { s->drawn = s->reached = to; return; }
    if (s->past) { s->drawn = to; return; }
    if (s->drawn < -(i32)LINE) s->drawn = -(i32)LINE;
    const i32 last = s->sprite[0] + (s->ctrl & 0x20u ? 16 : 8);
    while (s->drawn < to && !s->past) {
        const i32 line = (s->drawn + (i32)LINE) / (i32)LINE - 1, start = line * (i32)LINE;
        const i32 from = s->drawn - start;
        i32 end = to - start;
        if (line > last || line > 239) { s->past = 1; break; }
        if (end > (i32)LINE) end = (i32)LINE;
        if (from == 0 && line >= 0 && (s->v >> 5 & 31u) < 30u) {
            /* Whole lines above the sprite: only the row counts on, 240 to a screen. */
            i32 n = to / (i32)LINE - line;
            if (n > s->sprite[0] + 1 - line) n = s->sprite[0] + 1 - line;
            if (n > 1 && line + n <= 240) {
                whole_lines(s, line, n);
                s->drawn = start + n * (i32)LINE;
                continue;
            }
        }
        if (from == 0) {
            s->v0 = s->v;
            s->seam = 255;
            if (end == (i32)LINE && line >= 0) { /* a whole line at once: 32 columns come back to the same one */
                if (line > s->sprite[0]) sprite_line(c, line, from, end);
                next_row(s);
                s->fetched = line;
                s->v = (u16)((s->v & 0x7BE0u) | (s->t & 0x041Fu));
                next_column(s);
                next_column(s);
                s->drawn = start + end;
                continue;
            }
        }
        if (line > s->sprite[0]) sprite_line(c, line, from, end);
        turn(s, line, from, end);
        s->drawn = start + end;
    }
    s->reached = s->drawn;
    if (s->past) s->drawn = to;
}

/* ---- the sprite overflow flag. https://www.nesdev.org/wiki/PPU_sprite_evaluation */

/* The dot of line `line` in which a ninth sprite is found, or 0. Behind the eighth the chip takes other bytes for rows
 * as well: the one after the last each time. */
FN i32 ninth_sprite(const RtState *s, i32 line) {
    const i32 high = s->ctrl & 0x20u ? 16 : 8;
    u32 n = 0, found = 0, byte = 0;
    for (i32 dot = 66; n < 64u; n++, dot += 2) {
        const i32 row = line - (i32)s->sprites[4u * n + byte];
        const u32 on = row >= 0 && row < high;
        if (found == 8u) { if (on) return dot; byte = (byte + 1u) & 3u; }
        else if (on) { found++; dot += 6; }
    }
    return 0;
}

/* The first dot after `at` in which the flag shows, if the picture stays on. */
SLOW i32 overflow_after(const RtState *s, i32 at) {
    const u32 high = s->ctrl & 0x20u ? 16u : 8u, back = high >> 3;
    u8 n[34];
    for (u32 i = 0; i < 34u; i++) n[i] = 0;
    for (u32 i = 0; i < 64u; i++) n[2u + (s->sprites[4u * i] >> 3)]++;
    /* only where eight sprites begin near each other can a line have eight */
    for (i32 k = at < 0 ? 0 : at / (i32)LINE >> 3; k < 30; k++) {
        if ((u32)n[k + 2] + n[k + 1] + (back == 2u ? n[k] : 0u) < 8u) continue;
        i32 more[8];
        i32 on = 0;
        for (u32 i = 0; i < 8u; i++) more[i] = 0;
        for (u32 i = 0; i < 64u; i++) {
            const i32 top = (i32)s->sprites[4u * i] - 8 * k, end = top + (i32)high;
            if (top >= 8 || end <= 0) continue;
            if (top > 0) more[top]++; else on++;
            if (end < 8) more[end]--;
        }
        for (i32 i = 0; i < 8; i++) {
            on += more[i];
            if (on < 8) continue;
            const i32 dot = ninth_sprite(s, 8 * k + i), then = (8 * k + i) * (i32)LINE + dot + 1;
            if (dot && then > at) return then;
        }
    }
    return (i32)FRAME_DOTS;
}

/* Follows the flag up to dot `to` of the picture, before something changes that it depends on. */
FN void look_to(Ctx *c, i32 to) {
    RtState *s = c->s;
    if (to <= s->looked) return;
    if (!s->over && to > 0 && (s->mask & 0x18u)) {
        if (c->over_at < 0) c->over_at = overflow_after(s, s->looked);
        s->over = to >= c->over_at;
    }
    s->looked = to;
}

/* The dot of this picture that is done by master clock `m`. */
FN i32 dot_of(const RtState *s, u32 m) { return (i32)((m - 4u) / 4u) - (i32)s->vbl + 241 * (i32)LINE + 1; }

/* ... and up to the dots done by master clock `m`. */
FN void draw(Ctx *c, u32 m) {
    if (!c->s->frame) return;
    dots_to(c, m);
    draw_to(c, dot_of(c->s, m));
}

#if RT_IRQ
/* The flag that had been seen since cycle *flag is cleared, and the line is still seen low before cycle `to`. */
FN void let_go(RtState *s, u32 *flag, u32 to) {
    if (*flag < to) { s->ack_from = *flag; s->ack_to = to; }
    *flag = RT_NEVER;
}
#endif
#if RT_MMC3
#include "mmc3.h"
#endif

FN u8 video_read(const Ctx *c, u32 a) {
    const RtState *s = c->s;
    a &= 0x3FFFu;
    if (a < 0x2000u) return rt_chr(c, a);
    if (a < 0x3F00u) return s->nt[rt_nt(s, a)];
    return s->pal[a & (a & 3u ? 31u : 15u)];
}
FN void video_write(Ctx *c, u32 a, u32 v) {
    RtState *s = c->s;
    a &= 0x3FFFu;
    if (a >= 0x3F00u) s->pal[a & (a & 3u ? 31u : 15u)] = (u8)v;
    else if (a >= 0x2000u) { const u32 at = rt_nt(s, a); WIDE(2, at, 256u); s->nt[at] = (u8)v; }
#if RT_CHR_RAM
    else { const u32 at = rt_chr_at(s, a) & 0x1FFFu; WIDE(1, at, 256u); s->chr[at] = (u8)v; }
#endif
}

/* The address of the byte that the background fetches in dot `d` of a line, if the chip's address is `v`. */
FN u32 fetched_from(const Ctx *c, u32 v, i32 d) {
    const RtState *s = c->s;
    const u32 k = (u32)(d - 1) & 7u;
    if (k < 2u) return 0x2000u | (v & 0xFFFu);
    if (k < 4u) return 0x23C0u | (v & 0xC00u) | (v >> 4 & 0x38u) | (v >> 2 & 7u);
    return (s->ctrl >> 4 & 1u) * 0x1000u + s->nt[rt_nt(s, v & 0xFFFu)] * 16u + (v >> 12) + (k < 6u ? 0u : 8u);
}

/* The address of the low byte of the row that the chip fetches in line `line` for the sprite in place `slot` of eight.
 * An empty place has tile 255 and the row of a sprite in line 255. Only the first of them has the last sprite's row, if that
 * one isn't on the line: its Y was the last to be looked at, and is left there.
 * https://www.nesdev.org/wiki/PPU_sprite_evaluation and https://www.nesdev.org/wiki/PPU_rendering#Cycles_257-320 */
SLOW u32 sprite_from(const RtState *s, i32 line, u32 slot) {
    const u32 tall = s->ctrl >> 5 & 1u;
    u32 n = 0, y = 255, tile = 255, flip = 1, on = 0;
    for (u32 i = 0; i < 64u; i++) {
        const i32 row = line - (i32)s->sprites[4u * i];
        on = row >= 0 && row < (tall ? 16 : 8);
        if (!on) continue;
        if (n == slot) { y = s->sprites[4u * i]; tile = s->sprites[4u * i + 1u]; flip = s->sprites[4u * i + 2u] >> 7; }
        n++;
    }
    if (n == slot && !on) y = s->sprites[252];
    const u32 row = ((u32)line - y) ^ (flip ? 15u : 0u);
    if (tall) return (tile & 1u) << 12 | (tile & 0xFEu) << 4 | (row & 8u) << 1 | (row & 7u);
    return (s->ctrl >> 3 & 1u) << 12 | tile << 4 | (row & 7u);
}

/* The address that the chip fetches from in dot `d` of a line, 1 to 340. */
FN u32 address_in(const Ctx *c, i32 line, i32 d, u32 v) {
    const u32 k = (u32)(d - 1) & 7u;
    if (d > 336 || (d > 256 && d < 321 && k < 4u)) return 0x2000u | (v & 0xFFFu); /* names that nothing uses */
    if (d > 256 && d < 321) return sprite_from(c->s, line, (u32)(d - 257) >> 3) + (k < 6u ? 0u : 8u);
    return fetched_from(c, v, d);
}

/* A read of $2007 while the picture is drawn, which ends in dot `at`. The buffer gets what the chip fetches in that
 * dot. Every fetch takes two dots: one puts out the address, and the next reads, with the lower half of the address
 * from the dot before. In a dot in which the chip puts out an address, the byte before is still there and takes the
 * place of the address's lower half. The chip's own address moves by a column and a row, once, even where the picture
 * moves it too; where the picture sets the column again, in dot 257, both keep the bits that both have. Near sprite 0
 * the read is known only behind the line's last pixel and the sprite's own fetch: elsewhere it would change what is drawn.
 * https://www.nesdev.org/wiki/PPU_scrolling#$2007_(PPUDATA)_reads_and_writes and https://www.nesdev.org/wiki/Errata#Video */
SLOW u32 read_drawing(Ctx *c, i32 at) {
    RtState *s = c->s;
    const i32 line = (at + (i32)LINE) / (i32)LINE - 1, d = at - line * (i32)LINE;
    const u32 out = s->buffer;
    draw_to(c, at - 3); catch_up(s);
    const u32 v2 = s->v; /* the address two dots before */
    draw_to(c, at - 2); catch_up(s);
    const u32 v1 = s->v;
    draw_to(c, at - 1); catch_up(s);
    const i32 first = at - (d < 2 ? 4 : ((d - 1) & 7) + ((d & 7) == 1 ? 8 : 0)); /* where the fetches began that count */
    if (!s->known || (!s->past && line >= (i32)s->sprite[0] && (d < 265 || d > 320)) || s->turned >= first || s->lit >= at - d
        || (line < 0 && (d < 9 || d > 336 || (d > 256 && d < 329))) || (line == 0 && d < 2)) {
        rt_fail(c, RT_UNMODELLED, 0x2007u);
        return 0;
    }
    /* in dot 0 the chip puts out the address of the tile that it has read last, and reads nothing */
    const u32 idle = (s->ctrl >> 4 & 1u) * 0x1000u + s->nt[rt_nt(s, v1 & 0xFFFu)] * 16u + (v1 >> 12);
    u32 from = d ? address_in(c, line, d, s->v) & 0x3F00u : idle & 0x3F00u;
    if (d == 0) from |= video_read(c, 0x2000u | (v1 & 0xFFFu));
    else if (d == 1) from |= video_read(c, idle);
    else if (d & 1) from |= video_read(c, (address_in(c, line, d - 1, v1) & 0x3F00u) | (address_in(c, line, d - 2, v2) & 0xFFu));
    else from |= address_in(c, line, d - 1, v1) & 0xFFu;
    s->buffer = video_read(c, from);
    next_column(s);
    next_row(s);
    if (d == 256) s->fetched = line;
    if (d == 257) { const u32 h = s->v & s->t & 0x41Fu; s->t = (u16)((s->t & 0x7BE0u) | h); s->v = (u16)((s->v & 0x7BE0u) | h); }
    s->turned = s->drawn = s->reached = at;
#if RT_MMC3
    count_to(c, &s->count, at, 0);
    s->count.row = s->v >> 12 & 1u;
    s->count.stale = 1;
#endif
    s->bus = (u8)out;
    return out;
}

/* The chip's address may be used only while the picture is off or in vertical blank. */
FN u32 may_use(Ctx *c) {
    const RtState *s = c->s;
    const u32 off = !(s->mask & 0x18u) || s->drawn < -(i32)LINE;
    if (off && s->known) return 1;
    rt_fail(c, RT_UNMODELLED, 0x2007u);
    return 0;
}
FN void step_v(RtState *s) { s->v = (u16)((s->v + (s->ctrl & 4u ? 32u : 1u)) & 0x7FFFu); }

FN u32 read_data(Ctx *c, u32 cyc) {
    RtState *s = c->s;
    draw(c, 12u * cyc + 7u);
    if (s->frame && (s->mask & 0x18u)) {
        const i32 at = dot_of(s, 12u * cyc + 24u); /* the dot in which it ends (ratnes: registers::access_wait) */
        if (at >= -(i32)LINE && at < 240 * (i32)LINE) return read_drawing(c, at);
    }
    if (!may_use(c)) return 0;
    const u32 a = s->v & 0x3FFFu;
    u32 out = s->buffer; /* a read gives what the one before it fetched, but the palette's come at once */
    if (a < 0x3F00u) s->buffer = video_read(c, a);
    else { out = video_read(c, a); s->buffer = s->nt[rt_nt(s, a)]; }
    step_v(s);
#if RT_MMC3
    count_address(c, 3 * (i32)cyc + 5);
#endif
    s->bus = (u8)out;
    return out;
}

/* The program changes the address `t` that the picture begins with. The dot before may just have copied a part of it, and
 * goes on with that until it ends. In this position of the clocks it still sees the byte that was on the data lines
 * before: `held` is `t` with that one. https://www.nesdev.org/wiki/PPU_registers#Bit_0_race_condition */
FN void change_t(Ctx *c, u32 held, u32 t) {
    RtState *s = c->s;
    const i32 d = (s->mask & 0x18u) && s->drawn > -(i32)LINE && s->drawn < 240 * (i32)LINE ? (s->drawn + (i32)LINE) % (i32)LINE : 0;
    const u32 again = d == 257 || (d == 304 && s->drawn < 0);
    if (t == s->t && !again) return;
    if (s->reached < s->drawn) catch_up(s);
    if (again) s->v = (u16)(d == 257 ? (s->v & 0x7BE0u) | (held & 0x041Fu) : (s->v & 0x041Fu) | (held & 0x7BE0u));
    s->t = (u16)t;
}
/* Is there a step of the background's address in dot `d` of a line? */
FN u32 steps_in(i32 d) { return !(d & 7) && d && (d <= 256 || (d > 320 && d <= 336)); }

/* The address `t` becomes the background's own while the picture is drawn, at the end of dot `at`. If the picture moves
 * the address in the same dot, both keep the bits that both values have, in the parts that it moves. The tiles
 * that were fetched before are still drawn. https://www.nesdev.org/wiki/PPU_glitches#PPU-internal_bus_conflicts */
SLOW void move_to_t(Ctx *c, i32 at) {
    RtState *s = c->s;
    draw_to(c, at);
    catch_up(s);
    const i32 line = (at + (i32)LINE) / (i32)LINE - 1, d = at - line * (i32)LINE;
    if (steps_in(d)) {
        if (!s->known) rt_fail(c, RT_UNMODELLED, 0x2006u);
        s->t &= (u16)(s->v | (d == 256 ? 0u : 0x7BE0u));
    }
    s->v = s->t;
    s->turned = at;
    if (s->past || line <= (i32)s->sprite[0] || d > 256) return;
    /* Sprite 0 can still be hit in this line. */
    if (s->seam != 255u) rt_fail(c, RT_UNMODELLED, 0x2006u); /* a second time in one line */
    s->seam = (u8)(d / 8 + 2);
    s->done = d & 7;
    s->v1 = (u16)column_of(s->v, 2u - (u32)(d / 8));
}

/* `before` is what the data lines held before the write, which is the upper byte of the address. */
FN void write_picture(Ctx *c, u32 reg, u32 v, u32 before, u32 cyc) {
    RtState *s = c->s;
    draw(c, 12u * cyc + 7u);
#if RT_MMC3
    if (reg == 5u || reg == 6u) count_through(c, 3 * (i32)cyc); /* line -1 takes the row from t */
#endif
    if (reg == 3u) s->oam_at = (u8)v;
    else if (reg == 4u) rt_fail(c, RT_UNMODELLED, 0x2004u);
    else if (reg == 5u) {
        if (!s->second) { change_t(c, (s->t & 0x7FE0u) | before >> 3, (s->t & 0x7FE0u) | v >> 3); s->fine = v & 7u; }
        else change_t(c, (s->t & 0x0C1Fu) | (before & 7u) << 12 | (before & 0xF8u) << 2, (s->t & 0x0C1Fu) | (v & 7u) << 12 | (v & 0xF8u) << 2);
        s->second ^= 1u;
    } else if (reg == 6u) {
        if (!s->second) change_t(c, (s->t & 0xFFu) | (before & 0x3Fu) << 8, (s->t & 0xFFu) | (v & 0x3Fu) << 8);
        else {
            const i32 at = dot_of(s, 12u * cyc + 12u);
            change_t(c, (s->t & 0x7F00u) | before, (s->t & 0x7F00u) | v);
            if (s->frame && (s->mask & 0x18u) && at > -(i32)LINE && at < 240 * (i32)LINE) move_to_t(c, at);
            s->v = s->t; s->known = 1; s->reached = s->drawn;
#if RT_MMC3
            count_address(c, 3 * (i32)cyc + 2);
#endif
        }
        s->second ^= 1u;
    } else if (reg == 7u && may_use(c)) {
        video_write(c, s->v, v);
        step_v(s);
#if RT_MMC3
        count_address(c, 3 * (i32)cyc + 5);
#endif
    }
}

/* The cycle up to which nothing can happen that `run` has to look at. */
FN u32 quiet_until(const Ctx *c) {
    const RtState *s = c->s;
    u32 t = c->cut;
    if (s->frame && !(s->seen & 2u)) t = cycle_of(s->vbl - FRAME_DOTS + SKIP_AT, 7u);
    return c->nmi_at < t ? c->nmi_at : t;
}
FN u32 nmi_seen(const Ctx *c) { return c->nmi_at != RT_NEVER ? c->nmi_at : c->on ? c->see : RT_NEVER; }

/* ---- the sample channel */

TABLE u16 RT_RATE[16] = {428, 380, 340, 320, 286, 254, 226, 214, 190, 160, 142, 128, 106, 84, 72, 54};

#if RT_SOUND
/* ---- the frame counter and the length counters, as far as a program can see them
 * https://www.nesdev.org/wiki/APU_Frame_Counter and https://www.nesdev.org/wiki/APU_Length_Counter
 * Their clocks come at the end of a cycle: in the sequence that began at the end of cycle `beat`, the length
 * counters' at beat + 14913 and one before its last, and the flag is seen from beat + 29829 on. */
TABLE u8 RT_LENGTH[32] = {10, 254, 20, 2, 40, 4, 80, 6, 160, 8, 60, 10, 14, 12, 26, 14, 12, 16, 24, 18, 48, 20, 96, 22, 192, 24, 72, 26, 16, 28, 32, 30};
#define FLAG_AT 29829

FN void count_lengths(RtState *s) { for (u32 i = 0; i < 4u; i++) if (s->len[i] && !(s->halt >> i & 1u)) s->len[i]--; }

/* What happens at the ends of the cycles before `t`. 1 if the length counters are clocked at the end of the last. */
SLOW u32 sound_to(RtState *s, u32 t) {
    u32 last = 0;
    while (s->heard < t) {
        const i32 whole = s->five ? 37282 : 29830, at = (i32)s->heard - s->beat;
        const i32 next = at <= 14913 ? 14913 : at < whole ? whole - 1 : whole;
        const u32 when = (u32)(s->beat + next);
        if (when >= t) { s->heard = t; break; }
        s->heard = when + 1u;
        if (next != whole) { count_lengths(s); last = when + 1u == t; continue; }
        if (!s->five) { if (s->quiet) { s->quiet = 1; s->frame_irq = RT_NEVER; } else if (s->frame_irq == RT_NEVER) s->frame_irq = (u32)(s->beat + FLAG_AT); }
        s->beat += whole;
    }
    return last;
}

/* Is the frame counter's flag up in cycle `cyc`? For two cycles it is even if it may not interrupt. */
FN u32 flag_up(const RtState *s, u32 cyc) {
    const i32 at = (i32)cyc - s->beat;
    return s->frame_irq <= cyc || (s->quiet & 2u) || (!s->five && (at == FLAG_AT || at == FLAG_AT + 1));
}

/* Until the counter starts again, at the end of the third or fourth cycle, the old sequence goes on, but in the new mode: the
 * step before the last asks for it from the cycle of the write on, the last one of four from the next, and the last one of five
 * not at all. An inhibited flag that is up stays with four steps and goes with five. From the 2A03's netlist, by way of
 * crates/apu/src/frame.rt and docs/pinning.md. No program can look before the counter starts again. */
SLOW void write_4017(RtState *s, u32 cyc, u32 v) {
    const u32 then = cyc + (is_get(cyc) ? 3u : 2u), was = s->quiet & 1u;
    const u8 five = v >> 7 & 1u, quiet = v >> 6 & 1u;
    sound_to(s, cyc);
    u32 up = flag_up(s, cyc);
    if (up && !was && s->frame_irq > cyc) s->frame_irq = (u32)(s->beat + FLAG_AT);
    if (quiet || (was && five)) { let_go(s, &s->frame_irq, cyc); up = 0; }
    else if (up && s->frame_irq < cyc) s->frame_irq = cyc; /* the line only now follows it */
    else if (up && s->frame_irq == RT_NEVER) s->frame_irq = cyc;
    for (u32 t = cyc; t <= then; t++) {
        const i32 at = (i32)t - s->beat;
        const u32 four = !(t == cyc ? s->five : five);
        if (at == 14913 || (at == 29829 && four) || at == 37281 || (t + 1u == then && five)) count_lengths(s);
        if (at == 29828 && !five && t != then && !up) { up = 1; if (!quiet) s->frame_irq = t + 1u; }
        if (at == 29830 && four) { if (quiet) up = 0; s->beat = (i32)t; }
        if (at == 37282) s->beat = (i32)t;
    }
    s->heard = then + 1u;
    s->beat = (i32)then;
    s->five = five;
    s->quiet = (u8)(quiet | (quiet && up ? 2u : 0u));
}

/* $4000 to $400F: a halt counts from the next cycle on, and so does a new length, unless the old one is just clocked. */
FN void write_channel(RtState *s, u32 a, u32 v, u32 cyc) {
    const u32 i = a >> 2 & 3u;
    if ((a & 3u) == 0u) {
        sound_to(s, cyc + 1u);
        s->halt = (u8)((s->halt & ~(1u << i)) | (v >> (i == 2u ? 7u : 5u) & 1u) << i);
    } else if ((a & 3u) == 3u) {
        sound_to(s, cyc);
        const u32 was = s->len[i], clocked = sound_to(s, cyc + 1u);
        if ((s->on >> i & 1u) && !(clocked && was)) s->len[i] = RT_LENGTH[v >> 3 & 31u];
    }
}

/* The read clears the frame counter's flag at the end of the next put cycle, unless that is one that sets it. */
FN u32 read_4015(RtState *s, u32 cyc) {
    sound_to(s, cyc);
    u32 v = s->left ? 0x10u : 0u;
    for (u32 i = 0; i < 4u; i++) if (s->len[i]) v |= 1u << i;
    if (s->dmc_irq <= cyc) v |= 0x80u;
    if (flag_up(s, cyc)) v |= 0x40u;
    sound_to(s, cyc + 1u);
    const u32 end = cyc + is_get(cyc);
    const i32 then = (i32)end - s->beat;
    if (then != 0 && !(then >= FLAG_AT - 1 && then <= FLAG_AT + 1)) {
        if (s->frame_irq <= cyc) let_go(s, &s->frame_irq, end + 1u);
        s->quiet &= 1u;
    }
    return v;
}
#endif

#if RT_IRQ
/* The first cycle in which the processor sees the interrupt line low, if nobody writes. */
FN u32 irq_from(Ctx *c) {
    u32 at = RT_NEVER;
    (void)c;
#if RT_MMC3
    if (c->s->count.stale) count_ahead(c);
    at = c->s->count.irq;
#endif
#if RT_SOUND
    const RtState *s = c->s;
    if (s->dmc_irq < at) at = s->dmc_irq;
    if (s->frame_irq < at) at = s->frame_irq;
    if (!s->five && !s->quiet && s->beat + FLAG_AT >= 0 && (u32)(s->beat + FLAG_AT) < at) at = (u32)(s->beat + FLAG_AT);
#endif
    return at;
}
/* Is it low in cycle `cyc`, or was it before it was let go? `low`: what irq_from says. */
FN u32 irq_seen(const RtState *s, u32 low, u32 cyc) { return cyc >= low || (cyc >= s->ack_from && cyc < s->ack_to); }
#endif

/* The timer's ticks in the cycles up to `upto`. */
SLOW void dmc_ticks(RtState *s, u32 upto) {
    while (s->tick <= upto) {
        if (!s->full) { /* nothing but the bit counter moves */
            const u32 n = (upto - s->tick) / s->period + 1u;
            s->tick += n * s->period;
            s->bits = (u8)(((s->bits + 15u - (n & 7u)) & 7u) + 1u);
            return;
        }
        const u32 t = s->tick;
        s->tick += s->period;
        if (--s->bits) continue;
        s->bits = 8;
        s->full = 0;
        if (s->request != RT_NEVER) continue;
        const u32 put = t + 1u + is_get(t + 1u);
        if (s->left) {
            s->kind = 0;
            s->request = put;
            if (t < s->starts) { s->request = s->starts + (is_get(s->starts) ? 0u : 1u); s->kind = 1; }
        } else if (t < s->stops) {
            s->kind = s->stops - t == 1u ? 2 : 0;
            s->request = put;
        } else if (s->loaded && t <= s->loaded + 2u) { /* a sample of one byte, used up at once */
            s->kind = t == s->loaded ? 0 : 2;
            s->request = put;
        }
    }
}

/* Does the sample channel ask for a byte in one of the cycles up to `upto`? The ticks after that have to wait: the byte
 * may come before them. */
FN u32 asks(RtState *s, u32 upto) {
    while (s->request == RT_NEVER && s->tick <= upto) dmc_ticks(s, s->tick);
    return s->request <= upto;
}

/* The next cycle in which the sample channel asks for a byte, if nobody writes to it. */
FN u32 dmc_next(const RtState *s) {
    if (s->request != RT_NEVER) return s->request;
    if (!s->full || !(s->left || s->tick <= s->stops || (s->loaded && s->tick <= s->loaded + 2u))) return RT_NEVER;
    return s->tick + (u32)(s->bits - 1u) * s->period + 1u;
}

FN void dmc_fetched(RtState *s, u32 cyc) {
    dmc_ticks(s, cyc - 1u);
    s->request = RT_NEVER;
    if (s->kind == 1) s->loaded = cyc;
    s->full = 1; /* the buffer takes the byte even if the channel was stopped meanwhile */
#if RT_SOUND
    if (!s->left && s->last && (s->rate & 0xC0u) == 0x80u && s->dmc_irq == RT_NEVER) s->dmc_irq = cyc + 1u;
#endif
    if (!s->left) return;
    s->left--;
    s->next = (u16)((s->next + 1u) | 0x8000u);
    if (s->left) return;
    if (s->rate & 0x40u) { s->left = s->length; s->next = s->begin; return; }
#if RT_SOUND
    s->last = s->length == 1u;
    if ((s->rate & 0x80u) && s->dmc_irq == RT_NEVER) s->dmc_irq = cyc + 1u;
#endif
}

FN void write_4015(RtState *s, u32 cyc, u32 v) {
    dmc_ticks(s, cyc - 1u);
    const u32 then = cyc + (is_get(cyc) ? 3u : 2u);
#if RT_SOUND
    sound_to(s, cyc);
    s->on = v & 15u;
    for (u32 i = 0; i < 4u; i++) if (!(v >> i & 1u)) s->len[i] = 0;
    let_go(s, &s->dmc_irq, cyc);
    if (!(v & 0x10u) && s->left) s->last = s->left == 1u;
#endif
    if (!(v & 0x10u)) {
        if (s->left) s->stops = then; /* only a stop of something that ran */
        s->left = 0;
        if (s->request != RT_NEVER && s->kind == 1 && s->request > then) s->request = RT_NEVER;
        return;
    }
    if (s->left) return;
    s->left = s->length;
    s->next = s->begin;
    if (s->full) s->starts = then;
    else if (s->request == RT_NEVER) { s->request = then + 1u; s->kind = 1; } /* the first get cycle from `then` on */
}

/* ---- DMA. The machine of https://www.nesdev.org/wiki/DMA, one cycle at a time. Returns the cycles
 * that a sprite DMA takes whose first cycle, `at`, is the read of the next opcode. */
SLOW u32 sprite_dma(RtState *s, u32 at) {
    dmc_ticks(s, at - 1u);
    if (dmc_next(s) > at + 520u) return is_get(at) ? 514u : 513u;
    u32 moved = 0, have = 0, halted = 0, dmc = 0; /* dmc: 0 none, 1 dummy cycle next, 2 waits to read */
    for (u32 t = at; t < at + 4096u; t++) {
        dmc_ticks(s, t - 1u);
        const u32 get = is_get(t);
        if (dmc == 0 && s->request <= t) {
            if (s->kind == 2) s->request = RT_NEVER;
            else dmc = 1;
        } else if (dmc == 1) dmc = 2;
        else if (dmc == 2 && get) {
            dmc_fetched(s, t);
            dmc = 0;
            if (moved == 256u) return t + 1u - at;
            continue;
        }
        if (!halted) { halted = 1; continue; }
        if (moved < 256u) {
            if (get && !have) have = 1;
            else if (!get && have) { have = 0; moved++; }
        }
        if (moved == 256u && dmc == 0) return t + 1u - at;
    }
    return 0;
}

/* The sample channel stops the processor inside an instruction of `n` cycles that began at `at`, in
 * one of its first `upto` cycles: how many cycles that adds, and in `*from` the cycle that waits.
 * `tail` is the number of cycles at the instruction's end that are writes. */
SLOW u32 stall(RtState *s, u32 op, u32 tail, u32 at, u32 n, u32 upto, u32 *from) {
    if (!asks(s, at + upto - 1u)) return 0;
    u32 t = s->request < at ? at : s->request;
    for (;; t++) {
        const u32 k = t - at;
        if (k >= upto) return 0; /* only writes were left: the next instruction waits */
        const u32 writes = op == 0x20u ? (k == 3u || k == 4u) : op == 0u ? (k >= 2u && k <= 4u) : k + tail >= n;
        if (s->kind == 2) { /* broken off: it takes one cycle or none */
            s->request = RT_NEVER;
            *from = t;
            return writes ? 0u : 1u;
        }
        if (writes) continue;
        u32 extra = 0;
        *from = t;
        do { /* the byte may be used up in the cycle in which it comes: then the next is due at once */
            extra += is_get(t + extra) ? 3u : 4u;
            dmc_fetched(s, t + extra - 1u);
            dmc_ticks(s, t + extra - 1u);
        } while (s->request <= t + extra && s->kind != 2);
        return extra;
    }
}
#endif

/* ---- memory */

FN u32 rt_place(const Ctx *c, u32 pc) { return c->map[pc >> 13 & 3u] + (pc & 0x1FFFu); }

#if !RT_PLAIN
FN u32 read_status(Ctx *c, u32 cyc) {
    RtState *s = c->s;
    const u32 m = 12u * cyc + 2u, up = done_at(0); (void)up;
    draw(c, m);
    s->second = 0;
    if (s->frame) look_to(c, dot_of(s, m + 5u));
    const u32 rest = (u32)s->hit << 6 | (u32)s->over << 5 | (s->bus & 0x1Fu);
    const u32 rises = done_at(s->vbl);
    u32 v = s->flag;
    s->flag = 0;
    if (rises <= m + 4u && !c->gone) {
        if (rises <= m) v = 1; /* otherwise one dot early: no flag and no NMI this time */
        c->gone = 1;
        if (c->on && rises <= m && c->see < cyc) c->nmi_at = c->see;
        c->on = 0;
    }
    v = v << 7 | rest;
    s->bus = (u8)v;
    return v;
}
#endif

SLOW u32 read_io(Ctx *c, u32 a, u32 cyc) {
    RtState *s = c->s;
    if (a < 0x4000u) {
        if ((a & 7u) == 2u) return read_status(c, cyc);
        if ((a & 7u) == 7u) return read_data(c, cyc);
    }
    if (a == 0x4016u || a == 0x4017u) {
        const u32 k = a & 1u;
        if (s->strobe) {
            if (c->fork == 1u) rt_fail(c, RT_NO_FORK, a); /* the pads matter before they are latched */
            return (c->lines & 0xE0u) | (c->pad[k] & 1u);
        }
        const u32 bit = s->shift[k] & 1u;
        s->shift[k] = (u8)(s->shift[k] >> 1 | 0x80u);
        return (c->lines & 0xE0u) | bit;
    }
#if RT_SOUND
    /* Bit 5 is what the chip's inner bus still holds: the address's upper byte, or that of a sample. In plain.h every
     * sound is over. https://www.nesdev.org/wiki/Open_bus_behavior */
    if (a == 0x4015u) {
#if RT_PLAIN
        return 0;
#else
        const u32 held = c->held;
        c->held = 0;
        return read_4015(s, cyc) | held;
#endif
    }
#endif
    /* Nothing answers there, and the bus still holds what came last: see data_lines.
     * https://www.nesdev.org/wiki/Open_bus_behavior */
    if (RT_WRAM_LEFT_OUT && a >= 0x6000u) rt_fail(c, RT_UNMODELLED, a);
    if (a >= 0x4000u) return c->lines;
    rt_fail(c, RT_UNMODELLED, a);
    return 0;
}

#if !RT_PLAIN
FN void write_ctrl(Ctx *c, u32 v, u32 before, u32 cyc) {
    RtState *s = c->s;
    const u32 was = s->ctrl;
    dots_to(c, 12u * cyc + 3u);
    if (s->frame == 0u || (s->frame == 1u && !(s->seen & 1u))) return; /* the chip still warms up */
    draw(c, 12u * cyc + 7u);
#if RT_MMC3
    if ((was ^ v) & 0x38u) count_through(c, 3 * (i32)cyc + 1);
#endif
    if ((was ^ v) & 0x20u) { look_to(c, dot_of(s, 12u * cyc + 7u)); c->over_at = -1; }
    change_t(c, (s->t & 0x73FFu) | (before & 3u) << 10, (s->t & 0x73FFu) | (v & 3u) << 10);
    s->ctrl = (u8)v;
    if ((was ^ v) & 0x80u) {
        if (v & 0x80u) {
            dots_to(c, 12u * cyc + 6u);
            if (s->flag || (!c->gone && c->see <= cyc)) c->nmi_at = cyc; /* the flag is up: at once */
            if (!c->gone && c->see > cyc) c->on = 1;
        } else {
            if (c->on && c->see < cyc && c->nmi_at == RT_NEVER) c->nmi_at = c->see;
            c->on = 0;
        }
    }
}
#endif

/* A write to the board, in cycle `cyc`. `again`: it follows a write in the cycle before. */
FN void write_board(Ctx *c, u32 a, u32 v, u32 cyc, u32 again) {
    RtState *s = c->s;
    (void)a; (void)cyc; (void)again;
#if RT_CONFLICTS
    v &= c->rom->prg[rt_place(c, a)];
#endif
#if RT_MAPPER == 0
    (void)s; (void)v;
    return;
#elif RT_MAPPER == 2
    s->b[0] = (u8)(v & 15u);
#elif RT_MAPPER == 34
    s->b[0] = (u8)v;
#elif RT_MAPPER == 3
    if (s->b[2] != (v & 3u)) { draw(c, 12u * cyc + 7u); s->b[2] = v & 3u; }
#elif RT_MAPPER == 7
    if (s->b[1] != (v >> 4 & 1u)) { draw(c, 12u * cyc + 7u); s->b[1] = v >> 4 & 1u; }
    s->b[0] = v & 7u;
#elif RT_MAPPER == 11
    if (s->b[2] != v >> 4) { draw(c, 12u * cyc + 7u); s->b[2] = (u8)(v >> 4); }
    s->b[0] = v & 3u;
#elif RT_MAPPER == 66
    if (s->b[2] != (v & 3u)) { draw(c, 12u * cyc + 7u); s->b[2] = v & 3u; }
    s->b[0] = v >> 4 & 3u;
#elif RT_MAPPER == 1
    if (again) return; /* https://www.nesdev.org/wiki/MMC1#Consecutive-cycle_writes */
    if (v & 0x80u) {
        draw(c, 12u * cyc + 7u);
        s->b[0] = s->b[1] = 0;
        s->b[2] |= 12u;
    } else {
        s->b[0] = (u8)(s->b[0] | (v & 1u) << s->b[1]);
        if (++s->b[1] < 5u) return;
        draw(c, 12u * cyc + 7u);
        s->b[2u + (a >> 13 & 3u)] = s->b[0];
        s->b[0] = s->b[1] = 0;
    }
#elif RT_MAPPER == 4
    if (a >= 0xC000u) {
#if RT_MMC3
        write_counter(c, a, v, cyc);
#else
        if (a < 0xE000u) { if (a & 1u) s->b[5] = 1; else s->b[3] = (u8)v; }
        else s->b[4] = a & 1u;
#endif
        return;
    }
    if (a >= 0xA000u) {
        if (a & 1u) s->b[2] = v & 0xC0u;
        else if (s->b[1] != (v & 1u)) { draw(c, 12u * cyc + 7u); s->b[1] = v & 1u; }
        return;
    }
    if (a & 1u) {
        const u32 k = s->b[0] & 7u;
        if (k < 6u && s->b[8u + k] != v) draw(c, 12u * cyc + 7u);
        s->b[8u + k] = (u8)(k < 2u ? v & 0xFEu : k < 6u ? v : v & 0x3Fu);
    } else {
        if ((s->b[0] ^ v) & 0x80u) draw(c, 12u * cyc + 7u);
        s->b[0] = (u8)v;
    }
#endif
    rt_banks(c);
}

/* Is the cartridge's RAM switched on? SNROM's second switch, through the character bank, is left out:
 * with character RAM a set bit 4 there is an error. */
FN u32 rt_wram_on(Ctx *c) {
#if RT_WRAM && RT_MAPPER == 1
    if (RT_CHR_RAM && (c->s->b[3] & 16u) && RT_PRG <= 0x40000) rt_fail(c, RT_UNMODELLED, 0x6000u);
    return !(c->s->b[5] & 16u);
#elif RT_WRAM && RT_MAPPER == 4
    return c->s->b[2] >> 7;
#else
    (void)c;
    return RT_WRAM != 0;
#endif
}

/* ... and may it be written? */
FN u32 rt_wram_open(Ctx *c) { return rt_wram_on(c) && !(RT_MAPPER == 4 && (c->s->b[2] & 0x40u)); }

#if !RT_PLAIN
SLOW void write_io(Ctx *c, u32 a, u32 v, u32 cyc) {
    RtState *s = c->s;
    if (a >= 0x8000u) { write_board(c, a, v, cyc, 0); return; }
    if (a < 0x4000u) {
        s->bus = (u8)v;
        if ((a & 7u) == 0u) write_ctrl(c, v, a >> 8, cyc);
        else if ((a & 7u) == 1u) {
            draw(c, 12u * cyc + 7u);
            if (s->frame > 1u || (s->seen & 1u)) {
#if RT_MMC3
                const u32 was = s->mask & 0x18u;
                if (!was != !(v & 0x18u)) {
                    count_through(c, 3 * (i32)cyc + 1);
                    if (was) set_line(&s->count, s->count.row, 3 * (i32)cyc + 1);
                    else s->count.since = place_of(s, &s->count, 3 * (i32)cyc + 2);
                }
#endif
                if (!(s->mask & 0x18u) != !(v & 0x18u)) {
                    const i32 at = dot_of(s, 12u * cyc + 7u), next = (at / (i32)LINE + 1) * (i32)LINE;
                    if (s->frame && at >= -(i32)LINE && at < 240 * (i32)LINE) {
                        /* The next dot still moves the address, or doesn't yet. Dot 257 also needs the picture in the dot before. */
                        const i32 line = (at + (i32)LINE) / (i32)LINE - 1, d = at - line * (i32)LINE;
                        catch_up(s);
                        if (!(v & 0x18u)) turn(s, line, d, d + 1);
                        else s->drawn = s->reached = at + (d == 255 ? 2 : 1);
                    }
                    look_to(c, at);
                    if ((v & 0x18u) && at > 0) s->looked = next; /* not in the line in which it goes on */
                    if (v & 0x18u) s->lit = at;
                    c->over_at = -1;
                }
                s->mask = (u8)v;
            }
        } else if (s->frame > 1u || (s->seen & 1u)) write_picture(c, a & 7u, v, a >> 8, cyc);
        return;
    }
    if (a == 0x4014u) {
        s->oam = 1;
        /* The processor stands still until the copy is done, so nothing can change what is copied. */
        draw(c, 12u * cyc + 7u);
        if (v >= 0x20u || s->oam_at) rt_fail(c, RT_UNMODELLED, a);
        else {
            if (s->frame) look_to(c, dot_of(s, 12u * cyc + 7u));
            c->over_at = -1;
#if RT_MMC3
            count_through(c, 3 * (i32)cyc);
            c->rows_known = 0;
#endif
            for (u32 i = 0; i < 256u; i++) s->sprites[i] = s->ram[(v & 7u) * 256u + i];
            for (u32 i = 0; i < 4u; i++) s->sprite[i] = s->ram[(v & 7u) * 256u + i];
            s->bus = s->ram[(v & 7u) * 256u + 255u]; /* the copy goes through $2004 */
        }
    } else if (a == 0x4016u) {
        if ((v | s->strobe) & 1u) { s->shift[0] = c->pad[0]; s->shift[1] = c->pad[1]; }
        if (c->fork == 1u && s->strobe && !(v & 1u)) c->fork = 2;
        s->strobe = v & 1u;
    } else if (a == 0x4017u) {
#if RT_SOUND
        write_4017(s, cyc, v);
#else
        s->quiet = v >> 6 & 1u;
#endif
    }
#if RT_SOUND
    else if (a < 0x4010u) write_channel(s, a, v, cyc);
#endif
    else if (a == 0x4010u) {
        s->rate = (u8)v;
#if RT_SOUND
        if (!(v & 0x80u)) let_go(s, &s->dmc_irq, cyc);
#else
        if ((v & 0x80u) && (s->left || s->request != RT_NEVER)) rt_fail(c, RT_UNMODELLED, a);
#endif
        dmc_ticks(s, cyc - 1u);
        s->period = RT_RATE[v & 15u];
    } else if (a == 0x4012u) s->begin = (u16)(0xC000u + v * 64u);
    else if (a == 0x4013u) s->length = (u16)(v * 16u + 1u);
    else if (a == 0x4015u) {
        if (!RT_SOUND && (v & 0x10u) && (s->rate & 0x80u)) rt_fail(c, RT_UNMODELLED, a);
        write_4015(s, cyc, v);
    }
#if RT_WRAM
    else if (a >= 0x6000u && rt_wram_open(c)) { WIDE_WRAM(a); RT_WRAM_AT(s, a) = (u8)v; }
#endif
    else if (RT_WRAM_LEFT_OUT && a >= 0x6000u) rt_fail(c, RT_UNMODELLED, a);
}
#endif

/* ---- instructions. RT_INFO (lift.py) has a word for each opcode:
 *   bits 0-2 cycles, 3-6 the addressing mode, 7-12 what it does, 13 it reads, 14 it writes,
 *   15 a crossed page costs a cycle, 16-17 the writes at its end, 18-19 its length. 0: not official. */
enum { M_IMP, M_IMM, M_ZP, M_ZX, M_ZY, M_AB, M_AX, M_AY, M_IX, M_IY };
enum {
    O_ORA = 1, O_AND, O_EOR, O_ADC, O_SBC, O_CMP, O_CPX, O_CPY, O_BIT, O_LDA, O_LDX, O_LDY,
    O_STA, O_STX, O_STY, O_ASL, O_ROL, O_LSR, O_ROR, O_INC, O_DEC,
    O_TAX, O_TAY, O_TXA, O_TYA, O_TSX, O_TXS, O_INX, O_INY, O_DEX, O_DEY,
    O_CLC, O_SEC, O_CLI, O_SEI, O_CLV, O_CLD, O_SED, O_NOP,
    O_PHA, O_PHP, O_PLA, O_PLP, O_BRANCH, O_JMP, O_JMPI, O_JSR, O_RTS, O_RTI, O_BRK
};

#if RT_SLICED
#define RT_INFO_OF(b0) ((b0) == 0xEAu ? RT_INFO[0xEA] & ~7u : RT_INFO[(b0) == 0x80u ? 0x90u : (b0)])
#else
#define RT_INFO_OF(b0) RT_INFO[b0]
#endif

#define FLAGS_OF(r) (((r)->nz & 0x180u ? 0x80u : 0u) | (r)->vf << 6 | FU | (r)->id | ((r)->nz & 0xFFu ? 0u : FZ) | (r)->cf)
FN void set_flags(Regs *r, u32 f) {
    r->nz = ((f & FZ) ? 0u : 1u) | (f & 0x80u) << 1;
    r->vf = f >> 6 & 1u; r->cf = f & 1u; r->id = f & (FD | FI);
}

#ifdef RT_LATE
#define NOTE(ad, when) do { SET(ad); if (nw < 4u) { w_at[nw] = (u16)(ad); w_old[nw] = s->ram[ad]; w_cyc[nw++] = (when); } } while (0)
#else
#define NOTE(ad, when) SET(ad)
#endif

/* LDA f; ADC r; STA r; JMP back, `k` times over. With v = r plus the carry, a turn makes v + f of it
 * and takes off 255 if that is above 255, for the carry comes back in. */
FN void stir(u32 f, u8 *r, u32 *cf, u32 k) {
    u32 v = (u32)*r + *cf, sum = v;
    if (!k) return;
    if (--k) { sum = v + f; v = (sum & 255u) + (sum >> 8); k--; }
    if (k && v && v < 256u) v = (u32)((v - 1u + (k % 255u) * f) % 255u) + 1u;
    sum = v + f;
    *r = (u8)sum;
    *cf = sum >> 8 & 1u;
}

#if !RT_PLAIN
/* The first cycle in which a read of $2002 can give something else than the one before, as long as nobody
 * writes to the picture chip: the end of vertical blank, or the hit of sprite 0. */
FN u32 status_changes(Ctx *c) {
    RtState *s = c->s;
    u32 at = RT_NEVER;
    if (!s->frame) return at;
    if (!(s->seen & 1u)) at = cycle_of(s->vbl - FRAME_DOTS + FLAG_END, 2u);
    if (!s->over && (s->mask & 0x18u)) {
        if (c->over_at < 0) c->over_at = overflow_after(s, s->looked);
        if (c->over_at < 240 * (i32)LINE) {
            const u32 then = cycle_of((u32)(c->over_at - 1 - 241 * (i32)LINE + (i32)s->vbl), 7u);
            if (then < at) at = then;
        }
    }
    if (s->hit || s->past || (s->mask & 0x18u) != 0x18u) return at;
    const i32 drawn = s->drawn, reached = s->reached, fetched = s->fetched;
    const u16 v = s->v, v0 = s->v0;
    const u8 known = s->known, seam = s->seam;
    draw_to(c, 241 * (i32)LINE);
    if (s->hit) {
        const u32 dot = (u32)(c->hit_dot - 1 - 241 * (i32)LINE + (i32)s->vbl), then = (4u * dot + 13u) / 12u;
        if (then < at) at = then;
    }
    s->drawn = drawn; s->reached = reached; s->fetched = fetched; s->v = v; s->v0 = v0; s->known = known; s->seam = seam; s->hit = s->past = 0;
    return at;
}
#endif

/* A read that may be a register's. */
FN u32 rt_read(Ctx *c, u32 a, u32 cyc) {
    if (a < 0x2000u) { SAW(a); return c->s->ram[a & 0x7FFu]; }
    if (a >= 0x8000u) return c->rom->prg[rt_place(c, a)];
#if RT_WRAM
    if (a >= 0x6000u) {
        SAW(a);
        return rt_wram_on(c) ? (u32)RT_WRAM_AT(c->s, a) : c->lines;
    }
#endif
    return read_io(c, a, cyc);
}

/* The first of the two reads of an instruction with an index, at `a`, and what the data lines hold after it; before
 * it that is `v`. */
SLOW u32 first_read(Ctx *c, u32 a, u32 v, u32 cyc) {
    c->lines = (u8)v;
    if (a - 0x2000u < 0x2000u) {
        const u32 reg = a & 7u;
        if (reg == 2u || reg == 7u) return rt_read(c, a, cyc);
#if RT_PLAIN
        return v;
#else
        return c->s->bus;
#endif
    }
    if (a == 0x4015u) { (void)rt_read(c, a, cyc); return v; } /* the inner bus only */
    return rt_read(c, a, cyc);
}

#ifdef RT_LIFTED
#include "lifted.h"
#endif

#if !RT_PLAIN
/* After the instruction that ended in cycle `cyc`: 1 if an NMI is to be taken, 2 if the vertical blank has
 * begun without one, 0 if the program goes on. */
FN u32 due(Ctx *c, u32 cyc, u32 early) {
    RtState *s = c->s;
    if (s->frame && !(s->seen & 2u)) dots_to(c, 12u * (cyc - 1u) + 7u);
    const u32 seen = nmi_seen(c);
    if (seen != RT_NEVER && seen + 2u + early <= cyc) return 1;
    return seen > cyc - 1u && c->see <= cyc - 1u ? 2u : 0u;
}
#endif

#if !RT_PLAIN
/* Has the processor seen an NMI by cycle `cyc`, in the middle of an interrupt or a BRK? Then that goes to the NMI's
 * vector, and the NMI is used up. https://www.nesdev.org/wiki/CPU_interrupts#Interrupt_hijacking */
FN u32 nmi_instead(Ctx *c, u32 cyc) {
    RtState *s = c->s;
    if (s->frame && !(s->seen & 2u)) dots_to(c, 12u * cyc + 7u);
    if (nmi_seen(c) > cyc) return 0;
    c->nmi_at = RT_NEVER;
    if (c->see <= cyc) c->on = 0;
    return 1;
}

/* The sample channel holds the processor in a read at `a`, in the `n` cycles from `from` on. The processor repeats the
 * read until the sample's byte comes from `sample`, and a register hears that. While the processor's address is among
 * the chip's own registers, they also answer to the lower bits of the sample's address.
 * https://www.nesdev.org/wiki/DMA#Register_conflicts */
SLOW void read_again(Ctx *c, u32 a, u32 from, u32 n, u32 sample) {
    RtState *s = c->s;
    if ((a & 0xE007u) == 0x2007u) {
        /* Of two reads in cycles side by side the second is lost in this position of the clocks, so the first counts and
         * the third. https://www.nesdev.org/wiki/PPU_registers#PPUDATA */
        if (n == 1u || (s->frame && (s->mask & 0x18u) && s->drawn > -2 * (i32)LINE)) rt_fail(c, RT_UNMODELLED, a);
        for (u32 i = 0; i + 1u < n; i += 2u) (void)rt_read(c, a, from + i);
    }
    if ((a & 0xE007u) == 0x2002u || a == 0x4015u) for (u32 i = 0; i < (n == 1u ? 1u : n - 1u); i++) (void)rt_read(c, a, from + i);
    if (n == 1u) return; /* broken off: no byte comes */
    const u32 byte = c->rom->prg[rt_place(c, sample)], low = sample & 31u, reg = a & 31u;
    c->lines = (u8)byte;
    if ((a & 0xFFE0u) != 0x4000u) return;
#if RT_SOUND
    if (low == 0x15u) (void)read_4015(s, from + n - 1u);
    else if (a == 0x4015u) c->held = byte & 0x20u; /* for the read that waited, no later one */
#endif
    if (low == reg || s->strobe) return; /* the same port the whole time, or one that doesn't move on */
    if (reg == 0x16u || reg == 0x17u) s->shift[reg & 1u] = (u8)(s->shift[reg & 1u] >> 1 | 0x80u);
    if (low == 0x16u || low == 0x17u) {
        c->lines = (u8)((byte & 0xE0u) | (s->shift[low & 1u] & 1u));
        s->shift[low & 1u] = (u8)(s->shift[low & 1u] >> 1 | 0x80u);
    }
}
#endif

#if RT_IRQ
#ifdef RT_LATE
#define PUSH_AT(v, when) do { const u32 ad_ = 0x100u | r->sp; if ((when) > c->cut && c->late < 8u) { c->late_at[c->late] = (u16)ad_; c->late_old[c->late++] = s->ram[ad_]; } \
    SET(ad_); s->ram[ad_] = (u8)(v); r->sp = (r->sp - 1u) & 0xFFu; } while (0)
#else
#define PUSH_AT(v, when) do { SET(0x100u | r->sp); s->ram[0x100u | r->sp] = (u8)(v); r->sp = (r->sp - 1u) & 0xFFu; } while (0)
#endif
/* The seven cycles of an interrupt. */
SLOW void take_irq(Ctx *c, Regs *r) {
    RtState *s = c->s;
    if (s->oam) { r->cyc += sprite_dma(s, r->cyc); s->oam = 0; }
    const u32 at = r->cyc;
    u32 from = 0, more = 0;
    if (asks(s, at + 6u)) more = stall(s, 0u, 0u, at, 7u, 7u, &from);
    const u32 push = at + 2u + (more && from < at + 2u ? more : 0u), nmi = nmi_instead(c, push + 1u);
    PUSH_AT(r->pc >> 8, push); PUSH_AT(r->pc, push + 1u); PUSH_AT(FLAGS_OF(r), push + 2u);
    r->id |= FI;
    r->cyc = at + 7u + more;
    r->pc = rt_read(c, nmi ? 0xFFFAu : 0xFFFEu, r->cyc) | rt_read(c, nmi ? 0xFFFBu : 0xFFFFu, r->cyc) << 8;
}
#undef PUSH_AT
#endif

/* s is c->s: see rt_blocks. Runs until an NMI is to be taken (1), the vertical blank has begun without one (0), or an error. */
FN u32 rt_run(Ctx *c, RtState *s) {
    Regs r;
    Turn w = {RT_NEVER, 0, 0, 0, 0};
    u32 taken = 0, ask = dmc_next(s), stop = quiet_until(c), turns = 0;
    r.a = s->a; r.x = s->x; r.y = s->y; r.sp = s->s; r.pc = s->pc; r.cyc = s->cyc;
    set_flags(&r, s->p);
#if RT_IRQ
    u32 low = irq_from(c);
/* Nothing else can happen before this cycle, which is 0 while a line that was just let go may still be seen. */
#define UNTIL ((r.id & FI) ? (stop < ask ? stop : ask) : s->ack_to + 4u > r.cyc && s->ack_to ? 0u : (low < stop ? low : stop) < ask ? (low < stop ? low : stop) : ask)
#else
#define UNTIL (stop < ask ? stop : ask)
#endif
#if RT_MEETS
    for (u32 over = 0; !over; c->round++) for (over = 1;;) { /* a round: the inner loop ends when all lanes wait or are through */
        if (c->at > c->round) { over = 0; break; }
#else
    for (;;) {
#endif
#ifdef RT_LIFTED
        if (!s->oam && c->fork != 2u && rt_blocks(c, s, &r, UNTIL)) {
            w.at = RT_NEVER;
            if (c->err) { c->err_at |= r.pc << 16; break; }
            ask = dmc_next(s); stop = quiet_until(c);
#if RT_IRQ
            low = irq_from(c);
#endif
#if RT_MEETS
            if (c->at) continue;
#endif
            if (r.cyc > stop) {
                const u32 n = due(c, r.cyc, 0);
                if (n) { taken = n == 1u; break; }
                stop = quiet_until(c);
            }
        }
#endif
        if (UNLIKELY(c->fork == 2u)) { c->fork = 3; break; }
        /* one instruction */
        if (UNLIKELY(++turns > 2000000u)) { rt_fail(c, RT_STUCK, r.pc); break; }
        u32 at = r.pc, b0, b1, b2, place = RT_NEVER;
        if (at >= 0x8000u && (at & 0x1FFFu) < 0x1FFEu) {
            place = rt_place(c, at);
#if RT_SLICED && !defined(RT_SLICE) && !defined(RT_COVER)
            while (c->rom->prg[place] == 0xEAu && (at & 0x1FFFu) < 0x1FFDu) { at++; place++; }
#endif
            b0 = c->rom->prg[place]; b1 = c->rom->prg[place + 1u]; b2 = c->rom->prg[place + 2u];
        } else {
#if RT_PLAIN
            if (at == RT_BACK) { taken = 3; break; }
#endif
            if (at < 0x8000u && !(RT_RAM_CODE && at < 0x2000u) && !(RT_WRAM && at >= 0x6000u && rt_wram_on(c))) { rt_fail(c, RT_PC_OPEN, at); break; }
            if (at >= 0x8000u) place = rt_place(c, at);
            b0 = rt_read(c, at, r.cyc); b1 = rt_read(c, (at + 1u) & 0xFFFFu, r.cyc); b2 = rt_read(c, (at + 2u) & 0xFFFFu, r.cyc);
        }
#if defined(RT_COVER) && defined(__OPENCL_VERSION__)
        if (place != RT_NEVER && c->path_n < RT_PATH) c->path[c->path_n++] = place + (at >> 13 & 3u) * RT_PRG;
#elif defined(RT_COVER)
        if (c->cover && place != RT_NEVER) {
            c->cover[place + (at >> 13 & 3u) * RT_PRG]++;
            if (c->path && c->path_n < RT_PATH) c->path[c->path_n++] = place + (at >> 13 & 3u) * RT_PRG;
        }
#endif
#ifdef RT_SLICE
        slice_note(c, &r, place, b0, b1, b2);
#endif
#ifdef RT_COUNT
        c->instrs += !(RT_SLICED && b0 == 0xEAu);
#endif
        if (UNLIKELY(s->oam)) { r.cyc += sprite_dma(s, r.cyc); s->oam = 0; ask = dmc_next(s); }
        const u32 start = r.cyc, info = RT_INFO_OF(b0), word = b1 | b2 << 8;
        (void)start;
        const u32 cost = info & 7u, mode = info >> 3 & 15u, what = info >> 7 & 63u, tail = info >> 16 & 3u;
        if (UNLIKELY(!info)) { rt_fail(c, RT_BAD_OPCODE, at); break; }
        u32 early = 0, late = 0, io = 0, ad = 0, m = b1, nw = 0;
        const u32 id = r.id;
#ifdef RT_LATE
        u32 w_cyc[4]; u16 w_at[4]; u8 w_old[4];
#endif
        r.cyc += cost;
        r.pc = (at + (info >> 18 & 3u)) & 0xFFFFu;
        /* the address */
        if (mode >= M_ZP) {
            u32 by = 0;
            switch (mode) {
            case M_ZP: ad = b1; break;
            case M_ZX: ad = (b1 + r.x) & 0xFFu; break;
            case M_ZY: ad = (b1 + r.y) & 0xFFu; break;
            case M_AB: ad = word; break;
            case M_AX: by = word; ad = (by + r.x) & 0xFFFFu; break;
            case M_AY: by = word; ad = (by + r.y) & 0xFFFFu; break;
            case M_IX: { const u32 z = (b1 + r.x) & 0xFFu; SAW(z); SAW((z + 1u) & 0xFFu); ad = s->ram[z] | (u32)s->ram[(z + 1u) & 0xFFu] << 8; break; }
            default: SAW(b1); SAW((b1 + 1u) & 0xFFu); by = s->ram[b1] | (u32)s->ram[(b1 + 1u) & 0xFFu] << 8; ad = (by + r.y) & 0xFFFFu; break;
            }
            const u32 over = mode >= M_AX && mode != M_IX && ((ad ^ by) & 0xFF00u);
            if ((info & 0x8000u) && over) r.cyc++;
            /* The sample channel can stop the processor before the cycle that touches a register. */
            if (UNLIKELY(ad - 0x2000u < 0x6000u)) {
                io = 1;
                c->lines = (u8)(ad >> 8);
                if (tail == 2u && ad < 0x6000u) rt_fail(c, RT_UNMODELLED, ad);
                /* With an index the processor reads first where it is without a carry, before each store and before a
                 * read in another page. https://www.nesdev.org/wiki/CPU_addressing_modes */
                const u32 two = mode >= M_AX && mode != M_IX && (over || !(info & 0x2000u)), before = (by & 0xFF00u) | (ad & 0xFFu);
                if (over && (info & 0x2000u) && (ad & 0xE007u) == 0x2007u) rt_fail(c, RT_UNMODELLED, ad); /* two in a row */
                if (c->err) { c->err_at |= at << 16; break; }
                if (!(info & 0x2000u) || (ad & 0xE007u) != 0x2002u || s->flag) w.wrote = 1;
#if RT_PLAIN
                if (two) c->lines = (u8)first_read(c, before, by >> 8, r.cyc - 2u);
                if ((ad & 0xE007u) == 0x2002u && s->turn && place != RT_NEVER) /* does a loop wait for this hit? */
                    for (u32 i = 3; i < 9u; i++) if (c->rom->wait[place + i] - RT_POLL < 5u && r.cyc < hit_near(s)) { r.cyc = hit_near(s); break; }
#else
                u32 f = 0, more = 0;
                const u32 n = r.cyc - start, sample = s->next;
                if (ask < r.cyc - (tail ? 1u : 0u)) more = stall(s, b0, tail, start, n, n - (tail ? 1u : 0u), &f);
                if (two) {
                    if (more && f == r.cyc - 2u) read_again(c, before, f, more, sample);
                    else c->lines = (u8)(by >> 8);
                    c->lines = (u8)first_read(c, before, c->lines, r.cyc - 2u + (f <= r.cyc - 2u ? more : 0u));
                }
                if (more) {
                    if (!tail && f == r.cyc - 1u) read_again(c, ad, f, more, sample);
                    r.cyc += more; ask = dmc_next(s); w.at = RT_NEVER;
                }
                if (c->err) { c->err_at |= at << 16; break; }
#endif
            }
            if (info & 0x2000u) m = rt_read(c, ad, r.cyc - 1u);
        } else if (what >= O_ASL && what <= O_ROR) m = r.a;
        u32 old = m;
        /* what it does */
        switch (what) {
        case O_ORA: r.a |= m; r.nz = r.a; break;
        case O_AND: r.a &= m; r.nz = r.a; break;
        case O_EOR: r.a ^= m; r.nz = r.a; break;
        case O_SBC: m ^= 0xFFu; /* and on, as an addition */
        /* fall through */
        case O_ADC: { const u32 sum = r.a + m + r.cf; r.vf = (~(r.a ^ m) & (r.a ^ sum)) >> 7 & 1u; r.cf = sum >> 8; r.a = sum & 0xFFu; r.nz = r.a; break; }
        case O_CMP: r.cf = r.a >= m; r.nz = (r.a - m) & 0xFFu; break;
        case O_CPX: r.cf = r.x >= m; r.nz = (r.x - m) & 0xFFu; break;
        case O_CPY: r.cf = r.y >= m; r.nz = (r.y - m) & 0xFFu; break;
        case O_BIT: r.nz = (m & r.a) | (m & 0x80u) << 1; r.vf = m >> 6 & 1u; break;
        case O_LDA: r.a = m; r.nz = m; break;
        case O_LDX: r.x = m; r.nz = m; break;
        case O_LDY: r.y = m; r.nz = m; break;
        case O_STA: m = r.a; break;
        case O_STX: m = r.x; break;
        case O_STY: m = r.y; break;
        case O_ASL: r.cf = m >> 7; m = m << 1 & 0xFFu; break;
        case O_ROL: m = m << 1 | r.cf; r.cf = m >> 8; m &= 0xFFu; break;
        case O_LSR: r.cf = m & 1u; m >>= 1; break;
        case O_ROR: m |= r.cf << 8; r.cf = m & 1u; m >>= 1; break;
        case O_INC: m = (m + 1u) & 0xFFu; break;
        case O_DEC: m = (m - 1u) & 0xFFu; break;
        case O_TAX: r.x = r.nz = r.a; break;
        case O_TAY: r.y = r.nz = r.a; break;
        case O_TXA: r.a = r.nz = r.x; break;
        case O_TYA: r.a = r.nz = r.y; break;
        case O_TSX: r.x = r.nz = r.sp; break;
        case O_TXS: r.sp = r.x; break;
        case O_INX: r.x = r.nz = (r.x + 1u) & 0xFFu; break;
        case O_INY: r.y = r.nz = (r.y + 1u) & 0xFFu; break;
        case O_DEX: r.x = r.nz = (r.x - 1u) & 0xFFu; break;
        case O_DEY: r.y = r.nz = (r.y - 1u) & 0xFFu; break;
        case O_CLC: r.cf = 0; break;
        case O_SEC: r.cf = 1; break;
        case O_CLI: r.id &= ~(u32)FI; break;
        case O_SEI: r.id |= FI; break;
        case O_CLV: r.vf = 0; break;
        case O_CLD: r.id &= ~(u32)FD; break;
        case O_SED: r.id |= FD; break;
        case O_PHA: case O_PHP:
            NOTE(0x100u | r.sp, r.cyc - 1u);
            s->ram[0x100u | r.sp] = (u8)(what == O_PHA ? r.a : FLAGS_OF(&r) | FB);
            r.sp = (r.sp - 1u) & 0xFFu;
            break;
        case O_PLA: r.sp = (r.sp + 1u) & 0xFFu; SAW(0x100u | r.sp); r.a = r.nz = s->ram[0x100u | r.sp]; break;
        case O_PLP: r.sp = (r.sp + 1u) & 0xFFu; SAW(0x100u | r.sp); set_flags(&r, s->ram[0x100u | r.sp]); break;
        case O_BRANCH: {
            /* bits 7 and 6 of the opcode name the flag, bit 5 the value that takes the branch */
            const u32 which = b0 >> 6, is = which == 0u ? (r.nz & 0x180u) != 0u : which == 1u ? r.vf : which == 2u ? r.cf : (r.nz & 0xFFu) == 0u;
            if (is == (b0 >> 5 & 1u) || (RT_SLICED && b0 == 0x80u)) {
                const u32 to = (r.pc + (b1 ^ 0x80u) - 0x80u) & 0xFFFFu;
                /* A taken branch that stays in its page polls for interrupts one cycle earlier than anything else. */
                if ((to ^ r.pc) & 0xFF00u) r.cyc += 2u; else { r.cyc++; early = 1; }
                r.pc = to;
            } else { if (place != RT_NEVER && c->rom->wait[place]) w.at = RT_NEVER; break; }
        }
        /* fall through */
        case O_JMP: {
            if (what == O_JMP) r.pc = word;
            const u32 mark = place != RT_NEVER ? c->rom->wait[place] : 0u;
            u32 till = UNTIL;
            if (!mark || (mark == RT_STIR && word != ((at - 6u) & 0xFFFFu))) w.at = RT_NEVER; /* the jump may go to another bank's place */
#if RT_PLAIN
            else if (mark - RT_POLL - 1u < 4u) w.at = RT_NEVER; /* $2002 has both of its answers soon, or the count ends it */
            else if (mark == RT_STIR) rt_fail(c, RT_UNMODELLED, at);
            else {
                /* The frame ends when a turn has changed nothing. With $2002 it takes both of its answers. */
                const u32 r0 = r.a | r.x << 8 | r.y << 16 | r.sp << 24;
                w.r1 = w.at == at && !w.wrote && (mark == RT_POLL || w.r0 == r0) ? w.r1 + 1u : 0u;
                if (w.r1 == (mark == RT_POLL ? 4u : 1u)) taken = 3;
                w.at = at; w.r0 = r0; w.wrote = 0;
            }
            (void)till;
#else
            else if (till != RT_NEVER) {
                /* The same registers at the same place, and nothing written since: the program goes round for
                 * as long as nobody else changes the memory it looks at, so whole turns can be left out. */
                u32 r0 = r.a | r.x << 8 | r.y << 16 | r.sp << 24;
                const u32 r1 = r.nz | r.cf << 9 | r.vf << 10 | r.id << 11, turn = mark == RT_STIR ? 12u : r.cyc - w.cyc;
                /* A loop with a time limit counts in X or Y, up or down, and ends at 0. So many turns come before that: */
                const u32 way = mark - RT_POLL - 1u, counts = way < 4u, count = way > 1u ? r.y : r.x, unit = way > 1u ? 0x10000u : 0x100u, step = way & 1u ? 0u - unit : unit;
                const u32 at_most = !counts ? RT_NEVER : way & 1u ? count - (count != 0u) : 255u - count; /* none at 0: something else ends that loop */
                if (mark == RT_STIR || (w.at == at && w.r0 + (counts ? step : 0u) == r0 && w.r1 == r1 && !w.wrote)) {
                    if (mark != RT_LOOK && mark != RT_STIR && till > r.cyc + 2u * turn) { const u32 then = status_changes(c); if (then < till) till = then; }
                    u32 k = till > r.cyc + turn + 16u ? (till - r.cyc - 16u) / turn : 0u;
                    if (k > at_most) k = at_most;
                    if (counts) { r0 += step * k; r.x = r0 >> 8 & 0xFFu; r.y = r0 >> 16 & 0xFFu; }
                    if (mark == RT_STIR) stir(s->ram[c->rom->prg[place - 5u]], &s->ram[c->rom->prg[place - 3u]], &r.cf, k);
                    r.cyc += turn * k;
                }
                w.at = at; w.r0 = r0; w.r1 = r1; w.cyc = r.cyc; w.wrote = 0;
            }
#endif
            break;
        }
        case O_JMPI: {
            if (word - 0x2000u < 0x6000u && !(RT_WRAM && word >= 0x6000u && rt_wram_on(c))) { rt_fail(c, RT_UNMODELLED, word); break; }
            const u32 lo = rt_read(c, word, r.cyc - 2u); r.pc = lo | rt_read(c, (word & 0xFF00u) | ((word + 1u) & 0xFFu), r.cyc - 1u) << 8; break; }
        case O_JSR: {
            const u32 ret = (at + 2u) & 0xFFFFu, lo = (r.sp - 1u) & 0xFFu;
            NOTE(0x100u | r.sp, start + 3u); s->ram[0x100u | r.sp] = (u8)(ret >> 8);
            NOTE(0x100u | lo, start + 4u); s->ram[0x100u | lo] = (u8)ret;
            r.sp = (r.sp - 2u) & 0xFFu;
            r.pc = word;
            break;
        }
        case O_RTI: r.sp = (r.sp + 1u) & 0xFFu; SAW(0x100u | r.sp); set_flags(&r, s->ram[0x100u | r.sp]);
        /* fall through */
        case O_RTS: {
            const u32 lo = s->ram[0x100u | ((r.sp + 1u) & 0xFFu)], hi = s->ram[0x100u | ((r.sp + 2u) & 0xFFu)];
            SAW(0x100u | ((r.sp + 1u) & 0xFFu)); SAW(0x100u | ((r.sp + 2u) & 0xFFu));
            r.sp = (r.sp + 2u) & 0xFFu;
            r.pc = ((lo | hi << 8) + (what == O_RTS ? 1u : 0u)) & 0xFFFFu;
            break;
        }
        case O_BRK: {
            const u32 ret = (at + 2u) & 0xFFFFu, s1 = (r.sp - 1u) & 0xFFu, s2 = (r.sp - 2u) & 0xFFu;
            NOTE(0x100u | r.sp, start + 2u); s->ram[0x100u | r.sp] = (u8)(ret >> 8);
            NOTE(0x100u | s1, start + 3u); s->ram[0x100u | s1] = (u8)ret;
            NOTE(0x100u | s2, start + 4u); s->ram[0x100u | s2] = (u8)(FLAGS_OF(&r) | FB);
            r.sp = (r.sp - 3u) & 0xFFu;
            r.id |= FI;
#if RT_PLAIN
            const u32 nmi = 0;
#else
            const u32 nmi = nmi_instead(c, start + 3u);
#endif
            r.pc = rt_read(c, nmi ? 0xFFFAu : 0xFFFEu, r.cyc) | rt_read(c, nmi ? 0xFFFBu : 0xFFFFu, r.cyc) << 8;
            break;
        }
        default: break; /* NOP */
        }
        if (what == O_PHA || what == O_PHP || what >= O_JMPI) w.at = RT_NEVER;
        if (what >= O_ASL && what <= O_DEC) { r.nz = m; if (mode < M_ZP) r.a = m; }
        if (info & 0x4000u) {
            w.wrote = 1;
            if (ad < 0x2000u) { NOTE(ad & 0x7FFu, r.cyc - 1u); s->ram[ad & 0x7FFu] = (u8)m; }
#if RT_WRAM
            else if (ad - 0x6000u < 0x2000u && rt_wram_open(c)) { SET(ad); WIDE_WRAM(ad); RT_WRAM_AT(s, ad) = (u8)m; }
#endif
            else {
                /* A board without a clock ends with the second write, and the MMC1 takes only the first. */
                if (RT_MAPPER == 1 && ad >= 0x8000u && tail == 2u) m = old;
                io = 1;
                write_io(c, ad, m, r.cyc - 1u);
            }
        }
        if (UNLIKELY(c->err)) { c->err_at |= at << 16; break; }
#if RT_PLAIN
        if (taken) break;
#else
        if (UNLIKELY(r.cyc > ask)) {
            u32 from = 0, more = 0;
            const u32 len = r.cyc - start;
            if (asks(s, r.cyc - 1u)) more = stall(s, b0, tail, start, len, len, &from);
#ifdef RT_LATE
            for (u32 i = 0; i < nw; i++) if (more && w_cyc[i] >= from) w_cyc[i] += more;
#endif
            /* A branch that is taken looks for interrupts in its second cycle, and a halt after that comes too late. */
            if (what == O_BRANCH && more && from == start + 2u) late = more;
            r.cyc += more;
            ask = dmc_next(s);
            w.at = RT_NEVER; /* this turn was longer than the next */
        }
#endif
        if (io) { ask = dmc_next(s); stop = quiet_until(c); }
        if (early) early += late;
        (void)nw; (void)old; (void)id; (void)late;
#if RT_IRQ
        /* Is the line low in the cycle before the last? CLI, SEI and PLP change the flag too late for that. A branch to
         * another page looks twice. https://www.nesdev.org/wiki/CPU_interrupts */
#if RT_MMC3
        if (r.cyc > stop && s->frame && !(s->seen & 2u)) dots_to(c, 12u * (r.cyc - 1u) + 7u);
#endif
        low = irq_from(c);
        const u32 deaf = (what == O_CLI || what == O_SEI || what == O_PLP ? id : r.id) & FI;
        const u32 called = !deaf && what != O_BRK && (irq_seen(s, low, r.cyc - 2u - early) || (what == O_BRANCH && r.cyc - start >= 4u && irq_seen(s, low, r.cyc - 4u - late)));
        if (r.cyc <= stop && !called) continue;
#else
        if (r.cyc <= stop) continue;
#endif
#if defined RT_LATE && !RT_PLAIN
        if (s->frame && !(s->seen & 2u)) dots_to(c, 12u * (r.cyc - 1u) + 7u);
        for (u32 i = 0; i < nw; i++)
            if (w_cyc[i] > c->cut && c->late < 8u) { c->late_at[c->late] = w_at[i]; c->late_old[c->late++] = w_old[i]; }
#endif
        const u32 end = r.cyc > stop ? due(c, r.cyc, early) : 0u;
        /* After a BRK the first instruction of its handler comes before anything else. */
        if (end == 1u && what != O_BRK) { taken = 1; break; }
#if RT_IRQ
        if (called) {
            take_irq(c, &r);
            if (c->err) break;
            w.at = RT_NEVER; ask = dmc_next(s); low = irq_from(c);
            if (!c->on && c->nmi_at == RT_NEVER && c->see <= r.cyc - 1u) break;
            stop = quiet_until(c);
            continue;
        }
#endif
        if (end == 2u) break;
        stop = quiet_until(c);
#if RT_IRQ
        low = irq_from(c);
#endif
    }
#undef UNTIL
    s->a = (u8)r.a; s->x = (u8)r.x; s->y = (u8)r.y; s->s = (u8)r.sp; s->pc = (u16)r.pc; s->cyc = r.cyc;
    s->p = (u8)FLAGS_OF(&r);
    return taken;
}

#if !RT_PLAIN
FN void take_nmi(Ctx *c) {
    RtState *s = c->s;
    u32 from;
    if (s->oam) { s->cyc += sprite_dma(s, s->cyc); s->oam = 0; }
    const u32 at = s->cyc;
    SET(0x100u | s->s); SET(0x100u | (u8)(s->s - 1u)); SET(0x100u | (u8)(s->s - 2u));
    s->ram[0x100u | s->s--] = (u8)(s->pc >> 8);
    s->ram[0x100u | s->s--] = (u8)s->pc;
    s->ram[0x100u | s->s--] = (u8)((s->p & ~(u32)FB) | FU);
    s->p |= FI;
    s->pc = (u16)(rt_read(c, 0xFFFAu, at) | rt_read(c, 0xFFFBu, at) << 8);
    s->cyc += 7u;
    if (asks(s, s->cyc - 1u)) s->cyc += stall(s, 0u, 0u, at, 7u, 7u, &from);
}

/* Shifts all times by whole pairs of cycles (2 cycles are 6 dots) so that equal machines have equal bytes. */
FN void rebase(RtState *s) {
    const u32 by = s->cyc & ~1u;
    s->cyc -= by;
    s->vbl -= 3u * by;
    if (s->tick < by) dmc_ticks(s, by);
    s->tick -= by;
    if (s->request != RT_NEVER) s->request = s->request >= by ? s->request - by : 0u;
    s->starts = s->starts > by ? s->starts - by : 0u;
    s->stops = s->stops > by ? s->stops - by : 0u;
    s->loaded = s->loaded > by ? s->loaded - by : 0u;
#if RT_SOUND
    sound_to(s, by);
    s->beat -= (i32)by;
    s->heard -= by;
    if (s->frame_irq != RT_NEVER) s->frame_irq = s->frame_irq > by ? s->frame_irq - by : 0u;
    if (s->dmc_irq != RT_NEVER) s->dmc_irq = s->dmc_irq > by ? s->dmc_irq - by : 0u;
#endif
#if RT_MMC3
    count_rebase(&s->count, by);
#endif
#if RT_IRQ
    s->ack_to = s->ack_to > by ? s->ack_to - by : 0u;
    s->ack_from = s->ack_to && s->ack_from > by ? s->ack_from - by : 0u;
#endif
    if (s->frame > 3u) s->frame -= 2u;
}

/* The start of a frame: the NMI if one is due. */
FN void rt_begin(Ctx *c) {
    RtState *s = c->s;
    if (s->nmi) { s->nmi = 0; take_nmi(c); }
    c->nmi_at = RT_NEVER;
    c->gone = 0;
    c->on = s->ctrl >> 7;
    rt_banks(c);
    plan(c);
}

/* On to the next vertical blank, or to where the pads are latched if c->fork is 1. */
FN u32 rt_go_on(Ctx *c, RtState *s) {
    for (u32 i = 0; i < 64u; i++) {
        const u32 taken = rt_run(c, s);
        if (c->err) return c->err;
        if (c->fork == 3u) {
            c->fork = 0;
            /* looked up once for all inputs: most games have moved their sprites by now */
            if (s->frame && (s->mask & 0x18u) && c->over_at < 0) c->over_at = overflow_after(s, s->looked);
            return RT_FORKED;
        }
        if (c->see <= s->cyc - 1u) {
            if (c->fork == 2u) return RT_NO_FORK; /* latched by the frame's last instruction */
            s->nmi = (u8)taken;
            break;
        }
        take_nmi(c); /* one that was switched on while the flag was up */
        c->nmi_at = RT_NEVER;
    }
    /* An interrupt of the frame counter takes a frame from the write that allows it. */
    if (!RT_SOUND && !(s->p & FI) && !s->quiet) { rt_fail(c, RT_UNMODELLED, 0x4017u); return c->err; }
    draw_to(c, 241 * (i32)LINE);
#if RT_MMC3
    count_to(c, &s->count, 241 * (i32)LINE, 0);
    s->b[3] = s->count.latch; s->b[4] = s->count.on; s->b[5] = s->count.reload; s->b[6] = s->count.counter;
#endif
    look_to(c, 240 * (i32)LINE);
    c->over_at = -1;
    s->turned = s->lit = TOP;
    s->looked = TOP;
    if (s->reached < 240 * (i32)LINE) { s->known = 0; s->v = 0; } /* nobody has asked */
    s->drawn = s->reached = TOP;
    s->fetched = -2;
    s->past = 0;
    s->flag = !c->gone;
    s->vbl += FRAME_DOTS;
    s->seen = 0;
    s->frame++;
    rebase(s);
    return RT_OK;
}
#endif

FN u32 rt_go(Ctx *c) { return rt_go_on(c, c->s); }

FN void rt_context(Ctx *c, ROMQ RtRom *rom, RtState *s, u32 pad1, u32 pad2) {
    c->rom = rom; c->s = s; c->pad[0] = (u8)pad1; c->pad[1] = (u8)pad2;
    c->err = 0; c->err_at = 0; c->fork = 0;
#if RT_CARD
    c->dirty[0] = c->dirty[1] = 0;
    c->wide[0] = c->wide[1] = c->wide[2] = 0;
#if RT_MEETS
    c->round = c->at = 0;
#endif
#endif
#if !RT_PLAIN
    c->over_at = -1;
#endif
#if RT_MMC3
    c->rows_known = 0;
#endif
#if RT_SOUND
    c->held = 0;
#endif
#ifdef RT_LATE
    c->late = 0;
#endif
    rt_banks(c);
}

/* From one vertical blank to the next: the NMI if one is due, and the program until the next is.
 * The pads hold for the whole frame, A in bit 0 to Right in bit 7. */
FN u32 rt_frame(Ctx *c) {
#if RT_PLAIN && RT_OWN
    plan(c);
    return lift_step(c);
#else
    rt_begin(c);
    return rt_go(c);
#endif
}

/* For several inputs from one state: what the frame does before the pads are latched runs once.
 *   c->fork = 1; rt_begin(&c); e = rt_go(&c);
 * RT_OK: the pads were never latched, so the frame is over and is the same for all inputs.
 * RT_FORKED: copy the state and the context for each input; then rt_choose and rt_go.
 * RT_NO_FORK: run whole frames instead. */
FN void rt_choose(Ctx *c, u32 pad1, u32 pad2) {
    c->pad[0] = c->s->shift[0] = (u8)pad1;
    c->pad[1] = c->s->shift[1] = (u8)pad2;
}

#ifndef __OPENCL_VERSION__
#if !RT_PLAIN
/* What plain.h needs of this machine. */
FN void rt_hand_out(const RtState *s, u8 *to) {
    u8 *r = to + 2048 + RT_WRAM;
    memcpy(to, s->ram, 2048);
#if RT_WRAM
    memcpy(to + 2048, s->wram, RT_WRAM);
#endif
    const u8 v[13] = {(u8)s->pc, (u8)(s->pc >> 8), s->a, s->x, s->y, s->s, s->p, s->ctrl, s->mask, s->strobe, s->shift[0], s->shift[1], s->quiet};
    memcpy(r, v, 13);
    memcpy(r + 13, s->b, RT_BOARD);
}

/* Power-on with RAM all 0, or as given, up to the first vertical blank. The two numbers say which of
 * the console's power-on phases it is: docs/nondeterminism.md. */
FN u32 rt_init(Ctx *c, ROMQ RtRom *rom, RtState *s, const u8 *ram, u32 dot_offset, u32 get_first) {
    memset(s, 0, sizeof *s);
    if (ram) memcpy(s->ram, ram, 2048);
    s->s = 0xFD;
    s->p = FI | FU;
    const u32 first = get_first & 1u;
    s->cyc = 7u + first;
    s->vbl = 241u * LINE + 1u - LEAD - dot_offset % 3u + 3u * first;
    s->tick = 1023u;
    s->period = RT_RATE[0];
    s->length = 1;
    s->begin = s->next = 0xC000u;
    s->bits = 8;
    s->known = 1;
    s->seam = 255;
    s->request = RT_NEVER;
#if RT_SOUND
    s->beat = -1;
    s->frame_irq = s->dmc_irq = RT_NEVER;
#endif
    if (RT_MAPPER == 1) s->b[2] = 12;
    if (RT_MAPPER == 4) s->b[2] = 0x80;
#if RT_MMC3
    s->count.irq = RT_NEVER;
    s->count.slots = 0xFF;
    s->count.watched = TOP;
#endif
    rt_context(c, rom, s, 0, 0);
    s->pc = (u16)(rt_read(c, 0xFFFCu, 0) | rt_read(c, 0xFFFDu, 0) << 8);
    rt_begin(c);
    return rt_go(c);
}
#endif
#endif
#endif /* RT_ELSEWHERE */
#endif
