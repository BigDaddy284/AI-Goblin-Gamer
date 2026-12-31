/*
 * plain.h: the program alone, without clock, picture and sound: machine.h with RT_PLAIN. For searches in
 * games that do their work once a frame and then wait for the next.
 *
 * A step begins with the NMI and ends where the program waits: in a loop that only looks at memory. What it
 * does in between is what the whole machine does as long as the frame's work fits into the frame; if it
 * takes longer the step ends with RT_LONG and the search drops it. Reads of $2002 give the vertical blank
 * flag once and sprite 0's in turns, so every loop that waits for one of them goes on at once. The time of
 * that hit is a guess from the sprite's height; it only matters for RT_LONG. Writes to picture and sound
 * are left out. Reading them back, or a number that a waiting loop stirs, ends the step with RT_UNMODELLED.
 * The interrupts of an MMC3 come when the program waits, one after another, as many as fit into the picture's
 * lines.
 *
 * A question can also bring a step of its own (RT_OWN, `lift = FILE.h`): a function
 *   FN u32 lift_step(Ctx *c)
 * that changes c->s->ram and c->s->wram as a frame of the game does with the inputs c->pad[0] and c->pad[1],
 * and returns RT_OK or an error. It may run single routines of the game with rt_call. It has to be C and
 * OpenCL C 1.2 at once: u8, u16, u32, i32, FN and TABLE are there.
 *
 * So this is a lift, and an untrusted one: route.py compares it with the whole machine before each search,
 * and what is found counts when the whole machine has played it.
 */
#ifndef ROUTE_PLAIN_H
#define ROUTE_PLAIN_H

#define FRAME_CYCLES 29780u
#ifndef RT_OWN
#define RT_OWN 0
#endif
#ifdef RT_SLICE
#define PUSHES(c) slice_pushed(c) /* an interrupt puts three bytes on the stack */
#else
#define PUSHES(c) (void)0
#endif
#define RT_BACK 0x5FFFu /* an address without memory: where a routine called by rt_call returns to */

FN u32 rt_read(Ctx *c, u32 a, u32 cyc);
FN u32 rt_run(Ctx *c, RtState *s);

/* What the rest of machine.h asks of the clock, the picture and the sample channel. */
FN void draw(Ctx *c, u32 m) { (void)c; (void)m; }
FN void plan(Ctx *c) { c->cut = c->see = FRAME_CYCLES; }
FN u32 quiet_until(const Ctx *c) { return c->cut; }
FN u32 dmc_next(const RtState *s) { (void)s; return RT_NEVER; }
FN u32 sprite_dma(RtState *s, u32 at) { (void)s; return 513u + (at & 1u); }
FN u32 due(Ctx *c, u32 cyc, u32 early) { (void)c; (void)cyc; (void)early; return 1; }

FN u32 read_status(Ctx *c, u32 cyc) {
    RtState *s = c->s;
    const u32 v = (u32)s->flag << 7 | (u32)s->turn << 6;
    (void)cyc;
    s->flag = 0;
    s->turn ^= 1u;
    return v;
}
/* The cycle in which sprite 0 is hit, from the NMI on: 21 lines to the picture, and a sprite is a line late. */
FN u32 hit_near(const RtState *s) { return (22u + s->high) * 341u / 3u; }
FN u32 read_data(Ctx *c, u32 cyc) { (void)c; (void)cyc; return 0; }

FN void write_board(Ctx *c, u32 a, u32 v, u32 cyc, u32 again);
FN u32 rt_wram_open(Ctx *c);
SLOW void write_io(Ctx *c, u32 a, u32 v, u32 cyc) {
    RtState *s = c->s;
    if (a >= 0x8000u) write_board(c, a, v, cyc, 0);
    else if (a < 0x4000u) {
        if ((a & 7u) == 1u) s->mask = (u8)v;
        if (a & 7u) return;
        if (cyc > 2273u) s->flag = 0; /* added here: the vertical blank is over */
        /* An NMI in the middle of the frame. A program that slice.h has changed may have lost the read that clears the flag. */
        if (!RT_SLICED && s->flag && (v & ~(u32)s->ctrl & 0x80u)) rt_fail(c, RT_UNMODELLED, a);
        s->ctrl = (u8)v;
    } else if (a == 0x4014u) { s->oam = 1; s->high = s->ram[(v & 7u) * 256u]; }
    else if (a == 0x4016u) {
        if ((v | s->strobe) & 1u) { s->shift[0] = c->pad[0]; s->shift[1] = c->pad[1]; }
        if (c->fork == 1u && s->strobe && !(v & 1u)) c->fork = 2;
        s->strobe = v & 1u;
    } else if (a == 0x4017u) s->quiet = v >> 6 & 1u;
#if RT_WRAM
    else if (a >= 0x6000u && rt_wram_open(c)) { WIDE_WRAM(a); RT_WRAM_AT(s, a) = (u8)v; }
#endif
    else if (RT_WRAM_LEFT_OUT && a >= 0x6000u) rt_fail(c, RT_UNMODELLED, a);
}

FN void rt_begin(Ctx *c) {
    RtState *s = c->s;
    rt_banks(c);
    plan(c);
    s->cyc = 0;
    s->flag = 1;
    s->turn = s->nmi = 0;
    if (!(s->ctrl & 0x80u)) return;
    PUSHES(c);
    SET(0x100u | s->s); SET(0x100u | (u8)(s->s - 1u)); SET(0x100u | (u8)(s->s - 2u));
    s->ram[0x100u | s->s--] = (u8)(s->pc >> 8);
    s->ram[0x100u | s->s--] = (u8)s->pc;
    s->ram[0x100u | s->s--] = (u8)((s->p & ~(u32)FB) | FU);
    s->p |= FI;
    s->pc = (u16)(rt_read(c, 0xFFFAu, 0) | rt_read(c, 0xFFFBu, 0) << 8);
    s->cyc = 7;
}

#if RT_MAPPER == 4
/* The board's counter: b[3] what it starts from, b[4] 1 while it may interrupt, b[5] 1 if it is to start again, b[6]
 * where it stands. It counts line -1 and the 240 of the picture, if tiles and sprites have different tables; sprites of
 * 16 rows are taken to have the upper one. */
SLOW void rt_lines(Ctx *c) {
    RtState *s = c->s;
    const u32 back = s->ctrl >> 4 & 1u, front = (s->ctrl >> 3 & 1u) | (s->ctrl >> 5 & 1u);
    if (!(s->mask & 0x18u) || back == front) return;
    for (u32 left = 241; left; ) {
        const u32 n = s->b[5] || !s->b[6] ? s->b[3] + 1u : s->b[6];
        if (n > left) { s->b[6] = (u8)(n - left); s->b[5] = 0; return; }
        left -= n;
        s->b[5] = s->b[6] = 0;
        if (!s->b[4] || (s->p & FI)) continue;
        PUSHES(c);
        SET(0x100u | s->s); SET(0x100u | (u8)(s->s - 1u)); SET(0x100u | (u8)(s->s - 2u));
        s->ram[0x100u | s->s--] = (u8)(s->pc >> 8);
        s->ram[0x100u | s->s--] = (u8)s->pc;
        s->ram[0x100u | s->s--] = (u8)((s->p & ~(u32)FB) | FU);
        s->p |= FI;
        s->pc = (u16)(rt_read(c, 0xFFFEu, 0) | rt_read(c, 0xFFFFu, 0) << 8);
        s->cyc += 7u;
        rt_run(c, s);
        if (c->err || c->fork == 3u) return;
    }
}
#endif

FN u32 rt_go_on(Ctx *c, RtState *s) {
    const u32 long_ = rt_run(c, s) == 1u;
    if (c->err) return c->err;
#if RT_MAPPER == 4
    if (c->fork != 3u && !long_) rt_lines(c);
    if (c->err) return c->err;
#endif
    if (c->fork == 3u) { c->fork = 0; return RT_FORKED; }
    s->cyc = 0;
    s->flag = s->turn = 0;
    s->nmi = s->ctrl >> 7; /* so that both machines have the same keys */
    return RT_OK;
}

#if RT_OWN
/* Runs a routine of the game until it returns. The registers are those in c->s, before and after. */
FN u32 rt_call(Ctx *c, u32 routine) {
    RtState *s = c->s;
    const u32 back = (RT_BACK - 1u) & 0xFFFFu, pc = s->pc;
    s->ram[0x100u | s->s--] = (u8)(back >> 8);
    s->ram[0x100u | s->s--] = (u8)back;
    s->pc = (u16)routine;
    rt_run(c, s);
    s->pc = (u16)pc;
    s->cyc = 0;
    return c->err;
}
#include "own.h"
#endif

#ifndef __OPENCL_VERSION__
/* From the bytes that the whole machine hands over: rt_hand_out. 0 if they are not for this game. */
FN int rt_hand_in(RtState *s, const u8 *from, size_t n) {
    if (n != RT_HAND) return 0;
    const u8 *r = from + 2048 + RT_WRAM;
    memset(s, 0, sizeof *s);
    memcpy(s->ram, from, 2048);
#if RT_WRAM
    memcpy(s->wram, from + 2048, RT_WRAM);
#endif
    s->pc = (u16)(r[0] | r[1] << 8);
    s->a = r[2]; s->x = r[3]; s->y = r[4]; s->s = r[5]; s->p = r[6]; s->ctrl = r[7]; s->mask = r[8];
    s->strobe = r[9]; s->shift[0] = r[10]; s->shift[1] = r[11]; s->quiet = r[12];
    memcpy(s->b, r + 13, RT_BOARD);
    s->nmi = s->ctrl >> 7;
    return 1;
}
#endif
#endif
