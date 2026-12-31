/*
 * mmc3.h: the counter of an MMC3, part of machine.h. https://www.nesdev.org/wiki/MMC3#IRQ_Specifics
 *
 * The board counts how often address line 12 of the picture chip goes up after it was low while M2 fell three
 * times. In a line of the picture it is low for the first four dots of each eight, which hold one fall or two, and
 * then high if the pattern comes from the upper table. So of the eight sprites that a line fetches in dots 257 to
 * 320, and the first tile of the next line behind them, those count whose pattern is in the upper table while the
 * fetch before was not: with the tables as bits, m & ~(m << 1). Nothing else in a line does. Where rendering goes
 * on or off, and at both ends of the picture, the dots are followed one by one.
 *
 * Positions are dots of the picture from the start of line 0 on, as in draw_to; `fell` and the like are dots of the
 * console's clock. `ratnes` has the rules, with their sources: crates/cart/src/board/mmc3.rt, crates/ppu/src.
 */
#ifndef ROUTE_MMC3_H
#define ROUTE_MMC3_H

/* The dot at position 0. In an odd frame line -1 lacks its last dot, so what comes before that is one dot later. */
FN i32 first_dot(const RtState *s) { return (i32)s->vbl - 241 * (i32)LINE - 1; }
FN i32 dot_at(const RtState *s, const Counter *a, i32 at) { return first_dot(s) + at + (at < 0 ? (i32)a->skipped : 0); }
FN i32 place_of(const RtState *s, const Counter *a, i32 dot) { const i32 at = dot - first_dot(s); return at < 0 ? at - (i32)a->skipped : at; }
/* The falls of M2 before dot `dot` is done. */
FN i32 falls(i32 dot) { return (dot + 3000) / 3; }

FN void count_down(Counter *a, i32 dot) {
    const u8 again = a->reload;
    a->counter = again || !a->counter ? a->latch : (u8)(a->counter - 1u);
    a->reload = 0;
    a->held = again;
    if (!a->counter && a->on && !a->pending) { a->pending = 1; a->irq = cycle_of((u32)dot, 7u); }
}

FN void set_line(Counter *a, u32 high, i32 dot) {
    if (high == a->high) return;
    if (!high) a->fell = dot;
    else if (falls(dot) - falls(a->fell) >= 3) count_down(a, dot);
    a->high = (u8)high;
}

/* With sprites of 16 rows each tile number picks the table, and an empty place counts as tile 255. */
SLOW void find_rows(Ctx *c) {
    const RtState *s = c->s;
    u8 n[240];
    for (u32 i = 0; i < 240u; i++) { c->rows[i] = 0xFF; n[i] = 0; }
    c->mixed = 0;
    for (u32 i = 0; i < 64u; i++) {
        const u32 y = s->sprites[4u * i];
        if (y >= 240u) continue;
        for (u32 k = y; k < y + 16u && k < 240u; k++) {
            if (n[k] == 8u) continue;
            if (!(s->sprites[4u * i + 1u] & 1u)) { c->rows[k] &= (u8)~(1u << n[k]); c->mixed = 1; }
            n[k]++;
        }
    }
    c->rows_known = 1;
}

/* `n` whole lines from position `start` on, in each of which the counter is clocked in dot `dot`. */
FN void count_lines(const RtState *s, Counter *a, i32 start, u32 n, i32 dot, u32 ahead) {
    for (u32 i = 0; i < n && !(ahead && a->pending); ) {
        if (a->reload || !a->counter) { count_down(a, first_dot(s) + start + (i32)i * (i32)LINE + dot); i++; continue; }
        const u32 k = a->counter < n - i ? a->counter : n - i;
        a->counter = (u8)(a->counter - k);
        a->held = 0;
        i += k;
        if (!a->counter && a->on && !a->pending) {
            a->pending = 1;
            a->irq = cycle_of((u32)(first_dot(s) + start + (i32)(i - 1u) * (i32)LINE + dot), 7u);
        }
    }
}

/* The dots `p` to `end` of the line that starts at position `start`. */
FN void count_dots(const RtState *s, Counter *a, i32 start, i32 p, i32 end, u32 slots) {
    const u32 back = s->ctrl >> 4 & 1u;
    for (i32 q = p; q <= end; ) {
        u32 high = 0;
        i32 next = (i32)LINE;
        if (q == 0) { high = start == 0 && a->skipped ? 0u : back; next = 1; }
        else if (q <= 336) {
            const i32 tile = (q - 1) >> 3, in = (q - 1) & 7;
            const u32 table = tile >= 32 && tile < 40 ? slots >> (tile - 32) & 1u : back;
            high = in < 4 ? 0u : table;
            next = tile < 32 && !back ? 257 : q - in + (in < 4 && table ? 4 : 8);
        }
        set_line(a, high, dot_at(s, a, start + q));
        q = next;
    }
    if (p <= 256 && end >= 256) a->row ^= 1u;
    if (start < 0 && end >= 280 && p <= 304) a->row = s->t >> 12 & 1u;
}

/* Follows the counter up to position `to`; `ahead`: only until the interrupt comes. */
SLOW void count_to(Ctx *c, Counter *a, i32 to, u32 ahead) {
    const RtState *s = c->s;
    const u32 back = s->ctrl >> 4 & 1u, tall = s->ctrl >> 5 & 1u;
    i32 at = a->watched;
    if (to <= at) return;
    a->watched = to;
    if (!(s->mask & 0x18u)) return; /* the chip shows its address, which nobody has changed */
    if (at < -(i32)LINE) at = -(i32)LINE; /* the first dot of line -1 still shows it as well */
    if (tall && !c->rows_known) find_rows(c);
    while (at < to && at <= 240 * (i32)LINE && !(ahead && a->pending)) {
        const i32 line = (at + 1 + (i32)LINE) / (i32)LINE - 1, start = line * (i32)LINE, p = at + 1 - start;
        const i32 end = to - start < (i32)LINE ? to - start : (i32)LINE - 1;
        if (line == 240) { /* a last pattern, and then the chip's address, of which bit 12 is part of the scroll */
            if (p == 0) set_line(a, back, dot_at(s, a, start));
            if (p <= 1 && end >= 1) set_line(a, a->row, dot_at(s, a, start + 1));
            return;
        }
        u32 slots = s->ctrl & 8u ? 0xFFu : 0u;
        if (tall) {
            slots = line < 0 ? a->slots : c->mixed ? c->rows[line] : 0xFFu; /* line -1 has those of the last line */
            if (line == 239 && end >= 256) a->slots = (u8)slots;
            /* Rendering has gone on while this line's sprites were looked for. */
            if (line >= 0 && c->mixed && a->since > start && a->since < start + 257 && end >= 261 && !ahead) rt_fail(c, RT_UNMODELLED, 0x2001u);
        }
        if (p == 0 && end == (i32)LINE - 1 && (!back || (!a->high && first_dot(s) + start - a->fell == 4))) {
            const u32 m = back | slots << 1 | back << 9, rises = (m & ~(m << 1)) >> 1 & 0x1FFu;
            u32 n = 1;
            if (!tall || !c->mixed) {
                n = (u32)(to + 1 - start) / LINE;
                if (n > (u32)(240 - line)) n = (u32)(240 - line);
                if (tall && line + (i32)n == 240) a->slots = 0xFF;
            }
            if (!back) set_line(a, 0, dot_at(s, a, start));
            if (rises) {
                if (rises & (rises - 1u)) { for (u32 k = 0; k < 9u && !(ahead && a->pending); k++) if (rises >> k & 1u) count_down(a, dot_at(s, a, start + 261 + 8 * (i32)k)); }
                else { i32 k = 0; while (!(rises >> k & 1u)) k++; count_lines(s, a, start, n, 261 + 8 * k, ahead); }
            }
            const i32 last = start + (i32)(n - 1u) * (i32)LINE;
            if (back) a->fell = dot_at(s, a, last + 337);
            else if (slots) { i32 k = 7; while (!(slots >> k & 1u)) k--; a->fell = dot_at(s, a, last + 265 + 8 * k); }
            a->row ^= n & 1u;
            at = last + (i32)LINE - 1;
            continue;
        }
        count_dots(s, a, start, p, end, slots);
        at = start + end;
    }
}

/* Follows it through dot `dot`, before something changes that it depends on. */
FN void count_through(Ctx *c, i32 dot) {
    Counter *a = &c->s->count;
    if (c->s->frame) count_to(c, a, place_of(c->s, a, dot), 0);
    a->stale = 1;
}

/* The chip's address changes in dot `dot`. While it draws, the bus doesn't show that. */
FN void count_address(Ctx *c, i32 dot) {
    RtState *s = c->s;
    Counter *a = &s->count;
    count_through(c, dot);
    a->row = s->v >> 12 & 1u;
    const i32 at = place_of(s, a, dot);
    if (!(s->mask & 0x18u) || at < -(i32)LINE || at >= 240 * (i32)LINE) set_line(a, a->row, dot);
}

/* When will the interrupt come, if nothing changes before? */
SLOW void count_ahead(Ctx *c) {
    Counter *a = &c->s->count;
    a->stale = 0;
    if (a->pending) return;
    a->irq = RT_NEVER;
    if (!a->on || !c->s->frame) return;
    Counter b = *a;
    count_to(c, &b, 241 * (i32)LINE, 1);
    if (b.pending) a->irq = b.irq;
}

/* A write to $C000 to $FFFF. The board takes the byte 7 clocks into the cycle. */
FN void write_counter(Ctx *c, u32 a, u32 v, u32 cyc) {
    Counter *k = &c->s->count;
    count_through(c, 3 * (i32)cyc);
    if (a < 0xE000u) {
        if (!(a & 1u)) k->latch = (u8)v;
        else { k->counter |= 0x80u; if (!k->held) k->reload = 1; }
    } else if (a & 1u) k->on = 1;
    else {
        k->on = 0;
        if (k->pending) let_go(c->s, &k->irq, cyc);
        k->pending = 0;
        k->irq = RT_NEVER;
    }
}

FN void count_rebase(Counter *a, u32 by) {
    a->fell = a->fell - 3 * (i32)by > -64 ? a->fell - 3 * (i32)by : -64;
    a->watched -= (i32)FRAME_DOTS;
    a->since = -(i32)FRAME_DOTS;
    a->skipped = 0;
    a->stale = 1;
    if (a->irq != RT_NEVER) a->irq = a->irq > by ? a->irq - by : 0u;
}
#endif
