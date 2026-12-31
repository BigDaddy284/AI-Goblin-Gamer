/*
 * swarm.cl: many ways at once through a game that was converted, on a graphics card (T-843). Ours; the
 * machine it plays on is that of the files in ratnes/. swarm.py puts before this what the game needs
 * (spec.h, its converted program) and asks the questions.
 *
 * What a way is worth is worked out as player/practice_env.py and player/search.py do it, as far as the
 * console's memory tells: there is no picture here. So what is found is played again there, and judged.
 */
#include "machine.h"

typedef struct { /* one value of the game's value map, or an end rule of it */
    i32 role, at, size, letter, big, op, reference;
} Value;
enum { IS_PROGRESS = 1, IS_SCORE = 2, IS_LEVEL = 4, IS_HEALTH = 8, IS_LIVES = 16 };
enum { VALUES = 16, NICHES = 6 };

typedef struct {
    i32 pads, hold, values, full;   /* full: the player's health at first; 0: not known */
    i32 count_at[2], count_sign[2]; /* the bytes that the ground is counted by; -1: not known */
    i32 foe_at, foe_full;           /* the health of who bars the way, and what it is at first; -1: not known */
    i32 niches, niche_at[NICHES], niche_less[NICHES];
    i32 furthest_step, place_ground, place_sure, settled;
    float care, place_worth, health_worth, foe_worth, level, points_most, stretch, next_foe;
    Value value[VALUES];
} Ask;

typedef struct { /* what practice knows of a way: _Ground, _CountOff, _Foe and the pay */
    i32 place[2], far[2], front[2], placed[2];
    float share;
    i32 passed, sure, lasted, between, steady;
    float paid, hurt, health;
    i32 off_n, off_bits, off_paused;
    float off_lost, off_let;
    i32 foe_place, foe_whole, foe_left, foe_value, foe_held;
    float foe_taken, foe_at, progress, points_paid, ground_paid;
    i32 rules; /* bit for bit: the end rules that were not true as the try began */
    i32 seen; /* the places to come were seen before, as far as is known: they count as none, and pay no more */
} Way;

typedef struct { u32 key[2]; float careful, plain; u32 niche; i32 alive; } Child; /* alive: 0, or 1 and the places got to */

FN i32 value_in(__global const Value *v, const RtState *s) {
    i32 n = 0;
    for (i32 i = 0; i < v->size; i++) {
        const u32 b = s->ram[(v->at + (v->big ? i : v->size - 1 - i)) & 0x7FF];
        if (v->letter == 'd') n = n * 100 + (i32)((b >> 4) * 10u + (b & 15u));
        else if (v->letter == 'n') n = n * 10 + (i32)(b & 15u);
        else if (v->letter == 'i' && !i) n = (i32)(b ^ 0x80u) - 0x80;
        else n = (i32)((u32)n << 8 | b);
    }
    return n;
}
FN i32 rule_true(__global const Value *v, i32 n) {
    switch (v->op) {
    case 1: return n == 0;
    case 2: return n != 0;
    case 3: return n > 0;
    case 4: return n < 0;
    case 5: return n == v->reference;
    default: return 0;
    }
}
FN i32 size_of(i32 n) { return n < 0 ? -n : n; }
FN float behind(const Way *w) { /* _Ground.behind */
    i32 back = 0;
    for (u32 k = 0; k < 2u; k++) if (w->placed[k]) {
        const i32 a = size_of(w->front[k] - w->place[k]), b = w->far[k] - size_of(w->place[k]);
        back += a < b ? a : b;
    }
    return w->share * (float)back / 8.0f;
}
FN float worth(__global const Ask *ask, const Way *w, float care) {
    return ask->place_worth * care * (float)w->sure + w->paid - behind(w) + ask->foe_worth * w->foe_taken - ask->health_worth * care * w->hurt;
}
FN void off_again(Way *w) { w->off_n = w->off_bits = w->off_paused = 0; w->off_lost = w->off_let = 0.0f; }
/* _CountOff.seen: health that is counted off for points is no hit. */
FN void health_seen(Way *w, float now, i32 points) {
    const float lost = w->health - now, before = w->health;
    w->health = now;
    if (lost <= 0.0f) {
        if (lost < 0.0f || before <= 0.0f) off_again(w);
        else if (w->off_paused) { w->hurt += w->off_let; off_again(w); }
        else w->off_paused = 1;
        return;
    }
    w->off_bits = (w->off_bits << 1 | points) & 15;
    if (w->off_n < 4) w->off_n++;
    w->off_paused = 0;
    if (w->off_n == 4 && popcount((u32)w->off_bits) >= 3u) {
        w->hurt -= w->off_lost;
        w->off_let += w->off_lost + lost;
        w->off_lost = 0.0f;
    } else { w->hurt += lost; w->off_lost += lost; }
    if (w->hurt < 0.0f) w->hurt = 0.0f;
}
/* _Foe.seen */
FN void foe_seen(__global const Ask *ask, Way *w, const RtState *s) {
    const i32 b = s->ram[ask->foe_at & 0x7FF], top = ask->foe_full > 255 - ask->foe_full ? ask->foe_full : 255 - ask->foe_full, v = b <= top ? b : 0;
    if (w->foe_place != w->sure) {
        w->foe_place = w->sure;
        w->foe_taken = 0.0f;
        w->foe_whole = w->foe_left = w->foe_value = w->foe_held = 0;
        w->foe_at = -1e9f;
    }
    w->foe_held = v == w->foe_value ? w->foe_held + 1 : 1;
    w->foe_value = v;
    const i32 whole = v == ask->foe_full || (w->foe_held >= 15 && v * 4 >= ask->foe_full);
    if (v > w->foe_left && whole && (w->foe_left == 0 || w->foe_left == w->foe_whole) && w->progress >= w->foe_at + ask->next_foe) {
        w->foe_whole = w->foe_left = v;
        return;
    }
    if (v >= w->foe_left) return;
    w->foe_taken += (float)(w->foe_left - v) / (float)ask->foe_full;
    if (!v) w->foe_at = w->progress;
    w->foe_left = v;
}

/* Hold a move on for as long as a move is held, and see what came of it. 0: the go is over, or the machine does not
 * know how the game goes on. */
FN i32 play(__global const RtRom *rom, __global const Ask *ask, RtState *s, Way *w, u32 buttons) {
    Ctx c;
    i32 was[VALUES], count_was[2] = {0, 0};
    c.nmi_at = RT_NEVER; c.lines = 0; c.gone = 0; c.on = 0; c.vf = 0; c.hit_dot = 0;
    for (i32 i = 0; i < ask->values; i++) was[i] = value_in(&ask->value[i], s);
    for (u32 k = 0; k < 2u; k++) if (ask->count_at[k] >= 0) count_was[k] = s->ram[ask->count_at[k] & 0x7FF];
    for (i32 f = 0; f < ask->hold; f++) {
        rt_context(&c, rom, s, buttons, 0u);
        if (rt_frame(&c)) return 0;
    }
    float points = 0.0f, reward = 0.0f, health = w->health;
    i32 lost = 0, counted_ground = ask->count_at[0] >= 0 || ask->count_at[1] >= 0;
    for (i32 i = 0; i < ask->values; i++) {
        __global const Value *v = &ask->value[i];
        const i32 now = value_in(v, s);
        i32 more = now - was[i];
        if (v->role & IS_SCORE && more > 0) { const float p = 0.2f * log1p((float)more); points += p < 1.0f ? p : 1.0f; }
        if (v->role & IS_LEVEL && more > 0 && more < 4) {
            reward += ask->level;
            if (!counted_ground && !w->seen) w->sure = ++w->passed;
        }
        if (v->role & IS_LIVES && more < 0) lost = 1;
        if (v->role & IS_HEALTH && ask->full > 0 && now <= ask->full) health = (float)(now > 0 ? now : 0) / (float)ask->full;
        if (v->role & IS_PROGRESS) {
            if (v->size == 1) more = ((more + 128) & 255) - 128;
            if (size_of(more) <= ask->furthest_step) { reward += (float)more / 8.0f; w->progress += (float)more; }
        }
        if ((w->rules >> i & 1) && rule_true(v, now)) lost = 1;
    }
    if (lost) return 0;
    if (fabs(health - w->health) < 1e-5f) health = w->health; /* a card need not divide twice alike */
    health_seen(w, health, points > 0.0f);
    if (counted_ground) {
        if (!(s->mask & 0x18u)) { w->between = 1; w->steady = 0; } /* no picture: another place is being put up */
        else if (w->between) {
            if (++w->steady > ask->settled) {
                w->between = w->lasted = 0;
                if (!w->seen) { w->share = 1.0f; w->passed++; }
                for (u32 k = 0; k < 2u; k++) { w->place[k] = w->far[k] = w->front[k] = 0; w->placed[k] = ask->count_at[k] >= 0; }
            }
        } else {
            i32 fresh = 0;
            for (u32 k = 0; k < 2u; k++) if (w->placed[k] && ask->count_at[k] >= 0) {
                const i32 by = ask->count_sign[k] * (((s->ram[ask->count_at[k] & 0x7FF] - count_was[k] + 128) & 255) - 128);
                if (size_of(by) > ask->furthest_step) continue;
                w->place[k] += by;
                const i32 g = size_of(w->place[k]) - w->far[k];
                if (g > 0) { w->far[k] += g; fresh += g; }
            }
            if (fresh) { w->front[0] = w->place[0]; w->front[1] = w->place[1]; }
            w->progress += (float)fresh * w->share;
            reward += (float)fresh * w->share / 8.0f;
        }
    }
    w->lasted++;
    if (!counted_ground || w->lasted >= ask->place_sure || w->far[0] >= ask->place_ground || w->far[1] >= ask->place_ground) w->sure = w->passed;
    if (ask->foe_at >= 0) foe_seen(ask, w, s);
    /* where there is ground to gain, points pay only so much until more of it is gained */
    float counted = points;
    if (counted_ground || ask->stretch > 0.0f) {
        const float left = ask->points_most - w->points_paid;
        if (counted > left) counted = left > 0.0f ? left : 0.0f;
        if (reward > 0.0f) w->ground_paid += reward;
        w->points_paid += counted;
        if (w->ground_paid >= ask->stretch) w->points_paid = w->ground_paid = 0.0f;
    }
    w->paid += reward + counted;
    return 1;
}

FN u32 mixed_in(u32 h, u32 v) { h = (h ^ v) * 0x9E3779B1u; return h ^ h >> 15; }
FN void judged(__global const Ask *ask, const RtState *s, const Way *w, __global Child *out) {
    u32 a = 0x811C9DC5u ^ (u32)w->sure, b = 0x01000193u, kind = mixed_in(1u, (u32)w->passed);
    for (u32 i = 0; i < 2048u; i += 4u) {
        if (i >= 0x100u && i < 0x200u) continue; /* the stack keeps old bytes that say nothing */
        const u32 v = s->ram[i] | (u32)s->ram[i + 1u] << 8 | (u32)s->ram[i + 2u] << 16 | (u32)s->ram[i + 3u] << 24;
        a = mixed_in(a, v);
        b = (b ^ v) * 0x85EBCA6Bu;
        b ^= b >> 13;
    }
    kind = mixed_in(kind, (u32)(w->hurt * 24.0f));
    kind = mixed_in(kind, (u32)(w->foe_taken * 48.0f));
    for (u32 k = 0; k < 2u; k++) if (w->placed[k]) kind = mixed_in(kind, (u32)(w->place[k] >> 4));
    for (i32 i = 0; i < ask->niches; i++) kind = mixed_in(kind, s->ram[ask->niche_at[i] & 0x7FF] >> ask->niche_less[i]);
    out->key[0] = a;
    out->key[1] = b;
    out->niche = kind;
    out->careful = worth(ask, w, ask->care);
    out->plain = worth(ask, w, 1.0f);
}

/* How long the things are that go to and fro. */
__kernel void sizes(__global u32 *out) {
    out[0] = sizeof(RtState);
    out[1] = sizeof(Way);
    out[2] = sizeof(Ask);
    out[3] = sizeof(Child);
}
#ifndef RT_COVER
/* Every move from every way held. The lanes past `all` are there to fill up a group. */
__kernel void expand(__global const RtRom *rom, __global const Ask *ask, __global const uchar *pads, __global const RtState *held, __global const Way *ways, __global Child *out, u32 all) {
    const size_t i = get_global_id(0);
    if (i >= all) return;
    const u32 n = (u32)ask->pads, from = (u32)i / n;
    RtState s = held[from];
    Way w = ways[from];
    out[i].alive = play(rom, ask, &s, &w, pads[(u32)i % n]);
    if (out[i].alive) {
        out[i].alive = 1 + w.sure;
        judged(ask, &s, &w, &out[i]);
    }
}
/* The ones that were chosen are played again, for all there is of them. */
__kernel void follow(__global const RtRom *rom, __global const Ask *ask, __global const uchar *pads, __global const RtState *held, __global const Way *ways, __global const u32 *chosen, __global RtState *next,
                     __global Way *next_ways, u32 all) {
    const size_t i = get_global_id(0);
    if (i >= all) return;
    const u32 n = (u32)ask->pads, from = chosen[i] / n;
    RtState s = held[from];
    Way w = ways[from];
    play(rom, ask, &s, &w, pads[chosen[i] % n]);
    next[i] = s;
    next_ways[i] = w;
}
/* Play `count` of the `frames` frames that each moment has pads for, from frame `from` on, and tell the memory after each
 * of them. The moments go on in place, so that a long way can be played in pieces that are over soon. At a frame that the
 * machine does not know how to play a lane ends. */
__kernel void show(__global const RtRom *rom, __global RtState *held, __global const uchar *pads, u32 frames, u32 from, u32 count, __global u32 *played, __global uchar *seen, u32 all) {
    const size_t i = get_global_id(0);
    if (i >= all || played[3 * i + 1]) return;
    RtState s = held[i];
    Ctx c;
    c.nmi_at = RT_NEVER; c.lines = 0; c.gone = 0; c.on = 0; c.vf = 0; c.hit_dot = 0;
    for (u32 f = 0; f < count; f++) {
        rt_context(&c, rom, &s, pads[i * frames + from + f], 0u);
        if (rt_frame(&c)) { played[3 * i + 1] = c.err; played[3 * i + 2] = c.err_at; break; }
        played[3 * i]++;
        for (u32 k = 0; k < 2048u; k++) seen[(i * count + f) * 2048u + k] = s.ram[k];
    }
    held[i] = s;
}
#else
/* One frame for each lane, and which places of the program it ran. */
__kernel void walk(__global const RtRom *rom, __global RtState *held, __global const uchar *pads, __global u32 *path, __global u32 *path_n) {
    const size_t i = get_global_id(0);
    RtState s = held[i];
    Ctx c;
    c.nmi_at = RT_NEVER; c.lines = 0; c.gone = 0; c.on = 0; c.vf = 0; c.hit_dot = 0;
    c.path = path + i * RT_PATH;
    c.path_n = 0;
    rt_context(&c, rom, &s, pads[i], 0u);
    const u32 wrong = rt_frame(&c);
    path_n[i] = wrong ? 0u : c.path_n;
    if (!wrong) held[i] = s;
}
#endif
