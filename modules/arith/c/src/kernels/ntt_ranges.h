// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
/* ntt_ranges.h -- which corrections each stage of a transform makes, from the prime.
 *
 * A lane's value is known to be in [lo, hi) * q. It may be multiplied while it is below the Shoup
 * radix B (2^52 or 2^32), so M = floor(B / q) says how long it can go uncorrected. The schedules
 * are computed once, with the plan, which also holds 1/n for the inverse's last stage.
 *
 * The plan's public struct does not change: ntt_new_plan_at_shift allocates this one around it. */
#ifndef NTT_RANGES_H
#define NTT_RANGES_H
#include <alloc.h>
#include <arith.h>
#include <inttypes.h>
#include <string.h>

#include "arith_internal.h"

#define NTT_MAX_STAGES 40
#define NTT_INLINE static inline __attribute__((always_inline))

/* NTT_PREFETCH_ROW(p): p is a vector of the row a transform starts from, about to be read by its
   first pass; nothing is prefetched. NTT_ROW_FIRST_PASS: whether transforms in place take that
   first pass too. */
#define NTT_PREFETCH_ROW(p) ((void)0)
#define NTT_ROW_FIRST_PASS 0

#if VFHE_HAVE_AVX512IFMA

/* A forward stage: what happens to X before the butterfly. */
enum
{
    FWD_PLAIN = 0,  /* nothing */
    FWD_REDUCE = 1, /* 52-bit: X mod q in [c, c+2)q.  32-bit: X <- min(X, X - h q) */
    FWD_OFFSET = 2, /* X + c q (stage 0 only) */
};

typedef struct
{
    uint8_t type[NTT_MAX_STAGES];
    uint64_t c[NTT_MAX_STAGES]; /* reduce: -c, the quotient's start; offset: c q */
} FwdRanges52;

/* 32-bit words. y2q: the stage adds 2q to X - T; without it the lanes live on stage 0's offset. */
typedef struct
{
    uint8_t type[NTT_MAX_STAGES], y2q[NTT_MAX_STAGES];
    uint32_t c[NTT_MAX_STAGES]; /* reduce: h q; offset: c q */
    uint32_t top;               /* the last stage's X is below top * q */
} FwdRanges32;

/* An inverse stage forms X - Y + kq, and brings X + Y down for the vectors a <= j < b of a group
   (in the in-register stages: for all of them, or none). */
typedef struct
{
    uint64_t kq[NTT_MAX_STAGES];
    uint64_t a[NTT_MAX_STAGES], b[NTT_MAX_STAGES];
    uint64_t pq; /* 32-bit words: what the conditional subtraction subtracts */
} InvRanges;

typedef struct
{
    struct _NTT_Plan plan; /* first: an NTT_Plan points here */
    uint64_t mu52;         /* floor(2^52 / q) */
    uint32_t mu32;         /* floor(2^32 / q) */
    uint64_t inv_n, inv_n_p, inv_nw, inv_nw_p;
    FwdRanges52 fwd52;
    FwdRanges32 fwd32;
    InvRanges inv52, inv32;
} NTT_PlanRanges;

NTT_INLINE const NTT_PlanRanges *plan_ranges(NTT_Plan plan) { return (const NTT_PlanRanges *)plan; }

static void fwd52_ranges(FwdRanges52 *r, uint64_t m, uint64_t q, int stages)
{
    uint64_t width = 1; /* the lanes' spread: canonical, then 2 after a reduction */
    for (int s = 0; s < stages; width = 2)
    {
        /* every stage moves both ends by one q, so k stages need an offset of k and room for 2k */
        uint64_t k = (m - width) / 2;
        if (k > (uint64_t)(stages - s))
            k = (uint64_t)(stages - s);
        r->type[s] = s == 0 ? FWD_OFFSET : FWD_REDUCE;
        r->c[s] = s == 0 ? k * q : 0 - k;
        for (uint64_t i = 1; i < k; i++)
            r->type[s + (int)i] = FWD_PLAIN;
        s += (int)k;
    }
}

static void fwd32_ranges(FwdRanges32 *r, uint64_t m, uint64_t q, int stages)
{
    const int last = stages - 1;
    const uint64_t need = 1 + 2 * (uint64_t)last;
    uint64_t hi = 1;
    if (need <= m)
    {
        /* No subtraction anywhere. With room to spare, k stages also leave out their +2q; the
           offset costs one addition at stage 0, so one such stage alone gains nothing. */
        uint64_t k = (m - need) / 2;
        if (k > (uint64_t)last)
            k = (uint64_t)last;
        if (k < 2)
            k = 0;
        for (int s = 0; s < last; s++)
        {
            r->type[s] = FWD_PLAIN;
            r->y2q[s] = !(k && (s == 0 || (uint64_t)s > (uint64_t)last - k));
        }
        if (k)
        {
            r->type[0] = FWD_OFFSET;
            r->c[0] = (uint32_t)(2 * k * q);
        }
        r->top = (uint32_t)(need + 2 * k);
        return;
    }
    for (int s = 0; s < last; s++, hi += 2)
    {
        r->type[s] = FWD_PLAIN;
        r->y2q[s] = 1;
        if (hi + 2 > m)
        {
            hi = (hi + 1) / 2;
            r->type[s] = FWD_REDUCE;
            r->c[s] = (uint32_t)(hi * q);
        }
    }
    r->top = (uint32_t)hi;
}

/* `tail` in-register stages; `reset`: a reduction leaves [0, 2q), else it subtracts p q once. */
static void inv_ranges(InvRanges *r, uint64_t m, uint64_t q, int stages, int tail, bool reset)
{
    const uint64_t limit = m / 2; /* the largest bound a stage accepts: X - Y + kq < 2 limit q */
    uint64_t p = 1, bound[NTT_MAX_STAGES + 1], b = 1;
    while (2 * p <= limit)
        p *= 2;
    r->pq = p * q;
    const uint64_t reduced = reset ? 2 : p;
    /* In a register every lane pattern is present, so the largest bound decides. */
    for (int s = 0; s < tail; s++)
    {
        const bool red = 2 * b > limit && s < stages - 1;
        r->kq[s] = b * q;
        r->a[s] = 0;
        r->b[s] = red;
        b = red ? reduced : 2 * b;
    }
    /* Afterwards vector j of a half group: class 0 is j = 0, class c is 2^(c-1) <= j < 2^c. */
    int classes = 1;
    bound[0] = b;
    for (int s = tail; s < stages; s++, classes++)
    {
        uint64_t k = 0;
        int first = -1, end = -1;
        for (int c = 0; c < classes; c++)
        {
            k = bound[c] > k ? bound[c] : k;
            if (2 * bound[c] > limit)
            {
                first = first < 0 ? c : first;
                end = c;
            }
        }
        r->kq[s] = k * q;
        r->a[s] = r->b[s] = 0;
        if (s < stages - 1 && end >= 0) /* the last stage multiplies X + Y: nothing to bring down */
        {
            r->a[s] = (1ULL << first) >> 1;
            r->b[s] = 1ULL << end;
        }
        for (int c = 0; c < classes; c++)
            bound[c] = r->b[s] && c >= first && c <= end ? reduced : 2 * bound[c];
        bound[classes] = 2;
    }
}

/* m >= 4 is the families' own limit on q. A plan forced past it gets the schedule of
   m = 4, and wrong words. */
static uint64_t ranges_headroom(uint64_t radix, uint64_t q)
{
    return radix / q < 4 ? 4 : radix / q;
}

static inline void ntt_ranges_init(NTT_Plan plan)
{
    NTT_PlanRanges *r = (NTT_PlanRanges *)plan;
    const uint64_t q = plan->mod->q;
    int stages = 0;
    while ((1ULL << stages) < plan->n)
        stages++;
    if (plan->shoup_shift == MOD_SHIFT_50)
    {
        const uint64_t m = ranges_headroom(1ULL << 52, q);
        r->mu52 = (1ULL << 52) / q;
        fwd52_ranges(&r->fwd52, m, q, stages);
        inv_ranges(&r->inv52, m, q, stages, 3, true);
        r->inv_n = inverse_mod(plan->n, q);
        r->inv_nw = (uint64_t)(((unsigned __int128)r->inv_n *
                                ((const uint64_t *)plan->ws_inv[stages - 1])[0]) %
                               q);
        r->inv_n_p = (uint64_t)(((unsigned __int128)r->inv_n << 52) / q);
        r->inv_nw_p = (uint64_t)(((unsigned __int128)r->inv_nw << 52) / q);
    }
    if (plan->ws_fwd32 != NULL)
    {
        const uint64_t m = ranges_headroom(1ULL << 32, q);
        r->mu32 = (uint32_t)((1ULL << 32) / q);
        fwd32_ranges(&r->fwd32, m, q, stages);
        inv_ranges(&r->inv32, m, q, stages, 4, false);
    }
}

#endif // VFHE_HAVE_AVX512IFMA
#endif
