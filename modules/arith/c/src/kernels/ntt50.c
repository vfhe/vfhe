// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
#include <alloc.h>
#include <arith.h>
#include <assert.h>
#include <inttypes.h>
#include <string.h>

#include "arith_internal.h"
#include "ntt_tables_by_length.h"
#include "ntt_ranges.h"
#include "ntt_tail.h"
#include "ntt_tables.h"
#include "ntt_products.h"

#define NTT_FUSED_TAIL

#if VFHE_HAVE_AVX512IFMA

/* The 52-bit transforms, working modulo 2^52.
 *
 * vpmadd52 reads the low 52 bits of a lane. Between two reductions a lane therefore needs no mask:
 * its low 52 bits are the value, whatever has been carried above them. The bounds are in
 * ntt_ranges.h. Everything here is inlined with constant stage types, so a stage has one loop with
 * no test in it. */

/* W Y mod q in [start, start + 2q), modulo 2^52, for any Y. A start of -q centres it for free. */
NTT_INLINE __m512i shoup52(__m512i start, __m512i W, __m512i Wp, __m512i Y, __m512i mq)
{
    const __m512i Q = _mm512_madd52hi_epu64(_mm512_setzero_si512(), Wp, Y);
    return _mm512_madd52lo_epu64(_mm512_madd52lo_epu64(start, W, Y), Q, mq);
}

/* X mod q in [c, c + 2q), modulo 2^52: Barrett's quotient, less c. `mc` is -c. */
NTT_INLINE __m512i barrett52(__m512i X, __m512i mc, __m512i mu, __m512i mq)
{
    return _mm512_madd52lo_epu64(X, _mm512_madd52hi_epu64(mc, X, mu), mq);
}

/* The canonical residue of a value known modulo 2^52 and in [0, 2q). */
NTT_INLINE __m512i canon52(__m512i r, __m512i q)
{
    r = _mm512_and_epi64(r, _mm512_set1_epi64((1LL << 52) - 1));
    return _mm512_min_epu64(r, _mm512_sub_epi64(r, q));
}

NTT_INLINE void fwd52_bfly(__m512i *X, __m512i *Y, __m512i W, __m512i Wp, const int type, __m512i c,
                           __m512i mu, __m512i mq)
{
    __m512i x = *X;
    if (type == FWD_REDUCE)
        x = barrett52(x, c, mu, mq);
    if (type == FWD_OFFSET)
        x = _mm512_add_epi64(x, c);
    const __m512i T = shoup52(mq, W, Wp, *Y, mq);
    *X = _mm512_add_epi64(x, T);
    *Y = _mm512_sub_epi64(x, T);
}

NTT_INLINE void inv52_bfly(__m512i *X, __m512i *Y, __m512i W, __m512i Wp, const int reduce,
                           __m512i kq, __m512i mu, __m512i mq)
{
    const __m512i zero = _mm512_setzero_si512();
    const __m512i D = _mm512_sub_epi64(_mm512_add_epi64(*X, kq), *Y);
    const __m512i S = _mm512_add_epi64(*X, *Y);
    *X = reduce ? barrett52(S, zero, mu, mq) : S;
    *Y = shoup52(zero, W, Wp, D, mq);
}

/* --- forward ----------------------------------------------------------- */

/* A broadcast stage: m groups of 2t vectors, one scalar twiddle each. */
NTT_INLINE void fwd52_level_of(__m512i *x, const uint64_t *w, const uint64_t *wp, size_t m,
                               size_t t, const int type, __m512i c, __m512i mu, __m512i mq)
{
    for (size_t i = 0; i < m; i++, x += 2 * t)
    {
        const __m512i W = _mm512_set1_epi64((long long)w[i]);
        const __m512i Wp = _mm512_set1_epi64((long long)wp[i]);
        for (size_t j = 0; j < t; j++)
            fwd52_bfly(&x[j], &x[j + t], W, Wp, type, c, mu, mq);
    }
}

static void fwd52_level(__m512i *x, NTT_Plan plan, size_t level, size_t first, size_t m, size_t t)
{
    const NTT_PlanRanges *r = plan_ranges(plan);
    const uint64_t *w = (const uint64_t *)plan->ws_fwd[level] + first;
    const uint64_t *wp = (const uint64_t *)plan->w_precon_fwd[level] + first;
    const __m512i mq = _mm512_set1_epi64(-(long long)plan->mod->q);
    const __m512i mu = _mm512_set1_epi64((long long)r->mu52);
    const __m512i c = _mm512_set1_epi64((long long)r->fwd52.c[level]);
    if (r->fwd52.type[level] == FWD_PLAIN)
        fwd52_level_of(x, w, wp, m, t, FWD_PLAIN, c, mu, mq);
    else if (r->fwd52.type[level] == FWD_REDUCE)
        fwd52_level_of(x, w, wp, m, t, FWD_REDUCE, c, mu, mq);
    else
        fwd52_level_of(x, w, wp, m, t, FWD_OFFSET, c, mu, mq);
}

/* The three in-register stages of a leaf. */
static void fwd52_tails(__m512i *x, NTT_Plan plan, size_t level, size_t first, size_t pairs);
static void inv52_tails(__m512i *x, NTT_Plan plan, size_t first, size_t pairs);

static void fwd52(__m512i *x, NTT_Plan plan, uint64_t sub_n, size_t level, size_t offset);

/* --- inverse ----------------------------------------------------------- */

static void inv52_level(__m512i *x, NTT_Plan plan, size_t level, size_t first, size_t m, size_t t)
{
    const NTT_PlanRanges *r = plan_ranges(plan);
    const uint64_t *w = (const uint64_t *)plan->ws_inv[level] + first;
    const uint64_t *wp = (const uint64_t *)plan->w_precon_inv[level] + first;
    const size_t a = r->inv52.a[level], b = r->inv52.b[level];
    const __m512i mq = _mm512_set1_epi64(-(long long)plan->mod->q);
    const __m512i mu = _mm512_set1_epi64((long long)r->mu52);
    const __m512i kq = _mm512_set1_epi64((long long)r->inv52.kq[level]);
    for (size_t i = 0; i < m; i++, x += 2 * t)
    {
        const __m512i W = _mm512_set1_epi64((long long)w[i]);
        const __m512i Wp = _mm512_set1_epi64((long long)wp[i]);
        size_t j = 0;
        for (; j < a; j++)
            inv52_bfly(&x[j], &x[j + t], W, Wp, 0, kq, mu, mq);
        for (; j < b; j++)
            inv52_bfly(&x[j], &x[j + t], W, Wp, 1, kq, mu, mq);
        for (; j < t; j++)
            inv52_bfly(&x[j], &x[j + t], W, Wp, 0, kq, mu, mq);
    }
}

/* The last stage, with 1/n in its twiddles. X + Y needs no reduction: it is multiplied. */
static void inv52_last(__m512i *x, NTT_Plan plan, size_t level, size_t t)
{
    const NTT_PlanRanges *r = plan_ranges(plan);
    const __m512i zero = _mm512_setzero_si512();
    const __m512i q = _mm512_set1_epi64((long long)plan->mod->q);
    const __m512i mq = _mm512_set1_epi64(-(long long)plan->mod->q);
    const __m512i kq = _mm512_set1_epi64((long long)r->inv52.kq[level]);
    const __m512i N = _mm512_set1_epi64((long long)r->inv_n);
    const __m512i Np = _mm512_set1_epi64((long long)r->inv_n_p);
    const __m512i NW = _mm512_set1_epi64((long long)r->inv_nw);
    const __m512i NWp = _mm512_set1_epi64((long long)r->inv_nw_p);
    for (size_t j = 0; j < t; j++)
    {
        const __m512i S = _mm512_add_epi64(x[j], x[j + t]);
        const __m512i D = _mm512_sub_epi64(_mm512_add_epi64(x[j], kq), x[j + t]);
        x[j] = canon52(shoup52(zero, N, Np, S, mq), q);
        x[j + t] = canon52(shoup52(zero, NW, NWp, D, mq), q);
    }
}

/* `level` is this block's last stage; `top`: the block is the whole transform. */
static void inv52(__m512i *x, NTT_Plan plan, uint64_t sub_n, size_t level, size_t offset, bool top);

#endif

#if VFHE_HAVE_AVX512IFMA

/* Stages t = 1, 2, 4. r2, r4: whether X + Y is reduced; after t = 1 it is below 2q already. */
NTT_INLINE void inv52_blocks(__m512i *x, const __m512i *tw, const int b0, const int nb,
                             const int r2, const int r4, const __m512i *kq, __m512i mu, __m512i mq,
                             __m512i even, __m512i odd)
{
    __m512i X[4], Y[4], W, P;
    EACH_BLOCK
    {
        const __m512i *g = t52_group(tw, (size_t)b);
        const int k = (b0 + b) % T52_BLOCKS;
        X[b] = _mm512_permutex2var_epi64(x[2 * b], even, x[2 * b + 1]);
        Y[b] = _mm512_permutex2var_epi64(x[2 * b], odd, x[2 * b + 1]);
        t52_t1(g, k, &W, &P);
        inv52_bfly(&X[b], &Y[b], W, P, 0, kq[0], mu, mq);
    }
    EACH_BLOCK
    {
        const __m512i *g = t52_group(tw, (size_t)b);
        const int k = (b0 + b) % T52_BLOCKS;
        swap_qword(&X[b], &Y[b]);
        t52_t2(g, k, &W, &P);
        inv52_bfly(&X[b], &Y[b], W, P, r2, kq[1], mu, mq);
    }
    EACH_BLOCK
    {
        const __m512i *g = t52_group(tw, (size_t)b);
        const int k = (b0 + b) % T52_BLOCKS;
        swap_quarter(&X[b], &Y[b]);
        t52_t4(g, k, &W, &P);
        inv52_bfly(&X[b], &Y[b], W, P, r4, kq[2], mu, mq);
        swap_half(&X[b], &Y[b]);
        x[2 * b] = X[b];
        x[2 * b + 1] = Y[b];
    }
}

static void inv52_tails(__m512i *x, NTT_Plan plan, size_t first, size_t pairs)
{
    const NTT_PlanRanges *r = plan_ranges(plan);
    const __m512i *tw = t52_group((const __m512i *)plan->ws_inv[0], first);
    __m512i kq[3];
    for (int s = 0; s < 3; s++)
    {
        kq[s] = _mm512_set1_epi64((long long)r->inv52.kq[s]);
    }
    const __m512i mq = _mm512_set1_epi64(-(long long)plan->mod->q);
    const __m512i mu = _mm512_set1_epi64((long long)r->mu52);
    const __m512i even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    size_t i = 0;
#define TAIL(a, b_)                                                                                \
    {                                                                                              \
        for (; i + NTT_TAIL_BLOCKS <= pairs; i += NTT_TAIL_BLOCKS)                                 \
            inv52_blocks(x + 2 * i, t52_group(tw, i), 0, NTT_TAIL_BLOCKS, a, b_, kq, mu, mq, even, \
                         odd);                                                                     \
        for (; i < pairs; i++)                                                                     \
            inv52_blocks(x + 2 * i, t52_group(tw, i), (int)(i % T52_BLOCKS), 1, a, b_, kq, mu, mq, \
                         even, odd);                                                               \
    }
    /* The bounds grow 2, 4, 8 from canonical inputs: t = 2 reduces only if t = 4 does. */
    if (r->inv52.b[1])
        TAIL(1, 1)
    else if (r->inv52.b[2])
        TAIL(0, 1)
    else
        TAIL(0, 0)
#undef TAIL
}
#endif

#if VFHE_HAVE_AVX512IFMA
/* Stages t = 4, 2, 1 of nb blocks, from the ranges the plan's schedule gives them to [0, q).
   r4, r2, r1: whether each stage reduces X first; c: its -c. tw: the twiddles' group of the first
   block, which is number b0 in it (nb > 1: 0). wide: the table has the lanes expanded. */
NTT_INLINE void fwd52_blocks(__m512i *x, const __m512i *tw, const int wide, const int b0,
                             const int nb, const int r4, const int r2, const int r1,
                             const __m512i *c, __m512i mu, __m512i mq, __m512i q, __m512i lo,
                             __m512i hi)
{
    const __m512i zero = _mm512_setzero_si512();
    __m512i X[4], Y[4], W, P;
    EACH_BLOCK
    {
        X[b] = x[2 * b];
        Y[b] = x[2 * b + 1];
        swap_half(&X[b], &Y[b]);
        t52_read(tw, wide, b0 + b, 4, &W, &P);
        fwd52_bfly(&X[b], &Y[b], W, P, r4, c[0], mu, mq);
    }
    EACH_BLOCK
    {
        swap_quarter(&X[b], &Y[b]);
        t52_read(tw, wide, b0 + b, 2, &W, &P);
        fwd52_bfly(&X[b], &Y[b], W, P, r2, c[1], mu, mq);
    }
    EACH_BLOCK
    {
        swap_qword(&X[b], &Y[b]);
        t52_read(tw, wide, b0 + b, 1, &W, &P);
        fwd52_bfly(&X[b], &Y[b], W, P, r1, c[2], mu, mq);
    }
    EACH_BLOCK
    {
        X[b] = canon52(barrett52(X[b], zero, mu, mq), q);
        Y[b] = canon52(barrett52(Y[b], zero, mu, mq), q);
        x[2 * b] = _mm512_permutex2var_epi64(X[b], lo, Y[b]);
        x[2 * b + 1] = _mm512_permutex2var_epi64(X[b], hi, Y[b]);
    }
}

static void fwd52_tails(__m512i *x, NTT_Plan plan, size_t level, size_t first, size_t pairs)
{
    const NTT_PlanRanges *r = plan_ranges(plan);
    const int wide = t52_wide(plan->n);
    const __m512i *tw = (const __m512i *)plan->ws_fwd[level];
    __m512i c[3];
    int pattern = 0;
    for (int s = 0; s < 3; s++)
    {
        c[s] = _mm512_set1_epi64((long long)r->fwd52.c[level + (size_t)s]);
        pattern = 2 * pattern + (r->fwd52.type[level + (size_t)s] == FWD_REDUCE);
    }
    const __m512i q = _mm512_set1_epi64((long long)plan->mod->q);
    const __m512i mq = _mm512_set1_epi64(-(long long)plan->mod->q);
    const __m512i mu = _mm512_set1_epi64((long long)r->mu52);
    const __m512i lo = _mm512_set_epi64(11, 3, 10, 2, 9, 1, 8, 0);
    const __m512i hi = _mm512_set_epi64(15, 7, 14, 6, 13, 5, 12, 4);
    size_t i = 0;
    /* `wide` first and once: a leaf is all of one kind. */
#define RUN(wide_, at_, b0_, nb_, a, b_, d)                                                        \
    fwd52_blocks(x + 2 * i, at_, wide_, b0_, nb_, a, b_, d, c, mu, mq, q, lo, hi)
#define TAIL(a, b_, d)                                                                             \
    case 4 * a + 2 * b_ + d:                                                                       \
        if (wide)                                                                                  \
        {                                                                                          \
            for (; i + NTT_TAIL_BLOCKS <= pairs; i += NTT_TAIL_BLOCKS)                             \
                RUN(1, tw + T52_WIDE_LINES * (first + i), 0, NTT_TAIL_BLOCKS, a, b_, d);           \
            for (; i < pairs; i++)                                                                 \
                RUN(1, tw + T52_WIDE_LINES * (first + i), 0, 1, a, b_, d);                         \
        }                                                                                          \
        for (; i + NTT_TAIL_BLOCKS <= pairs; i += NTT_TAIL_BLOCKS)                                 \
            RUN(0, t52_group(tw, first + i), 0, NTT_TAIL_BLOCKS, a, b_, d);                        \
        for (; i < pairs; i++)                                                                     \
            RUN(0, t52_group(tw, first + i), (int)(i % T52_BLOCKS), 1, a, b_, d);                  \
        break;
    switch (pattern)
    {
        TAIL(0, 0, 0) /* a reduction every fourth stage or less */
        TAIL(0, 0, 1)
        TAIL(0, 1, 0)
        TAIL(1, 0, 0)
        TAIL(1, 0, 1)
        TAIL(1, 1, 1) /* 50 bits */
        TAIL(0, 1, 1) /* fwd52_ranges makes neither of these two */
        TAIL(1, 1, 0)
    }
#undef RUN
#undef TAIL
}
#endif

#if VFHE_HAVE_AVX512IFMA
/* Two stages a pass. A group is 4h vectors; x0..x3 are h apart. The butterflies are those of
 * the single stages, with the types and reductions the plan's schedule gives each. */

/* --- forward: stage `level`, then level + 1 ------------------------------ */

NTT_INLINE void fwd52_pass_of(__m512i *x, const uint64_t *w, const uint64_t *wp, const uint64_t *v,
                              const uint64_t *vp, size_t m, size_t h, const int type1,
                              const int type2, __m512i c1, __m512i c2, __m512i mu, __m512i mq)
{
    for (size_t g = 0; g < m; g++, x += 4 * h)
    {
        const __m512i W = _mm512_set1_epi64((long long)w[g]),
                      Wp = _mm512_set1_epi64((long long)wp[g]);
        const __m512i V0 = _mm512_set1_epi64((long long)v[2 * g]);
        const __m512i V0p = _mm512_set1_epi64((long long)vp[2 * g]);
        const __m512i V1 = _mm512_set1_epi64((long long)v[2 * g + 1]);
        const __m512i V1p = _mm512_set1_epi64((long long)vp[2 * g + 1]);
        for (size_t j = 0; j < h; j++)
        {
            __m512i x0 = x[j], x1 = x[j + h], x2 = x[j + 2 * h], x3 = x[j + 3 * h];
            fwd52_bfly(&x0, &x2, W, Wp, type1, c1, mu, mq);
            fwd52_bfly(&x1, &x3, W, Wp, type1, c1, mu, mq);
            fwd52_bfly(&x0, &x1, V0, V0p, type2, c2, mu, mq);
            fwd52_bfly(&x2, &x3, V1, V1p, type2, c2, mu, mq);
            x[j] = x0;
            x[j + h] = x1;
            x[j + 2 * h] = x2;
            x[j + 3 * h] = x3;
        }
    }
}

static void fwd52_pass(__m512i *x, NTT_Plan plan, size_t level, size_t first, size_t m, size_t h)
{
    const NTT_PlanRanges *r = plan_ranges(plan);
    const uint64_t *w = (const uint64_t *)plan->ws_fwd[level] + first;
    const uint64_t *wp = (const uint64_t *)plan->w_precon_fwd[level] + first;
    const uint64_t *v = (const uint64_t *)plan->ws_fwd[level + 1] + 2 * first;
    const uint64_t *vp = (const uint64_t *)plan->w_precon_fwd[level + 1] + 2 * first;
    const __m512i mq = _mm512_set1_epi64(-(long long)plan->mod->q);
    const __m512i mu = _mm512_set1_epi64((long long)r->mu52);
    const __m512i c1 = _mm512_set1_epi64((long long)r->fwd52.c[level]);
    const __m512i c2 = _mm512_set1_epi64((long long)r->fwd52.c[level + 1]);
    /* Only stage 0 has an offset, so the second stage never does. */
#define PASS(t1, t2)                                                                               \
    if (r->fwd52.type[level] == t1 && r->fwd52.type[level + 1] == t2)                              \
        fwd52_pass_of(x, w, wp, v, vp, m, h, t1, t2, c1, c2, mu, mq);
    PASS(FWD_PLAIN, FWD_PLAIN)
    PASS(FWD_PLAIN, FWD_REDUCE)
    PASS(FWD_REDUCE, FWD_PLAIN)
    PASS(FWD_REDUCE, FWD_REDUCE)
    PASS(FWD_OFFSET, FWD_PLAIN)
    PASS(FWD_OFFSET, FWD_REDUCE)
#undef PASS
}

static void fwd52(__m512i *x, NTT_Plan plan, uint64_t sub_n, size_t level, size_t offset)
{
    if (sub_n > NTT_LEAF_ELEMENTS)
    {
        const size_t h = sub_n >> 5;
        fwd52_pass(x, plan, level, offset, 1, h);
        for (size_t i = 0; i < 4; i++)
            fwd52(x + i * h, plan, sub_n / 4, level + 2, 4 * offset + i);
        return;
    }
    const size_t pairs = sub_n / 16;
    size_t m = 1;
    if (__builtin_ctzll(pairs) % 2 == 0) /* an odd number of stages: the first one alone */
    {
        fwd52_level(x, plan, level++, offset, 1, pairs);
        m = 2;
    }
    for (; m <= pairs; m *= 4, level += 2)
        fwd52_pass(x, plan, level, offset * m, m, pairs / (2 * m));
    fwd52_tails(x, plan, level, offset * pairs, pairs);
}

/* --- inverse: stage `level`, then level + 1 ------------------------------ */

typedef struct
{
    __m512i W0, W0p, W1, W1p; /* stage level, the two halves of the group */
    __m512i V, Vp;            /* stage level + 1; in the last one V is 1/n times it */
    __m512i N, Np;            /* the last stage: 1/n */
    __m512i kq1, kq2, mu, mq, q;
} Inv52Pass;

/* Vectors from <= j < to of a group. r1: stage level brings its X + Y down; r2, r3: stage level + 1
   does, for (x0, x2) and for (x1, x3). last: level + 1 is the transform's last stage. */
NTT_INLINE void inv52_run(__m512i *x, size_t h, size_t from, size_t to, const int r1, const int r2,
                          const int r3, const int last, const Inv52Pass *p)
{
    const Inv52Pass k = *p;
    const __m512i zero = _mm512_setzero_si512();
    for (size_t j = from; j < to; j++)
    {
        __m512i x0 = x[j], x1 = x[j + h], x2 = x[j + 2 * h], x3 = x[j + 3 * h];
        inv52_bfly(&x0, &x1, k.W0, k.W0p, r1, k.kq1, k.mu, k.mq);
        inv52_bfly(&x2, &x3, k.W1, k.W1p, r1, k.kq1, k.mu, k.mq);
        if (last)
        {
            const __m512i s0 = _mm512_add_epi64(x0, x2), s1 = _mm512_add_epi64(x1, x3);
            const __m512i d0 = _mm512_sub_epi64(_mm512_add_epi64(x0, k.kq2), x2);
            const __m512i d1 = _mm512_sub_epi64(_mm512_add_epi64(x1, k.kq2), x3);
            x0 = canon52(shoup52(zero, k.N, k.Np, s0, k.mq), k.q);
            x1 = canon52(shoup52(zero, k.N, k.Np, s1, k.mq), k.q);
            x2 = canon52(shoup52(zero, k.V, k.Vp, d0, k.mq), k.q);
            x3 = canon52(shoup52(zero, k.V, k.Vp, d1, k.mq), k.q);
        }
        else
        {
            inv52_bfly(&x0, &x2, k.V, k.Vp, r2, k.kq2, k.mu, k.mq);
            inv52_bfly(&x1, &x3, k.V, k.Vp, r3, k.kq2, k.mu, k.mq);
        }
        x[j] = x0;
        x[j + h] = x1;
        x[j + 2 * h] = x2;
        x[j + 3 * h] = x3;
    }
}

/* The five sets of flags that occur, as 4 r1 + 2 r2 + r3. */
#define INV52_KINDS(DO) DO(0, 0, 0) DO(0, 1, 0) DO(1, 0, 0) DO(1, 1, 0) DO(1, 1, 1)

static void inv52_pass(__m512i *x, NTT_Plan plan, size_t level, size_t first, size_t m, size_t h,
                       bool last)
{
    const NTT_PlanRanges *r = plan_ranges(plan);
    const uint64_t *w = (const uint64_t *)plan->ws_inv[level] + 2 * first;
    const uint64_t *wp = (const uint64_t *)plan->w_precon_inv[level] + 2 * first;
    const uint64_t *v = (const uint64_t *)plan->ws_inv[level + 1] + first;
    const uint64_t *vp = (const uint64_t *)plan->w_precon_inv[level + 1] + first;
    const size_t a1 = r->inv52.a[level], b1 = r->inv52.b[level];
    const size_t a2 = r->inv52.a[level + 1], b2 = r->inv52.b[level + 1];
    Inv52Pass p;
    p.mq = _mm512_set1_epi64(-(long long)plan->mod->q);
    p.q = _mm512_set1_epi64((long long)plan->mod->q);
    p.mu = _mm512_set1_epi64((long long)r->mu52);
    p.kq1 = _mm512_set1_epi64((long long)r->inv52.kq[level]);
    p.kq2 = _mm512_set1_epi64((long long)r->inv52.kq[level + 1]);
    p.N = _mm512_set1_epi64((long long)r->inv_n);
    p.Np = _mm512_set1_epi64((long long)r->inv_n_p);

    /* The runs of vectors with equal flags: the bounds cut [0, h) in at most 5. */
    size_t end[5];
    int kind[5], runs = 0;
    for (size_t j = 0; j < h; runs++)
    {
        size_t e = h;
        if (a1 > j && a1 < e)
            e = a1;
        if (b1 > j && b1 < e)
            e = b1;
        if (a2 > j && a2 < e)
            e = a2;
        if (b2 > j && b2 < e)
            e = b2;
        kind[runs] =
            4 * (a1 <= j && j < b1) + 2 * (a2 <= j && j < b2) + (a2 <= j + h && j + h < b2);
        end[runs] = j = e;
    }
#define TWIDDLES(g)                                                                                \
    p.W0 = _mm512_set1_epi64((long long)w[2 * (g)]);                                               \
    p.W0p = _mm512_set1_epi64((long long)wp[2 * (g)]);                                             \
    p.W1 = _mm512_set1_epi64((long long)w[2 * (g) + 1]);                                           \
    p.W1p = _mm512_set1_epi64((long long)wp[2 * (g) + 1]);                                         \
    p.V = _mm512_set1_epi64((long long)v[g]);                                                      \
    p.Vp = _mm512_set1_epi64((long long)vp[g]);
    if (last) /* one group; its second stage multiplies X + Y, so only r1 can be set */
    {
        TWIDDLES(0)
        p.V = _mm512_set1_epi64((long long)r->inv_nw);
        p.Vp = _mm512_set1_epi64((long long)r->inv_nw_p);
        for (int i = 0; i < runs; i++)
            if (kind[i])
                inv52_run(x, h, i ? end[i - 1] : 0, end[i], 1, 0, 0, 1, &p);
            else
                inv52_run(x, h, i ? end[i - 1] : 0, end[i], 0, 0, 0, 1, &p);
        return;
    }
    if (runs == 1)
    {
#define ALL(r1, r2, r3)                                                                            \
    if (kind[0] == 4 * r1 + 2 * r2 + r3)                                                           \
        for (size_t g = 0; g < m; g++)                                                             \
        {                                                                                          \
            TWIDDLES(g)                                                                            \
            inv52_run(x + 4 * h * g, h, 0, h, r1, r2, r3, 0, &p);                                  \
        }
        INV52_KINDS(ALL)
#undef ALL
        return;
    }
    for (size_t g = 0; g < m; g++)
    {
        TWIDDLES(g)
        for (int i = 0; i < runs; i++)
        {
#define ONE(r1, r2, r3)                                                                            \
    if (kind[i] == 4 * r1 + 2 * r2 + r3)                                                           \
        inv52_run(x + 4 * h * g, h, i ? end[i - 1] : 0, end[i], r1, r2, r3, 0, &p);
            INV52_KINDS(ONE)
#undef ONE
        }
    }
#undef TWIDDLES
}

static void inv52(__m512i *x, NTT_Plan plan, uint64_t sub_n, size_t level, size_t offset, bool top)
{
    if (sub_n > NTT_LEAF_ELEMENTS)
    {
        const size_t h = sub_n >> 5;
        for (size_t i = 0; i < 4; i++)
            inv52(x + i * h, plan, sub_n / 4, level - 2, 4 * offset + i, false);
        inv52_pass(x, plan, level - 1, offset, 1, h, top);
        return;
    }
    const size_t pairs = sub_n / 16;
    size_t l = 3, m = pairs / 2, h = 1; /* m groups of 4h vectors */
    inv52_tails(x, plan, offset * pairs, pairs);
    for (; m > 0; m /= 4, h *= 4, l += 2)
        inv52_pass(x, plan, l, offset * m, m, h, m == 1 && top);
    if (__builtin_ctzll(pairs) % 2 == 0) /* an odd number of stages: the last one alone */
    {
        if (top)
            inv52_last(x, plan, l, pairs);
        else
            inv52_level(x, plan, l, offset, 1, pairs);
    }
}
#endif

#if VFHE_HAVE_AVX512IFMA
/* From `in` to another `out` without copying first: the first pass reads s and writes x. Functions
 * named
 * *_from are the passes above with the row's loads from s. `in` and `out` may be the same row (then
 * the in-place passes run) or must not overlap. */

NTT_INLINE void fwd52_pass_of_from(__m512i *x, const __m512i *s, const uint64_t *w,
                                   const uint64_t *wp, const uint64_t *v, const uint64_t *vp,
                                   size_t m, size_t h, const int type1, const int type2, __m512i c1,
                                   __m512i c2, __m512i mu, __m512i mq)
{
    for (size_t g = 0; g < m; g++, x += 4 * h, s += 4 * h)
    {
        const __m512i W = _mm512_set1_epi64((long long)w[g]),
                      Wp = _mm512_set1_epi64((long long)wp[g]);
        const __m512i V0 = _mm512_set1_epi64((long long)v[2 * g]);
        const __m512i V0p = _mm512_set1_epi64((long long)vp[2 * g]);
        const __m512i V1 = _mm512_set1_epi64((long long)v[2 * g + 1]);
        const __m512i V1p = _mm512_set1_epi64((long long)vp[2 * g + 1]);
        for (size_t j = 0; j < h; j++)
        {
            NTT_PREFETCH_ROW(&s[j]), NTT_PREFETCH_ROW(&s[j + h]), NTT_PREFETCH_ROW(&s[j + 2 * h]),
                NTT_PREFETCH_ROW(&s[j + 3 * h]);
            __m512i x0 = s[j], x1 = s[j + h], x2 = s[j + 2 * h], x3 = s[j + 3 * h];
            fwd52_bfly(&x0, &x2, W, Wp, type1, c1, mu, mq);
            fwd52_bfly(&x1, &x3, W, Wp, type1, c1, mu, mq);
            fwd52_bfly(&x0, &x1, V0, V0p, type2, c2, mu, mq);
            fwd52_bfly(&x2, &x3, V1, V1p, type2, c2, mu, mq);
            x[j] = x0;
            x[j + h] = x1;
            x[j + 2 * h] = x2;
            x[j + 3 * h] = x3;
        }
    }
}

static void fwd52_pass_from(__m512i *x, const __m512i *s, NTT_Plan plan, size_t level, size_t first,
                            size_t m, size_t h)
{
    const NTT_PlanRanges *r = plan_ranges(plan);
    const uint64_t *w = (const uint64_t *)plan->ws_fwd[level] + first;
    const uint64_t *wp = (const uint64_t *)plan->w_precon_fwd[level] + first;
    const uint64_t *v = (const uint64_t *)plan->ws_fwd[level + 1] + 2 * first;
    const uint64_t *vp = (const uint64_t *)plan->w_precon_fwd[level + 1] + 2 * first;
    const __m512i mq = _mm512_set1_epi64(-(long long)plan->mod->q);
    const __m512i mu = _mm512_set1_epi64((long long)r->mu52);
    const __m512i c1 = _mm512_set1_epi64((long long)r->fwd52.c[level]);
    const __m512i c2 = _mm512_set1_epi64((long long)r->fwd52.c[level + 1]);
    /* Stage 0 is the one with the offset. */
#define PASS(t1, t2)                                                                               \
    if (r->fwd52.type[level] == t1 && r->fwd52.type[level + 1] == t2)                              \
        fwd52_pass_of_from(x, s, w, wp, v, vp, m, h, t1, t2, c1, c2, mu, mq);
    PASS(FWD_OFFSET, FWD_PLAIN)
    PASS(FWD_OFFSET, FWD_REDUCE)
#undef PASS
}

/* Stage 0 alone, where the number of broadcast stages in the first leaf is odd. */
static void fwd52_stage0_from(__m512i *x, const __m512i *s, NTT_Plan plan, size_t t)
{
    const NTT_PlanRanges *r = plan_ranges(plan);
    const __m512i W = _mm512_set1_epi64((long long)((const uint64_t *)plan->ws_fwd[0])[0]);
    const __m512i Wp = _mm512_set1_epi64((long long)((const uint64_t *)plan->w_precon_fwd[0])[0]);
    const __m512i mq = _mm512_set1_epi64(-(long long)plan->mod->q);
    const __m512i mu = _mm512_set1_epi64((long long)r->mu52);
    const __m512i c = _mm512_set1_epi64((long long)r->fwd52.c[0]);
    for (size_t j = 0; j < t; j++)
    {
        NTT_PREFETCH_ROW(&s[j]), NTT_PREFETCH_ROW(&s[j + t]);
        __m512i X = s[j], Y = s[j + t];
        fwd52_bfly(&X, &Y, W, Wp, FWD_OFFSET, c, mu, mq);
        x[j] = X;
        x[j + t] = Y;
    }
}

static void fwd52_from(__m512i *x, const __m512i *s, NTT_Plan plan)
{
    const size_t n = plan->n, pairs = n / 16;
    if (n > NTT_LEAF_ELEMENTS)
    {
        const size_t h = n >> 5;
        fwd52_pass_from(x, s, plan, 0, 0, 1, h);
        for (size_t i = 0; i < 4; i++)
            fwd52(x + i * h, plan, n / 4, 2, i);
        return;
    }
    size_t level = 1, m = 2;
    if (__builtin_ctzll(pairs) % 2 == 0)
        fwd52_stage0_from(x, s, plan, pairs);
    else
    {
        fwd52_pass_from(x, s, plan, 0, 0, 1, pairs / 2);
        level = 2;
        m = 4;
    }
    for (; m <= pairs; m *= 4, level += 2)
        fwd52_pass(x, plan, level, 0, m, pairs / (2 * m));
    fwd52_tails(x, plan, level, 0, pairs);
}

NTT_INLINE void inv52_blocks_from(__m512i *x, const __m512i *s, const __m512i *tw, const int b0,
                                  const int nb, const int r2, const int r4, const __m512i *kq,
                                  __m512i mu, __m512i mq, __m512i even, __m512i odd)
{
    __m512i X[4], Y[4], W, P;
    EACH_BLOCK
    {
        const __m512i *g = t52_group(tw, (size_t)b);
        const int k = (b0 + b) % T52_BLOCKS;
        NTT_PREFETCH_ROW(&s[2 * b]), NTT_PREFETCH_ROW(&s[2 * b + 1]);
        X[b] = _mm512_permutex2var_epi64(s[2 * b], even, s[2 * b + 1]);
        Y[b] = _mm512_permutex2var_epi64(s[2 * b], odd, s[2 * b + 1]);
        t52_t1(g, k, &W, &P);
        inv52_bfly(&X[b], &Y[b], W, P, 0, kq[0], mu, mq);
    }
    EACH_BLOCK
    {
        const __m512i *g = t52_group(tw, (size_t)b);
        const int k = (b0 + b) % T52_BLOCKS;
        swap_qword(&X[b], &Y[b]);
        t52_t2(g, k, &W, &P);
        inv52_bfly(&X[b], &Y[b], W, P, r2, kq[1], mu, mq);
    }
    EACH_BLOCK
    {
        const __m512i *g = t52_group(tw, (size_t)b);
        const int k = (b0 + b) % T52_BLOCKS;
        swap_quarter(&X[b], &Y[b]);
        t52_t4(g, k, &W, &P);
        inv52_bfly(&X[b], &Y[b], W, P, r4, kq[2], mu, mq);
        swap_half(&X[b], &Y[b]);
        x[2 * b] = X[b];
        x[2 * b + 1] = Y[b];
    }
}

static void inv52_tails_from(__m512i *x, const __m512i *s, NTT_Plan plan, size_t first,
                             size_t pairs)
{
    const NTT_PlanRanges *r = plan_ranges(plan);
    const __m512i *tw = t52_group((const __m512i *)plan->ws_inv[0], first);
    __m512i kq[3];
    for (int l = 0; l < 3; l++)
    {
        kq[l] = _mm512_set1_epi64((long long)r->inv52.kq[l]);
    }
    const __m512i mq = _mm512_set1_epi64(-(long long)plan->mod->q);
    const __m512i mu = _mm512_set1_epi64((long long)r->mu52);
    const __m512i even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    size_t i = 0;
#define TAIL(a, b_)                                                                                \
    {                                                                                              \
        for (; i + NTT_TAIL_BLOCKS <= pairs; i += NTT_TAIL_BLOCKS)                                 \
            inv52_blocks_from(x + 2 * i, s + 2 * i, t52_group(tw, i), 0, NTT_TAIL_BLOCKS, a, b_,   \
                              kq, mu, mq, even, odd);                                              \
        for (; i < pairs; i++)                                                                     \
            inv52_blocks_from(x + 2 * i, s + 2 * i, t52_group(tw, i), (int)(i % T52_BLOCKS), 1, a, \
                              b_, kq, mu, mq, even, odd);                                          \
    }
    /* The bounds grow 2, 4, 8 from canonical inputs: t = 2 reduces only if t = 4 does. */
    if (r->inv52.b[1])
        TAIL(1, 1)
    else if (r->inv52.b[2])
        TAIL(0, 1)
    else
        TAIL(0, 0)
#undef TAIL
}

/* inv52, whose tails read s. */
static void inv52_from(__m512i *x, const __m512i *s, NTT_Plan plan, uint64_t sub_n, size_t level,
                       size_t offset, bool top)
{
    if (sub_n > NTT_LEAF_ELEMENTS)
    {
        const size_t h = sub_n >> 5;
        for (size_t i = 0; i < 4; i++)
            inv52_from(x + i * h, s + i * h, plan, sub_n / 4, level - 2, 4 * offset + i, false);
        inv52_pass(x, plan, level - 1, offset, 1, h, top);
        return;
    }
    const size_t pairs = sub_n / 16;
    size_t l = 3, m = pairs / 2, h = 1; /* m groups of 4h vectors */
    inv52_tails_from(x, s, plan, offset * pairs, pairs);
    for (; m > 0; m /= 4, h *= 4, l += 2)
        inv52_pass(x, plan, l, offset * m, m, h, m == 1 && top);
    if (__builtin_ctzll(pairs) % 2 == 0) /* an odd number of stages: the last one alone */
    {
        if (top)
            inv52_last(x, plan, l, pairs);
        else
            inv52_level(x, plan, l, offset, 1, pairs);
    }
}

void ntt_forward_50(uint64_t *out, uint64_t *in, NTT_Plan plan)
{
    if (out == in && !NTT_ROW_FIRST_PASS)
        fwd52((__m512i *)out, plan, plan->n, 0, 0);
    else
        fwd52_from((__m512i *)out, (const __m512i *)in, plan);
}

void ntt_reverse_50(uint64_t *out, uint64_t *in, NTT_Plan plan)
{
    const size_t stages = (size_t)__builtin_ctzll(plan->n);
    if (out == in && !NTT_ROW_FIRST_PASS)
        inv52((__m512i *)out, plan, plan->n, stages - 1, 0, true);
    else
        inv52_from((__m512i *)out, (const __m512i *)in, plan, plan->n, stages - 1, 0, true);
}
#endif
#if VFHE_HAVE_AVX512IFMA
/* The first pass of the forward, on centered residues mod q_in: X and Y are s + (s > half ? neg :
 * 0), below q_in + q. Y may be anything below 2^52. X starts 2q wide where the schedule expects q:
 * below q_in = q it takes the schedule's offset as it is; above, a reduction to [k, k + 2)q in its
 * place. */
NTT_INLINE void fwd52_lift_pass_of(__m512i *x, const __m512i *s, const uint64_t *w,
                                   const uint64_t *wp, const uint64_t *v, const uint64_t *vp,
                                   size_t m, size_t h, const int type1, const int type2, __m512i c1,
                                   __m512i c2, __m512i mu, __m512i mq, __m512i half, __m512i neg)
{
    for (size_t g = 0; g < m; g++, x += 4 * h, s += 4 * h)
    {
        const __m512i W = _mm512_set1_epi64((long long)w[g]),
                      Wp = _mm512_set1_epi64((long long)wp[g]);
        const __m512i V0 = _mm512_set1_epi64((long long)v[2 * g]);
        const __m512i V0p = _mm512_set1_epi64((long long)vp[2 * g]);
        const __m512i V1 = _mm512_set1_epi64((long long)v[2 * g + 1]);
        const __m512i V1p = _mm512_set1_epi64((long long)vp[2 * g + 1]);
        for (size_t j = 0; j < h; j++)
        {
            NTT_PREFETCH_ROW(&s[j]), NTT_PREFETCH_ROW(&s[j + h]), NTT_PREFETCH_ROW(&s[j + 2 * h]),
                NTT_PREFETCH_ROW(&s[j + 3 * h]);
            __m512i x0 = centered_shift(s[j], half, neg), x1 = centered_shift(s[j + h], half, neg);
            __m512i x2 = centered_shift(s[j + 2 * h], half, neg),
                    x3 = centered_shift(s[j + 3 * h], half, neg);
            fwd52_bfly(&x0, &x2, W, Wp, type1, c1, mu, mq);
            fwd52_bfly(&x1, &x3, W, Wp, type1, c1, mu, mq);
            fwd52_bfly(&x0, &x1, V0, V0p, type2, c2, mu, mq);
            fwd52_bfly(&x2, &x3, V1, V1p, type2, c2, mu, mq);
            x[j] = x0;
            x[j + h] = x1;
            x[j + 2 * h] = x2;
            x[j + 3 * h] = x3;
        }
    }
}

/* Whether the schedule has room for that start. */
bool fwd52_lift_fits(uint64_t q_in, NTT_Plan plan)
{
    const uint64_t q = plan->mod->q, k = plan_ranges(plan)->fwd52.c[0] / q;
    return q_in + q <= 1ULL << 52 && 2 * k + 2 <= (1ULL << 52) / q;
}

void fwd52_lift(__m512i *x, const __m512i *s, uint64_t q_in, NTT_Plan plan)
{
    const NTT_PlanRanges *r = plan_ranges(plan);
    const uint64_t q = plan->mod->q;
    const size_t n = plan->n, pairs = n / 16;
    const uint64_t *w = (const uint64_t *)plan->ws_fwd[0],
                   *wp = (const uint64_t *)plan->w_precon_fwd[0];
    const __m512i mq = _mm512_set1_epi64(-(long long)q), mu = _mm512_set1_epi64((long long)r->mu52);
    const __m512i half = _mm512_set1_epi64((long long)(q_in >> 1));
    const __m512i neg = _mm512_set1_epi64((long long)negate_modq(modq(q_in, plan->mod), q));
    const bool wide = q_in > q;
    const __m512i c1 = _mm512_set1_epi64((long long)(wide ? 0 - r->fwd52.c[0] / q : r->fwd52.c[0]));
    size_t level = 1, m = 2;
    if (n <= NTT_LEAF_ELEMENTS && __builtin_ctzll(pairs) % 2 == 0)
    {
        const __m512i W = _mm512_set1_epi64((long long)w[0]),
                      Wp = _mm512_set1_epi64((long long)wp[0]);
        for (size_t j = 0; j < pairs; j++)
        {
            NTT_PREFETCH_ROW(&s[j]), NTT_PREFETCH_ROW(&s[j + pairs]);
            __m512i X = centered_shift(s[j], half, neg),
                    Y = centered_shift(s[j + pairs], half, neg);
            if (wide)
                fwd52_bfly(&X, &Y, W, Wp, FWD_REDUCE, c1, mu, mq);
            else
                fwd52_bfly(&X, &Y, W, Wp, FWD_OFFSET, c1, mu, mq);
            x[j] = X;
            x[j + pairs] = Y;
        }
    }
    else
    {
        const uint64_t *v = (const uint64_t *)plan->ws_fwd[1],
                       *vp = (const uint64_t *)plan->w_precon_fwd[1];
        const __m512i c2 = _mm512_set1_epi64((long long)r->fwd52.c[1]);
        const size_t h = n >> 5;
        const int second = r->fwd52.type[1];
#define PASS(t1, t2)                                                                               \
    if ((wide ? FWD_REDUCE : FWD_OFFSET) == t1 && second == t2)                                    \
        fwd52_lift_pass_of(x, s, w, wp, v, vp, 1, h, t1, t2, c1, c2, mu, mq, half, neg);
        PASS(FWD_OFFSET, FWD_PLAIN)
        PASS(FWD_OFFSET, FWD_REDUCE)
        PASS(FWD_REDUCE, FWD_PLAIN)
        PASS(FWD_REDUCE, FWD_REDUCE)
#undef PASS
        level = 2;
        m = 4;
        if (n > NTT_LEAF_ELEMENTS)
        {
            for (size_t i = 0; i < 4; i++)
                fwd52(x + i * h, plan, n / 4, 2, i);
            return;
        }
    }
    for (; m <= pairs; m *= 4, level += 2)
        fwd52_pass(x, plan, level, 0, m, pairs / (2 * m));
    fwd52_tails(x, plan, level, 0, pairs);
}
#endif
#if VFHE_HAVE_AVX512IFMA
/* fwd52, with the products of each leaf after it. */
static void fwd52_then(__m512i *x, NTT_Plan plan, uint64_t sub_n, size_t level, size_t offset,
                       const LeafProducts *p)
{
    if (sub_n <= NTT_LEAF_ELEMENTS)
    {
        fwd52(x, plan, sub_n, level, offset);
        leaf_products(p, offset * sub_n, sub_n);
        return;
    }
    const size_t h = sub_n >> 5;
    fwd52_pass(x, plan, level, offset, 1, h);
    for (size_t i = 0; i < 4; i++)
        fwd52_then(x + i * h, plan, sub_n / 4, level + 2, 4 * offset + i, p);
}

void fwd52_lift_products(__m512i *x, const __m512i *s, uint64_t q_in, NTT_Plan plan,
                         const LeafProducts *p)
{
    const NTT_PlanRanges *r = plan_ranges(plan);
    const uint64_t q = plan->mod->q;
    const size_t n = plan->n, pairs = n / 16;
    const uint64_t *w = (const uint64_t *)plan->ws_fwd[0],
                   *wp = (const uint64_t *)plan->w_precon_fwd[0];
    const __m512i mq = _mm512_set1_epi64(-(long long)q), mu = _mm512_set1_epi64((long long)r->mu52);
    const __m512i half = _mm512_set1_epi64((long long)(q_in >> 1));
    const __m512i neg = _mm512_set1_epi64((long long)negate_modq(modq(q_in, plan->mod), q));
    const bool wide = q_in > q;
    const __m512i c1 = _mm512_set1_epi64((long long)(wide ? 0 - r->fwd52.c[0] / q : r->fwd52.c[0]));
    size_t level = 1, m = 2;
    if (n <= NTT_LEAF_ELEMENTS && __builtin_ctzll(pairs) % 2 == 0)
    {
        const __m512i W = _mm512_set1_epi64((long long)w[0]),
                      Wp = _mm512_set1_epi64((long long)wp[0]);
        for (size_t j = 0; j < pairs; j++)
        {
            __m512i X = centered_shift(s[j], half, neg),
                    Y = centered_shift(s[j + pairs], half, neg);
            if (wide)
                fwd52_bfly(&X, &Y, W, Wp, FWD_REDUCE, c1, mu, mq);
            else
                fwd52_bfly(&X, &Y, W, Wp, FWD_OFFSET, c1, mu, mq);
            x[j] = X;
            x[j + pairs] = Y;
        }
    }
    else
    {
        const uint64_t *v = (const uint64_t *)plan->ws_fwd[1],
                       *vp = (const uint64_t *)plan->w_precon_fwd[1];
        const __m512i c2 = _mm512_set1_epi64((long long)r->fwd52.c[1]);
        const size_t h = n >> 5;
        const int second = r->fwd52.type[1];
#define PASS(t1, t2)                                                                               \
    if ((wide ? FWD_REDUCE : FWD_OFFSET) == t1 && second == t2)                                    \
        fwd52_lift_pass_of(x, s, w, wp, v, vp, 1, h, t1, t2, c1, c2, mu, mq, half, neg);
        PASS(FWD_OFFSET, FWD_PLAIN)
        PASS(FWD_OFFSET, FWD_REDUCE)
        PASS(FWD_REDUCE, FWD_PLAIN)
        PASS(FWD_REDUCE, FWD_REDUCE)
#undef PASS
        level = 2;
        m = 4;
        if (n > NTT_LEAF_ELEMENTS)
        {
            for (size_t i = 0; i < 4; i++)
                fwd52_then(x + i * h, plan, n / 4, 2, i, p);
            return;
        }
    }
    for (; m <= pairs; m *= 4, level += 2)
        fwd52_pass(x, plan, level, 0, m, pairs / (2 * m));
    fwd52_tails(x, plan, level, 0, pairs);
    leaf_products(p, 0, plan->n);
}
#endif
