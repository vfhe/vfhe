// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
/* ntt_plan64.h -- the 64-bit class's schedule and tables.
 *
 * Products are in [0, 4q). M = min(floor(2^64 / q), 16) says how far lanes may grow. The plan keeps
 * what the 52-bit class keeps, in the same fields: the forward's stage types (fwd52.type), the
 * inverse's kq and intervals (inv52), 1/n and its products. The tail's twiddles are the small
 * tables of ntt_tables.h. The multiples of q that the reductions look up lie where the tail's
 * second table was (w_precon_fwd of its first level), so the plan is freed as before. */
#ifndef NTT_PLAN64_H
#define NTT_PLAN64_H
#include <alloc.h>
#include <arith.h>
#include <inttypes.h>
#include <string.h>

#include "arith_internal.h"
#include "ntt_tables_by_length.h"

#if VFHE_HAVE_AVX512IFMA

/* Whether the kernels with lazy ranges take the prime; else the *_no_room ones do, on their own
 * tables. */
NTT_INLINE bool w64_has_room(uint64_t q) { return q <= UINT64_MAX / 8; }

static void w64_ranges(NTT_PlanRanges *r, uint64_t q, int stages)
{
    uint64_t m = UINT64_MAX / q; /* floor(2^64 / q): q is odd */
    m = m > 16 ? 16 : m;
    uint64_t hi = 1;
    for (int s = 0; s < stages; s++)
    {
        const bool red = hi + 4 > m || s == stages - 1;
        r->fwd52.type[s] = red ? FWD_REDUCE : FWD_PLAIN;
        hi = (red ? 3 : hi) + 4;
    }

    const uint64_t limit = m / 2;
    uint64_t bound[NTT_MAX_STAGES + 1], b = 1;
    for (int s = 0; s < 3; s++)
    {
        const bool red = 2 * b > limit && s < stages - 1;
        r->inv52.kq[s] = b * q;
        r->inv52.a[s] = 0;
        r->inv52.b[s] = red;
        b = red ? 3 : 2 * b;
        b = b < 4 ? 4 : b; /* the products share the register */
    }
    int classes = 1; /* 0: j = 0; c: 2^(c-1) <= j < 2^c */
    bound[0] = b;
    for (int s = 3; s < stages; s++, classes++)
    {
        uint64_t k = 0;
        int first = -1, end = -1;
        for (int c = 0; c < classes; c++)
        {
            k = bound[c] > k ? bound[c] : k;
            if (2 * bound[c] > limit && s < stages - 1)
            {
                first = first < 0 ? c : first;
                end = c;
            }
        }
        r->inv52.kq[s] = k * q;
        r->inv52.a[s] = end >= 0 ? (1ULL << first) >> 1 : 0;
        r->inv52.b[s] = end >= 0 ? 1ULL << end : 0;
        for (int c = 0; c < classes; c++)
            bound[c] = end >= 0 && c >= first && c <= end ? 3 : 2 * bound[c];
        bound[classes] = 4;
    }
}

static inline void ntt_plan64_init(NTT_Plan plan)
{
    const uint64_t q = plan->mod->q;
    int stages = 0;
    ntt_tables_by_length(plan);
    if (plan->shoup_shift != MOD_SHIFT_64 || !w64_has_room(q))
        return;
    while ((1ULL << stages) < plan->n)
        stages++;
    NTT_PlanRanges *r = (NTT_PlanRanges *)plan;
    w64_ranges(r, q, stages);
    r->inv_n = inverse_mod(plan->n, q);
    r->inv_nw =
        (uint64_t)(((unsigned __int128)r->inv_n * ((const uint64_t *)plan->ws_inv[stages - 1])[0]) %
                   q);
    r->inv_n_p = (uint64_t)(((unsigned __int128)r->inv_n << 64) / q);
    r->inv_nw_p = (uint64_t)(((unsigned __int128)r->inv_nw << 64) / q);

    for (int inverse = 0; inverse < 2; inverse++)
    {
        void **ws = inverse ? plan->ws_inv : plan->ws_fwd;
        void **wp = inverse ? plan->w_precon_inv : plan->w_precon_fwd;
        const int first = inverse ? 0 : stages - 3;
        char *out = (char *)safe_aligned_malloc((plan->n / 16 + 1) / T52_BLOCKS * T52_LINES * 64);
        t_compact(out, ws, wp, first, 3, inverse, plan->n / 16, 8, T52_BLOCKS, T52_LINES);
        for (int l = first; l < first + 3; l++)
        {
            free(ws[l]);
            free(wp[l]);
            ws[l] = wp[l] = NULL;
        }
        ws[first] = out;
    }
    /* multiples[i]: the largest multiple of q not above i 2^bits; multiples[16 + i]: i 2^(bits-1)
     */
    uint64_t *multiples = (uint64_t *)safe_aligned_malloc(32 * sizeof(uint64_t));
    const int bits = 64 - __builtin_clzll(q);
    for (int i = 0; i < 16; i++)
    {
        multiples[i] = (uint64_t)(((unsigned __int128)i << bits) / q * q);
        multiples[16 + i] = (uint64_t)(((unsigned __int128)i << (bits - 1)) / q * q);
    }
    plan->w_precon_fwd[stages - 3] = multiples;
}
#endif // VFHE_HAVE_AVX512IFMA
#endif
