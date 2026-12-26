// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
/* ntt_tables_by_length.h -- short 52-bit forward transforms keep their twiddles expanded.
 *
 * Expanding the small tables of ntt_tables.h costs the forward 3 uops a block. Below
 * NTT52_SMALL_TABLES_FROM points the full tables fit the cache with everything else a caller holds,
 * so there the plan stores them expanded: 6 lines a block, W and W' of t = 4, 2, 1, still one
 * stream in reading order. The inverse and the 32-bit words lose nothing by the small tables. */
#ifndef NTT_TABLES_BY_LENGTH_H
#define NTT_TABLES_BY_LENGTH_H
#include <alloc.h>
#include <arith.h>
#include <inttypes.h>
#include <string.h>

#include "arith_internal.h"
#include "ntt_tables.h"

#if VFHE_HAVE_AVX512IFMA

#define NTT52_SMALL_TABLES_FROM 4096
enum
{
    T52_WIDE_LINES = 6
};

NTT_INLINE int t52_wide(uint64_t n) { return n < NTT52_SMALL_TABLES_FROM; }

/* The twiddles of block b for stage t: `tw` is the first block's lines if wide, else its group. */
NTT_INLINE void t52_read(const __m512i *tw, const int wide, int b, const int t, __m512i *W,
                         __m512i *P)
{
    if (wide)
    {
        const __m512i *v = tw + T52_WIDE_LINES * b + (t == 4 ? 0 : t == 2 ? 2 : 4);
        *W = v[0];
        *P = v[1];
        return;
    }
    const __m512i *g = t52_group(tw, (size_t)b);
    if (t == 4)
        t52_t4(g, b % T52_BLOCKS, W, P);
    else if (t == 2)
        t52_t2(g, b % T52_BLOCKS, W, P);
    else
        t52_t1(g, b % T52_BLOCKS, W, P);
}

static inline void ntt_tables_by_length(NTT_Plan plan)
{
    __m512i *wide = NULL;
    size_t first = 0;
    if (plan->shoup_shift == MOD_SHIFT_50 && t52_wide(plan->n))
    {
        while ((16ULL << first) < 2 * plan->n)
            first++; /* log2(n) - 3: the tail's first level */
        const size_t pairs = plan->n / 16;
        wide = (__m512i *)safe_aligned_malloc(pairs * T52_WIDE_LINES * sizeof(__m512i));
        for (size_t i = 0; i < pairs; i++)
            for (size_t s = 0; s < 3; s++)
            {
                wide[T52_WIDE_LINES * i + 2 * s] = ((const __m512i *)plan->ws_fwd[first + s])[i];
                wide[T52_WIDE_LINES * i + 2 * s + 1] =
                    ((const __m512i *)plan->w_precon_fwd[first + s])[i];
            }
    }
    ntt_tables_compact(plan);
    if (wide != NULL)
    {
        free(plan->ws_fwd[first]);
        plan->ws_fwd[first] = wide;
    }
}
#endif // VFHE_HAVE_AVX512IFMA
#endif
