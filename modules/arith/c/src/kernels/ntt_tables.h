// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
/* ntt_tables.h -- the twiddles of the fused tails, each stored once, in one stream.
 *
 * In a stage of distance t, t neighbouring lanes share a twiddle. A pair (w, w') is stored once and
 * expanded as it is read, and the stages of the tail lie together in the order the pass reads them:
 *
 *   64-bit words, 2 blocks in 7 lines   | 32-bit words, 4 blocks in 15 lines
 *     t=4  1 line,  2 pairs a block     |   t=8  1 line,  2 pairs a block
 *     t=2  2 lines, 4 pairs a block     |   t=4  2 lines, 4 pairs a block
 *     t=1  4 lines, W then W' a block   |   t=2  4 lines, 8 pairs a block
 *                                       |   t=1  8 lines, W then W' a block
 *
 * The inverse uses the same layout and reads it from t = 1 up. The stream replaces the table of the
 * tail's first level (ws); the tail's other tables are NULL. */
#ifndef NTT_TABLES_H
#define NTT_TABLES_H
#include <alloc.h>
#include <arith.h>
#include <inttypes.h>
#include <string.h>

#include "arith_internal.h"
#include "ntt_ranges.h"

#if VFHE_HAVE_AVX512IFMA

enum
{
    T52_BLOCKS = 2,
    T52_LINES = 7,
    T32_BLOCKS = 4,
    T32_LINES = 15
};

/* The first line of block i's group. */
NTT_INLINE const __m512i *t52_group(const __m512i *s, size_t i)
{
    return s + i / T52_BLOCKS * T52_LINES;
}
NTT_INLINE const __m512i *t32_group(const __m512i *s, size_t i)
{
    return s + i / T32_BLOCKS * T32_LINES;
}

/* --- reading: g the group, b the block in it. One uop a permute; the duplicating loads take none.
 */
NTT_INLINE void t52_t4(const __m512i *g, int b, __m512i *W, __m512i *P)
{
    const __m512i v = _mm512_castsi256_si512(_mm256_load_si256((const __m256i *)g + b));
    *W = _mm512_permutexvar_epi64(_mm512_set_epi64(2, 2, 2, 2, 0, 0, 0, 0), v);
    *P = _mm512_permutexvar_epi64(_mm512_set_epi64(3, 3, 3, 3, 1, 1, 1, 1), v);
}
NTT_INLINE void t52_t2(const __m512i *g, int b, __m512i *W, __m512i *P)
{
    const __m512d *v = (const __m512d *)(g + 1 + b);
    *W = _mm512_castpd_si512(_mm512_movedup_pd(*v));
    *P = _mm512_castpd_si512(_mm512_permute_pd(*v, 0xFF));
}
NTT_INLINE void t52_t1(const __m512i *g, int b, __m512i *W, __m512i *P)
{
    *W = g[3 + 2 * b];
    *P = g[4 + 2 * b];
}
NTT_INLINE void t32_t8(const __m512i *g, int b, __m512i *W, __m512i *P)
{
    const __m512i v = _mm512_castsi128_si512(_mm_load_si128((const __m128i *)g + b));
    *W = _mm512_permutexvar_epi32(_mm512_set_epi32(2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0),
                                  v);
    *P = _mm512_permutexvar_epi32(_mm512_set_epi32(3, 3, 3, 3, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1),
                                  v);
}
NTT_INLINE void t32_t4(const __m512i *g, int b, __m512i *W, __m512i *P)
{
    const __m512i v = _mm512_castsi256_si512(_mm256_load_si256((const __m256i *)(g + 1) + b));
    *W = _mm512_permutexvar_epi32(_mm512_set_epi32(6, 6, 6, 6, 4, 4, 4, 4, 2, 2, 2, 2, 0, 0, 0, 0),
                                  v);
    *P = _mm512_permutexvar_epi32(_mm512_set_epi32(7, 7, 7, 7, 5, 5, 5, 5, 3, 3, 3, 3, 1, 1, 1, 1),
                                  v);
}
NTT_INLINE void t32_t2(const __m512i *g, int b, __m512i *W, __m512i *P)
{
    const __m512 *v = (const __m512 *)(g + 3 + b);
    *W = _mm512_castps_si512(_mm512_moveldup_ps(*v));
    *P = _mm512_castps_si512(_mm512_movehdup_ps(*v));
}
NTT_INLINE void t32_t1(const __m512i *g, int b, __m512i *W, __m512i *P)
{
    *W = g[7 + 2 * b];
    *P = g[8 + 2 * b];
}

/* --- building, from the full tables, which are then freed --- */

/* Into `out`. The forward's levels go down in t, the inverse's up. */
static void t_compact(char *out, void **ws, void **wp, int first, int stages, bool inverse,
                      size_t blocks, size_t word, size_t per, size_t lines)
{
    const size_t lanes = 64 / word, groups = (blocks + per - 1) / per;
    char *p = out;
    memset(out, 0, groups * lines * 64);
    for (size_t g = 0; g < groups; g++)
        for (int s = 0; s < stages; s++) /* t = lanes / 2, ..., 1 */
        {
            const size_t t = lanes >> (s + 1);
            const int l = first + (inverse ? stages - 1 - s : s);
            for (size_t b = g * per; b < (g + 1) * per; b++)
            {
                const char *w = (const char *)ws[l] + 64 * b, *q = (const char *)wp[l] + 64 * b;
                const size_t bytes = t == 1 ? 128 : 2 * word * lanes / t;
                if (b < blocks && t == 1)
                {
                    memcpy(p, w, 64);
                    memcpy(p + 64, q, 64);
                }
                else if (b < blocks)
                    for (size_t j = 0; j < lanes / t; j++)
                    {
                        memcpy(p + 2 * j * word, w + j * t * word, word);
                        memcpy(p + (2 * j + 1) * word, q + j * t * word, word);
                    }
                p += bytes;
            }
        }
}

static inline void ntt_tables_compact(NTT_Plan plan)
{
    int stages = 0;
    while ((1ULL << stages) < plan->n)
        stages++;
    if (plan->shoup_shift == MOD_SHIFT_50)
        for (int inverse = 0; inverse < 2; inverse++)
        {
            void **ws = inverse ? plan->ws_inv : plan->ws_fwd;
            void **wp = inverse ? plan->w_precon_inv : plan->w_precon_fwd;
            const int first = inverse ? 0 : stages - 3;
            char *out =
                (char *)safe_aligned_malloc((plan->n / 16 + 1) / T52_BLOCKS * T52_LINES * 64);
            t_compact(out, ws, wp, first, 3, inverse, plan->n / 16, 8, T52_BLOCKS, T52_LINES);
            for (int l = first; l < first + 3; l++)
            {
                free(ws[l]);
                free(wp[l]);
                ws[l] = wp[l] = NULL;
            }
            ws[first] = out;
        }
    if (plan->ws_fwd32 != NULL)
        for (int inverse = 0; inverse < 2; inverse++)
        {
            void **ws = inverse ? plan->ws_inv32 : plan->ws_fwd32;
            void **wp = inverse ? plan->w_precon_inv32 : plan->w_precon_fwd32;
            const int first = inverse ? 0 : stages - 4;
            char *out = (char *)_mm_malloc((plan->n / 32 + 3) / T32_BLOCKS * T32_LINES * 64, 64);
            t_compact(out, ws, wp, first, 4, inverse, plan->n / 32, 4, T32_BLOCKS, T32_LINES);
            for (int l = first; l < first + 4; l++)
            {
                _mm_free(ws[l]);
                _mm_free(wp[l]);
                ws[l] = wp[l] = NULL;
            }
            ws[first] = out;
        }
}
#endif // VFHE_HAVE_AVX512IFMA
#endif
