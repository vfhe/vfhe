// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
//
// Arithmetic on residues held as `uint16_t`, for a modulus q < 2^14.
//
// This header is a word layer: a `W16` is W16_LANES residues in a register, and
// the functions below are what a kernel does with whole words (load, add,
// multiply, multiply in an extension field, split pairs, store). A kernel is
// written once over them and works at both widths:
// - 32 lanes of AVX-512BW where the engine has it;
// - one residue in a uint32_t everywhere else.
//
// Values are canonical, in [0, q), wherever they are in memory and wherever a
// function does not say otherwise. The lane arithmetic keeps lazy values below
// 4q, which fits 16 bits exactly because q < 2^14.
//
// The bounds used below hold for every odd q in [3, 2^14):
// - Shoup form at radix 2^16. For s in [0, q) fixed and sp = floor(s 2^16 / q),
//   any 16-bit x gives x s - floor(x sp / 2^16) q = x s mod q or that plus q.
//   Below x < q it is less than 1.25 q, and below x < 2q less than 1.5 q.
// - Barrett reduction of a product, or of a sum of two, in 16-bit halves. With
//   b = bits(q) and shift = 2^(16 - b), T = hi(x shift, 2 y) is
//   floor(x y / 2^(b - 1)), and hi(T0 + T1, floor(2^(15 + b) / q)) is the
//   quotient of x0 y0 + x1 y1 by q or up to 3 less: the remainder is below 4q.
#ifndef VFHE_MOD_W16_H
#define VFHE_MOD_W16_H

#include <arith.h>
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include "arith_internal.h"

#if VFHE_HAVE_AVX512BW
#include <immintrin.h>
#endif

#define W16_INLINE static inline __attribute__((always_inline))

// Unrolls the next loop, whose trip count is a compile-time constant below 32.
#if defined(__GNUC__) && !defined(__clang__)
#define W16_UNROLL _Pragma("GCC unroll 31")
#else
#define W16_UNROLL
#endif

// for (init; condition; step) body, a loop over an extension's coefficients that
// runs up to `bound`. Where the bound is a compile-time constant, which it is in
// every instance of a kernel but the one for the uncommon degrees, the loop is
// unrolled, and its arrays of words become registers. Elsewhere it stays a loop:
// copies of its body would be code and nothing else.
#define W16_EACH(bound, init, condition, step, ...)                                                \
    do                                                                                             \
    {                                                                                              \
        if (__builtin_constant_p(bound))                                                           \
        {                                                                                          \
            W16_UNROLL                                                                             \
            for (init; condition; step)                                                            \
                __VA_ARGS__                                                                        \
        }                                                                                          \
        else                                                                                       \
            for (init; condition; step)                                                            \
                __VA_ARGS__                                                                        \
    } while (0)

// Pairs of products a 32-bit sum takes: 16 (q - 1)^2 < 2^32 for every odd q.
#define W16_WIDE_PAIRS 8

// The largest extension degree the word functions take.
#define W16_MAX_D FIELD_MAX_STACK_D

// --- scalars ------------------------------------------------------------------

// x mod q, for any 32-bit x.
W16_INLINE uint32_t mod_w16_reduce(uint32_t x, Modulus mod)
{
    const uint32_t q = (uint32_t)mod->q;
    const uint32_t r = x - (uint32_t)(((uint64_t)x * mod->w16.inv) >> 32) * q;
    return r >= q ? r - q : r;
}

// floor(s 2^16 / q) for s in [0, q): the constant of a product by s in Shoup form.
W16_INLINE uint32_t mod_w16_shoup(uint32_t s, Modulus mod)
{
    const uint32_t q = (uint32_t)mod->q, x = s << 16;
    const uint32_t h = (uint32_t)(((uint64_t)x * mod->w16.inv) >> 32);
    return h + (x - h * q >= q);
}

#if VFHE_HAVE_AVX512BW

// === 32 lanes =================================================================

typedef __m512i W16;
#define W16_LANES 32

// The first `live` words from p, the other lanes zero. A `live` of W16_LANES or
// more is a plain load; memory past `live` is not read.
W16_INLINE W16 w16_load(const uint16_t *p, uint64_t live)
{
    if (live >= W16_LANES)
        return _mm512_loadu_si512((const void *)p);
    if (live == 0)
        return _mm512_setzero_si512();
    return _mm512_maskz_loadu_epi16((__mmask32)((1u << live) - 1), (const void *)p);
}

// The first `live` lanes of v to p; memory past them is not written.
W16_INLINE void w16_store(uint16_t *p, uint64_t live, W16 v)
{
    if (live >= W16_LANES)
        _mm512_storeu_si512((void *)p, v);
    else if (live != 0)
        _mm512_mask_storeu_epi16((void *)p, (__mmask32)((1u << live) - 1), v);
}

W16_INLINE W16 w16_set1(uint32_t x) { return _mm512_set1_epi16((short)x); }
W16_INLINE W16 w16_zero(void) { return _mm512_setzero_si512(); }

// x in [0, 2m) to [0, m), for a multiple m of q: the wrapped difference is the
// larger unsigned word exactly when x < m.
W16_INLINE W16 w16_reduce_once(W16 x, W16 m) { return _mm512_min_epu16(x, _mm512_sub_epi16(x, m)); }

W16_INLINE W16 w16_add(W16 a, W16 b, W16 q) { return w16_reduce_once(_mm512_add_epi16(a, b), q); }

W16_INLINE W16 w16_sub(W16 a, W16 b, W16 q)
{
    const W16 d = _mm512_sub_epi16(a, b);
    return _mm512_min_epu16(d, _mm512_add_epi16(d, q));
}

// a - b mod q as a value in (0, 2q), the cheapest input w16_ext_scale takes.
W16_INLINE W16 w16_sub_lazy(W16 a, W16 b, W16 q)
{
    return _mm512_add_epi16(_mm512_sub_epi16(a, b), q);
}

// The field's constants, one value in every lane.
typedef struct
{
    W16 q, q2;       // q and 2q
    W16 shift;       // 2^(16 - bits(q))
    W16 m1, m2;      // the Barrett multipliers of one product and of a sum of two
    __mmask32 twice; // all lanes when one product takes 4y in place of 2y
    // Plantard's constants of the product by w (see w16_mul_w).
    W16 w_low, w_high, w_round;
} W16Field;

W16_INLINE W16Field w16_field(Modulus mod, uint64_t w)
{
    const uint64_t q = mod->q;
    const uint64_t neg = (q - ((w % q) << 32) % q) % q;
    const uint32_t c = (uint32_t)neg * mod->w16.q_inverse;
    W16Field F;
    F.q = w16_set1((uint32_t)q);
    F.q2 = w16_set1((uint32_t)(2 * q));
    F.shift = w16_set1(mod->w16.shift);
    F.m1 = w16_set1(mod->w16.m1);
    F.m2 = w16_set1(mod->w16.m2);
    F.twice = mod->w16.twice ? 0xffffffffu : 0;
    F.w_low = w16_set1(c & 0xffff);
    F.w_high = w16_set1((c >> 16) + ((c >> 15) & 1));
    F.w_round = w16_set1((uint32_t)(32768 / q));
    return F;
}

// x in [0, 4q) to [0, q).
W16_INLINE W16 w16_reduce_twice(W16 x, const W16Field *F)
{
    return w16_reduce_once(w16_reduce_once(x, F->q2), F->q);
}

// x w mod q for x in [0, 2q), canonical without a conditional subtraction:
// Plantard multiplication by a constant (ePrint 2026/1743, Thm. 5.7), q odd.
W16_INLINE W16 w16_mul_w(W16 x, const W16Field *F)
{
    const W16 t =
        _mm512_add_epi16(_mm512_mulhi_epi16(x, F->w_low), _mm512_mullo_epi16(x, F->w_high));
    return _mm512_mulhi_epu16(_mm512_add_epi16(t, F->w_round), F->q);
}

// x y mod q for x, y in [0, q). The quotient is one short at most, given the
// factor 2 or 4 on y that the modulus calls for.
W16_INLINE W16 w16_mul(W16 x, W16 y, const W16Field *F)
{
    const W16 y2 = _mm512_add_epi16(y, y);
    const W16 t = _mm512_mulhi_epu16(_mm512_mullo_epi16(x, F->shift),
                                     _mm512_mask_add_epi16(y2, F->twice, y2, y2));
    const W16 h = _mm512_mulhi_epu16(t, F->m1);
    return w16_reduce_once(_mm512_sub_epi16(_mm512_mullo_epi16(x, y), _mm512_mullo_epi16(h, F->q)),
                           F->q);
}

// c = a b in F_q[x]/(x^d - w), lane by lane. c may be a or b.
//
// Coefficient k is sum_i a_i Y_(k - i), with Y_j = b_j for j >= 0 and w b_(j + d)
// below. Products go two to a quotient, so a pair's remainder is below 4q; it is
// brought below 2q before it is added to the pairs so far.
W16_INLINE void w16_ext_mul(W16 *c, const W16 *a, const W16 *b, const uint64_t d, const W16Field *F)
{
    if (d == 1)
    {
        c[0] = w16_mul(a[0], b[0], F);
        return;
    }
    // Y[j + d - 1] is Y_j above; T is 2 Y and A is a shift.
    W16 A[W16_MAX_D], Y[2 * W16_MAX_D - 1], T[2 * W16_MAX_D - 1], out[W16_MAX_D];
    W16_EACH(d, uint64_t i = 0, i < d, i++, { A[i] = _mm512_mullo_epi16(a[i], F->shift); });
    W16_EACH(2 * d - 1, uint64_t j = 0, j < 2 * d - 1, j++, {
        Y[j] = j >= d - 1 ? b[j - (d - 1)] : w16_mul_w(b[j + 1], F);
        T[j] = _mm512_add_epi16(Y[j], Y[j]);
    });
    W16_EACH(d, uint64_t k = 0, k < d, k++, {
        const uint64_t top = k + d - 1;
        W16 sum = w16_zero();
        W16_EACH(d, uint64_t i = 0, i < d, i += 2, {
            W16 lo = _mm512_mullo_epi16(a[i], Y[top - i]);
            W16 t = _mm512_mulhi_epu16(A[i], T[top - i]);
            if (i + 1 < d)
            {
                lo = _mm512_add_epi16(lo, _mm512_mullo_epi16(a[i + 1], Y[top - i - 1]));
                t = _mm512_add_epi16(t, _mm512_mulhi_epu16(A[i + 1], T[top - i - 1]));
            }
            const W16 pair =
                _mm512_sub_epi16(lo, _mm512_mullo_epi16(_mm512_mulhi_epu16(t, F->m2), F->q));
            if (d == 2)
                sum = pair;
            else
            {
                const W16 reduced = w16_reduce_once(pair, F->q2);
                sum = i == 0 ? reduced : _mm512_add_epi16(sum, reduced);
                if (i != 0 && i + 2 < d)
                    sum = w16_reduce_once(sum, F->q2);
            }
        });
        out[k] = w16_reduce_twice(sum, F);
    });
    W16_EACH(d, uint64_t k = 0, k < d, k++, { c[k] = out[k]; });
}

// One element s of the extension, prepared for products by it: s[j + d - 1] is
// s_j for j >= 0 and w s_(j + d) below, each with its Shoup constant.
typedef struct
{
    W16 s[2 * W16_MAX_D - 1], shoup[2 * W16_MAX_D - 1];
} W16Multiplier;

W16_INLINE void w16_multiplier_set(W16Multiplier *M, uint64_t j, uint32_t value, Modulus mod)
{
    M->s[j] = w16_set1(value);
    M->shoup[j] = w16_set1(mod_w16_shoup(value, mod));
}

// The multiplier stored in a table entry of 2 (2d - 1) words: the values, in the
// order of W16Multiplier, and then their Shoup constants.
W16_INLINE void w16_multiplier_load(W16Multiplier *M, const uint16_t *table, const uint64_t d)
{
    W16_EACH(2 * d - 1, uint64_t j = 0, j < 2 * d - 1, j++, {
        M->s[j] = w16_set1(table[j]);
        M->shoup[j] = w16_set1(table[2 * d - 1 + j]);
    });
}

// x s for one lane-constant s, as a value below 1.25 q (x < q) or 1.5 q (x < 2q).
W16_INLINE W16 w16_shoup_lazy(W16 x, W16 s, W16 shoup, W16 q)
{
    return _mm512_sub_epi16(_mm512_mullo_epi16(x, s),
                            _mm512_mullo_epi16(_mm512_mulhi_epu16(x, shoup), q));
}

// x s_j mod q for x in [0, q), with s_j entry j of the multiplier.
W16_INLINE W16 w16_scale_by(W16 x, const W16Multiplier *M, uint64_t j, const W16Field *F)
{
    return w16_reduce_once(w16_shoup_lazy(x, M->s[j], M->shoup[j], F->q), F->q);
}

// c = acc + x s in F_q[x]/(x^d - w), or c = x s where `acc` is NULL; `acc` is
// canonical, and x is canonical or, with an acc, may be below 2q. c may be x or acc.
//
// The terms of a coefficient share one multiplication by q while their sum is
// below 4q: two on top of a canonical value, one on top of a value below 2q, or
// three with nothing below them.
W16_INLINE void w16_ext_scale(W16 *c, const W16 *acc, const W16 *x, const W16Multiplier *M,
                              const uint64_t d, const W16Field *F)
{
    const uint64_t first = acc ? 2 : 3; // terms in the first group
    W16 out[W16_MAX_D];
    W16_EACH(d, uint64_t k = 0, k < d, k++, {
        W16 sum = acc ? acc[k] : w16_zero(), h = w16_zero();
        W16_EACH(d, uint64_t i = 0, i < d, i++, {
            const uint64_t j = k + d - 1 - i, done = i + 1, left = d - done;
            sum = _mm512_add_epi16(sum, _mm512_mullo_epi16(x[i], M->s[j]));
            h = _mm512_add_epi16(h, _mm512_mulhi_epu16(x[i], M->shoup[j]));
            if (left != 0 && (done < first || (done - first) % 2 != 0))
                continue;
            sum = _mm512_sub_epi16(sum, _mm512_mullo_epi16(h, F->q));
            h = w16_zero();
            if (d == 1 && !acc)
                sum = w16_reduce_once(sum, F->q);
            else if (left == 1)
                sum = w16_reduce_once(sum, F->q2);
            else
                sum = w16_reduce_twice(sum, F);
        });
        out[k] = sum;
    });
    W16_EACH(d, uint64_t k = 0, k < d, k++, { c[k] = out[k]; });
}

// The lane numbers of the even positions of 64 consecutive words.
W16_INLINE W16 w16_even_positions(void)
{
    return _mm512_set_epi16(62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32, 30, 28,
                            26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
}

// The pairs of the 64 words (x0, x1): lane i of u is word 2i, of v word 2i + 1.
W16_INLINE void w16_split_pairs(W16 *u, W16 *v, W16 x0, W16 x1)
{
    const W16 even = w16_even_positions();
    *u = _mm512_permutex2var_epi16(x0, even, x1);
    *v = _mm512_permutex2var_epi16(x0, _mm512_add_epi16(even, w16_set1(1)), x1);
}

// `live` pairs (p[2i], p[2i + 1]) as two words; lanes past them are zero.
W16_INLINE void w16_load_pairs(W16 *u, W16 *v, const uint16_t *p, uint64_t live)
{
    const W16 x0 = w16_load(p, 2 * live);
    const W16 x1 = w16_load(p + W16_LANES, 2 * live > W16_LANES ? 2 * live - W16_LANES : 0);
    w16_split_pairs(u, v, x0, x1);
}

// p[2i] = u_i and p[2i + 1] = v_i for the first `live` lanes.
W16_INLINE void w16_store_pairs(uint16_t *p, uint64_t live, W16 u, W16 v)
{
    const W16 low = _mm512_set_epi16(47, 15, 46, 14, 45, 13, 44, 12, 43, 11, 42, 10, 41, 9, 40, 8,
                                     39, 7, 38, 6, 37, 5, 36, 4, 35, 3, 34, 2, 33, 1, 32, 0);
    w16_store(p, 2 * live, _mm512_permutex2var_epi16(u, low, v));
    w16_store(p + W16_LANES, 2 * live > W16_LANES ? 2 * live - W16_LANES : 0,
              _mm512_permutex2var_epi16(u, _mm512_add_epi16(low, w16_set1(16)), v));
}

// A sum of products kept lane by lane, not reduced: lane i of the 32 is a 32-bit
// value, in `low` or in `high` by the half of its 128-bit lane it came from. A
// multiply-add takes two products at a time, of terms interleaved lane by lane.
typedef struct
{
    __m512i low, high;
} W16Wide;

W16_INLINE W16Wide w16_interleave(W16 a, W16 b)
{
    return (W16Wide){_mm512_unpacklo_epi16(a, b), _mm512_unpackhi_epi16(a, b)};
}
W16_INLINE W16Wide w16_wide_zero(void)
{
    return (W16Wide){_mm512_setzero_si512(), _mm512_setzero_si512()};
}
// S + x0 y0 + x1 y1, for x and y interleaved pairs of terms. At most
// W16_WIDE_PAIRS pairs fit between two reductions.
W16_INLINE W16Wide w16_wide_add(W16Wide S, W16Wide x, W16Wide y)
{
    return (W16Wide){_mm512_add_epi32(S.low, _mm512_madd_epi16(x.low, y.low)),
                     _mm512_add_epi32(S.high, _mm512_madd_epi16(x.high, y.high))};
}
// The pair of constants (s0, s1), packed as s0 + 2^16 s1, in every lane.
W16_INLINE W16Wide w16_constant_pair(uint32_t packed)
{
    const __m512i s = _mm512_set1_epi32((int)packed);
    return (W16Wide){s, s};
}

// A sum of products over all lanes and many words, not reduced. `low` holds
// sixteen 32-bit sums of adjacent products; w16_sum_widen moves them into the
// 64-bit sums `wide` before they can overflow.
typedef struct
{
    __m512i low, wide;
} W16Sum;

W16_INLINE W16Sum w16_sum_zero(void)
{
    return (W16Sum){_mm512_setzero_si512(), _mm512_setzero_si512()};
}
W16_INLINE __m512i w16_sum_step(__m512i low, W16 x, W16 y)
{
    return _mm512_add_epi32(low, _mm512_madd_epi16(x, y));
}
W16_INLINE void w16_sum_widen(W16Sum *S)
{
    const __m512i even = _mm512_and_si512(S->low, _mm512_set1_epi64(0xffffffff));
    S->wide = _mm512_add_epi64(S->wide, _mm512_add_epi64(even, _mm512_srli_epi64(S->low, 32)));
    S->low = _mm512_setzero_si512();
}
// The value of a widened sum.
W16_INLINE uint64_t w16_sum_total(const W16Sum *S)
{
    return (uint64_t)_mm512_reduce_add_epi64(S->wide);
}
// The steps one 32-bit sum takes between two widenings; at least 8.
W16_INLINE uint64_t w16_sum_steps(uint64_t q) { return 0xffffffffULL / (2 * (q - 1) * (q - 1)); }

#else // !VFHE_HAVE_AVX512BW

// === one residue ==============================================================
//
// The same functions on one residue in a uint32_t. A sum of up to sixteen
// products of values below 2^14 fits 32 bits, so every coefficient takes one
// reduction. Nothing is lazy: where the vector form allows a value below 2q,
// this one is canonical.

typedef uint32_t W16;
#define W16_LANES 1

W16_INLINE W16 w16_load(const uint16_t *p, uint64_t live) { return live ? *p : 0; }
W16_INLINE void w16_store(uint16_t *p, uint64_t live, W16 v)
{
    if (live)
        *p = (uint16_t)v;
}
W16_INLINE W16 w16_set1(uint32_t x) { return x; }
W16_INLINE W16 w16_add(W16 a, W16 b, W16 q)
{
    const uint32_t s = a + b;
    return s >= q ? s - q : s;
}
W16_INLINE W16 w16_sub(W16 a, W16 b, W16 q) { return a >= b ? a - b : a + q - b; }
W16_INLINE W16 w16_sub_lazy(W16 a, W16 b, W16 q) { return w16_sub(a, b, q); }

typedef struct
{
    W16 q;
    uint32_t w;
    Modulus mod;
} W16Field;

W16_INLINE W16Field w16_field(Modulus mod, uint64_t w)
{
    return (W16Field){(uint32_t)mod->q, (uint32_t)(w % mod->q), mod};
}

W16_INLINE W16 w16_mul(W16 x, W16 y, const W16Field *F) { return mod_w16_reduce(x * y, F->mod); }
W16_INLINE W16 w16_mul_w(W16 x, const W16Field *F) { return mod_w16_reduce(x * F->w, F->mod); }

typedef struct
{
    W16 s[2 * W16_MAX_D - 1];
} W16Multiplier;

W16_INLINE void w16_multiplier_set(W16Multiplier *M, uint64_t j, uint32_t value, Modulus mod)
{
    (void)mod;
    M->s[j] = value;
}
W16_INLINE W16 w16_scale_by(W16 x, const W16Multiplier *M, uint64_t j, const W16Field *F)
{
    return mod_w16_reduce(x * M->s[j], F->mod);
}
W16_INLINE void w16_multiplier_load(W16Multiplier *M, const uint16_t *table, const uint64_t d)
{
    for (uint64_t j = 0; j < 2 * d - 1; j++)
        M->s[j] = table[j];
}

W16_INLINE void w16_ext_scale(W16 *c, const W16 *acc, const W16 *x, const W16Multiplier *M,
                              const uint64_t d, const W16Field *F)
{
    W16 out[W16_MAX_D];
    W16_EACH(d, uint64_t k = 0, k < d, k++, {
        uint32_t sum = 0;
        W16_EACH(d, uint64_t i = 0, i < d, i++, { sum += x[i] * M->s[k + d - 1 - i]; });
        out[k] = mod_w16_reduce(sum, F->mod);
    });
    W16_EACH(d, uint64_t k = 0, k < d, k++,
             { c[k] = acc ? w16_add(acc[k], out[k], F->q) : out[k]; });
}

W16_INLINE void w16_ext_mul(W16 *c, const W16 *a, const W16 *b, const uint64_t d, const W16Field *F)
{
    W16Multiplier M;
    W16_EACH(2 * d - 1, uint64_t j = 0, j < 2 * d - 1, j++,
             { M.s[j] = j >= d - 1 ? b[j - (d - 1)] : mod_w16_reduce(F->w * b[j + 1], F->mod); });
    w16_ext_scale(c, NULL, a, &M, d, F);
}

W16_INLINE void w16_split_pairs(W16 *u, W16 *v, W16 x0, W16 x1)
{
    *u = x0;
    *v = x1;
}
W16_INLINE void w16_load_pairs(W16 *u, W16 *v, const uint16_t *p, uint64_t live)
{
    *u = live ? p[0] : 0;
    *v = live ? p[1] : 0;
}
W16_INLINE void w16_store_pairs(uint16_t *p, uint64_t live, W16 u, W16 v)
{
    if (live)
    {
        p[0] = (uint16_t)u;
        p[1] = (uint16_t)v;
    }
}

typedef struct
{
    uint32_t a, b;
} W16Wide; // an interleaved pair, or in `a` a sum of products
W16_INLINE W16Wide w16_interleave(W16 a, W16 b) { return (W16Wide){a, b}; }
W16_INLINE W16Wide w16_wide_zero(void) { return (W16Wide){0, 0}; }
W16_INLINE W16Wide w16_wide_add(W16Wide S, W16Wide x, W16Wide y)
{
    return (W16Wide){S.a + x.a * y.a + x.b * y.b, 0};
}
W16_INLINE W16Wide w16_constant_pair(uint32_t packed)
{
    return (W16Wide){packed & 0xffff, packed >> 16};
}

typedef struct
{
    uint64_t low;
} W16Sum;
W16_INLINE W16Sum w16_sum_zero(void) { return (W16Sum){0}; }
W16_INLINE uint64_t w16_sum_step(uint64_t low, W16 x, W16 y) { return low + (uint64_t)(x * y); }
W16_INLINE void w16_sum_widen(W16Sum *S) { (void)S; }
W16_INLINE uint64_t w16_sum_total(const W16Sum *S) { return S->low; }
// A 64-bit sum of products below 2^28 takes 2^36 of them.
W16_INLINE uint64_t w16_sum_steps(uint64_t q)
{
    (void)q;
    return 1ULL << 36;
}

#endif // VFHE_HAVE_AVX512BW

// --- both widths ----------------------------------------------------------------

// Reduces words given by their 16-bit limbs: c[j] is 2^(16 j) mod q, with its Shoup
// constant. A Shoup product takes any 16-bit operand, so limbs need no reduction.
typedef struct
{
    W16Multiplier M; // entries 0 .. 3
    W16Field F;
} W16Limbs;

W16_INLINE W16Limbs w16_limbs(Modulus mod)
{
    W16Limbs L;
    L.F = w16_field(mod, 0);
    for (uint64_t j = 0; j < 4; j++)
        w16_multiplier_set(&L.M, j, (uint32_t)((1ULL << (16 * j)) % mod->q), mod);
    return L;
}

#if VFHE_HAVE_AVX512BW
// l0 + 2^16 l1 mod q as a value below 2q; `at` 2 gives 2^32 (l0 + 2^16 l1).
W16_INLINE W16 w16_reduce_limb_pair(W16 l0, W16 l1, int at, const W16Limbs *L)
{
    const W16 h = _mm512_add_epi16(_mm512_mulhi_epu16(l0, L->M.shoup[at]),
                                   _mm512_mulhi_epu16(l1, L->M.shoup[at + 1]));
    const W16 low = at == 0 ? l0 : _mm512_mullo_epi16(l0, L->M.s[at]); // 2^0 is 1
    const W16 s = _mm512_add_epi16(low, _mm512_mullo_epi16(l1, L->M.s[at + 1]));
    return w16_reduce_once(_mm512_sub_epi16(s, _mm512_mullo_epi16(h, L->F.q)), L->F.q2);
}
// The residues of the sums in S, lanes back in order.
W16_INLINE W16 w16_wide_reduce(W16Wide S, const W16Limbs *L)
{
    const __m512i mask = _mm512_set1_epi32(0xffff);
    const W16 l0 =
        _mm512_packus_epi32(_mm512_and_si512(S.low, mask), _mm512_and_si512(S.high, mask));
    const W16 l1 = _mm512_packus_epi32(_mm512_srli_epi32(S.low, 16), _mm512_srli_epi32(S.high, 16));
    return w16_reduce_once(w16_reduce_limb_pair(l0, l1, 0, L), L->F.q);
}
#else
W16_INLINE W16 w16_wide_reduce(W16Wide S, const W16Limbs *L)
{
    return mod_w16_reduce(S.a, L->F.mod);
}
#endif

// The multiplier of one element s, d coefficients of any 64-bit values.
W16_INLINE void w16_multiplier(W16Multiplier *M, const uint64_t *s, const uint64_t d, uint64_t w,
                               Modulus mod)
{
    const uint32_t w_mod_q = (uint32_t)(w % mod->q);
    W16_EACH(d, uint64_t i = 0, i < d, i++, {
        const uint32_t value = (uint32_t)(s[i] < mod->q ? s[i] : s[i] % mod->q);
        w16_multiplier_set(M, i + d - 1, value, mod);
        if (i > 0)
            w16_multiplier_set(M, i - 1, mod_w16_reduce(w_mod_q * value, mod), mod);
    });
}

// Runs the statement given last over [begin, end) in steps of W16_LANES. It sees
// the position `i` and `live`, the positions it covers: W16_LANES for a whole
// word, a constant the loads and stores fold on, and what is left for the last.
#define W16_FOR_EACH_WORD(i, live, begin, end, ...)                                                \
    do                                                                                             \
    {                                                                                              \
        const uint64_t w16_end_ = (end);                                                           \
        uint64_t i = (begin);                                                                      \
        for (; i + W16_LANES <= w16_end_; i += W16_LANES)                                          \
        {                                                                                          \
            const uint64_t live = W16_LANES;                                                       \
            __VA_ARGS__                                                                            \
        }                                                                                          \
        if (W16_LANES > 1 && i < w16_end_)                                                         \
        {                                                                                          \
            const uint64_t live = w16_end_ - i;                                                    \
            __VA_ARGS__                                                                            \
        }                                                                                          \
    } while (0)

#endif // VFHE_MOD_W16_H
