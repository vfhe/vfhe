// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
#include <alloc.h>
#include <arith.h>
#include <assert.h>
#include <inttypes.h>
#include <string.h>

#include "arith_internal.h"

#if VFHE_HAVE_AVX512IFMA

/* A copy of the modulus that no store to an output can alias, so that its
   constants stay in registers. */
#define LOCAL_MODULUS(mod)                                                                         \
    const struct _Modulus mod##_copy = *(mod);                                                     \
    (mod) = (Modulus) & mod##_copy

static inline __m512i _mm512_hexl_reduce_prod_50(__m512i v_prod_hi, __m512i v_prod_lo, Modulus mod)
{
    const __m512i zero = _mm512_setzero_si512();
    const __m512i low52b_mask = _mm512_set1_epi64((1ULL << 52) - 1);
    const __m512i q_vec = _mm512_set1_epi64(mod->q);
    const __m512i neg_q_vec = _mm512_set1_epi64(-(int64_t)mod->q);
    const __m512i m_ifma = _mm512_set1_epi64(mod->ifma_barr_lo);

    const uint64_t shift = mod->ifma_prod_right_shift;
    const __m128i v_shift = _mm_cvtsi64_si128(shift);
    const __m128i v_shift_rev = _mm_cvtsi64_si128(52 - shift);

    __m512i c1 = _mm512_or_si512(_mm512_srl_epi64(v_prod_lo, v_shift),
                                 _mm512_sll_epi64(v_prod_hi, v_shift_rev));

    __m512i q_hat = _mm512_madd52hi_epu64(zero, c1, m_ifma);
    __m512i v_result = _mm512_madd52lo_epu64(v_prod_lo, q_hat, neg_q_vec);
    v_result = _mm512_and_epi64(v_result, low52b_mask);

    __m512i r2 = _mm512_sub_epi64(v_result, q_vec);
    return _mm512_min_epu64(v_result, r2);
}

static inline __m512i _mm512_hexl_reduce_64b_50(__m512i v, Modulus mod)
{
    const __m512i zero = _mm512_setzero_si512();
    const __m512i low52b_mask = _mm512_set1_epi64((1ULL << 52) - 1);
    const __m512i q_vec = _mm512_set1_epi64(mod->q);
    const __m512i neg_q_vec = _mm512_set1_epi64(-(int64_t)mod->q);
    const __m512i m_ifma = _mm512_set1_epi64(mod->ifma_barr_lo);

    const uint64_t shift = mod->ifma_prod_right_shift;
    const __m128i v_shift = _mm_cvtsi64_si128(shift);

    __m512i c1 = _mm512_srl_epi64(v, v_shift);

    __m512i q_hat = _mm512_madd52hi_epu64(zero, c1, m_ifma);
    __m512i v_result = _mm512_madd52lo_epu64(v, q_hat, neg_q_vec);
    v_result = _mm512_and_epi64(v_result, low52b_mask);

    __m512i r2 = _mm512_sub_epi64(v_result, q_vec);
    return _mm512_min_epu64(v_result, r2);
}

static inline __m512i _mm512_hexl_reduce_epi64(__m512i v_hi, __m512i v_lo, Modulus mod)
{
    const __m512i zero = _mm512_setzero_si512();
    const __m512i low52b_mask = _mm512_set1_epi64((1ULL << 52) - 1);
    const __m512i q_vec = _mm512_set1_epi64(mod->q);
    const __m512i neg_q_vec = _mm512_set1_epi64(-(int64_t)mod->q);
    const __m512i m_ifma = _mm512_set1_epi64(mod->ifma_barr_lo);
    const __m512i v_w1 = _mm512_set1_epi64(mod->mp_w1);

    __m512i v2_hi = _mm512_madd52hi_epu64(zero, v_hi, v_w1);
    __m512i v2_lo = _mm512_madd52lo_epu64(v_lo, v_hi, v_w1);
    __m512i v3_hi = _mm512_madd52hi_epu64(zero, v2_hi, v_w1);
    __m512i v3_lo = _mm512_madd52lo_epu64(v2_lo, v2_hi, v_w1);

    v3_hi = _mm512_add_epi64(v3_hi, _mm512_srli_epi64(v3_lo, 52));
    v3_lo = _mm512_and_epi64(v3_lo, low52b_mask);

    const uint64_t shift = mod->ifma_prod_right_shift;
    const __m128i v_shift = _mm_cvtsi64_si128(shift);
    const __m128i v_shift_rev = _mm_cvtsi64_si128(52 - shift);

    __m512i c1 =
        _mm512_or_si512(_mm512_srl_epi64(v3_lo, v_shift), _mm512_sll_epi64(v3_hi, v_shift_rev));

    __m512i q_hat = _mm512_madd52hi_epu64(zero, c1, m_ifma);
    __m512i v_result = _mm512_madd52lo_epu64(v3_lo, q_hat, neg_q_vec);
    v_result = _mm512_and_epi64(v_result, low52b_mask);

    __m512i r2 = _mm512_sub_epi64(v_result, q_vec);
    __m512i res = _mm512_min_epu64(v_result, r2);
    __m512i r3 = _mm512_sub_epi64(res, q_vec);
    return _mm512_min_epu64(res, r3);
}

void mod_eltwise_mul_50(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n, Modulus mod)
{
    LOCAL_MODULUS(mod);
    const __m512i *in1v = (const __m512i *)in1;
    const __m512i *in2v = (const __m512i *)in2;
    __m512i *outv = (__m512i *)out;
    const __m512i zero = _mm512_setzero_si512();
    const size_t n_vec = n / 8;
    for (size_t i = 0; i < n_vec; i++)
    {
        __m512i v_op1 = in1v[i];
        __m512i v_op2 = in2v[i];
        __m512i v_prod_hi = _mm512_madd52hi_epu64(zero, v_op1, v_op2);
        __m512i v_prod_lo = _mm512_madd52lo_epu64(zero, v_op1, v_op2);
        outv[i] = _mm512_hexl_reduce_prod_50(v_prod_hi, v_prod_lo, mod);
    }
}

/* out += sum_t a[t] * b[t] (mod q), with one reduction per element. A product of two values below
 * q < 2^50 has a low 52-bit half and a high half below q^2 / 2^52; madd52lo and madd52hi add them
 * to two 64-bit sums, which hold up to MOD_INNER_PRODUCT_MAX_TERMS terms. With the low sum's carry
 * moved up the total is H 2^52 + L, L < 2^52, reduced as (H mod q) (2^52 mod q) + (L mod q). Each
 * of those three reductions takes a value below (q - 1)^2, as _mm512_hexl_reduce_prod_50
 * requires; for L that needs q > 2^26, so the dispatcher keeps smaller moduli on per-term
 * products. */

// acc + (hi 2^52 + lo) mod q, for the two sums above.
static inline __m512i inner_product_reduce_50(__m512i lo, __m512i hi, __m512i acc, Modulus mod)
{
    const __m512i zero = _mm512_setzero_si512();
    const __m512i low52b_mask = _mm512_set1_epi64((1ULL << 52) - 1);
    const __m512i q_vec = _mm512_set1_epi64(mod->q);
    const __m512i w1 = _mm512_set1_epi64(mod->mp_w1); // 2^52 mod q
    hi = _mm512_add_epi64(hi, _mm512_srli_epi64(lo, 52));
    lo = _mm512_and_epi64(lo, low52b_mask);
    const __m512i h = _mm512_hexl_reduce_prod_50(_mm512_srli_epi64(hi, 52),
                                                 _mm512_and_epi64(hi, low52b_mask), mod);
    const __m512i folded = _mm512_hexl_reduce_prod_50(_mm512_madd52hi_epu64(zero, h, w1),
                                                      _mm512_madd52lo_epu64(zero, h, w1), mod);
    __m512i res = _mm512_add_epi64(folded, _mm512_hexl_reduce_prod_50(zero, lo, mod));
    res = _mm512_min_epu64(res, _mm512_sub_epi64(res, q_vec));
    res = _mm512_add_epi64(res, acc);
    return _mm512_min_epu64(res, _mm512_sub_epi64(res, q_vec));
}

/* Linear combinations for an output group: the inner product above, with one operand of each
   product a matrix entry broadcast to every lane.

   A register tile covers the group's outputs by COMBINATION_TILE_VECTORS vectors of coefficients
   and keeps its sums in registers: a low and a high half for each output vector. For each listed
   term it loads the term's vectors and one entry per output, and issues two madd52 for every pair
   of an entry and a vector. The sums hold at most MOD_INNER_PRODUCT_MAX_TERMS terms and are
   reduced into the outputs once.

   While it sums a term, a register tile prefetches the coefficients it will read
   COMBINATION_PREFETCH_TERMS terms later in the list: consecutive terms are inputs far apart in
   memory, which the hardware prefetchers do not follow. */
#define COMBINATION_TILE_VECTORS 4
#define COMBINATION_PREFETCH_TERMS 8

/* `scale` and `fma` multiply by a scalar that does not vary over the array,
   and a fixed operand is what Shoup's form needs: precompute
   s' = floor(s * 2^52 / q) once, and the reduction per element is a
   multiply-high, a multiply and a subtract. The general two-varying-operand
   Barrett that `mul` must use is not needed here. One 128-bit divide per call
   sets s' up.

   Both madd52 operands stay under 2^52 as the instruction requires: s and a
   are below q < 2^50, and s' below 2^52 because s < q. The 52-bit mask is
   exact because the value it truncates, s*a - q_hat*q, is in [0, 2q), which
   one conditional subtract then brings into [0, q). */
static inline __m512i shoup_mul_50(__m512i a, __m512i s, __m512i sp, __m512i q_vec,
                                   __m512i neg_q_vec)
{
    const __m512i zero = _mm512_setzero_si512();
    const __m512i low52b_mask = _mm512_set1_epi64((1ULL << 52) - 1);
    const __m512i q_hat = _mm512_madd52hi_epu64(zero, sp, a);
    const __m512i res = _mm512_and_epi64(
        _mm512_madd52lo_epu64(_mm512_madd52lo_epu64(zero, s, a), q_hat, neg_q_vec), low52b_mask);
    return _mm512_min_epu64(res, _mm512_sub_epi64(res, q_vec));
}

void mod_eltwise_scale_50(uint64_t *out, uint64_t *in, uint64_t scale, uint64_t n, Modulus mod)
{
    const __m512i *inv = (const __m512i *)in;
    __m512i *outv = (__m512i *)out;
    const uint64_t s = modq(scale, mod);
    const __m512i v_s = _mm512_set1_epi64(s);
    const __m512i v_sp = _mm512_set1_epi64((uint64_t)(((unsigned __int128)s << 52) / mod->q));
    const __m512i q_vec = _mm512_set1_epi64(mod->q);
    const __m512i neg_q_vec = _mm512_set1_epi64(-(int64_t)mod->q);
    const size_t n_vec = n / 8;
    for (size_t i = 0; i < n_vec; i++)
    {
        outv[i] = shoup_mul_50(inv[i], v_s, v_sp, q_vec, neg_q_vec);
    }
}

void mod_eltwise_fma_50(uint64_t *out, uint64_t *in, uint64_t scale, uint64_t n, Modulus mod)
{
    __m512i *outv = (__m512i *)out;
    const __m512i *inv = (const __m512i *)in;
    const uint64_t s = modq(scale, mod);
    const __m512i v_s = _mm512_set1_epi64(s);
    const __m512i v_sp = _mm512_set1_epi64((uint64_t)(((unsigned __int128)s << 52) / mod->q));
    const __m512i q_vec = _mm512_set1_epi64(mod->q);
    const __m512i neg_q_vec = _mm512_set1_epi64(-(int64_t)mod->q);
    const size_t n_vec = n / 8;
    for (size_t i = 0; i < n_vec; i++)
    {
        __m512i res = _mm512_add_epi64(outv[i], shoup_mul_50(inv[i], v_s, v_sp, q_vec, neg_q_vec));
        outv[i] = _mm512_min_epu64(res, _mm512_sub_epi64(res, q_vec));
    }
}

static void lifted_combination_50_generic(uint64_t *out, const uint64_t *const *in,
                                          const uint64_t *q_in, const uint64_t *scale, uint64_t m,
                                          bool centered, uint64_t n, Modulus mod)
{
    const uint64_t p = mod->q;
    uint64_t s[MOD_COMBINATION_MAX_TERMS], sp[MOD_COMBINATION_MAX_TERMS];
    uint64_t half[MOD_COMBINATION_MAX_TERMS], h[MOD_COMBINATION_MAX_TERMS];
    assert(m <= MOD_COMBINATION_MAX_TERMS);
    for (uint64_t t = 0; t < m; t++)
    {
        assert(q_in[t] < (1ULL << 52));
        s[t] = modq(scale[t], mod);
        sp[t] = (uint64_t)(((unsigned __int128)s[t] << 52) / p);
        half[t] = centered ? q_in[t] >> 1 : UINT64_MAX;
        h[t] = negate_modq(mul_modq(s[t], modq(q_in[t], mod), mod), p);
    }
    const __m512i zero = _mm512_setzero_si512();
    const __m512i low52b_mask = _mm512_set1_epi64((1ULL << 52) - 1);
    const __m512i neg_p = _mm512_set1_epi64(-(int64_t)p);
    // A copy no store to `out` can alias, so its constants stay in registers.
    struct _Modulus m_copy = *mod;
    for (uint64_t j = 0; j < n; j += 8)
    {
        // Each term is a lazy Shoup product in [0, 2p) plus the centering
        // correction, below 3p < 2^52, so the 64-bit lanes sum them all
        // without reducing until the end.
        __m512i acc = zero;
        for (uint64_t t = 0; t < m; t++)
        {
            const __m512i v = _mm512_loadu_si512((const void *)(in[t] + j));
            const __m512i q_hat = _mm512_madd52hi_epu64(zero, _mm512_set1_epi64(sp[t]), v);
            const __m512i r = _mm512_and_epi64(
                _mm512_madd52lo_epu64(_mm512_madd52lo_epu64(zero, _mm512_set1_epi64(s[t]), v),
                                      q_hat, neg_p),
                low52b_mask);
            const __mmask8 above = _mm512_cmpgt_epu64_mask(v, _mm512_set1_epi64(half[t]));
            acc = _mm512_add_epi64(acc, r);
            acc = _mm512_mask_add_epi64(acc, above, acc, _mm512_set1_epi64(h[t]));
        }
        _mm512_storeu_si512((void *)(out + j), _mm512_hexl_reduce_64b_50(acc, &m_copy));
    }
}

void mod_eltwise_add_scalar_50(uint64_t *out, uint64_t *in, uint64_t scalar, uint64_t n,
                               Modulus mod)
{
    const __m512i *inv = (const __m512i *)in;
    __m512i *outv = (__m512i *)out;
    const uint64_t s = modq(scalar, mod);
    const __m512i v_scalar = _mm512_set1_epi64(s);
    const __m512i q_vec = _mm512_set1_epi64(mod->q);
    const size_t n_vec = n / 8;
    for (size_t i = 0; i < n_vec; i++)
    {
        __m512i res = _mm512_add_epi64(inv[i], v_scalar);
        __m512i r2 = _mm512_sub_epi64(res, q_vec);
        outv[i] = _mm512_min_epu64(res, r2);
    }
}

void mod_eltwise_sub_scalar_50(uint64_t *out, uint64_t *in, uint64_t scalar, uint64_t n,
                               Modulus mod)
{
    const __m512i *inv = (const __m512i *)in;
    __m512i *outv = (__m512i *)out;
    const uint64_t s = modq(scalar, mod);
    const __m512i v_scalar = _mm512_set1_epi64(s);
    const __m512i q_vec = _mm512_set1_epi64(mod->q);
    const size_t n_vec = n / 8;
    for (size_t i = 0; i < n_vec; i++)
    {
        __m512i diff = _mm512_sub_epi64(inv[i], v_scalar);
        __mmask8 sign_bits = _mm512_movepi64_mask(diff);
        outv[i] = _mm512_mask_add_epi64(diff, sign_bits, diff, q_vec);
    }
}

void mod_eltwise_negate_50(uint64_t *out, uint64_t *in, uint64_t n, Modulus mod)
{
    const __m512i *inv = (const __m512i *)in;
    __m512i *outv = (__m512i *)out;
    const __m512i q_vec = _mm512_set1_epi64(mod->q);
    const size_t n_vec = n / 8;
    const __m512i zero = _mm512_setzero_si512();
    for (size_t i = 0; i < n_vec; i++)
    {
        __m512i v = inv[i];
        __m512i res = _mm512_sub_epi64(q_vec, v);
        __mmask8 mask = _mm512_cmpeq_epu64_mask(v, zero);
        outv[i] = _mm512_mask_blend_epi64(mask, res, zero);
    }
}

void mod_eltwise_add_50(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n, Modulus mod)
{
    const __m512i *in1v = (const __m512i *)in1;
    const __m512i *in2v = (const __m512i *)in2;
    __m512i *outv = (__m512i *)out;
    const __m512i q_vec = _mm512_set1_epi64(mod->q);
    const size_t n_vec = n / 8;
    for (size_t i = 0; i < n_vec; i++)
    {
        __m512i v1 = in1v[i];
        __m512i v2 = in2v[i];
        __m512i res = _mm512_add_epi64(v1, v2);
        __m512i r2 = _mm512_sub_epi64(res, q_vec);
        outv[i] = _mm512_min_epu64(res, r2);
    }
}

void mod_eltwise_sub_50(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n, Modulus mod)
{
    const __m512i *in1v = (const __m512i *)in1;
    const __m512i *in2v = (const __m512i *)in2;
    __m512i *outv = (__m512i *)out;
    const __m512i q_vec = _mm512_set1_epi64(mod->q);
    const size_t n_vec = n / 8;
    for (size_t i = 0; i < n_vec; i++)
    {
        __m512i v1 = in1v[i];
        __m512i v2 = in2v[i];
        __m512i diff = _mm512_sub_epi64(v1, v2);
        __mmask8 sign_bits = _mm512_movepi64_mask(diff);
        outv[i] = _mm512_mask_add_epi64(diff, sign_bits, diff, q_vec);
    }
}

void mod_eltwise_reduce_50(uint64_t *out, uint64_t *in, uint64_t n, Modulus mod)
{
    LOCAL_MODULUS(mod);
    const __m512i *inv = (const __m512i *)in;
    __m512i *outv = (__m512i *)out;
    const size_t n_vec = n / 8;
    for (size_t i = 0; i < n_vec; i++)
    {
        outv[i] = _mm512_hexl_reduce_64b_50(inv[i], mod);
    }
}

void mod_eltwise_reduce_signed_50(uint64_t *out, int64_t *in, uint64_t n, Modulus mod)
{
    LOCAL_MODULUS(mod);
    const __m512i *inv = (const __m512i *)in;
    __m512i *outv = (__m512i *)out;
    const size_t n_vec = n / 8;
    const __m512i q_vec = _mm512_set1_epi64(mod->q);

    for (size_t i = 0; i < n_vec; i++)
    {
        __m512i a = _mm512_loadu_si512(&inv[i]);
        __mmask8 is_negative = _mm512_movepi64_mask(a);
        __m512i v_abs = _mm512_mask_sub_epi64(a, is_negative, _mm512_setzero_si512(), a);

        __m512i res = _mm512_hexl_reduce_64b_50(v_abs, mod);

        __mmask8 is_zero = _mm512_cmpeq_epu64_mask(res, _mm512_setzero_si512());
        __mmask8 adjust_mask = is_negative & ~is_zero;
        __m512i v_final = _mm512_mask_sub_epi64(res, adjust_mask, q_vec, res);

        _mm512_storeu_si512(&outv[i], v_final);
    }
}

void mod_eltwise_reduce_centered_50(uint64_t *out, uint64_t *in, uint64_t q_in, uint64_t n,
                                    Modulus mod)
{
    const __m512i *inv = (const __m512i *)in;
    __m512i *outv = (__m512i *)out;
    const size_t n_vec = n / 8;
    const __m512i half = _mm512_set1_epi64(q_in >> 1);
    const __m512i neg_q_in = _mm512_set1_epi64(negate_modq(modq(q_in, mod), mod->q));
    // A copy no store to `out` can alias, so its constants stay in registers.
    struct _Modulus m = *mod;

    for (size_t i = 0; i < n_vec; i++)
        outv[i] = _mm512_hexl_reduce_64b_50(centered_shift(inv[i], half, neg_q_in), &m);
}

void mod_reduce_array_mp_50(uint64_t *out, uint64_t *in_high, uint64_t *in_low, uint64_t n,
                            Modulus mod)
{
    LOCAL_MODULUS(mod);
    const __m512i *in_hiv = (const __m512i *)in_high;
    const __m512i *in_lov = (const __m512i *)in_low;
    __m512i *outv = (__m512i *)out;
    const __m512i zero = _mm512_setzero_si512();
    const __m512i low52b_mask = _mm512_set1_epi64((1ULL << 52) - 1);
    const size_t n_vec = n / 8;
    const __m512i v_w1 = _mm512_set1_epi64(mod->mp_w1);
    const __m512i v_w2 = _mm512_set1_epi64(mod->mp_w2);
    for (size_t i = 0; i < n_vec; i++)
    {
        __m512i v_hi = in_hiv[i];
        __m512i v_lo = in_lov[i];
        __m512i x0 = _mm512_and_epi64(v_lo, low52b_mask);
        __m512i x1 = _mm512_or_si512(
            _mm512_srli_epi64(v_lo, 52),
            _mm512_slli_epi64(_mm512_and_epi64(v_hi, _mm512_set1_epi64((1ULL << 40) - 1)), 12));
        __m512i x2 = _mm512_srli_epi64(v_hi, 40);

        __m512i v_S_hi = _mm512_madd52hi_epu64(zero, x1, v_w1);
        __m512i v_S_lo = _mm512_madd52lo_epu64(x0, x1, v_w1);
        v_S_hi = _mm512_madd52hi_epu64(v_S_hi, x2, v_w2);
        v_S_lo = _mm512_madd52lo_epu64(v_S_lo, x2, v_w2);
        v_S_hi = _mm512_add_epi64(v_S_hi, _mm512_srli_epi64(v_S_lo, 52));
        v_S_lo = _mm512_and_epi64(v_S_lo, low52b_mask);

        outv[i] = _mm512_hexl_reduce_epi64(v_S_hi, v_S_lo, mod);
    }
}

#endif

#if VFHE_HAVE_AVX512IFMA
/* Helpers later versions use as well: outside the switch. */
/* A sum of products is lo + 2^52 hi, lo and hi sums of 52-bit halves. While terms * q^2 < 2^104 its
 * high part, lo's carry included, is below 2^52, and one quotient serves both parts: h = hi + (lo
 * >> 52),  Q = hi52(c' h) + hi52(mu lo),  r = lo + c h - Q q  in [0, 4q), modulo 2^52. */
typedef struct
{
    __m512i q, mq, q2, c, cp, mu, mask;
} Sum52Mod;

static inline __attribute__((always_inline)) Sum52Mod sum52_mod(uint64_t q)
{
    const uint64_t c = (1ULL << 52) % q;
    return (Sum52Mod){_mm512_set1_epi64((long long)q),
                      _mm512_set1_epi64(-(long long)q),
                      _mm512_set1_epi64((long long)(2 * q)),
                      _mm512_set1_epi64((long long)c),
                      _mm512_set1_epi64((long long)(((unsigned __int128)c << 52) / q)),
                      _mm512_set1_epi64((long long)((1ULL << 52) / q)),
                      _mm512_set1_epi64((1LL << 52) - 1)};
}

static inline __attribute__((always_inline)) __m512i sum52_close(__m512i lo, __m512i hi,
                                                                 const Sum52Mod *m)
{
    const __m512i h = _mm512_add_epi64(hi, _mm512_srli_epi64(lo, 52));
    const __m512i Q =
        _mm512_madd52hi_epu64(_mm512_madd52hi_epu64(_mm512_setzero_si512(), m->cp, h), m->mu, lo);
    __m512i r = _mm512_madd52lo_epu64(_mm512_madd52lo_epu64(lo, m->c, h), Q, m->mq);
    r = _mm512_and_si512(r, m->mask);
    r = _mm512_min_epu64(r, _mm512_sub_epi64(r, m->q2));
    return _mm512_min_epu64(r, _mm512_sub_epi64(r, m->q));
}

static inline __attribute__((always_inline)) __m512i sum52_add_mod(__m512i a, __m512i b, __m512i q)
{
    a = _mm512_add_epi64(a, b);
    return _mm512_min_epu64(a, _mm512_sub_epi64(a, q));
}

#endif

#if VFHE_HAVE_AVX512IFMA
/* out +- t k mod q. With B the bits of q, hi52((t << (52 - B)) (k << 2)) is t k >> (B - 2), the
 * quotient's argument; the low products go onto `out`, modulo 2^52, and leave it below 4q. */
typedef struct
{
    __m512i q, mq, q2, mu, mask, three;
    __m128i shift;
} Product52;
static inline Product52 product52_mod(uint64_t q)
{
    const int bits = 64 - __builtin_clzll(q);
    return (Product52){_mm512_set1_epi64((long long)q),
                       _mm512_set1_epi64(-(long long)q),
                       _mm512_set1_epi64((long long)(2 * q)),
                       _mm512_set1_epi64((long long)(((unsigned __int128)1 << (50 + bits)) / q)),
                       _mm512_set1_epi64((1LL << 52) - 1),
                       _mm512_set1_epi64(3),
                       _mm_cvtsi32_si128(52 - bits)};
}
static inline __attribute__((always_inline)) __m512i product52_close(__m512i r, const Product52 *m)
{
    r = _mm512_and_si512(r, m->mask);
    r = _mm512_min_epu64(r, _mm512_sub_epi64(r, m->q2));
    return _mm512_min_epu64(r, _mm512_sub_epi64(r, m->q));
}
/* ts: t shifted. */
static inline __attribute__((always_inline)) __m512i product52_add(__m512i o, __m512i t, __m512i ts,
                                                                   __m512i k, const Product52 *m)
{
    const __m512i zero = _mm512_setzero_si512(),
                  c = _mm512_madd52hi_epu64(zero, ts, _mm512_slli_epi64(k, 2));
    const __m512i Q = _mm512_madd52hi_epu64(zero, c, m->mu);
    return product52_close(_mm512_madd52lo_epu64(_mm512_madd52lo_epu64(o, t, k), Q, m->mq), m);
}
/* nt: -t. The quotient starts at 3, which keeps o - t k + Q q above 0. */
static inline __attribute__((always_inline)) __m512i product52_sub(__m512i o, __m512i nt,
                                                                   __m512i ts, __m512i k,
                                                                   const Product52 *m)
{
    const __m512i c = _mm512_madd52hi_epu64(_mm512_setzero_si512(), ts, _mm512_slli_epi64(k, 2));
    const __m512i Q = _mm512_madd52hi_epu64(m->three, c, m->mu);
    return product52_close(_mm512_madd52lo_epu64(_mm512_madd52lo_epu64(o, nt, k), Q, m->q), m);
}

/* `n` is a multiple of 8. */
void mod_eltwise_mul_addto_50(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n, Modulus mod)
{
    const Product52 m = product52_mod(mod->q);
    for (uint64_t i = 0; i < n; i += 8)
    {
        const __m512i t = _mm512_loadu_si512(in1 + i);
        _mm512_storeu_si512(out + i, product52_add(_mm512_loadu_si512(out + i), t,
                                                   _mm512_sll_epi64(t, m.shift),
                                                   _mm512_loadu_si512(in2 + i), &m));
    }
}
void mod_eltwise_mul_subto_50(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n, Modulus mod)
{
    const Product52 m = product52_mod(mod->q);
    for (uint64_t i = 0; i < n; i += 8)
    {
        const __m512i t = _mm512_loadu_si512(in1 + i);
        _mm512_storeu_si512(out + i, product52_sub(_mm512_loadu_si512(out + i),
                                                   _mm512_sub_epi64(_mm512_setzero_si512(), t),
                                                   _mm512_sll_epi64(t, m.shift),
                                                   _mm512_loadu_si512(in2 + i), &m));
    }
}

#define LEAF_PRODUCTS_52(p, at, n)                                                                 \
    mul_subto_pair_52((p)->out[0] + (at), (p)->out[1] + (at), (p)->key[0] + (at),                  \
                      (p)->key[1] + (at), (p)->t + (at), n, (p)->mod)
#endif

#if VFHE_HAVE_AVX512IFMA
/* out = sum over t of scale[t] times the residue in[t], centered modulo q_in[t] < 2^52 if
 * `centered`. The sum of products stays below 2^104 for m q < 2^52; more terms take the old body.
 */
static inline __attribute__((always_inline)) void
lifted_sum_52(const int terms, uint64_t *out, const uint64_t *const *in, const __m512i *s,
              const __m512i *half, const __m512i *h, uint64_t m, const int centered, uint64_t n,
              const Sum52Mod *c)
{
    const uint64_t count = terms ? (uint64_t)terms : m;
    for (uint64_t j = 0; j < n; j += 8)
    {
        __m512i lo = _mm512_setzero_si512(), hi = lo;
        for (uint64_t t = 0; t < count; t++)
        {
            const __m512i v = _mm512_loadu_si512(in[t] + j);
            lo = _mm512_madd52lo_epu64(lo, s[t], v);
            hi = _mm512_madd52hi_epu64(hi, s[t], v);
            if (centered)
                lo = _mm512_mask_add_epi64(lo, _mm512_cmpgt_epu64_mask(v, half[t]), lo, h[t]);
        }
        _mm512_storeu_si512(out + j, sum52_close(lo, hi, c));
    }
}

void mod_eltwise_lifted_combination_50(uint64_t *out, const uint64_t *const *in,
                                       const uint64_t *q_in, const uint64_t *scale, uint64_t m,
                                       bool centered, uint64_t n, Modulus mod)
{
    const uint64_t q = mod->q;
    if (m == 0 || m > (1ULL << 52) / q)
    {
        lifted_combination_50_generic(out, in, q_in, scale, m, centered, n, mod);
        return;
    }
    __m512i s[MOD_COMBINATION_MAX_TERMS], half[MOD_COMBINATION_MAX_TERMS],
        h[MOD_COMBINATION_MAX_TERMS];
    for (uint64_t t = 0; t < m; t++)
    {
        const uint64_t st = modq(scale[t], mod);
        s[t] = _mm512_set1_epi64((long long)st);
        half[t] = _mm512_set1_epi64((long long)(q_in[t] >> 1));
        h[t] = _mm512_set1_epi64((long long)negate_modq(mul_modq(st, modq(q_in[t], mod), mod), q));
    }
    const Sum52Mod c = sum52_mod(q);
#define KIND(k)                                                                                    \
    if (centered)                                                                                  \
        lifted_sum_52(k, out, in, s, half, h, m, 1, n, &c);                                        \
    else                                                                                           \
        lifted_sum_52(k, out, in, s, half, h, m, 0, n, &c);
    switch (m) /* the usual few terms with their constants in registers */
    {
    case 1:
        KIND(1) break;
    case 2:
        KIND(2) break;
    case 3:
        KIND(3) break;
    case 4:
        KIND(4) break;
    default:
        KIND(0)
    }
#undef KIND
}
#endif

#if VFHE_HAVE_AVX512IFMA
/* Multiples of q that bring the high part of a sum of `terms` products, a coefficient of 2^52
 * modulo q, below 2^52: h <- min(h, h - k) for each. None for sums below 2^104; about one for each
 * doubling above. */
#define SUM52_STEPS 12
typedef struct
{
    int steps;
    uint64_t k[SUM52_STEPS];
} Sum52Ladder;
static Sum52Ladder sum52_ladder(uint64_t q, uint64_t terms)
{
    Sum52Ladder l = {0, {0}};
    /* the high halves, and the carry of the low sum */
    uint64_t bound = (uint64_t)((unsigned __int128)(q - 1) * (q - 1) * terms >> 52) + terms + 1;
    while (bound > 1ULL << 52)
    {
        const uint64_t k = bound / 2 / q * q;
        l.k[l.steps++] = k;
        bound = k > bound - k ? k : bound - k;
    }
    return l; /* the rest of k is 0: a step that changes nothing */
}

static inline __attribute__((always_inline)) __m512i sum52_close_any(__m512i lo, __m512i hi,
                                                                     const int steps,
                                                                     const Sum52Ladder *l,
                                                                     const Sum52Mod *m)
{
    /* `steps` is a constant at every call: with a count known only at run time gcc keeps the
     * callers' sums in memory */
    if (steps == 0)
        return sum52_close(lo, hi, m);
    __m512i h = _mm512_add_epi64(hi, _mm512_srli_epi64(lo, 52));
#pragma GCC unroll 12
    for (int i = 0; i < steps; i++)
        h = _mm512_min_epu64(h, _mm512_sub_epi64(h, _mm512_set1_epi64((long long)l->k[i])));
    return sum52_close(_mm512_and_si512(lo, m->mask), h, m); /* the carry is in h already */
}

/* Constant step counts: none (45 bits, or few terms), 3 (64 terms at 50 bits), all. */
#define SUM52_BY_STEPS(l, CALL)                                                                    \
    do                                                                                             \
    {                                                                                              \
        if ((l).steps == 0)                                                                        \
            CALL(0);                                                                               \
        else if ((l).steps <= 3)                                                                   \
            CALL(3);                                                                               \
        else                                                                                       \
            CALL(SUM52_STEPS);                                                                     \
    } while (0)

static inline __attribute__((always_inline)) void
inner_product_once(const int steps, uint64_t *out, uint64_t *const *a, uint64_t *const *b,
                   uint64_t terms, uint64_t n, const Sum52Ladder *l, const Sum52Mod *mp)
{
    const Sum52Mod m = *mp;
    for (uint64_t i = 0; i < n; i += 8)
    {
        __m512i lo = _mm512_setzero_si512(), hi = lo;
        for (uint64_t t = 0; t < terms; t++)
        {
            const __m512i x = _mm512_loadu_si512(a[t] + i), y = _mm512_loadu_si512(b[t] + i);
            lo = _mm512_madd52lo_epu64(lo, x, y);
            hi = _mm512_madd52hi_epu64(hi, x, y);
        }
        _mm512_storeu_si512(out + i, sum52_add_mod(_mm512_loadu_si512(out + i),
                                                   sum52_close_any(lo, hi, steps, l, &m), m.q));
    }
}

void mod_eltwise_inner_product_addto_50(uint64_t *out, uint64_t *const *a, uint64_t *const *b,
                                        uint64_t terms, uint64_t n, Modulus mod)
{
    const Sum52Mod m = sum52_mod(mod->q);
    const Sum52Ladder l = sum52_ladder(mod->q, terms);
#define CALL(steps) inner_product_once(steps, out, a, b, terms, n, &l, &m)
    SUM52_BY_STEPS(l, CALL);
#undef CALL
}

/* The register tile, in one run over the terms. Its loops over registers must unroll fully, or the
 * sums live in memory (measured: 13 to 36% slower on a laptop); with the longer close gcc does not
 * do it unasked. */
#define UNROLL_TILE _Pragma("GCC unroll 8")
static inline __attribute__((always_inline)) void
combination_tile_once(const int steps, const int outputs, const int vecs, uint64_t *const *out,
                      uint64_t *const *x, uint64_t off, const uint64_t *const *entries,
                      const uint32_t *terms, uint64_t count, int first, const Sum52Ladder *l,
                      const Sum52Mod *m)
{
    const __m512i zero = _mm512_setzero_si512();
    __m512i lo[MOD_COMBINATION_ROWS][COMBINATION_TILE_VECTORS],
        hi[MOD_COMBINATION_ROWS][COMBINATION_TILE_VECTORS];
    UNROLL_TILE
    for (int r = 0; r < outputs; r++)
        UNROLL_TILE
    for (int v = 0; v < vecs; v++)
        lo[r][v] = hi[r][v] = zero;
    for (uint64_t k = 0; k < count; k++)
    {
        if (k + COMBINATION_PREFETCH_TERMS < count)
        {
            const char *ahead = (const char *)(x[terms[k + COMBINATION_PREFETCH_TERMS]] + off);
            UNROLL_TILE
            for (int v = 0; v < vecs; v++)
                _mm_prefetch(ahead + 64 * v, _MM_HINT_T0);
        }
        const uint64_t *xt = x[terms[k]] + off;
        __m512i xv[COMBINATION_TILE_VECTORS];
        UNROLL_TILE
        for (int v = 0; v < vecs; v++)
            xv[v] = _mm512_loadu_si512(xt + 8 * v);
        UNROLL_TILE
        for (int r = 0; r < outputs; r++)
        {
            const __m512i e = _mm512_set1_epi64((long long)entries[r][k]);
            UNROLL_TILE
            for (int v = 0; v < vecs; v++)
            {
                lo[r][v] = _mm512_madd52lo_epu64(lo[r][v], e, xv[v]);
                hi[r][v] = _mm512_madd52hi_epu64(hi[r][v], e, xv[v]);
            }
        }
    }
    UNROLL_TILE
    for (int r = 0; r < outputs; r++)
        UNROLL_TILE
    for (int v = 0; v < vecs; v++)
    {
        uint64_t *o = out[r] + off + 8 * v;
        const __m512i z = sum52_close_any(lo[r][v], hi[r][v], steps, l, m);
        _mm512_storeu_si512(o, first ? z : sum52_add_mod(z, _mm512_loadu_si512(o), m->q));
    }
}

static inline __attribute__((always_inline)) void
combination_once(const int steps, uint64_t *const *out, uint64_t *const *x, uint64_t offset,
                 const uint64_t *const *entries, const uint32_t *terms, uint64_t count,
                 uint64_t outputs, uint64_t n, int first, const Sum52Ladder *l, const Sum52Mod *m)
{
#define TILES(o)                                                                                   \
    if (outputs == o)                                                                              \
    {                                                                                              \
        uint64_t i = 0;                                                                            \
        for (; i + 8 * COMBINATION_TILE_VECTORS <= n; i += 8 * COMBINATION_TILE_VECTORS)           \
            combination_tile_once(steps, o, COMBINATION_TILE_VECTORS, out, x, offset + i, entries, \
                                  terms, count, first, l, m);                                      \
        for (; i < n; i += 8)                                                                      \
            combination_tile_once(steps, o, 1, out, x, offset + i, entries, terms, count, first,   \
                                  l, m);                                                           \
    }
    TILES(3)
    TILES(2)
    TILES(1)
#undef TILES
}

/* `n` is a multiple of 8; count <= MOD_INNER_PRODUCT_MAX_TERMS, which the low sums' 64 bits take.
 */
void mod_eltwise_linear_combination_group_50(uint64_t *const *out, uint64_t *const *x,
                                             uint64_t offset, const uint64_t *const *entries,
                                             const uint32_t *terms, uint64_t count,
                                             uint64_t outputs, uint64_t n, int first, Modulus mod)
{
    const Sum52Mod m = sum52_mod(mod->q);
    const Sum52Ladder l = sum52_ladder(mod->q, count);
#define CALL(steps)                                                                                \
    combination_once(steps, out, x, offset, entries, terms, count, outputs, n, first, &l, &m)
    SUM52_BY_STEPS(l, CALL);
#undef CALL
}
#endif
