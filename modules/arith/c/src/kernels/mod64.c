// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
#include <alloc.h>
#include <arith.h>
#include <assert.h>
#include <inttypes.h>
#include <string.h>

#include "arith_internal.h"

#if VFHE_HAVE_AVX512IFMA

static inline __m512i mulhi_approx_64(__m512i x, __m512i y)
{
    __m512i lo_mask = _mm512_set1_epi64(0x00000000ffffffff);
    __m512i x_hi = _mm512_shuffle_epi32(x, (_MM_PERM_ENUM)0xB1);
    __m512i y_hi = _mm512_shuffle_epi32(y, (_MM_PERM_ENUM)0xB1);
    __m512i z_lo_hi = _mm512_mul_epu32(x, y_hi);
    __m512i z_hi_lo = _mm512_mul_epu32(x_hi, y);
    __m512i z_hi_hi = _mm512_mul_epu32(x_hi, y_hi);

    __m512i sum_lo = _mm512_and_si512(z_lo_hi, lo_mask);
    __m512i sum_mid = _mm512_srli_epi64(z_lo_hi, 32);
    __m512i sum_mid2 = _mm512_add_epi64(z_hi_lo, sum_lo);
    __m512i sum_mid2_hi = _mm512_srli_epi64(sum_mid2, 32);
    __m512i sum_hi = _mm512_add_epi64(z_hi_hi, sum_mid);
    return _mm512_add_epi64(sum_hi, sum_mid2_hi);
}

static inline __m512i mulhi_64(__m512i x, __m512i y)
{
    __m512i lo_mask = _mm512_set1_epi64(0x00000000ffffffff);
    __m512i x_hi = _mm512_shuffle_epi32(x, (_MM_PERM_ENUM)0xB1);
    __m512i y_hi = _mm512_shuffle_epi32(y, (_MM_PERM_ENUM)0xB1);
    __m512i z_lo_lo = _mm512_mul_epu32(x, y);
    __m512i z_lo_hi = _mm512_mul_epu32(x, y_hi);
    __m512i z_hi_lo = _mm512_mul_epu32(x_hi, y);
    __m512i z_hi_hi = _mm512_mul_epu32(x_hi, y_hi);

    __m512i z_lo_lo_shift = _mm512_srli_epi64(z_lo_lo, 32);
    __m512i sum_tmp = _mm512_add_epi64(z_lo_hi, z_lo_lo_shift);
    __m512i sum_lo = _mm512_and_si512(sum_tmp, lo_mask);
    __m512i sum_mid = _mm512_srli_epi64(sum_tmp, 32);
    __m512i sum_mid2 = _mm512_add_epi64(z_hi_lo, sum_lo);
    __m512i sum_mid2_hi = _mm512_srli_epi64(sum_mid2, 32);
    __m512i sum_hi = _mm512_add_epi64(z_hi_hi, sum_mid);
    return _mm512_add_epi64(sum_hi, sum_mid2_hi);
}

static inline __m512i shrdi_64(__m512i x, __m512i y, unsigned int bit_shift)
{
    __m512i c_lo = _mm512_srli_epi64(x, bit_shift);
    __m512i c_hi = _mm512_slli_epi64(y, 64 - bit_shift);
    return _mm512_add_epi64(c_lo, c_hi);
}

static inline __m512i small_mod_epu64_4(__m512i x, __m512i q, __m512i twice_q)
{
    x = _mm512_min_epu64(x, _mm512_sub_epi64(x, twice_q));
    return _mm512_min_epu64(x, _mm512_sub_epi64(x, q));
}

void mod_eltwise_mul_64(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n, Modulus mod)
{
    const __m512i *in1v = (const __m512i *)in1;
    const __m512i *in2v = (const __m512i *)in2;
    __m512i *outv = (__m512i *)out;
    const size_t n_vec = n / 8;
    const __m512i q_vec = _mm512_set1_epi64(mod->q);
    const __m512i twice_q_vec = _mm512_set1_epi64(2 * mod->q);

    const uint64_t prod_right_shift = mod->prod_right_shift;
    const __m512i barr_lo_vec = _mm512_set1_epi64(mod->barr_lo);

    for (size_t i = 0; i < n_vec; i++)
    {
        __m512i a = _mm512_loadu_si512(&in1v[i]);
        __m512i b = _mm512_loadu_si512(&in2v[i]);

        __m512i prod_hi = mulhi_64(a, b);
        __m512i prod_lo = _mm512_mullo_epi64(a, b);
        __m512i c1 = shrdi_64(prod_lo, prod_hi, prod_right_shift);
        __m512i q_hat = mulhi_approx_64(c1, barr_lo_vec);
        __m512i res = _mm512_sub_epi64(prod_lo, _mm512_mullo_epi64(q_hat, q_vec));
        res = small_mod_epu64_4(res, q_vec, twice_q_vec);
        _mm512_storeu_si512(&outv[i], res);
    }
}

/* out += in1 * in2 (mod q), fused (see mod_eltwise_mul_addto_50). small_mod_epu64_4
 * leaves each product in [0,q); the accumulator is in [0,q), so one conditional
 * subtract completes the add. */
void mod_eltwise_mul_addto_64(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n, Modulus mod)
{
    const __m512i *in1v = (const __m512i *)in1;
    const __m512i *in2v = (const __m512i *)in2;
    __m512i *outv = (__m512i *)out;
    const size_t n_vec = n / 8;
    const __m512i q_vec = _mm512_set1_epi64(mod->q);
    const __m512i twice_q_vec = _mm512_set1_epi64(2 * mod->q);

    const uint64_t prod_right_shift = mod->prod_right_shift;
    const __m512i barr_lo_vec = _mm512_set1_epi64(mod->barr_lo);

    for (size_t i = 0; i < n_vec; i++)
    {
        __m512i a = _mm512_loadu_si512(&in1v[i]);
        __m512i b = _mm512_loadu_si512(&in2v[i]);
        __m512i prod_hi = mulhi_64(a, b);
        __m512i prod_lo = _mm512_mullo_epi64(a, b);
        __m512i c1 = shrdi_64(prod_lo, prod_hi, prod_right_shift);
        __m512i q_hat = mulhi_approx_64(c1, barr_lo_vec);
        __m512i res = _mm512_sub_epi64(prod_lo, _mm512_mullo_epi64(q_hat, q_vec));
        res = small_mod_epu64_4(res, q_vec, twice_q_vec);
        __m512i acc = _mm512_add_epi64(_mm512_loadu_si512(&outv[i]), res);
        acc = _mm512_min_epu64(acc, _mm512_sub_epi64(acc, q_vec));
        _mm512_storeu_si512(&outv[i], acc);
    }
}

/* out -= in1 * in2 (mod q), fused. */
void mod_eltwise_mul_subto_64(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n, Modulus mod)
{
    const __m512i *in1v = (const __m512i *)in1;
    const __m512i *in2v = (const __m512i *)in2;
    __m512i *outv = (__m512i *)out;
    const size_t n_vec = n / 8;
    const __m512i q_vec = _mm512_set1_epi64(mod->q);
    const __m512i twice_q_vec = _mm512_set1_epi64(2 * mod->q);

    const uint64_t prod_right_shift = mod->prod_right_shift;
    const __m512i barr_lo_vec = _mm512_set1_epi64(mod->barr_lo);

    for (size_t i = 0; i < n_vec; i++)
    {
        __m512i a = _mm512_loadu_si512(&in1v[i]);
        __m512i b = _mm512_loadu_si512(&in2v[i]);
        __m512i prod_hi = mulhi_64(a, b);
        __m512i prod_lo = _mm512_mullo_epi64(a, b);
        __m512i c1 = shrdi_64(prod_lo, prod_hi, prod_right_shift);
        __m512i q_hat = mulhi_approx_64(c1, barr_lo_vec);
        __m512i res = _mm512_sub_epi64(prod_lo, _mm512_mullo_epi64(q_hat, q_vec));
        res = small_mod_epu64_4(res, q_vec, twice_q_vec);
        __m512i diff = _mm512_sub_epi64(_mm512_loadu_si512(&outv[i]), res);
        __mmask8 sign_bits = _mm512_movepi64_mask(diff);
        diff = _mm512_mask_add_epi64(diff, sign_bits, diff, q_vec);
        _mm512_storeu_si512(&outv[i], diff);
    }
}

/* `scale` and `fma` multiply by a scalar that does not vary over the array,
   and a fixed operand is what Shoup's form needs: precompute
   s' = floor(s * 2^64 / q) once, and the reduction per element is a
   multiply-high, a multiply and a subtract. The general two-varying-operand
   Barrett that `mul` must use is not needed here. One 128-bit divide per call
   sets s' up.

   The multiply-high must be the exact one: `mulhi_approx_64` can be one too
   small, and unlike the general path there is no second conditional subtract
   left to absorb that. s < q and a < q place the result in [0, 2q), which the
   single subtract below brings into [0, q). */
static inline __m512i shoup_mul_64(__m512i a, __m512i s, __m512i sp, __m512i q_vec)
{
    const __m512i q_hat = mulhi_64(sp, a);
    const __m512i res =
        _mm512_sub_epi64(_mm512_mullo_epi64(s, a), _mm512_mullo_epi64(q_hat, q_vec));
    return _mm512_min_epu64(res, _mm512_sub_epi64(res, q_vec));
}

void mod_eltwise_scale_64(uint64_t *out, uint64_t *in, uint64_t scale, uint64_t n, Modulus mod)
{
    const __m512i *inv = (const __m512i *)in;
    __m512i *outv = (__m512i *)out;
    const size_t n_vec = n / 8;
    const uint64_t s = modq(scale, mod);
    const __m512i s_vec = _mm512_set1_epi64(s);
    const __m512i sp_vec = _mm512_set1_epi64((uint64_t)(((unsigned __int128)s << 64) / mod->q));
    const __m512i q_vec = _mm512_set1_epi64(mod->q);

    for (size_t i = 0; i < n_vec; i++)
    {
        __m512i a = _mm512_loadu_si512(&inv[i]);
        _mm512_storeu_si512(&outv[i], shoup_mul_64(a, s_vec, sp_vec, q_vec));
    }
}

void mod_eltwise_fma_64(uint64_t *out, uint64_t *in, uint64_t scale, uint64_t n, Modulus mod)
{
    const __m512i *inv = (const __m512i *)in;
    __m512i *outv = (__m512i *)out;
    const size_t n_vec = n / 8;
    const uint64_t s = modq(scale, mod);
    const __m512i s_vec = _mm512_set1_epi64(s);
    const __m512i sp_vec = _mm512_set1_epi64((uint64_t)(((unsigned __int128)s << 64) / mod->q));
    const __m512i q_vec = _mm512_set1_epi64(mod->q);

    for (size_t i = 0; i < n_vec; i++)
    {
        __m512i a = _mm512_loadu_si512(&inv[i]);
        __m512i res = shoup_mul_64(a, s_vec, sp_vec, q_vec);
        __m512i sum = _mm512_add_epi64(_mm512_loadu_si512(&outv[i]), res);
        sum = _mm512_min_epu64(sum, _mm512_sub_epi64(sum, q_vec));
        _mm512_storeu_si512(&outv[i], sum);
    }
}

void mod_eltwise_add_scalar_64(uint64_t *out, uint64_t *in, uint64_t scalar, uint64_t n,
                               Modulus mod)
{
    const __m512i *inv = (const __m512i *)in;
    __m512i *outv = (__m512i *)out;
    const size_t n_vec = n / 8;
    const uint64_t s = modq(scalar, mod);
    const __m512i s_vec = _mm512_set1_epi64(s);
    const __m512i q_vec = _mm512_set1_epi64(mod->q);

    for (size_t i = 0; i < n_vec; i++)
    {
        __m512i res = _mm512_add_epi64(_mm512_loadu_si512(&inv[i]), s_vec);
        res = _mm512_min_epu64(res, _mm512_sub_epi64(res, q_vec));
        _mm512_storeu_si512(&outv[i], res);
    }
}

void mod_eltwise_sub_scalar_64(uint64_t *out, uint64_t *in, uint64_t scalar, uint64_t n,
                               Modulus mod)
{
    const __m512i *inv = (const __m512i *)in;
    __m512i *outv = (__m512i *)out;
    const size_t n_vec = n / 8;
    const uint64_t s = modq(scalar, mod);
    const __m512i s_vec = _mm512_set1_epi64(s);
    const __m512i q_vec = _mm512_set1_epi64(mod->q);

    for (size_t i = 0; i < n_vec; i++)
    {
        __m512i diff = _mm512_sub_epi64(_mm512_loadu_si512(&inv[i]), s_vec);
        __mmask8 sign_bits = _mm512_movepi64_mask(diff);
        diff = _mm512_mask_add_epi64(diff, sign_bits, diff, q_vec);
        _mm512_storeu_si512(&outv[i], diff);
    }
}

void mod_eltwise_negate_64(uint64_t *out, uint64_t *in, uint64_t n, Modulus mod)
{
    const __m512i *inv = (const __m512i *)in;
    __m512i *outv = (__m512i *)out;
    const size_t n_vec = n / 8;
    const __m512i q_vec = _mm512_set1_epi64(mod->q);
    const __m512i zero = _mm512_setzero_si512();

    for (size_t i = 0; i < n_vec; i++)
    {
        __m512i v = _mm512_loadu_si512(&inv[i]);
        __m512i res = _mm512_sub_epi64(q_vec, v);
        __mmask8 mask = _mm512_cmpeq_epu64_mask(v, zero);
        res = _mm512_mask_blend_epi64(mask, res, zero);
        _mm512_storeu_si512(&outv[i], res);
    }
}

void mod_eltwise_add_64(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n, Modulus mod)
{
    const __m512i *in1v = (const __m512i *)in1;
    const __m512i *in2v = (const __m512i *)in2;
    __m512i *outv = (__m512i *)out;
    const size_t n_vec = n / 8;
    const __m512i q_vec = _mm512_set1_epi64(mod->q);

    for (size_t i = 0; i < n_vec; i++)
    {
        __m512i res = _mm512_add_epi64(_mm512_loadu_si512(&in1v[i]), _mm512_loadu_si512(&in2v[i]));
        res = _mm512_min_epu64(res, _mm512_sub_epi64(res, q_vec));
        _mm512_storeu_si512(&outv[i], res);
    }
}

void mod_eltwise_sub_64(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n, Modulus mod)
{
    const __m512i *in1v = (const __m512i *)in1;
    const __m512i *in2v = (const __m512i *)in2;
    __m512i *outv = (__m512i *)out;
    const size_t n_vec = n / 8;
    const __m512i q_vec = _mm512_set1_epi64(mod->q);

    for (size_t i = 0; i < n_vec; i++)
    {
        __m512i diff = _mm512_sub_epi64(_mm512_loadu_si512(&in1v[i]), _mm512_loadu_si512(&in2v[i]));
        __mmask8 sign_bits = _mm512_movepi64_mask(diff);
        diff = _mm512_mask_add_epi64(diff, sign_bits, diff, q_vec);
        _mm512_storeu_si512(&outv[i], diff);
    }
}

void mod_eltwise_reduce_64(uint64_t *out, uint64_t *in, uint64_t n, Modulus mod)
{
    const __m512i *inv = (const __m512i *)in;
    __m512i *outv = (__m512i *)out;
    const size_t n_vec = n / 8;
    const __m512i q_vec = _mm512_set1_epi64(mod->q);
    const __m512i twice_q_vec = _mm512_set1_epi64(2 * mod->q);

    const uint64_t prod_right_shift = mod->prod_right_shift;
    const __m512i barr_lo_vec = _mm512_set1_epi64(mod->barr_lo);

    for (size_t i = 0; i < n_vec; i++)
    {
        __m512i a = _mm512_loadu_si512(&inv[i]);
        __m512i c1 = _mm512_srli_epi64(a, prod_right_shift);
        __m512i q_hat = mulhi_approx_64(c1, barr_lo_vec);
        __m512i res = _mm512_sub_epi64(a, _mm512_mullo_epi64(q_hat, q_vec));
        res = small_mod_epu64_4(res, q_vec, twice_q_vec);
        _mm512_storeu_si512(&outv[i], res);
    }
}

void mod_eltwise_reduce_signed_64(uint64_t *out, int64_t *in, uint64_t n, Modulus mod)
{
    const __m512i *inv = (const __m512i *)in;
    __m512i *outv = (__m512i *)out;
    const size_t n_vec = n / 8;
    const __m512i q_vec = _mm512_set1_epi64(mod->q);
    const __m512i twice_q_vec = _mm512_set1_epi64(2 * mod->q);

    const uint64_t prod_right_shift = mod->prod_right_shift;
    const __m512i barr_lo_vec = _mm512_set1_epi64(mod->barr_lo);

    for (size_t i = 0; i < n_vec; i++)
    {
        __m512i a = _mm512_loadu_si512(&inv[i]);
        __mmask8 is_negative = _mm512_movepi64_mask(a);
        __m512i v_abs = _mm512_mask_sub_epi64(a, is_negative, _mm512_setzero_si512(), a);

        __m512i c1 = _mm512_srli_epi64(v_abs, prod_right_shift);
        __m512i q_hat = mulhi_approx_64(c1, barr_lo_vec);
        __m512i res = _mm512_sub_epi64(v_abs, _mm512_mullo_epi64(q_hat, q_vec));
        res = small_mod_epu64_4(res, q_vec, twice_q_vec);

        __mmask8 is_zero = _mm512_cmpeq_epu64_mask(res, _mm512_setzero_si512());
        __mmask8 adjust_mask = is_negative & ~is_zero;
        __m512i v_final = _mm512_mask_sub_epi64(res, adjust_mask, q_vec, res);

        _mm512_storeu_si512(&outv[i], v_final);
    }
}

void mod_eltwise_reduce_centered_64(uint64_t *out, uint64_t *in, uint64_t q_in, uint64_t n,
                                    Modulus mod)
{
    const __m512i *inv = (const __m512i *)in;
    __m512i *outv = (__m512i *)out;
    const size_t n_vec = n / 8;
    const __m512i q_vec = _mm512_set1_epi64(mod->q);
    const __m512i twice_q_vec = _mm512_set1_epi64(2 * mod->q);
    const __m512i half = _mm512_set1_epi64(q_in >> 1);
    const __m512i neg_q_in = _mm512_set1_epi64(negate_modq(modq(q_in, mod), mod->q));

    const uint64_t prod_right_shift = mod->prod_right_shift;
    const __m512i barr_lo_vec = _mm512_set1_epi64(mod->barr_lo);

    for (size_t i = 0; i < n_vec; i++)
    {
        __m512i a = centered_shift(_mm512_loadu_si512(&inv[i]), half, neg_q_in);
        __m512i c1 = _mm512_srli_epi64(a, prod_right_shift);
        __m512i q_hat = mulhi_approx_64(c1, barr_lo_vec);
        __m512i res = _mm512_sub_epi64(a, _mm512_mullo_epi64(q_hat, q_vec));
        res = small_mod_epu64_4(res, q_vec, twice_q_vec);
        _mm512_storeu_si512(&outv[i], res);
    }
}

/* Linear combinations for an output group, for primes of 50 bits and more: each product is a
   Shoup product with the entry's precomputed factor, left in [0, 2q), and the sums are kept in
   [0, 2q) by one conditional subtract of 2q per term (q < 2^62, so a sum below 4q fits a lane).

   A register tile covers the group's outputs by COMBINATION64_TILE_VECTORS vectors of
   coefficients; its sums stay in registers over the whole list of terms and are written once.
   While it sums a term, it prefetches the coefficients it will read COMBINATION64_PREFETCH_TERMS
   terms later in the list. */
#define COMBINATION64_TILE_VECTORS 2
#define COMBINATION64_PREFETCH_TERMS 8

// Sums the listed terms into the register tile of `outputs` outputs by `vecs` vectors that starts
// at coefficient `off`, then writes the sums into the outputs, replacing what they hold when
// `first` and adding to it otherwise.
static inline __attribute__((always_inline)) void
linear_combination_tile_64(const int outputs, const int vecs, uint64_t *const *out,
                           uint64_t *const *x, uint64_t off, const uint64_t *const *entries,
                           const uint64_t *const *shoup, const uint32_t *terms, uint64_t count,
                           int first, Modulus mod)
{
    const __m512i q_vec = _mm512_set1_epi64(mod->q);
    const __m512i twice_q = _mm512_set1_epi64(2 * mod->q);
    __m512i acc[MOD_COMBINATION_ROWS][COMBINATION64_TILE_VECTORS];
    for (int r = 0; r < outputs; r++)
        for (int v = 0; v < vecs; v++)
            acc[r][v] = _mm512_setzero_si512();
    for (uint64_t k = 0; k < count; k++)
    {
        if (k + COMBINATION64_PREFETCH_TERMS < count)
        {
            const char *ahead = (const char *)(x[terms[k + COMBINATION64_PREFETCH_TERMS]] + off);
            for (int v = 0; v < vecs; v++)
                _mm_prefetch(ahead + 64 * v, _MM_HINT_T0);
        }
        const __m512i *xt = (const __m512i *)(x[terms[k]] + off);
        __m512i xv[COMBINATION64_TILE_VECTORS];
        for (int v = 0; v < vecs; v++)
            xv[v] = _mm512_loadu_si512(xt + v);
        for (int r = 0; r < outputs; r++)
        {
            const __m512i s = _mm512_set1_epi64((long long)entries[r][k]);
            const __m512i sp = _mm512_set1_epi64((long long)shoup[r][k]);
            for (int v = 0; v < vecs; v++)
            {
                const __m512i q_hat = mulhi_64(sp, xv[v]);
                const __m512i product = _mm512_sub_epi64(_mm512_mullo_epi64(s, xv[v]),
                                                         _mm512_mullo_epi64(q_hat, q_vec));
                const __m512i sum = _mm512_add_epi64(acc[r][v], product);
                acc[r][v] = _mm512_min_epu64(sum, _mm512_sub_epi64(sum, twice_q));
            }
        }
    }
    for (int r = 0; r < outputs; r++)
        for (int v = 0; v < vecs; v++)
        {
            __m512i *o = (__m512i *)(out[r] + off) + v;
            __m512i res = _mm512_min_epu64(acc[r][v], _mm512_sub_epi64(acc[r][v], q_vec));
            if (!first)
            {
                res = _mm512_add_epi64(res, _mm512_loadu_si512(o));
                res = _mm512_min_epu64(res, _mm512_sub_epi64(res, q_vec));
            }
            _mm512_storeu_si512(o, res);
        }
}

// Runs linear_combination_tile_64 over the coefficients: register tiles of
// COMBINATION64_TILE_VECTORS vectors as far as they fit, then of one vector.
static inline __attribute__((always_inline)) void
linear_combination_tiles_64(const int outputs, uint64_t *const *out, uint64_t *const *x,
                            uint64_t offset, const uint64_t *const *entries,
                            const uint64_t *const *shoup, const uint32_t *terms, uint64_t count,
                            uint64_t n_vec, int first, Modulus mod)
{
    uint64_t v = 0;
    for (; v + COMBINATION64_TILE_VECTORS <= n_vec; v += COMBINATION64_TILE_VECTORS)
        linear_combination_tile_64(outputs, COMBINATION64_TILE_VECTORS, out, x, offset + 8 * v,
                                   entries, shoup, terms, count, first, mod);
    for (; v < n_vec; v++)
        linear_combination_tile_64(outputs, 1, out, x, offset + 8 * v, entries, shoup, terms, count,
                                   first, mod);
}

// `n` is a multiple of 8.
static void combination64_no_room(uint64_t *const *out, uint64_t *const *x, uint64_t offset,
                                  const uint64_t *const *entries, const uint64_t *const *shoup,
                                  const uint32_t *terms, uint64_t count, uint64_t outputs,
                                  uint64_t n, int first, Modulus mod)
{
    const uint64_t n_vec = n / 8;
    if (outputs == 3)
        linear_combination_tiles_64(3, out, x, offset, entries, shoup, terms, count, n_vec, first,
                                    mod);
    else if (outputs == 2)
        linear_combination_tiles_64(2, out, x, offset, entries, shoup, terms, count, n_vec, first,
                                    mod);
    else if (outputs == 1)
        linear_combination_tiles_64(1, out, x, offset, entries, shoup, terms, count, n_vec, first,
                                    mod);
}

#endif

#if VFHE_HAVE_AVX512IFMA
/* Sums of products of values below 2^62, reduced once.
 *
 * a = a1 2^52 + a0. vpmadd52 reads the low 52 bits of a lane, so a0 is a itself; a1 is one shift.
 * Seven multiply-adds a term go into three sums of weight 1, 2^52 and 2^104, with no other
 * operation. SUM64_SPAN terms keep each sum below 2^64. */
#define SUM64_SPAN 1024
#define SUM64_PREFETCH_TERMS 8

typedef struct
{
    __m512i s0, s1, s2;
} Sum64;

/* A constant c below q with floor(2^64 c / q) and that one's high half. */
typedef struct
{
    __m512i c, p, ph;
} Shoup64;

typedef struct
{
    __m512i q, q2;
    Shoup64 one, c52, c104; /* 1, 2^52 and 2^104 mod q */
} Sum64Mod;

static inline __attribute__((always_inline)) Shoup64 shoup64_const(uint64_t c, uint64_t q)
{
    const uint64_t p = (uint64_t)(((unsigned __int128)c << 64) / q);
    return (Shoup64){_mm512_set1_epi64((long long)c), _mm512_set1_epi64((long long)p),
                     _mm512_set1_epi64((long long)(p >> 32))};
}

static inline __attribute__((always_inline)) Sum64Mod sum64_mod(uint64_t q)
{
    const uint64_t c52 = (1ULL << 52) % q, c104 = (uint64_t)(((unsigned __int128)c52 * c52) % q);
    return (Sum64Mod){_mm512_set1_epi64((long long)q), _mm512_set1_epi64((long long)(2 * q)),
                      shoup64_const(1, q), shoup64_const(c52, q), shoup64_const(c104, q)};
}

/* floor(c y / q), short by less than 4: the parts of the high product without their carries. */
static inline __attribute__((always_inline)) __m512i sum64_quotient(const Shoup64 *c, __m512i y)
{
    const __m512i yh = _mm512_shuffle_epi32(y, (_MM_PERM_ENUM)0xF5);
    const __m512i a = _mm512_srli_epi64(_mm512_mul_epu32(c->p, yh), 32);
    const __m512i b = _mm512_srli_epi64(_mm512_mul_epu32(c->ph, y), 32);
    return _mm512_add_epi64(_mm512_mul_epu32(c->ph, yh), _mm512_add_epi64(a, b));
}

static inline __attribute__((always_inline)) void sum64_add(Sum64 *s, __m512i a, __m512i a1,
                                                            __m512i b, __m512i b1)
{
    s->s0 = _mm512_madd52lo_epu64(s->s0, a, b);
    s->s1 = _mm512_madd52hi_epu64(s->s1, a, b);
    s->s1 = _mm512_madd52lo_epu64(s->s1, a, b1);
    s->s1 = _mm512_madd52lo_epu64(s->s1, a1, b);
    s->s2 = _mm512_madd52hi_epu64(s->s2, a, b1);
    s->s2 = _mm512_madd52hi_epu64(s->s2, a1, b);
    s->s2 = _mm512_madd52lo_epu64(s->s2, a1, b1);
}

/* The sum modulo q, in [0, q). */
static inline __attribute__((always_inline)) __m512i sum64_close(const Sum64 *s, const Sum64Mod *m)
{
    const __m512i q_hat =
        _mm512_add_epi64(sum64_quotient(&m->c52, s->s1), sum64_quotient(&m->c104, s->s2));
    const __m512i high =
        _mm512_add_epi64(_mm512_mullo_epi64(m->c52.c, s->s1), _mm512_mullo_epi64(m->c104.c, s->s2));
    const __m512i t =
        _mm512_add_epi64(s->s0, _mm512_sub_epi64(high, _mm512_mullo_epi64(q_hat, m->q)));
    __m512i r = _mm512_sub_epi64(t, _mm512_mullo_epi64(sum64_quotient(&m->one, t), m->q));
    r = _mm512_min_epu64(r, _mm512_sub_epi64(r, m->q2));
    return _mm512_min_epu64(r, _mm512_sub_epi64(r, m->q));
}

static inline __attribute__((always_inline)) __m512i sum64_add_mod(__m512i a, __m512i b, __m512i q)
{
    a = _mm512_add_epi64(a, b);
    return _mm512_min_epu64(a, _mm512_sub_epi64(a, q));
}

static inline __attribute__((always_inline)) void
inner_product_tile_64(const int vecs, uint64_t *out, uint64_t *const *a, uint64_t *const *b,
                      uint64_t terms, const Sum64Mod *m)
{
    const __m512i zero = _mm512_setzero_si512();
    Sum64 s[4];
    for (int v = 0; v < vecs; v++)
        s[v] = (Sum64){zero, zero, zero};
    for (uint64_t t = 0; t < terms; t++)
#pragma GCC unroll 4
        for (int v = 0; v < vecs; v++)
        {
            const __m512i x = _mm512_loadu_si512(a[t] + 8 * v),
                          y = _mm512_loadu_si512(b[t] + 8 * v);
            sum64_add(&s[v], x, _mm512_srli_epi64(x, 52), y, _mm512_srli_epi64(y, 52));
        }
    for (int v = 0; v < vecs; v++)
        _mm512_storeu_si512(out + 8 * v, sum64_add_mod(sum64_close(&s[v], m),
                                                       _mm512_loadu_si512(out + 8 * v), m->q));
}

/* out += sum over t of a[t] b[t]; `n` is a multiple of 8, any number of terms. */
void mod_eltwise_inner_product_addto_64(uint64_t *out, uint64_t *const *a, uint64_t *const *b,
                                        uint64_t terms, uint64_t n, Modulus mod)
{
    const Sum64Mod m = sum64_mod(mod->q);
    uint64_t *at[SUM64_SPAN], *bt[SUM64_SPAN];
    for (uint64_t t0 = 0; t0 < terms; t0 += SUM64_SPAN)
    {
        const uint64_t span = terms - t0 < SUM64_SPAN ? terms - t0 : SUM64_SPAN;
        for (uint64_t t = 0; t < span; t++)
        {
            at[t] = a[t0 + t];
            bt[t] = b[t0 + t];
        }
        uint64_t i = 0;
        for (; i + 32 <= n; i += 32)
        {
            inner_product_tile_64(4, out + i, at, bt, span, &m);
            for (uint64_t t = 0; t < span; t++)
            {
                at[t] += 32;
                bt[t] += 32;
            }
        }
        for (; i < n; i += 8)
        {
            inner_product_tile_64(1, out + i, at, bt, span, &m);
            for (uint64_t t = 0; t < span; t++)
            {
                at[t] += 8;
                bt[t] += 8;
            }
        }
    }
}

/* One register tile of a linear combination: `outputs` outputs by `vecs` vectors from coefficient
 * `off`. */
static inline __attribute__((always_inline)) void
combination_tile_64(const int outputs, const int vecs, uint64_t *const *out, uint64_t *const *x,
                    uint64_t off, const uint64_t *const *entries, const uint32_t *terms,
                    uint64_t count, uint64_t k0, uint64_t k1, int first, const Sum64Mod *m)
{
    const __m512i zero = _mm512_setzero_si512();
    Sum64 s[MOD_COMBINATION_ROWS][4];
    for (int r = 0; r < outputs; r++)
        for (int v = 0; v < vecs; v++)
            s[r][v] = (Sum64){zero, zero, zero};
    for (uint64_t k = k0; k < k1; k++)
    {
        const uint64_t *xt = x[terms[k]] + off;
        if (k + SUM64_PREFETCH_TERMS < count)
        {
            const char *ahead = (const char *)(x[terms[k + SUM64_PREFETCH_TERMS]] + off);
            for (int v = 0; v < vecs; v++)
                _mm_prefetch(ahead + 64 * v, _MM_HINT_T0);
        }
        __m512i xv[4], xh[4];
        for (int v = 0; v < vecs; v++)
        {
            xv[v] = _mm512_loadu_si512(xt + 8 * v);
            xh[v] = _mm512_srli_epi64(xv[v], 52);
        }
        for (int r = 0; r < outputs; r++)
        {
            const __m512i e = _mm512_set1_epi64((long long)entries[r][k]),
                          eh = _mm512_srli_epi64(e, 52);
            for (int v = 0; v < vecs; v++)
                sum64_add(&s[r][v], xv[v], xh[v], e, eh);
        }
    }
    for (int r = 0; r < outputs; r++)
        for (int v = 0; v < vecs; v++)
        {
            uint64_t *o = out[r] + off + 8 * v;
            const __m512i z = sum64_close(&s[r][v], m);
            _mm512_storeu_si512(
                o, first && k0 == 0 ? z : sum64_add_mod(z, _mm512_loadu_si512(o), m->q));
        }
}

/* `n` is a multiple of 8. The Shoup constants are for the primes that leave no room. */
void mod_eltwise_linear_combination_group_64(uint64_t *const *out, uint64_t *const *x,
                                             uint64_t offset, const uint64_t *const *entries,
                                             const uint64_t *const *shoup, const uint32_t *terms,
                                             uint64_t count, uint64_t outputs, uint64_t n,
                                             int first, Modulus mod)
{
    if (!mod_sum64_has_room(mod->q) || count == 0)
    {
        combination64_no_room(out, x, offset, entries, shoup, terms, count, outputs, n, first, mod);
        return;
    }
    const Sum64Mod m = sum64_mod(mod->q);
    for (uint64_t k0 = 0; k0 < count; k0 += SUM64_SPAN)
    {
        const uint64_t k1 = count - k0 < SUM64_SPAN ? count : k0 + SUM64_SPAN;
        /* Enough sums that a term's three dependent multiply-adds are not waited for, and no more
           than the registers hold. */
#define TILES(o, v)                                                                                \
    if (outputs == o)                                                                              \
    {                                                                                              \
        uint64_t i = 0;                                                                            \
        for (; i + 8 * v <= n; i += 8 * v)                                                         \
            combination_tile_64(o, v, out, x, offset + i, entries, terms, count, k0, k1, first,    \
                                &m);                                                               \
        for (; i < n; i += 8)                                                                      \
            combination_tile_64(o, 1, out, x, offset + i, entries, terms, count, k0, k1, first,    \
                                &m);                                                               \
    }
        TILES(3, 2)
        TILES(2, 2)
        TILES(1, 4)
#undef TILES
    }
}
#endif
