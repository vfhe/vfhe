// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
//
// Element-wise kernels on planes of `uint16_t` residues, for a modulus below
// 2^14, and the moves and conversions such planes need. The arithmetic is
// mod_w16.h's; arith_internal.h documents the functions.
//
// Every length works, no alignment is required, and nothing past the length is
// read or written: the last word of a plane is loaded and stored under a mask.
// Outputs may alias inputs.
#include <arith.h>
#include <string.h>
#include "arith_internal.h"
#include "mod_w16.h"

void mod_w16_constants(Modulus mod)
{
    memset(&mod->w16, 0, sizeof(mod->w16));
    if (mod_word(mod->q) != MOD_WORD_16)
        return;
    const uint32_t q = (uint32_t)mod->q;
    const uint32_t bits = 32 - (uint32_t)__builtin_clz(q);
    const uint64_t square = (uint64_t)(q - 1) * (q - 1);
    mod->w16.inv = (uint32_t)((1ULL << 32) / q);
    mod->w16.shift = (uint16_t)(1u << (16 - bits));
    // One product: with y scaled by 2^e and t = bits - e, the quotient estimate
    // is at most one short when (q - 1)^2 / 2^(16 + t) + 2^t / q <= 1. e = 1
    // does for most moduli and e = 2 for the others, those just above a power
    // of two.
    for (uint32_t e = 1; e <= 2; e++)
    {
        const uint32_t t = bits - e;
        const uint64_t m = (1ULL << (16 + t)) / q;
        if (m < 65536 && square * q + (1ULL << (16 + 2 * t)) <= (uint64_t)q << (16 + t))
        {
            mod->w16.m1 = (uint16_t)m;
            mod->w16.twice = e == 2;
            break;
        }
    }
    // A sum of two products: e = 1 keeps the remainder below 4q for every odd q.
    mod->w16.m2 = (uint16_t)((1ULL << (15 + bits)) / q);
    // q^-1 mod 2^32 by Newton's iteration, for q odd.
    uint32_t inverse = 1;
    for (int i = 0; (q & 1) && i < 5; i++)
        inverse *= 2u - q * inverse;
    mod->w16.q_inverse = inverse;
}

// --- arithmetic ---------------------------------------------------------------

void mod_eltwise_add_w16(uint16_t *out, const uint16_t *a, const uint16_t *b, uint64_t n,
                         Modulus mod)
{
    const W16 q = w16_set1((uint32_t)mod->q);
    W16_FOR_EACH_WORD(i, live, 0, n, {
        w16_store(out + i, live, w16_add(w16_load(a + i, live), w16_load(b + i, live), q));
    });
}

void mod_eltwise_sub_w16(uint16_t *out, const uint16_t *a, const uint16_t *b, uint64_t n,
                         Modulus mod)
{
    const W16 q = w16_set1((uint32_t)mod->q);
    W16_FOR_EACH_WORD(i, live, 0, n, {
        w16_store(out + i, live, w16_sub(w16_load(a + i, live), w16_load(b + i, live), q));
    });
}

void mod_eltwise_negate_w16(uint16_t *out, const uint16_t *a, uint64_t n, Modulus mod)
{
    mod_eltwise_scalar_sub_w16(out, 0, a, n, mod);
}

void mod_eltwise_add_scalar_w16(uint16_t *out, const uint16_t *a, uint64_t s, uint64_t n,
                                Modulus mod)
{
    const W16 q = w16_set1((uint32_t)mod->q), sv = w16_set1((uint32_t)(s % mod->q));
    W16_FOR_EACH_WORD(i, live, 0, n,
                      { w16_store(out + i, live, w16_add(w16_load(a + i, live), sv, q)); });
}

void mod_eltwise_sub_scalar_w16(uint16_t *out, const uint16_t *a, uint64_t s, uint64_t n,
                                Modulus mod)
{
    const W16 q = w16_set1((uint32_t)mod->q), sv = w16_set1((uint32_t)(s % mod->q));
    W16_FOR_EACH_WORD(i, live, 0, n,
                      { w16_store(out + i, live, w16_sub(w16_load(a + i, live), sv, q)); });
}

void mod_eltwise_scalar_sub_w16(uint16_t *out, uint64_t s, const uint16_t *a, uint64_t n,
                                Modulus mod)
{
    const W16 q = w16_set1((uint32_t)mod->q), sv = w16_set1((uint32_t)(s % mod->q));
    W16_FOR_EACH_WORD(i, live, 0, n,
                      { w16_store(out + i, live, w16_sub(sv, w16_load(a + i, live), q)); });
}

void mod_eltwise_mul_w16(uint16_t *out, const uint16_t *a, const uint16_t *b, uint64_t n,
                         Modulus mod)
{
    const W16Field F = w16_field(mod, 0);
    W16_FOR_EACH_WORD(i, live, 0, n, {
        w16_store(out + i, live, w16_mul(w16_load(a + i, live), w16_load(b + i, live), &F));
    });
}

void mod_eltwise_scale_w16(uint16_t *out, const uint16_t *a, uint64_t s, uint64_t n, Modulus mod)
{
    const W16Field F = w16_field(mod, 0);
    W16Multiplier M;
    w16_multiplier(&M, &s, 1, 0, mod);
    W16_FOR_EACH_WORD(i, live, 0, n, {
        W16 x = w16_load(a + i, live);
        w16_ext_scale(&x, NULL, &x, &M, 1, &F);
        w16_store(out + i, live, x);
    });
}

void mod_eltwise_fma_w16(uint16_t *out, const uint16_t *a, uint64_t s, uint64_t n, Modulus mod)
{
    const W16Field F = w16_field(mod, 0);
    W16Multiplier M;
    w16_multiplier(&M, &s, 1, 0, mod);
    W16_FOR_EACH_WORD(i, live, 0, n, {
        const W16 x = w16_load(a + i, live);
        W16 o = w16_load(out + i, live);
        w16_ext_scale(&o, &o, &x, &M, 1, &F);
        w16_store(out + i, live, o);
    });
}

void mod_eltwise_mul_addto_w16(uint16_t *out, const uint16_t *a, const uint16_t *b, uint64_t n,
                               Modulus mod)
{
    const W16Field F = w16_field(mod, 0);
    W16_FOR_EACH_WORD(i, live, 0, n, {
        const W16 product = w16_mul(w16_load(a + i, live), w16_load(b + i, live), &F);
        w16_store(out + i, live, w16_add(w16_load(out + i, live), product, F.q));
    });
}

void mod_eltwise_mul_subto_w16(uint16_t *out, const uint16_t *a, const uint16_t *b, uint64_t n,
                               Modulus mod)
{
    const W16Field F = w16_field(mod, 0);
    W16_FOR_EACH_WORD(i, live, 0, n, {
        const W16 product = w16_mul(w16_load(a + i, live), w16_load(b + i, live), &F);
        w16_store(out + i, live, w16_sub(w16_load(out + i, live), product, F.q));
    });
}

// Both sums below keep a word of results in 32-bit lanes and take their terms two
// at a time, reducing once every W16_WIDE_PAIRS pairs.

void mod_eltwise_inner_product_addto_w16(uint16_t *out, uint16_t *const *a, uint16_t *const *b,
                                         uint64_t terms, uint64_t n, Modulus mod)
{
    const W16Limbs L = w16_limbs(mod);
    W16_FOR_EACH_WORD(i, live, 0, n, {
        W16 o = w16_load(out + i, live);
        for (uint64_t t = 0; t < terms;)
        {
            const uint64_t stop = terms - t < 2 * W16_WIDE_PAIRS ? terms : t + 2 * W16_WIDE_PAIRS;
            W16Wide sum = w16_wide_zero();
            for (; t < stop; t += 2)
            {
                const bool pair = t + 1 < terms;
                const W16 x1 = pair ? w16_load(a[t + 1] + i, live) : w16_set1(0);
                const W16 y1 = pair ? w16_load(b[t + 1] + i, live) : w16_set1(0);
                sum = w16_wide_add(sum, w16_interleave(w16_load(a[t] + i, live), x1),
                                   w16_interleave(w16_load(b[t] + i, live), y1));
            }
            o = w16_add(o, w16_wide_reduce(sum, &L), L.F.q);
        }
        w16_store(out + i, live, o);
    });
}

// The combination of `outputs` rows, a compile-time constant. packed[r * pairs + k]
// is the pair of entries of output r for terms 2k and 2k + 1.
W16_INLINE void linear_combination(uint16_t *const *out, uint16_t *const *x, uint64_t offset,
                                   const uint32_t *packed, const uint32_t *terms, uint64_t count,
                                   const uint64_t outputs, uint64_t n, bool first, Modulus mod)
{
    const W16Limbs L = w16_limbs(mod);
    const uint64_t pairs = (count + 1) / 2;
    W16_FOR_EACH_WORD(i, live, offset, offset + n, {
        W16 o[MOD_COMBINATION_ROWS];
        W16_EACH(outputs, uint64_t r = 0, r < outputs, r++,
                 { o[r] = first ? w16_set1(0) : w16_load(out[r] + i, live); });
        for (uint64_t k = 0; k < pairs;)
        {
            const uint64_t stop = pairs - k < W16_WIDE_PAIRS ? pairs : k + W16_WIDE_PAIRS;
            W16Wide sum[MOD_COMBINATION_ROWS];
            W16_EACH(outputs, uint64_t r = 0, r < outputs, r++, { sum[r] = w16_wide_zero(); });
            for (; k < stop; k++)
            {
                const W16 x1 =
                    2 * k + 1 < count ? w16_load(x[terms[2 * k + 1]] + i, live) : w16_set1(0);
                const W16Wide xs = w16_interleave(w16_load(x[terms[2 * k]] + i, live), x1);
                W16_EACH(outputs, uint64_t r = 0, r < outputs, r++, {
                    sum[r] = w16_wide_add(sum[r], xs, w16_constant_pair(packed[r * pairs + k]));
                });
            }
            W16_EACH(outputs, uint64_t r = 0, r < outputs, r++,
                     { o[r] = w16_add(o[r], w16_wide_reduce(sum[r], &L), L.F.q); });
        }
        W16_EACH(outputs, uint64_t r = 0, r < outputs, r++, { w16_store(out[r] + i, live, o[r]); });
    });
}

void mod_eltwise_linear_combination_group_w16(uint16_t *const *out, uint16_t *const *x,
                                              uint64_t offset, const uint64_t *const *entries,
                                              const uint32_t *terms, uint64_t count,
                                              uint64_t outputs, uint64_t n, int first, Modulus mod)
{
    assert(count <= MOD_INNER_PRODUCT_MAX_TERMS && outputs <= MOD_COMBINATION_ROWS);
    const uint64_t pairs = (count + 1) / 2;
    uint32_t packed[MOD_COMBINATION_ROWS * MOD_INNER_PRODUCT_MAX_TERMS / 2 + 1];
    for (uint64_t r = 0; r < outputs; r++)
        for (uint64_t k = 0; k < pairs; k++)
            packed[r * pairs + k] = (uint32_t)entries[r][2 * k] |
                                    (2 * k + 1 < count ? (uint32_t)entries[r][2 * k + 1] << 16 : 0);
    if (outputs == 3)
        linear_combination(out, x, offset, packed, terms, count, 3, n, first, mod);
    else if (outputs == 2)
        linear_combination(out, x, offset, packed, terms, count, 2, n, first, mod);
    else if (outputs == 1)
        linear_combination(out, x, offset, packed, terms, count, 1, n, first, mod);
}

// --- moves --------------------------------------------------------------------

void vec_interleave_u16(uint16_t *out, const uint16_t *even, const uint16_t *odd, uint64_t n)
{
    W16_FOR_EACH_WORD(i, live, 0, n, {
        w16_store_pairs(out + 2 * i, live, w16_load(even + i, live), w16_load(odd + i, live));
    });
}

void vec_split_pairs_u16(uint16_t *even, uint16_t *odd, const uint16_t *in, uint64_t n)
{
    W16_FOR_EACH_WORD(i, live, 0, n, {
        W16 u;
        W16 v;
        w16_load_pairs(&u, &v, in + 2 * i, live);
        w16_store(even + i, live, u);
        w16_store(odd + i, live, v);
    });
}

// --- between word sizes ---------------------------------------------------------

void vec_narrow_u16_from_u64(uint16_t *out, const uint64_t *in, uint64_t n)
{
    for (uint64_t i = 0; i < n; i++)
        out[i] = (uint16_t)in[i];
}

void vec_widen_u64_from_u16(uint64_t *out, const uint16_t *in, uint64_t n)
{
    for (uint64_t i = 0; i < n; i++)
        out[i] = in[i];
}

void vec_widen_u32_from_u16(uint32_t *out, const uint16_t *in, uint64_t n)
{
    for (uint64_t i = 0; i < n; i++)
        out[i] = in[i];
}

// The centered representative of x < q_in modulo q > q_in: x, or x + (q - q_in).
void mod_eltwise_reduce_centered_w32_from_u16(uint32_t *out, const uint16_t *in, uint64_t q_in,
                                              uint64_t n, Modulus mod)
{
    assert(q_in < mod->q);
    const uint32_t half = (uint32_t)(q_in >> 1), shift = (uint32_t)(mod->q - q_in);
    for (uint64_t i = 0; i < n; i++)
        out[i] = in[i] + (in[i] > half ? shift : 0);
}

void mod_eltwise_reduce_centered_from_u16(uint64_t *out, const uint16_t *in, uint64_t q_in,
                                          uint64_t n, Modulus mod)
{
    assert(q_in < mod->q);
    const uint64_t half = q_in >> 1, shift = mod->q - q_in;
    for (uint64_t i = 0; i < n; i++)
        out[i] = in[i] + (in[i] > half ? shift : 0);
}

// A 16-bit word mod q: its product by 1, which Shoup's form takes any word for.
W16_INLINE void reduce_u16(uint16_t *out, const uint16_t *in, bool centered, uint64_t q_in,
                           uint64_t n, Modulus mod)
{
    const W16Limbs L = w16_limbs(mod);
#if VFHE_HAVE_AVX512BW
    const W16 half = w16_set1((uint32_t)(q_in >> 1));
    const W16 lift = w16_set1((uint32_t)((mod->q - q_in % mod->q) % mod->q)); // -q_in mod q
#else
    const uint32_t half = (uint32_t)(q_in >> 1);
    const uint32_t lift = (uint32_t)((mod->q - q_in % mod->q) % mod->q);
#endif
    W16_FOR_EACH_WORD(i, live, 0, n, {
        W16 x = w16_load(in + i, live);
#if VFHE_HAVE_AVX512BW
        if (centered)
            x = _mm512_mask_add_epi16(x, _mm512_cmpgt_epu16_mask(x, half), x, lift);
#else
        if (centered && x > half)
            x += lift;
#endif
        w16_store(out + i, live, w16_scale_by(x, &L.M, 0, &L.F));
    });
}

void mod_eltwise_reduce_w16(uint16_t *out, const uint16_t *in, uint64_t n, Modulus mod)
{
    reduce_u16(out, in, false, 0, n, mod);
}

void mod_eltwise_reduce_centered_w16(uint16_t *out, const uint16_t *in, uint64_t q_in, uint64_t n,
                                     Modulus mod)
{
    reduce_u16(out, in, true, q_in, n, mod);
}

#if VFHE_HAVE_AVX512BW

// Limbs j and j + 1 of 16 words of 64 bits: lanes 0..15 take limb j and 16..31
// limb j + 1.
W16_INLINE W16 limbs_of_u64(__m512i a, __m512i b, int j)
{
    const W16 at = _mm512_set_epi16(61, 57, 53, 49, 45, 41, 37, 33, 29, 25, 21, 17, 13, 9, 5, 1, 60,
                                    56, 52, 48, 44, 40, 36, 32, 28, 24, 20, 16, 12, 8, 4, 0);
    return _mm512_permutex2var_epi16(a, _mm512_add_epi16(at, w16_set1((uint32_t)j)), b);
}

// 32 words of 64 bits, given 8 to a register, mod q.
W16_INLINE W16 reduce_u64_word(const __m512i *x, const W16Limbs *L)
{
    const W16 a = limbs_of_u64(x[0], x[1], 0), b = limbs_of_u64(x[2], x[3], 0);
    const W16 c = limbs_of_u64(x[0], x[1], 2), d = limbs_of_u64(x[2], x[3], 2);
    const W16 low = w16_reduce_limb_pair(_mm512_shuffle_i64x2(a, b, 0x44),
                                         _mm512_shuffle_i64x2(a, b, 0xEE), 0, L);
    const W16 high = w16_reduce_limb_pair(_mm512_shuffle_i64x2(c, d, 0x44),
                                          _mm512_shuffle_i64x2(c, d, 0xEE), 2, L);
    return w16_reduce_twice(_mm512_add_epi16(low, high), &L->F);
}

// What a word goes through before it is reduced as an unsigned one.
typedef enum
{
    PLAIN,
    CENTERED, // a residue mod q_in, moved to (-q_in / 2, q_in / 2]
    SIGNED    // two's complement
} WordKind;

W16_INLINE void reduce_u64(uint16_t *out, const uint64_t *in, const WordKind kind, uint64_t q_in,
                           uint64_t n, Modulus mod)
{
    const W16Limbs L = w16_limbs(mod);
    const __m512i half = _mm512_set1_epi64((long long)(q_in >> 1));
    const __m512i lift = _mm512_set1_epi64((long long)((mod->q - q_in % mod->q) % mod->q));
    const __m512i sign = _mm512_set1_epi64(INT64_MIN);
    const W16 bias = w16_set1((uint32_t)((1ULL << 63) % mod->q));
    for (uint64_t i = 0; i < n; i += W16_LANES)
    {
        const uint64_t live = n - i < W16_LANES ? n - i : W16_LANES;
        const uint32_t lanes = UINT32_MAX >> (W16_LANES - live);
        __m512i x[4];
        W16_UNROLL
        for (int j = 0; j < 4; j++)
            x[j] = _mm512_maskz_loadu_epi64((__mmask8)(lanes >> (8 * j)), in + i + 8 * j);
        W16_UNROLL
        for (int j = 0; j < 4; j++)
            x[j] =
                kind == CENTERED
                    ? _mm512_mask_add_epi64(x[j], _mm512_cmpgt_epu64_mask(x[j], half), x[j], lift)
                : kind == SIGNED ? _mm512_xor_si512(x[j], sign) // adds 2^63
                                 : x[j];
        W16 r = reduce_u64_word(x, &L);
        if (kind == SIGNED)
            r = w16_sub(r, bias, L.F.q);
        w16_store(out + i, live, r);
    }
}

W16_INLINE void reduce_u32(uint16_t *out, const uint32_t *in, const bool centered, uint64_t q_in,
                           uint64_t n, Modulus mod)
{
    const W16Limbs L = w16_limbs(mod);
    const __m512i half = _mm512_set1_epi32((int)(q_in >> 1));
    const __m512i lift = _mm512_set1_epi32((int)((mod->q - q_in % mod->q) % mod->q));
    const W16 even = w16_even_positions();
    for (uint64_t i = 0; i < n; i += W16_LANES)
    {
        const uint64_t live = n - i < W16_LANES ? n - i : W16_LANES;
        const uint32_t lanes = UINT32_MAX >> (W16_LANES - live);
        __m512i x[2];
        x[0] = _mm512_maskz_loadu_epi32((__mmask16)lanes, in + i);
        x[1] = _mm512_maskz_loadu_epi32((__mmask16)(lanes >> 16), in + i + 16);
        if (centered)
        {
            x[0] = _mm512_mask_add_epi32(x[0], _mm512_cmpgt_epu32_mask(x[0], half), x[0], lift);
            x[1] = _mm512_mask_add_epi32(x[1], _mm512_cmpgt_epu32_mask(x[1], half), x[1], lift);
        }
        const W16 l0 = _mm512_permutex2var_epi16(x[0], even, x[1]);
        const W16 l1 = _mm512_permutex2var_epi16(x[0], _mm512_add_epi16(even, w16_set1(1)), x[1]);
        w16_store(out + i, live, w16_reduce_once(w16_reduce_limb_pair(l0, l1, 0, &L), L.F.q));
    }
}

void mod_eltwise_reduce_w16_from_u64(uint16_t *out, const uint64_t *in, uint64_t n, Modulus mod)
{
    reduce_u64(out, in, PLAIN, 0, n, mod);
}

void mod_eltwise_reduce_centered_w16_from_u64(uint16_t *out, const uint64_t *in, uint64_t q_in,
                                              uint64_t n, Modulus mod)
{
    reduce_u64(out, in, CENTERED, q_in, n, mod);
}

void mod_eltwise_reduce_signed_w16(uint16_t *out, const int64_t *in, uint64_t n, Modulus mod)
{
    reduce_u64(out, (const uint64_t *)in, SIGNED, 0, n, mod);
}

void mod_eltwise_reduce_w16_from_u32(uint16_t *out, const uint32_t *in, uint64_t n, Modulus mod)
{
    reduce_u32(out, in, false, 0, n, mod);
}

void mod_eltwise_reduce_centered_w16_from_u32(uint16_t *out, const uint32_t *in, uint64_t q_in,
                                              uint64_t n, Modulus mod)
{
    reduce_u32(out, in, true, q_in, n, mod);
}

#else

void mod_eltwise_reduce_w16_from_u64(uint16_t *out, const uint64_t *in, uint64_t n, Modulus mod)
{
    for (uint64_t i = 0; i < n; i++)
        out[i] = (uint16_t)modq(in[i], mod);
}

void mod_eltwise_reduce_centered_w16_from_u64(uint16_t *out, const uint64_t *in, uint64_t q_in,
                                              uint64_t n, Modulus mod)
{
    const uint64_t lift = (mod->q - q_in % mod->q) % mod->q;
    for (uint64_t i = 0; i < n; i++)
        out[i] = (uint16_t)reduce_centered_modq(in[i], q_in >> 1, lift, mod);
}

void mod_eltwise_reduce_signed_w16(uint16_t *out, const int64_t *in, uint64_t n, Modulus mod)
{
    const uint64_t bias = (1ULL << 63) % mod->q;
    for (uint64_t i = 0; i < n; i++)
        out[i] = (uint16_t)sub_modq(modq((uint64_t)in[i] ^ (1ULL << 63), mod), bias, mod->q);
}

void mod_eltwise_reduce_w16_from_u32(uint16_t *out, const uint32_t *in, uint64_t n, Modulus mod)
{
    for (uint64_t i = 0; i < n; i++)
        out[i] = (uint16_t)mod_w16_reduce(in[i], mod);
}

void mod_eltwise_reduce_centered_w16_from_u32(uint16_t *out, const uint32_t *in, uint64_t q_in,
                                              uint64_t n, Modulus mod)
{
    const uint32_t half = (uint32_t)(q_in >> 1);
    const uint32_t lift = (uint32_t)((mod->q - q_in % mod->q) % mod->q);
    for (uint64_t i = 0; i < n; i++)
        out[i] = (uint16_t)mod_w16_reduce(in[i] + (in[i] > half ? lift : 0), mod);
}

#endif // VFHE_HAVE_AVX512BW
