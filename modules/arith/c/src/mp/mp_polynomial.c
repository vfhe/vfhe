// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
#include <inttypes.h>
#include <arith.h>
#include <alloc.h>
#include <crypto.h>
#include "kernels/ifma52.h"
// RNS row width and accessors, for the RNS <-> MP conversions below.
#include "arith_internal.h"

int get_mp_vector_size(void)
{
#if VFHE_HAVE_AVX512IFMA
    return 8;
#else
    return 1;
#endif
}

// Whole vectors a plane of N words spans, and the words that many hold. A
// plane is allocated to the second and zeroed, so the vector bodies below walk
// the first without a tail: the words past N are scratch nobody reads.
static inline size_t vector_count(uint64_t N) { return (size_t)((N + 7) / 8); }
static inline size_t padded_length(uint64_t N) { return 8 * vector_count(N); }

MPPolynomial new_mp_polynomial(uint64_t N, uint64_t d)
{
    MPPolynomial res = (MPPolynomial)safe_malloc(sizeof(*res));
    res->coeffs = (uint64_t **)safe_malloc(sizeof(*res->coeffs) * d);
    res->d = d;
    res->N = N;
    for (size_t i = 0; i < d; i++)
    {
        const size_t bytes = sizeof(**(res->coeffs)) * padded_length(N);
        res->coeffs[i] = (uint64_t *)safe_aligned_malloc(bytes);
        memset(res->coeffs[i], 0, bytes);
    }
    return res;
}

void free_mp_polynomial(MPPolynomial p)
{
    for (size_t i = 0; i < p->d; i++)
    {
        free(p->coeffs[i]);
    }
    free(p->coeffs);
    free(p);
}

// out = in*X^a mod (X^N + 1)
void mp_polynomial_mul_by_xai(MPPolynomial out, MPPolynomial in, uint64_t a)
{
    const uint64_t N = out->N;
    assert(out->d == in->d);
    assert(out->N == in->N);
    a &= ((N << 1) - 1); // a % 2N
    if (!a)
        return;
    for (size_t j = 0; j < in->d; j++)
    {
        if (a < N)
        {
            for (uint64_t i = 0; i < a; i++)
                out->coeffs[j][i] = -in->coeffs[j][i - a + N];
            for (uint64_t i = a; i < N; i++)
                out->coeffs[j][i] = in->coeffs[j][i - a];
        }
        else
        {
            for (uint64_t i = 0; i < a - N; i++)
                out->coeffs[j][i] = in->coeffs[j][i - a + 2 * N];
            for (uint64_t i = a - N; i < N; i++)
                out->coeffs[j][i] = -in->coeffs[j][i - a + N];
        }
    }
}

void mp_polynomial_negate(MPPolynomial out, MPPolynomial in)
{
#if VFHE_HAVE_AVX512IFMA
    __m512i neg_mask = _mm512_set1_epi64(0x000FFFFFFFFFFFFFULL);
    __m512i neg_mask2 = _mm512_set1_epi64(1);
    for (size_t j = 0; j < in->d; j++)
    {
        __m512i *inv = (__m512i *)in->coeffs[j];
        __m512i *outv = (__m512i *)out->coeffs[j];
        for (size_t i = 0; i < vector_count(in->N); i++)
        {
            outv[i] = _mm512_xor_epi64(inv[i], neg_mask);
            if (j == 0)
                outv[i] = _mm512_add_epi64(outv[i], neg_mask2);
        }
    }
#else
    for (size_t j = 0; j < in->d; j++)
    {
        for (size_t i = 0; i < in->N; i++)
        {
            out->coeffs[j][i] = in->coeffs[j][i] ^ 0x000FFFFFFFFFFFFFULL;
            if (j == 0)
                out->coeffs[j][i] += 1;
        }
    }
#endif
}

void mp_polynomial_add(MPPolynomial out, MPPolynomial a, MPPolynomial b)
{
#if VFHE_HAVE_AVX512IFMA
    for (size_t j = 0; j < a->d; j++)
    {
        __m512i *av = (__m512i *)a->coeffs[j];
        __m512i *bv = (__m512i *)b->coeffs[j];
        __m512i *outv = (__m512i *)out->coeffs[j];
        for (size_t i = 0; i < vector_count(a->N); i++)
        {
            outv[i] = _mm512_add_epi64(av[i], bv[i]);
        }
    }
#else
    for (size_t j = 0; j < a->d; j++)
    {
        for (size_t i = 0; i < a->N; i++)
        {
            out->coeffs[j][i] = a->coeffs[j][i] + b->coeffs[j][i];
        }
    }
#endif
}

void mp_polynomial_drop_digits(MPPolynomial p, uint64_t num_digits)
{
    for (size_t i = 1; i <= num_digits; i++)
    {
        free(p->coeffs[p->d - i]);
    }
    p->d -= num_digits;
}

void mp_polynomial_rnd(MPPolynomial poly)
{
#if VFHE_HAVE_AVX512IFMA
    __m512i and_mask = _mm512_set1_epi64(0x000FFFFFFFFFFFFFULL);
    for (size_t j = 0; j < poly->d; j++)
    {
        generate_random_bytes(sizeof(uint64_t) * poly->N, (uint8_t *)poly->coeffs[j]);
        __m512i *polyv = (__m512i *)poly->coeffs[j];
        for (size_t i = 0; i < vector_count(poly->N); i++)
        {
            polyv[i] = _mm512_and_epi64(polyv[i], and_mask);
        }
    }
#else
    for (size_t j = 0; j < poly->d; j++)
    {
        generate_random_bytes(sizeof(uint64_t) * poly->N, (uint8_t *)poly->coeffs[j]);
        for (size_t i = 0; i < poly->N; i++)
        {
            poly->coeffs[j][i] &= 0x000FFFFFFFFFFFFFULL;
        }
    }
#endif
}

// MPPolynomials should not have carry bits
void mp_polynomial_scale(MPPolynomial out, MPPolynomial in, uint64_t scale)
{
#if VFHE_HAVE_AVX512IFMA
    __m512i zero = _mm512_setzero_si512();
    __m512i scalev = _mm512_set1_epi64(scale);
    for (size_t j = 0; j < in->d; j++)
    {
        __m512i *inv = (__m512i *)in->coeffs[j];
        __m512i *outv_prev = (__m512i *)out->coeffs[j - 1];
        __m512i *outv = (__m512i *)out->coeffs[j];
        for (size_t i = 0; i < vector_count(in->N); i++)
        {
            if (j > 0)
                outv_prev[i] = _mm512_madd52hi_epu64(outv_prev[i], inv[i], scalev);
            outv[i] = _mm512_madd52lo_epu64(zero, inv[i], scalev);
        }
    }
#else
    for (size_t j = 0; j < in->d; j++)
    {
        for (size_t i = 0; i < in->N; i++)
        {
            if (j > 0)
                out->coeffs[j - 1][i] = madd52hi(out->coeffs[j - 1][i], in->coeffs[j][i], scale);
            out->coeffs[j][i] = madd52lo(0, in->coeffs[j][i], scale);
        }
    }
#endif
}

void mp_polynomial_sp_scale_mp(MPPolynomial out, MPPolynomial in, mp_vector_t *scale)
{
#if VFHE_HAVE_AVX512IFMA
    __m512i zero = _mm512_setzero_si512();
    for (size_t j = 0; j < in->d; j++)
    {
        __m512i *inv_sp = (__m512i *)in->coeffs[0];
        __m512i *outv_prev = (__m512i *)out->coeffs[j - 1];
        __m512i *outv = (__m512i *)out->coeffs[j];
        for (size_t i = 0; i < vector_count(in->N); i++)
        {
            if (j > 0)
                outv_prev[i] = _mm512_madd52hi_epu64(outv_prev[i], scale[j], inv_sp[i]);
            outv[i] = _mm512_madd52lo_epu64(zero, scale[j], inv_sp[i]);
        }
    }
#else
    for (size_t j = 0; j < in->d; j++)
    {
        for (size_t i = 0; i < in->N; i++)
        {
            if (j > 0)
                out->coeffs[j - 1][i] = madd52hi(out->coeffs[j - 1][i], scale[j], in->coeffs[0][i]);
            out->coeffs[j][i] = madd52lo(0, scale[j], in->coeffs[0][i]);
        }
    }
#endif
}

void mp_polynomial_int_sp_scale_mp(MPPolynomial out, uint64_t *in, MPScalar scale)
{
#if VFHE_HAVE_AVX512IFMA
    __m512i zero = _mm512_setzero_si512();
    for (size_t j = 0; j < out->d - 1; j++)
    {
        __m512i *inv_sp = (__m512i *)in;
        __m512i *outv_next = (__m512i *)out->coeffs[j + 1];
        __m512i *outv = (__m512i *)out->coeffs[j];
        for (size_t i = 0; i < vector_count(out->N); i++)
        {
            outv_next[i] = _mm512_madd52hi_epu64(zero, scale->digits[j], inv_sp[i]);
            if (j == 0)
            {
                outv[i] = _mm512_madd52lo_epu64(zero, scale->digits[j], inv_sp[i]);
            }
            else
            {
                outv[i] = _mm512_madd52lo_epu64(outv[i], scale->digits[j], inv_sp[i]);
            }
        }
    }
#else
    for (size_t j = 0; j < out->d - 1; j++)
    {
        for (size_t i = 0; i < out->N; i++)
        {
            out->coeffs[j + 1][i] = madd52hi(0, scale->digits[j], in[i]);
            if (j == 0)
            {
                out->coeffs[j][i] = madd52lo(0, scale->digits[j], in[i]);
            }
            else
            {
                out->coeffs[j][i] = madd52lo(out->coeffs[j][i], scale->digits[j], in[i]);
            }
        }
    }
#endif
}

void mp_polynomial_int_sp_scale_addto_mp(MPPolynomial out, uint64_t *in, MPScalar scale)
{
#if VFHE_HAVE_AVX512IFMA
    for (size_t j = 0; j < out->d - 1; j++)
    {
        __m512i *inv_sp = (__m512i *)in;
        __m512i *outv_next = (__m512i *)out->coeffs[j + 1];
        __m512i *outv = (__m512i *)out->coeffs[j];
        for (size_t i = 0; i < vector_count(out->N); i++)
        {
            outv_next[i] = _mm512_madd52hi_epu64(outv_next[i], scale->digits[j], inv_sp[i]);
            outv[i] = _mm512_madd52lo_epu64(outv[i], scale->digits[j], inv_sp[i]);
        }
    }
#else
    for (size_t j = 0; j < out->d - 1; j++)
    {
        for (size_t i = 0; i < out->N; i++)
        {
            out->coeffs[j + 1][i] = madd52hi(out->coeffs[j + 1][i], scale->digits[j], in[i]);
            out->coeffs[j][i] = madd52lo(out->coeffs[j][i], scale->digits[j], in[i]);
        }
    }
#endif
}

void mp_polynomial_scale_addto(MPPolynomial out, MPPolynomial in, uint64_t scale)
{
#if VFHE_HAVE_AVX512IFMA
    __m512i scalev = _mm512_set1_epi64(scale);
    for (size_t j = 0; j < in->d; j++)
    {
        __m512i *inv = (__m512i *)in->coeffs[j];
        __m512i *outv_prev = (__m512i *)out->coeffs[j - 1];
        __m512i *outv = (__m512i *)out->coeffs[j];
        for (size_t i = 0; i < vector_count(in->N); i++)
        {
            if (j > 0)
                outv_prev[i] = _mm512_madd52hi_epu64(outv_prev[i], inv[i], scalev);
            outv[i] = _mm512_madd52lo_epu64(outv[i], inv[i], scalev);
        }
    }
#else
    for (size_t j = 0; j < in->d; j++)
    {
        for (size_t i = 0; i < in->N; i++)
        {
            if (j > 0)
                out->coeffs[j - 1][i] = madd52hi(out->coeffs[j - 1][i], in->coeffs[j][i], scale);
            out->coeffs[j][i] = madd52lo(out->coeffs[j][i], in->coeffs[j][i], scale);
        }
    }
#endif
}

void mp_polynomial_zero(MPPolynomial poly)
{
    for (size_t j = 0; j < poly->d; j++)
    {
        memset(poly->coeffs[j], 0, sizeof(uint64_t) * poly->N);
    }
}

void mp_polynomial_propagate_carry(MPPolynomial p)
{
#if VFHE_HAVE_AVX512IFMA
    __m512i mod_mask = _mm512_set1_epi64(0x000FFFFFFFFFFFFFULL);
    for (uint64_t j = 0; j < p->d - 1; j++)
    {
        __m512i *pv = (__m512i *)p->coeffs[j];
        __m512i *pv_next = (__m512i *)p->coeffs[j + 1];
        for (size_t i = 0; i < vector_count(p->N); i++)
        {
            // propagate carry
            // this can be cheaper in enchange for some bits of precision using
            // _mm512_madd52hi_epu64
            pv_next[i] = _mm512_add_epi64(pv_next[i], _mm512_srli_epi64(pv[i], 52));
            pv[i] = _mm512_and_epi64(pv[i], mod_mask); // remove MSB
        }
    }
    __m512i *pv = (__m512i *)p->coeffs[p->d - 1];
    for (size_t i = 0; i < vector_count(p->N); i++)
    {
        pv[i] = _mm512_and_epi64(pv[i], mod_mask); // remove MSB
    }
#else
    for (uint64_t j = 0; j < p->d - 1; j++)
    {
        for (size_t i = 0; i < p->N; i++)
        {
            p->coeffs[j + 1][i] += p->coeffs[j][i] >> 52;
            p->coeffs[j][i] &= 0x000FFFFFFFFFFFFFULL;
        }
    }
    for (size_t i = 0; i < p->N; i++)
    {
        p->coeffs[p->d - 1][i] &= 0x000FFFFFFFFFFFFFULL;
    }
#endif
}

// out = a*b mod (X^N + 1)
void mp_polynomial_mul_addto_sparse_MPPolynomial(MPPolynomial out, MPPolynomial a, uint64_t *b,
                                                 uint64_t size)
{
    const uint64_t N = a->N, N_mask = N - 1;
    MPPolynomial a_neg = new_mp_polynomial(N, a->d);
    mp_polynomial_negate(a_neg, a);
    mp_polynomial_propagate_carry(a_neg);
    for (size_t i = 0; i < size; i++)
    {
        for (size_t j = 0; j < N; j++)
        {
            const uint64_t pos = (b[i] + j) & N_mask,
                           sign = (((b[i] & N_mask) + j) >= N) ^ (b[i] >> 63);
            for (size_t k = 0; k < a->d; k++)
            {
                if (sign)
                    out->coeffs[k][j] += a_neg->coeffs[k][pos];
                else
                    out->coeffs[k][j] += a->coeffs[k][pos];
            }
        }
    }
    mp_polynomial_propagate_carry(out);
    free_mp_polynomial(a_neg);
}

void print_MPScalar(MPScalar x)
{
#if VFHE_HAVE_AVX512IFMA
    uint64_t *v_int = (uint64_t *)x->digits;
    printf("0x");
    for (int64_t i = x->d - 1; i >= 0; i--)
    {
        printf("%013" PRIx64, v_int[i * 8]);
    }
    printf("\n");
#else
    printf("0x");
    for (int64_t i = x->d - 1; i >= 0; i--)
    {
        printf("%013" PRIx64, x->digits[i]);
    }
    printf("\n");
#endif
}

uint64_t array32_bit_slice52(uint64_t *array, uint64_t start)
{
    uint64_t res = 0;
    const uint64_t word_idx = start / 32, word_shift = 52 - 32 + (start % 32),
                   mod_mask = (1ULL << 52) - 1;
    res |= array[word_idx] << word_shift;
    if (word_shift < 32)
    {
        res |= array[word_idx + 1] >> (32 - word_shift);
    }
    else
    {
        res |= array[word_idx + 1] << (word_shift - 32);
        res |= array[word_idx + 2] >> (64 - word_shift);
    }
    res &= mod_mask;
    return res;
}

mp_vector_t *load_m512(uint64_t in)
{
#if VFHE_HAVE_AVX512IFMA
    __m512i *res = (__m512i *)safe_aligned_malloc(sizeof(__m512i));
    *res = _mm512_set1_epi64(in);
    return res;
#else
    uint64_t *res = (uint64_t *)safe_malloc(sizeof(uint64_t));
    *res = in;
    return res;
#endif
}

MPScalar mp_load(uint64_t *in, uint64_t d)
{
    MPScalar out;
    out = (MPScalar)safe_malloc(sizeof(*out));
    out->d = d;
#if VFHE_HAVE_AVX512IFMA
    out->digits = (__m512i *)safe_aligned_malloc(d * sizeof(__m512i));
    for (size_t i = 0; i < d; i++)
        out->digits[i] = _mm512_set1_epi64(in[i]);
#else
    out->digits = (uint64_t *)safe_malloc(d * sizeof(uint64_t));
    for (size_t i = 0; i < d; i++)
        out->digits[i] = in[i];
#endif
    return out;
}

void mp_scale(MPScalar out, MPScalar in, mp_vector_t *m)
{
    assert(in != out);
    assert(out->d >= in->d + 1);
#if VFHE_HAVE_AVX512IFMA
    __m512i mod_mask = _mm512_set1_epi64(0x000FFFFFFFFFFFFFULL);
    __m512i zero = _mm512_setzero_si512();
    out->digits[0] = zero;
    for (size_t j = 0; j < in->d; j++)
    {
        out->digits[j + 1] = _mm512_madd52hi_epu64(zero, in->digits[j], *m);
        out->digits[j] = _mm512_madd52lo_epu64(out->digits[j], in->digits[j], *m);
        out->digits[j + 1] =
            _mm512_add_epi64(out->digits[j + 1], _mm512_srli_epi64(out->digits[j], 52));
        out->digits[j] = _mm512_and_epi64(out->digits[j], mod_mask); // remove MSB
    }
#else
    out->digits[0] = 0;
    for (size_t j = 0; j < in->d; j++)
    {
        out->digits[j + 1] = madd52hi(0, in->digits[j], *m);
        out->digits[j] = madd52lo(out->digits[j], in->digits[j], *m);
        out->digits[j + 1] += out->digits[j] >> 52;
        out->digits[j] &= 0x000FFFFFFFFFFFFFULL;
    }
#endif
}

void mp_sub(MPScalar out, MPScalar a, MPScalar b)
{
    assert(b != out);
#if VFHE_HAVE_AVX512IFMA
    __m512i mod_mask = _mm512_set1_epi64(0x000FFFFFFFFFFFFFULL);
    __m512i neg_mask = _mm512_set1_epi64(0x000FFFFFFFFFFFFFULL);
    __m512i one = _mm512_set1_epi64(1), tmp;
    for (size_t j = 0; j < out->d; j++)
    {
        // out = - b
        if (j < b->d)
        {
            tmp = _mm512_xor_epi64(b->digits[j], neg_mask);
        }
        else
        {
            tmp = neg_mask;
        }
        if (j == 0)
            tmp = _mm512_add_epi64(tmp, one);
        // out = -b + a
        out->digits[j] = _mm512_add_epi64(tmp, a->digits[j]);
    }
    for (size_t j = 0; j < out->d - 1; j++)
    {
        out->digits[j + 1] =
            _mm512_add_epi64(out->digits[j + 1], _mm512_srli_epi64(out->digits[j], 52));
        out->digits[j] = _mm512_and_epi64(out->digits[j], mod_mask);
    }
    out->digits[out->d - 1] = _mm512_and_epi64(out->digits[out->d - 1], mod_mask);
#else
    for (size_t j = 0; j < out->d; j++)
    {
        uint64_t tmp;
        if (j < b->d)
        {
            tmp = b->digits[j] ^ 0x000FFFFFFFFFFFFFULL;
        }
        else
        {
            tmp = 0x000FFFFFFFFFFFFFULL;
        }
        if (j == 0)
            tmp += 1;
        out->digits[j] = tmp + a->digits[j];
    }
    for (size_t j = 0; j < out->d - 1; j++)
    {
        out->digits[j + 1] += out->digits[j] >> 52;
        out->digits[j] &= 0x000FFFFFFFFFFFFFULL;
    }
    out->digits[out->d - 1] &= 0x000FFFFFFFFFFFFFULL;
#endif
}

#if VFHE_HAVE_AVX512IFMA
#define MPScalar_stack_alloc_(var, size, suffix)                                                   \
    struct _MPScalar __p##suffix;                                                                  \
    __p##suffix.d = (size);                                                                        \
    __m512i __tmp##suffix[(size)];                                                                 \
    __p##suffix.digits = __tmp##suffix;                                                            \
    var = &__p##suffix;

#define MPScalar_stack_alloc__(var, size, suffix) MPScalar_stack_alloc_(var, size, suffix)
#define MPScalar_stack_alloc(var, size) MPScalar_stack_alloc__(var, size, __LINE__)
#endif

void mp_polynomial_mod_reduce(MPPolynomial out, MPScalar q, mp_vector_t *m, uint64_t k)
{
#if VFHE_HAVE_AVX512IFMA
    __m512i zero = _mm512_setzero_si512();
    MPScalar tmp1, tmp2;
    MPScalar_stack_alloc(tmp1, out->d + 1);
    MPScalar_stack_alloc(tmp2, out->d);

    for (size_t i = 0; i < vector_count(out->N); i++)
    {
        // tmp2 = x
        for (size_t j = 0; j < out->d; j++)
            tmp2->digits[j] = ((__m512i *)(out->coeffs[j]))[i];
        // tmp1 = x*m
        tmp1->d = out->d + 1;
        mp_scale(tmp1, tmp2, m);
        // quo = tmp/2**k = x*m / 2**k
        const uint64_t bit_length = 52 * out->d - k;
        __m512i quo = tmp1->digits[out->d] << bit_length;
        quo |= tmp1->digits[out->d - 1] >> (52 - bit_length);
        // tmp1 = quo*q
        tmp1->d = out->d;
        mp_scale(tmp1, q, &quo);
        // x = x - quo*q
        mp_sub(tmp2, tmp2, tmp1);
        mp_sub(tmp1, tmp2, q);
        __mmask8 select = _mm512_cmpeq_epi64_mask(tmp1->digits[out->d - 1], zero);
        // x = tmp2 or tmp 1
        for (size_t j = 0; j < out->d; j++)
        {
            ((__m512i *)(out->coeffs[j]))[i] =
                _mm512_mask_blend_epi64(select, tmp2->digits[j], tmp1->digits[j]);
        }
    }
#else
    MPScalar tmp1, tmp2;
    uint64_t tmp1_digits[out->d + 1];
    uint64_t tmp2_digits[out->d];
    struct _MPScalar s_tmp1 = {tmp1_digits, out->d + 1};
    struct _MPScalar s_tmp2 = {tmp2_digits, out->d};
    tmp1 = &s_tmp1;
    tmp2 = &s_tmp2;

    for (size_t i = 0; i < out->N; i++)
    {
        for (size_t j = 0; j < out->d; j++)
            tmp2->digits[j] = out->coeffs[j][i];
        tmp1->d = out->d + 1;
        mp_scale(tmp1, tmp2, m);
        const uint64_t bit_length = 52 * out->d - k;
        uint64_t quo = tmp1->digits[out->d] << bit_length;
        quo |= tmp1->digits[out->d - 1] >> (52 - bit_length);
        tmp1->d = out->d;
        mp_scale(tmp1, q, &quo);
        mp_sub(tmp2, tmp2, tmp1);
        mp_sub(tmp1, tmp2, q);
        int select = (tmp1->digits[out->d - 1] == 0);
        for (size_t j = 0; j < out->d; j++)
        {
            out->coeffs[j][i] = select ? tmp1->digits[j] : tmp2->digits[j];
        }
    }
#endif
}

void mp_polynomial_to_RNSc(RNSc_Polynomial out, MPPolynomial in)
{
    /* Horner over the limbs, most significant first, a whole row per step:
       value = value * 2^52 + limb. `value` and `next` exchange roles, so a limb
       is reduced into the one and the other is multiplied into it. */
    const uint64_t N = in->N, D = in->d;
    uint64_t *scratch = (uint64_t *)safe_aligned_malloc(2 * N * sizeof(uint64_t));
    for (size_t i = 0; i < out->base->l; i++)
    {
        if (!(out->rns_mask & (1ULL << i)))
            continue;
        Modulus mod = out->base->mods[i];
        uint64_t *value = scratch, *next = scratch + N;
        mod_eltwise_reduce(value, in->coeffs[D - 1], N, mod);
        for (uint64_t j = D - 1; j-- > 0;)
        {
            mod_eltwise_reduce(next, in->coeffs[j], N, mod);
            mod_eltwise_fma(next, value, mod->mp_w1, N, mod);
            uint64_t *swap = value;
            value = next;
            next = swap;
        }
        switch (rns_row_word(out->base, i))
        {
        case MOD_WORD_16:
            vec_narrow_u16_from_u64(out->rows16[i], value, N);
            break;
        case MOD_WORD_32:
            vec_narrow_u32_from_u64(out->rows32[i], value, N);
            break;
        case MOD_WORD_64:
            memcpy(out->rows64[i], value, N * sizeof(uint64_t));
            break;
        }
    }
    free(scratch);
}

void mp_polynomial_from_RNS(MPPolynomial out, RNS_Polynomial in, MPScalar *PW, MPScalar q,
                            mp_vector_t *m, uint64_t k)
{
    /* Leaving RNS for multiprecision limbs is a change of representation, so a
       row of smaller words is widened here by nature rather than by accident: one
       vectorized pass per row, into the scratch the accumulator reads. */
    const uint64_t N = in->base->N;
    uint64_t *sv = (uint64_t *)safe_aligned_malloc(padded_length(N) * sizeof(uint64_t));
    memset(sv, 0, padded_length(N) * sizeof(uint64_t));
    /* The base is shared by every ring of this (N, split_degree), so it holds
       rows this polynomial does not own; only the primes in `rns_mask` have a
       row, and PW is indexed by their position within it, not by base index. */
    size_t j = 0;
    for (size_t i = 0; i < in->base->l; i++)
    {
        if (!(in->rns_mask & (1ULL << i)))
            continue;
        const ModWord word = rns_row_word(in->base, i);
        /* The accumulator reads whole vectors, which a 64-bit row shorter than
           one does not hold. */
        uint64_t *row = word == MOD_WORD_64 && N >= 8 ? in->rows64[i] : sv;
        if (word == MOD_WORD_64 && N < 8)
            memcpy(sv, in->rows64[i], N * sizeof(uint64_t));
        else if (word == MOD_WORD_32)
            vec_widen_u64_from_u32(sv, in->rows32[i], N);
        else if (word == MOD_WORD_16)
            vec_widen_u64_from_u16(sv, in->rows16[i], N);
        if (j == 0)
            mp_polynomial_int_sp_scale_mp(out, row, PW[0]);
        else
            mp_polynomial_int_sp_scale_addto_mp(out, row, PW[j]);
        if (j && (j & 0xFF) == 0)
        {
            mp_polynomial_propagate_carry(out);
        }
        j++;
    }
    mp_polynomial_propagate_carry(out);
    free(sv);
    mp_polynomial_mod_reduce(out, q, m, k);
}

static void scale_to_2k_words(uint64_t *out, MPPolynomial in, const uint64_t *half,
                              uint64_t q_inv_neg, uint64_t k)
{
    /* `in` holds w = 2^k * c mod q, so the quotient this wants,
       floor((2^k * c + (q-1)/2) / q), is (w_0 - w) / q rounded up when w
       reaches half, and 2^k * c vanishes modulo 2^k -- which leaves a
       multiply by -q^-1 on w's low word and a carry from the comparison.
       Digits at 2^104 and above vanish modulo 2^64, so the low word is the
       first two.

       `w >= half` is read from the top digit down, and equality throughout
       rounds up. The scalar body stops at the first digit that differs; the
       vector one cannot, so it carries the comparison in two mask registers --
       `eq` for the lanes still equal above the digit in hand, `gt` for those
       already decided greater. Loads are unaligned because `out` belongs to
       the caller. A length below 8 has no whole vector and takes the scalar
       body. */
    const uint64_t mask = (k >= 64) ? UINT64_MAX : ((UINT64_C(1) << k) - 1);
#if VFHE_HAVE_AVX512IFMA
    const __m512i maskv = _mm512_set1_epi64((long long)mask);
    const __m512i scalev = _mm512_set1_epi64((long long)q_inv_neg);
    const __m512i onev = _mm512_set1_epi64(1);
    for (size_t i = 0; i < in->N / 8; i++)
    {
        __m512i word = _mm512_loadu_si512(in->coeffs[0] + i * 8);
        if (in->d > 1)
        {
            const __m512i hi = _mm512_loadu_si512(in->coeffs[1] + i * 8);
            word = _mm512_add_epi64(word, _mm512_slli_epi64(hi, 52));
        }
        __mmask8 gt = 0, eq = 0xFF;
        for (int64_t j = (int64_t)in->d - 1; j >= 0; j--)
        {
            const __m512i digit = _mm512_loadu_si512(in->coeffs[j] + i * 8);
            const __m512i h = _mm512_set1_epi64((long long)half[j]);
            gt = (__mmask8)(gt | (eq & _mm512_cmpgt_epu64_mask(digit, h)));
            eq = (__mmask8)(eq & _mm512_cmpeq_epi64_mask(digit, h));
        }
        __m512i res = _mm512_mullo_epi64(word, scalev);
        res = _mm512_mask_add_epi64(res, (__mmask8)(gt | eq), res, onev);
        _mm512_storeu_si512(out + i * 8, _mm512_and_si512(res, maskv));
    }
    if (in->N >= 8)
        return;
#endif
    const uint64_t *lo = in->coeffs[0];
    const uint64_t *hi = (in->d > 1) ? in->coeffs[1] : NULL;
    for (uint64_t i = 0; i < in->N; i++)
    {
        uint64_t word = lo[i];
        if (hi)
            word += hi[i] << 52;
        uint64_t round_up = 1; /* every digit equal so far */
        for (int64_t j = (int64_t)in->d - 1; j >= 0; j--)
        {
            const uint64_t digit = in->coeffs[j][i];
            if (digit != half[j])
            {
                round_up = digit > half[j];
                break;
            }
        }
        out[i] = (q_inv_neg * word + round_up) & mask;
    }
}

void mp_polynomial_scale_to_2k(uint64_t *out, MPPolynomial in, const uint64_t *half,
                               uint64_t q_inv_neg, uint64_t k, uint64_t split_degree)
{
    if (split_degree == 1)
    {
        scale_to_2k_words(out, in, half, q_inv_neg, k);
        return;
    }
    const uint64_t N = in->N, block = N / split_degree;
    uint64_t *words = (uint64_t *)safe_aligned_malloc(N * sizeof(uint64_t));
    scale_to_2k_words(words, in, half, q_inv_neg, k);
    for (uint64_t u = 0; u < split_degree; u++)
        for (uint64_t t = 0; t < block; t++)
            out[u + split_degree * t] = words[u * block + t];
    free(words);
}

mp_vector_t *_delta = NULL;
uint64_t _p = 0, _d = 0;
void setup_mod_switch_delta(uint64_t d, uint64_t p)
{
    if (p == _p && _d >= d)
    {
        return;
    }
    else
    {
        if (_delta)
            free(_delta);
#if VFHE_HAVE_AVX512IFMA
        _delta = (__m512i *)safe_aligned_malloc(sizeof(__m512i) * d);
#else
        _delta = (uint64_t *)safe_malloc(sizeof(uint64_t) * d);
#endif
    }
    assert(p < (1ULL << 32));
    uint64_t delta32[2 * d], rem = 1;
    memset(delta32, 0, sizeof(uint64_t) * 2 * d);
    for (size_t i = 0; i < 2 * d; i++)
    {
        delta32[i] = (rem << 32) / p;
        rem = (rem << 32) % p;
    }
    for (size_t i = 0; i < d; i++)
    {
#if VFHE_HAVE_AVX512IFMA
        _delta[i] = _mm512_set1_epi64(array32_bit_slice52(delta32, 52 * i));
#else
        _delta[i] = array32_bit_slice52(delta32, 52 * i);
#endif
    }
    _p = p;
    _d = d;
}
