// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
#include <alloc.h>
#include <arith.h>
#include <assert.h>
#include <inttypes.h>
#include <string.h>

#include "arith_internal.h"
#include "ntt_plan64.h"
#include "ntt_tail.h"
#include "ntt_products.h"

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

static inline void FwdButterfly64(__m512i *X, __m512i *Y, __m512i W, __m512i W_precon,
                                  __m512i neg_modulus, __m512i twice_modulus)
{
    *X = _mm512_min_epu64(*X, _mm512_sub_epi64(*X, twice_modulus));
    __m512i Q = mulhi_approx_64(W_precon, *Y);
    __m512i W_Y = _mm512_mullo_epi64(W, *Y);
    __m512i T = _mm512_add_epi64(W_Y, _mm512_mullo_epi64(Q, neg_modulus));
    T = _mm512_min_epu64(T, _mm512_sub_epi64(T, twice_modulus));

    __m512i twice_mod_minus_T = _mm512_sub_epi64(twice_modulus, T);
    *Y = _mm512_add_epi64(*X, twice_mod_minus_T);
    *X = _mm512_add_epi64(*X, T);
}

static inline void InvButterfly64(__m512i *X, __m512i *Y, __m512i W, __m512i W_precon,
                                  __m512i neg_modulus, __m512i twice_modulus)
{
    __m512i Y_minus_2q = _mm512_sub_epi64(*Y, twice_modulus);
    __m512i T = _mm512_sub_epi64(*X, Y_minus_2q);

    *X = _mm512_add_epi64(*X, Y_minus_2q);
    __mmask8 sign_bits = _mm512_movepi64_mask(*X);
    *X = _mm512_mask_add_epi64(*X, sign_bits, *X, twice_modulus);

    __m512i Q = mulhi_approx_64(W_precon, T);
    __m512i Q_p = _mm512_mullo_epi64(Q, neg_modulus);
    __m512i prod = _mm512_mullo_epi64(W, T);
    *Y = _mm512_add_epi64(prod, Q_p);
    *Y = _mm512_min_epu64(*Y, _mm512_sub_epi64(*Y, twice_modulus));
}

static inline void InvButterfly_Final_64(__m512i *X, __m512i *Y, __m512i v_inv_n,
                                         __m512i v_inv_n_prime, __m512i v_inv_n_w,
                                         __m512i v_inv_n_w_prime, __m512i minus_q, __m512i q2,
                                         __m512i q_vec)
{
    __m512i Y_minus_2q = _mm512_sub_epi64(*Y, q2);
    __m512i T = _mm512_sub_epi64(*X, Y_minus_2q);

    __m512i X_plus_Y = _mm512_add_epi64(*X, *Y);
    X_plus_Y = _mm512_min_epu64(X_plus_Y, _mm512_sub_epi64(X_plus_Y, q2));

    __m512i Q1 = mulhi_64(v_inv_n_prime, X_plus_Y);
    __m512i Q1_p = _mm512_mullo_epi64(Q1, minus_q);
    __m512i prod_X = _mm512_mullo_epi64(v_inv_n, X_plus_Y);
    *X = _mm512_add_epi64(prod_X, Q1_p);

    __m512i Q2 = mulhi_64(v_inv_n_w_prime, T);
    __m512i Q2_p = _mm512_mullo_epi64(Q2, minus_q);
    __m512i prod_Y = _mm512_mullo_epi64(v_inv_n_w, T);
    *Y = _mm512_add_epi64(prod_Y, Q2_p);

    *X = _mm512_min_epu64(*X, _mm512_sub_epi64(*X, q_vec));
    *Y = _mm512_min_epu64(*Y, _mm512_sub_epi64(*Y, q_vec));
}

static uint64_t barrett_factor_64(uint64_t val, uint64_t q)
{
    unsigned __int128 num = (unsigned __int128)val << 64;
    return (uint64_t)(num / q);
}

// Reuse layout helper functions
static inline void FwdInterleaveT4(__m512i *A, __m512i *B)
{
    const __m512i vperm2_idx = _mm512_set_epi64(3, 2, 1, 0, 7, 6, 5, 4);
    __m512i perm_hi = _mm512_permutexvar_epi64(vperm2_idx, *B);
    *B = _mm512_mask_blend_epi64(0xf0, perm_hi, *A);
    *A = _mm512_mask_blend_epi64(0x0f, perm_hi, *A);
    *B = _mm512_permutexvar_epi64(vperm2_idx, *B);
}

static inline void LoadInvInterleavedT2(__m512i *out1, __m512i *out2, __m512i *in)
{
    __m512i v1 = _mm512_loadu_si512(in++);
    __m512i v2 = _mm512_loadu_si512(in);
    const __m512i v1_perm_idx = _mm512_set_epi64(6, 7, 4, 5, 2, 3, 0, 1);
    __m512i v1_perm = _mm512_permutexvar_epi64(v1_perm_idx, v1);
    __m512i v2_perm = _mm512_permutexvar_epi64(v1_perm_idx, v2);
    *out1 = _mm512_mask_blend_epi64(0xaa, v1, v2_perm);
    *out2 = _mm512_mask_blend_epi64(0xaa, v1_perm, v2);
}

static inline void FwdInterleaveT2(__m512i *A, __m512i *B)
{
    const __m512i v1_perm_idx = _mm512_set_epi64(5, 4, 7, 6, 1, 0, 3, 2);
    __m512i v1_perm = _mm512_permutexvar_epi64(v1_perm_idx, *A);
    __m512i v2_perm = _mm512_permutexvar_epi64(v1_perm_idx, *B);
    *A = _mm512_mask_blend_epi64(0xcc, *A, v2_perm);
    *B = _mm512_mask_blend_epi64(0xcc, v1_perm, *B);
}

static inline void FwdInterleaveT1(__m512i *A, __m512i *B)
{
    const __m512i perm_idx = _mm512_set_epi64(6, 7, 4, 5, 2, 3, 0, 1);
    __m512i v1_perm = _mm512_permutexvar_epi64(perm_idx, *A);
    __m512i v2_perm = _mm512_permutexvar_epi64(perm_idx, *B);
    *A = _mm512_mask_blend_epi64(0xaa, *A, v2_perm);
    *B = _mm512_mask_blend_epi64(0xaa, v1_perm, *B);
}

static inline void FwdReInterleaveT1(__m512i *A, __m512i *B)
{
    const __m512i vperm2_idx = _mm512_set_epi64(3, 2, 1, 0, 7, 6, 5, 4);
    const __m512i v_X_out_idx = _mm512_set_epi64(7, 3, 6, 2, 5, 1, 4, 0);
    const __m512i v_Y_out_idx = _mm512_set_epi64(3, 7, 2, 6, 1, 5, 0, 4);
    *B = _mm512_permutexvar_epi64(vperm2_idx, *B);
    __m512i perm_lo = _mm512_mask_blend_epi64(0x0f, *A, *B);
    __m512i perm_hi = _mm512_mask_blend_epi64(0xf0, *A, *B);
    *A = _mm512_permutexvar_epi64(v_X_out_idx, perm_hi);
    *B = _mm512_permutexvar_epi64(v_Y_out_idx, perm_lo);
}

static inline void InvInterleaveT1(__m512i *A, __m512i *B)
{
    const __m512i vperm_hi_idx = _mm512_set_epi64(6, 4, 2, 0, 7, 5, 3, 1);
    const __m512i vperm_lo_idx = _mm512_set_epi64(7, 5, 3, 1, 6, 4, 2, 0);
    const __m512i vperm2_idx = _mm512_set_epi64(3, 2, 1, 0, 7, 6, 5, 4);
    __m512i perm_lo = _mm512_permutexvar_epi64(vperm_lo_idx, *A);
    __m512i perm_hi = _mm512_permutexvar_epi64(vperm_hi_idx, *B);
    *A = _mm512_mask_blend_epi64(0x0f, perm_hi, perm_lo);
    *B = _mm512_mask_blend_epi64(0xf0, perm_hi, perm_lo);
    *B = _mm512_permutexvar_epi64(vperm2_idx, *B);
}

static inline void InvInterleaveT4(__m512i *A, __m512i *B)
{
    const __m512i perm_idx = _mm512_set_epi64(5, 4, 7, 6, 1, 0, 3, 2);
    __m512i v1_perm = _mm512_permutexvar_epi64(perm_idx, *A);
    __m512i v2_perm = _mm512_permutexvar_epi64(perm_idx, *B);
    *A = _mm512_mask_blend_epi64(0xcc, *A, v2_perm);
    *B = _mm512_mask_blend_epi64(0xcc, v1_perm, *B);
}

static inline void InvReInterleaveT4(__m512i *A, __m512i *B)
{
    __m256i x0 = _mm512_extracti64x4_epi64(*A, 0);
    __m256i x1 = _mm512_extracti64x4_epi64(*A, 1);
    __m256i y0 = _mm512_extracti64x4_epi64(*B, 0);
    __m256i y1 = _mm512_extracti64x4_epi64(*B, 1);
    *A = _mm512_inserti64x4(_mm512_castsi256_si512(x0), y0, 1);
    *B = _mm512_inserti64x4(_mm512_castsi256_si512(x1), y1, 1);
}

static void ntt_CT_NR_internal_64(__m512i *x, __m512i **ws, __m512i **w_precon, uint64_t sub_n,
                                  size_t level, size_t offset_i, NTT_Plan plan)
{
    const uint64_t q = plan->mod->q;
    __m512i minus_q = _mm512_set1_epi64(-q);
    __m512i q2 = _mm512_set1_epi64(2 * q);
    __m512i q_vec = _mm512_set1_epi64(q);

    if (sub_n <= NTT_LEAF_ELEMENTS)
    {
        size_t l = level;
        for (; (1ULL << (l - level + 3)) < sub_n; l++)
        {
            /* A broadcast level stores one twiddle per butterfly group as a
               scalar (see ntt_precompute_fwd), so a read broadcasts it. */
            const uint64_t *wsb = (const uint64_t *)ws[l];
            const uint64_t *wpb = (const uint64_t *)w_precon[l];
            const uint64_t t = sub_n >> (l - level + 4);
            size_t m = 1ULL << (l - level);
            size_t start_i = offset_i << (l - level);
            for (size_t i = 0; i < m; i++)
            {
                const uint64_t slice = 2 * i * t;
                const __m512i w_i = _mm512_set1_epi64(wsb[start_i + i]);
                const __m512i wp_i = _mm512_set1_epi64(wpb[start_i + i]);
                for (size_t j = slice; j < slice + t; j++)
                {
                    FwdButterfly64(&x[j], &x[j + t], w_i, wp_i, minus_q, q2);
                }
            }
        }

        if (sub_n >= 16)
        {
            size_t w_offset = offset_i * (sub_n / 16);

            { // t = 4
                const __m512i *wsv = ws[l];
                const __m512i *ws_precon_v = w_precon[l];
                for (size_t i = 0; i < sub_n / 16; i++)
                {
                    const uint64_t slice = 2 * i;
                    const __m512i w_i = wsv[w_offset + i];
                    const __m512i wp_i = ws_precon_v[w_offset + i];
                    FwdInterleaveT4(&x[slice], &x[slice + 1]);
                    FwdButterfly64(&x[slice], &x[slice + 1], w_i, wp_i, minus_q, q2);
                }
            }
            l++;

            { // t = 2
                const __m512i *wsv = ws[l];
                const __m512i *ws_precon_v = w_precon[l];
                for (size_t i = 0; i < sub_n / 16; i++)
                {
                    const uint64_t slice = 2 * i;
                    const __m512i w_i = wsv[w_offset + i];
                    const __m512i wp_i = ws_precon_v[w_offset + i];
                    FwdInterleaveT2(&x[slice], &x[slice + 1]);
                    FwdButterfly64(&x[slice], &x[slice + 1], w_i, wp_i, minus_q, q2);
                }
            }
            l++;

            { // t = 1
                const __m512i *wsv = ws[l];
                const __m512i *ws_precon_v = w_precon[l];
                for (size_t i = 0; i < sub_n / 16; i++)
                {
                    const uint64_t slice = 2 * i;
                    const __m512i w_i = wsv[w_offset + i];
                    const __m512i wp_i = ws_precon_v[w_offset + i];
                    FwdInterleaveT1(&x[slice], &x[slice + 1]);
                    FwdButterfly64(&x[slice], &x[slice + 1], w_i, wp_i, minus_q, q2);
                    FwdReInterleaveT1(&x[slice], &x[slice + 1]);
                    /* Values are lazy in [0, 4q) between stages, and this is
                       the last stage to touch these elements, so bring them
                       home here rather than in a sweep of their own. */
                    x[slice] = _mm512_min_epu64(x[slice], _mm512_sub_epi64(x[slice], q2));
                    x[slice] = _mm512_min_epu64(x[slice], _mm512_sub_epi64(x[slice], q_vec));
                    x[slice + 1] =
                        _mm512_min_epu64(x[slice + 1], _mm512_sub_epi64(x[slice + 1], q2));
                    x[slice + 1] =
                        _mm512_min_epu64(x[slice + 1], _mm512_sub_epi64(x[slice + 1], q_vec));
                }
            }
        }
    }
    else
    {
        size_t t = sub_n >> 4;
        const __m512i w_i = _mm512_set1_epi64(((const uint64_t *)ws[level])[offset_i]);
        const __m512i wp_i = _mm512_set1_epi64(((const uint64_t *)w_precon[level])[offset_i]);
        for (size_t j = 0; j < t; j++)
        {
            FwdButterfly64(&x[j], &x[j + t], w_i, wp_i, minus_q, q2);
        }
        ntt_CT_NR_internal_64(x, ws, w_precon, sub_n / 2, level + 1, 2 * offset_i, plan);
        ntt_CT_NR_internal_64(x + t, ws, w_precon, sub_n / 2, level + 1, 2 * offset_i + 1, plan);
    }
}

static void w64_forward_no_room(uint64_t *out, uint64_t *in, NTT_Plan plan)
{
    if (out != in)
    {
        for (size_t i = 0; i < plan->n; i++)
        {
            out[i] = in[i];
        }
    }
    /* The transform leaves every element in [0, q): the t = 1 tail stage
       reduces as it finishes with them, so there is no closing sweep. */
    ntt_CT_NR_internal_64((__m512i *)out, (__m512i **)plan->ws_fwd, (__m512i **)plan->w_precon_fwd,
                          plan->n, 0, 0, plan);
}

static void ntt_GS_RN_internal_64(__m512i *x, __m512i **ws, __m512i **w_precon, uint64_t sub_n,
                                  size_t l_merge, size_t offset_i, int is_top_level, uint64_t inv_n,
                                  NTT_Plan plan)
{
    const uint64_t q = plan->mod->q;
    __m512i minus_q = _mm512_set1_epi64(-q);
    __m512i q2 = _mm512_set1_epi64(2 * q);

    if (sub_n <= NTT_LEAF_ELEMENTS)
    {
        size_t l = 0;
        if (sub_n >= 16)
        {
            size_t w_offset = offset_i * (sub_n / 16);

            { // t = 1
                const __m512i *wsv = ws[l];
                const __m512i *ws_precon_v = w_precon[l];
                for (size_t i = 0; i < sub_n / 16; i++)
                {
                    const uint64_t slice = 2 * i;
                    const __m512i w_i = wsv[w_offset + i];
                    const __m512i wp_i = ws_precon_v[w_offset + i];
                    InvInterleaveT1(&x[slice], &x[slice + 1]);
                    InvButterfly64(&x[slice], &x[slice + 1], w_i, wp_i, minus_q, q2);
                }
            }
            l++;

            { // t = 2
                const __m512i *wsv = ws[l];
                const __m512i *ws_precon_v = w_precon[l];
                for (size_t i = 0; i < sub_n / 16; i++)
                {
                    const uint64_t slice = 2 * i;
                    const __m512i w_i = wsv[w_offset + i];
                    const __m512i wp_i = ws_precon_v[w_offset + i];
                    __m512i v_X, v_Y;
                    LoadInvInterleavedT2(&v_X, &v_Y, &x[slice]);
                    InvButterfly64(&v_X, &v_Y, w_i, wp_i, minus_q, q2);
                    x[slice] = v_X;
                    x[slice + 1] = v_Y;
                }
            }
            l++;

            { // t = 4
                const __m512i *wsv = ws[l];
                const __m512i *ws_precon_v = w_precon[l];
                for (size_t i = 0; i < sub_n / 16; i++)
                {
                    const uint64_t slice = 2 * i;
                    const __m512i w_i = wsv[w_offset + i];
                    const __m512i wp_i = ws_precon_v[w_offset + i];
                    InvInterleaveT4(&x[slice], &x[slice + 1]);
                    InvButterfly64(&x[slice], &x[slice + 1], w_i, wp_i, minus_q, q2);
                    InvReInterleaveT4(&x[slice], &x[slice + 1]);
                }
            }
            l++;
        }

        for (; (1ULL << (l + is_top_level)) < sub_n; l++)
        {
            // Broadcast level, stored as scalars -- see ntt_CT_NR_internal above.
            const uint64_t *wsb = (const uint64_t *)ws[l];
            const uint64_t *wpb = (const uint64_t *)w_precon[l];
            const uint64_t t = 1ULL << (l - 3);
            const uint64_t m_sub = sub_n >> (l + 1);
            size_t start_i = offset_i * m_sub;
            for (size_t i = 0; i < m_sub; i++)
            {
                const uint64_t slice = 2 * i * t;
                const __m512i w_i = _mm512_set1_epi64(wsb[start_i + i]);
                const __m512i wp_i = _mm512_set1_epi64(wpb[start_i + i]);
                for (size_t j = slice; j < slice + t; j++)
                {
                    InvButterfly64(&x[j], &x[j + t], w_i, wp_i, minus_q, q2);
                }
            }
        }

        if (is_top_level)
        {
            size_t l_top = l;
            const uint64_t *wsb = (const uint64_t *)ws[l_top];
            const uint64_t t = 1ULL << (l_top - 3);
            uint64_t inv_n_prime = barrett_factor_64(inv_n, q);
            __m512i v_inv_n = _mm512_set1_epi64(inv_n);
            __m512i v_inv_n_prime = _mm512_set1_epi64(inv_n_prime);
            __m512i q_vec = _mm512_set1_epi64(q);
            uint64_t w = wsb[0];
            uint64_t inv_n_w = (uint64_t)(((unsigned __int128)inv_n * w) % q);
            uint64_t inv_n_w_prime = barrett_factor_64(inv_n_w, q);
            __m512i v_inv_n_w = _mm512_set1_epi64(inv_n_w);
            __m512i v_inv_n_w_prime = _mm512_set1_epi64(inv_n_w_prime);
            for (size_t j = 0; j < t; j++)
            {
                InvButterfly_Final_64(&x[j], &x[j + t], v_inv_n, v_inv_n_prime, v_inv_n_w,
                                      v_inv_n_w_prime, minus_q, q2, q_vec);
            }
        }
    }
    else
    {
        size_t t = sub_n >> 4;
        ntt_GS_RN_internal_64(x, ws, w_precon, sub_n / 2, l_merge - 1, 2 * offset_i, 0, inv_n,
                              plan);
        ntt_GS_RN_internal_64(x + t, ws, w_precon, sub_n / 2, l_merge - 1, 2 * offset_i + 1, 0,
                              inv_n, plan);
        if (is_top_level)
        {
            uint64_t inv_n_prime = barrett_factor_64(inv_n, q);
            __m512i v_inv_n = _mm512_set1_epi64(inv_n);
            __m512i v_inv_n_prime = _mm512_set1_epi64(inv_n_prime);
            __m512i q_vec = _mm512_set1_epi64(q);
            uint64_t w = ((const uint64_t *)ws[l_merge])[offset_i];
            uint64_t inv_n_w = (uint64_t)(((unsigned __int128)inv_n * w) % q);
            uint64_t inv_n_w_prime = barrett_factor_64(inv_n_w, q);
            __m512i v_inv_n_w = _mm512_set1_epi64(inv_n_w);
            __m512i v_inv_n_w_prime = _mm512_set1_epi64(inv_n_w_prime);
            for (size_t j = 0; j < t; j++)
            {
                InvButterfly_Final_64(&x[j], &x[j + t], v_inv_n, v_inv_n_prime, v_inv_n_w,
                                      v_inv_n_w_prime, minus_q, q2, q_vec);
            }
        }
        else
        {
            const __m512i w_i = _mm512_set1_epi64(((const uint64_t *)ws[l_merge])[offset_i]);
            const __m512i wp_i = _mm512_set1_epi64(((const uint64_t *)w_precon[l_merge])[offset_i]);
            for (size_t j = 0; j < t; j++)
            {
                InvButterfly64(&x[j], &x[j + t], w_i, wp_i, minus_q, q2);
            }
        }
    }
}

static void w64_reverse_no_room(uint64_t *out, uint64_t *in, NTT_Plan plan)
{
    if (out != in)
    {
        for (size_t i = 0; i < plan->n; i++)
        {
            out[i] = in[i];
        }
    }
    int logn = 0;
    while ((1ULL << logn) < plan->n)
        logn++;
    uint64_t inv_n = inverse_mod(plan->n, plan->mod->q);
    ntt_GS_RN_internal_64((__m512i *)out, (__m512i **)plan->ws_inv, (__m512i **)plan->w_precon_inv,
                          plan->n, logn - 1, 0, 1, inv_n, plan);
}

#endif

#if VFHE_HAVE_AVX512IFMA

/* A twiddle: w, w' = floor(2^64 w / q), and the high half of w' in the low half of each lane. */
typedef struct
{
    __m512i W, P, Ph;
} Tw64;

typedef struct
{
    __m512i q, q4;     /* q, 4q */
    __m512i low, high; /* 16 multiples of q, by the bits from `shift` up */
    __m128i shift;
} K64;

NTT_INLINE __m512i high_half(__m512i v) { return _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0xF5); }

/* The same, from memory: a duplicating load, which takes no shuffle port. In assembly because the
   compiler, having loaded *p already, would shuffle the register. */
NTT_INLINE __m512i high_half_load(const __m512i *p)
{
    __m512i r;
    __asm__("vmovshdup %1, %0" : "=v"(r) : "m"(*p));
    return r;
}

NTT_INLINE Tw64 tw64_set1(uint64_t w, uint64_t p)
{
    return (Tw64){_mm512_set1_epi64((long long)w), _mm512_set1_epi64((long long)p),
                  _mm512_set1_epi64((long long)(p >> 32))};
}

/* The tail's twiddles, block b of a group (ntt_tables.h), for t = 4, 2 or 1. */
NTT_INLINE Tw64 tw64_read(const __m512i *tw, int b, const int t)
{
    const __m512i *g = t52_group(tw, (size_t)b);
    Tw64 r;
    b %= T52_BLOCKS;
    if (t == 4)
        t52_t4(g, b, &r.W, &r.P);
    else if (t == 2)
        t52_t2(g, b, &r.W, &r.P);
    else
    {
        t52_t1(g, b, &r.W, &r.P);
        r.Ph = high_half_load(&g[4 + 2 * b]);
        return r;
    }
    r.Ph = high_half(r.P);
    return r;
}

/* w Y mod q in [0, 4q), for any Y; Yh: its high half. The quotient's parts are shifted down one by
   one, without their carries, and the low product is left out. */
NTT_INLINE __m512i shoup64(const Tw64 *w, __m512i Y, __m512i Yh, __m512i q)
{
    const __m512i a = _mm512_mul_epu32(w->P, Yh), b = _mm512_mul_epu32(w->Ph, Y);
    const __m512i Q =
        _mm512_add_epi64(_mm512_add_epi64(_mm512_mul_epu32(w->Ph, Yh), _mm512_srli_epi64(a, 32)),
                         _mm512_srli_epi64(b, 32));
    return _mm512_sub_epi64(_mm512_mullo_epi64(w->W, Y), _mm512_mullo_epi64(Q, q));
}

/* X less the multiple of q its top bits name. */
NTT_INLINE __m512i look_up64(__m512i X, const K64 *k)
{
    return _mm512_sub_epi64(
        X, _mm512_permutex2var_epi64(k->low, _mm512_srl_epi64(X, k->shift), k->high));
}
NTT_INLINE __m512i csub64(__m512i X, __m512i m)
{
    return _mm512_min_epu64(X, _mm512_sub_epi64(X, m));
}

/* fine: the second table, one bit finer. */
NTT_INLINE K64 k64_load(NTT_Plan plan, const uint64_t *multiples, const int fine)
{
    const uint64_t q = plan->mod->q;
    return (K64){_mm512_set1_epi64((long long)q), _mm512_set1_epi64((long long)(4 * q)),
                 _mm512_load_si512(multiples + 16 * fine),
                 _mm512_load_si512(multiples + 16 * fine + 8),
                 _mm_cvtsi32_si128(64 - __builtin_clzll(q) - fine)};
}

static size_t log2_64(uint64_t n) { return (size_t)__builtin_ctzll(n); }

/* --- forward ----------------------------------------------------------- */

NTT_INLINE void fwd64_bfly(__m512i *X, __m512i *Y, __m512i Yh, const Tw64 *w, const int reduce,
                           const K64 *k)
{
    const __m512i x = reduce ? look_up64(*X, k) : *X;
    const __m512i T = shoup64(w, *Y, Yh, k->q);
    *X = _mm512_add_epi64(x, T);
    *Y = _mm512_add_epi64(x, _mm512_sub_epi64(k->q4, T));
}

/* Two broadcast stages; groups of 4h vectors. */
NTT_INLINE void fwd64_pass_of(__m512i *x, const uint64_t *w, const uint64_t *wp, const uint64_t *v,
                              const uint64_t *vp, size_t m, size_t h, const int r1, const int r2,
                              const K64 *kp)
{
    const K64 k = *kp;
    for (size_t g = 0; g < m; g++, x += 4 * h)
    {
        const Tw64 W = tw64_set1(w[g], wp[g]), V0 = tw64_set1(v[2 * g], vp[2 * g]);
        const Tw64 V1 = tw64_set1(v[2 * g + 1], vp[2 * g + 1]);
        for (size_t j = 0; j < h; j++)
        {
            __m512i x0 = x[j], x1 = x[j + h], x2 = x[j + 2 * h], x3 = x[j + 3 * h];
            fwd64_bfly(&x0, &x2, high_half_load(&x[j + 2 * h]), &W, r1, &k);
            fwd64_bfly(&x1, &x3, high_half_load(&x[j + 3 * h]), &W, r1, &k);
            fwd64_bfly(&x0, &x1, high_half(x1), &V0, r2, &k);
            fwd64_bfly(&x2, &x3, high_half(x3), &V1, r2, &k);
            x[j] = x0;
            x[j + h] = x1;
            x[j + 2 * h] = x2;
            x[j + 3 * h] = x3;
        }
    }
}

static void fwd64_pass(__m512i *x, NTT_Plan plan, const uint64_t *multiples, size_t level,
                       size_t first, size_t m, size_t h)
{
    const uint8_t *type = plan_ranges(plan)->fwd52.type;
    const uint64_t *w = (const uint64_t *)plan->ws_fwd[level] + first;
    const uint64_t *wp = (const uint64_t *)plan->w_precon_fwd[level] + first;
    const uint64_t *v = (const uint64_t *)plan->ws_fwd[level + 1] + 2 * first;
    const uint64_t *vp = (const uint64_t *)plan->w_precon_fwd[level + 1] + 2 * first;
    const K64 k = k64_load(plan, multiples, 0);
#define PASS(a, b)                                                                                 \
    if (type[level] == a && type[level + 1] == b)                                                  \
        fwd64_pass_of(x, w, wp, v, vp, m, h, a, b, &k);
    PASS(0, 0)
    PASS(0, 1)
    PASS(1, 0)
    PASS(1, 1)
#undef PASS
}

/* One broadcast stage alone, a group of 2t vectors: the first of an odd number. */
static void fwd64_stage(__m512i *x, NTT_Plan plan, const uint64_t *multiples, size_t level,
                        size_t first, size_t t)
{
    const Tw64 W = tw64_set1(((const uint64_t *)plan->ws_fwd[level])[first],
                             ((const uint64_t *)plan->w_precon_fwd[level])[first]);
    const K64 k = k64_load(plan, multiples, 0);
    if (plan_ranges(plan)->fwd52.type[level])
        for (size_t j = 0; j < t; j++)
            fwd64_bfly(&x[j], &x[j + t], high_half_load(&x[j + t]), &W, 1, &k);
    else
        for (size_t j = 0; j < t; j++)
            fwd64_bfly(&x[j], &x[j + t], high_half_load(&x[j + t]), &W, 0, &k);
}

/* Stages t = 4, 2, 1 of nb blocks, to canonical words. The last one always reduces X, so its
   outputs are below 7q. */
NTT_INLINE void fwd64_blocks(__m512i *x, const __m512i *tw, const int b0, const int nb,
                             const int r4, const int r2, const K64 *k, const K64 *fine, __m512i lo,
                             __m512i hi)
{
    __m512i X[4], Y[4];
    EACH_BLOCK
    {
        X[b] = x[2 * b];
        Y[b] = x[2 * b + 1];
        swap_half(&X[b], &Y[b]);
        const Tw64 w = tw64_read(tw, b0 + b, 4);
        fwd64_bfly(&X[b], &Y[b], high_half(Y[b]), &w, r4, k);
    }
    EACH_BLOCK
    {
        swap_quarter(&X[b], &Y[b]);
        const Tw64 w = tw64_read(tw, b0 + b, 2);
        fwd64_bfly(&X[b], &Y[b], high_half(Y[b]), &w, r2, k);
    }
    EACH_BLOCK
    {
        swap_qword(&X[b], &Y[b]);
        const Tw64 w = tw64_read(tw, b0 + b, 1);
        fwd64_bfly(&X[b], &Y[b], high_half(Y[b]), &w, 1, k);
    }
    EACH_BLOCK
    {
        X[b] = csub64(look_up64(X[b], fine), k->q);
        Y[b] = csub64(look_up64(Y[b], fine), k->q);
        x[2 * b] = _mm512_permutex2var_epi64(X[b], lo, Y[b]);
        x[2 * b + 1] = _mm512_permutex2var_epi64(X[b], hi, Y[b]);
    }
}

static void fwd64_tails(__m512i *x, NTT_Plan plan, const uint64_t *multiples, size_t level,
                        size_t first, size_t pairs)
{
    const uint8_t *type = plan_ranges(plan)->fwd52.type + level;
    const __m512i *tw = t52_group((const __m512i *)plan->ws_fwd[level], first);
    const K64 k = k64_load(plan, multiples, 0), fine = k64_load(plan, multiples, 1);
    const __m512i lo = _mm512_set_epi64(11, 3, 10, 2, 9, 1, 8, 0);
    const __m512i hi = _mm512_set_epi64(15, 7, 14, 6, 13, 5, 12, 4);
    size_t i = 0;
#define TAIL(a, b_)                                                                                \
    if (type[0] == a && type[1] == b_)                                                             \
    {                                                                                              \
        for (; i + 4 <= pairs; i += 4)                                                             \
            fwd64_blocks(x + 2 * i, t52_group(tw, i), 0, 4, a, b_, &k, &fine, lo, hi);             \
        for (; i < pairs; i++)                                                                     \
            fwd64_blocks(x + 2 * i, t52_group(tw, i), (int)(i % T52_BLOCKS), 1, a, b_, &k, &fine,  \
                         lo, hi);                                                                  \
    }
    TAIL(0, 0)
    TAIL(0, 1)
    TAIL(1, 0)
    TAIL(1, 1)
#undef TAIL
}

static void fwd64(__m512i *x, NTT_Plan plan, const uint64_t *multiples, uint64_t sub_n,
                  size_t level, size_t offset)
{
    if (sub_n > NTT_LEAF_ELEMENTS)
    {
        const size_t h = sub_n >> 5;
        fwd64_pass(x, plan, multiples, level, offset, 1, h);
        for (size_t i = 0; i < 4; i++)
            fwd64(x + i * h, plan, multiples, sub_n / 4, level + 2, 4 * offset + i);
        return;
    }
    const size_t pairs = sub_n / 16;
    size_t m = 1;
    if (log2_64(pairs) % 2 == 0)
    {
        fwd64_stage(x, plan, multiples, level++, offset, pairs);
        m = 2;
    }
    for (; 2 * m <= pairs; m *= 4, level += 2)
        fwd64_pass(x, plan, multiples, level, offset * m, m, pairs / (2 * m));
    fwd64_tails(x, plan, multiples, level, offset * pairs, pairs);
}

/* --- inverse ----------------------------------------------------------- */

NTT_INLINE void inv64_bfly(__m512i *X, __m512i *Y, const Tw64 *w, const int reduce, __m512i kq,
                           const K64 *k)
{
    const __m512i D = _mm512_sub_epi64(_mm512_add_epi64(*X, kq), *Y);
    const __m512i S = _mm512_add_epi64(*X, *Y);
    *X = reduce ? look_up64(S, k) : S;
    *Y = shoup64(w, D, high_half(D), k->q);
}

NTT_INLINE __m512i inv64_close(__m512i v, const Tw64 *w, const K64 *k, __m512i q2)
{
    return csub64(csub64(shoup64(w, v, high_half(v), k->q), q2), k->q);
}

/* The last stage of the transform on one pair, 1/n in its twiddles. */
NTT_INLINE void inv64_last_bfly(__m512i *X, __m512i *Y, const Tw64 *n, const Tw64 *nw, __m512i kq,
                                const K64 *k, __m512i q2)
{
    const __m512i D = _mm512_sub_epi64(_mm512_add_epi64(*X, kq), *Y);
    const __m512i S = _mm512_add_epi64(*X, *Y);
    *X = inv64_close(S, n, k, q2);
    *Y = inv64_close(D, nw, k, q2);
}

typedef struct
{
    Tw64 W0, W1, V, N;
    __m512i kq1, kq2, q2;
    K64 k;
} Inv64Pass;

/* As inv52_run: vectors from <= j < to of a group of 4h. */
NTT_INLINE void inv64_run(__m512i *x, size_t h, size_t from, size_t to, const int r1, const int r2,
                          const int r3, const int last, const Inv64Pass *pass)
{
    const Inv64Pass p = *pass;
    for (size_t j = from; j < to; j++)
    {
        __m512i x0 = x[j], x1 = x[j + h], x2 = x[j + 2 * h], x3 = x[j + 3 * h];
        inv64_bfly(&x0, &x1, &p.W0, r1, p.kq1, &p.k);
        inv64_bfly(&x2, &x3, &p.W1, r1, p.kq1, &p.k);
        if (last)
        {
            inv64_last_bfly(&x0, &x2, &p.N, &p.V, p.kq2, &p.k, p.q2);
            inv64_last_bfly(&x1, &x3, &p.N, &p.V, p.kq2, &p.k, p.q2);
        }
        else
        {
            inv64_bfly(&x0, &x2, &p.V, r2, p.kq2, &p.k);
            inv64_bfly(&x1, &x3, &p.V, r3, p.kq2, &p.k);
        }
        x[j] = x0;
        x[j + h] = x1;
        x[j + 2 * h] = x2;
        x[j + 3 * h] = x3;
    }
}

static void inv64_pass(__m512i *x, NTT_Plan plan, const uint64_t *multiples, size_t level,
                       size_t first, size_t m, size_t h, bool last)
{
    const NTT_PlanRanges *r = plan_ranges(plan);
    const uint64_t *w = (const uint64_t *)plan->ws_inv[level] + 2 * first;
    const uint64_t *wp = (const uint64_t *)plan->w_precon_inv[level] + 2 * first;
    const uint64_t *v = (const uint64_t *)plan->ws_inv[level + 1] + first;
    const uint64_t *vp = (const uint64_t *)plan->w_precon_inv[level + 1] + first;
    const size_t a1 = r->inv52.a[level], b1 = r->inv52.b[level];
    const size_t a2 = r->inv52.a[level + 1], b2 = r->inv52.b[level + 1];
    Inv64Pass p;
    p.k = k64_load(plan, multiples, 0);
    p.q2 = _mm512_add_epi64(p.k.q, p.k.q);
    p.kq1 = _mm512_set1_epi64((long long)r->inv52.kq[level]);
    p.kq2 = _mm512_set1_epi64((long long)r->inv52.kq[level + 1]);
    p.N = tw64_set1(r->inv_n, r->inv_n_p);
    for (size_t g = 0; g < m; g++, x += 4 * h)
    {
        p.W0 = tw64_set1(w[2 * g], wp[2 * g]);
        p.W1 = tw64_set1(w[2 * g + 1], wp[2 * g + 1]);
        p.V = last ? tw64_set1(r->inv_nw, r->inv_nw_p) : tw64_set1(v[g], vp[g]);
        for (size_t j = 0; j < h;)
        {
            /* up to where a flag changes */
            size_t e = h;
            if (a1 > j && a1 < e)
                e = a1;
            if (b1 > j && b1 < e)
                e = b1;
            if (a2 > j && a2 < e)
                e = a2;
            if (b2 > j && b2 < e)
                e = b2;
            const int kind =
                4 * (a1 <= j && j < b1) + 2 * (a2 <= j && j < b2) + (a2 <= j + h && j + h < b2);
            switch (last ? 8 + kind / 4 : kind) /* the last stage reduces nothing itself */
            {
#define RUN(n, r1, r2, r3, last_)                                                                  \
    case n:                                                                                        \
        inv64_run(x, h, j, e, r1, r2, r3, last_, &p);                                              \
        break;
                RUN(0, 0, 0, 0, 0)
                RUN(1, 0, 0, 1, 0)
                RUN(2, 0, 1, 0, 0)
                RUN(3, 0, 1, 1, 0)
                RUN(4, 1, 0, 0, 0)
                RUN(5, 1, 0, 1, 0)
                RUN(6, 1, 1, 0, 0)
                RUN(7, 1, 1, 1, 0)
                RUN(8, 0, 0, 0, 1)
                RUN(9, 1, 0, 0, 1)
#undef RUN
            }
            j = e;
        }
    }
}

/* The last of an odd number of broadcast stages alone, a group of 2t vectors. */
static void inv64_stage(__m512i *x, NTT_Plan plan, const uint64_t *multiples, size_t level,
                        size_t first, size_t t, bool last)
{
    const NTT_PlanRanges *r = plan_ranges(plan);
    const K64 k = k64_load(plan, multiples, 0);
    const __m512i kq = _mm512_set1_epi64((long long)r->inv52.kq[level]);
    if (last)
    {
        const Tw64 n = tw64_set1(r->inv_n, r->inv_n_p), nw = tw64_set1(r->inv_nw, r->inv_nw_p);
        const __m512i q2 = _mm512_add_epi64(k.q, k.q);
        for (size_t j = 0; j < t; j++)
            inv64_last_bfly(&x[j], &x[j + t], &n, &nw, kq, &k, q2);
        return;
    }
    const Tw64 W = tw64_set1(((const uint64_t *)plan->ws_inv[level])[first],
                             ((const uint64_t *)plan->w_precon_inv[level])[first]);
    const size_t a = r->inv52.a[level], b = r->inv52.b[level];
    size_t j = 0;
    for (; j < a; j++)
        inv64_bfly(&x[j], &x[j + t], &W, 0, kq, &k);
    for (; j < b; j++)
        inv64_bfly(&x[j], &x[j + t], &W, 1, kq, &k);
    for (; j < t; j++)
        inv64_bfly(&x[j], &x[j + t], &W, 0, kq, &k);
}

NTT_INLINE void inv64_blocks(__m512i *x, const __m512i *tw, const int b0, const int nb,
                             const int r2, const int r4, const __m512i *kq, const K64 *k,
                             __m512i even, __m512i odd)
{
    __m512i X[4], Y[4];
    EACH_BLOCK
    {
        X[b] = _mm512_permutex2var_epi64(x[2 * b], even, x[2 * b + 1]);
        Y[b] = _mm512_permutex2var_epi64(x[2 * b], odd, x[2 * b + 1]);
        const Tw64 w = tw64_read(tw, b0 + b, 1);
        inv64_bfly(&X[b], &Y[b], &w, 0, kq[0], k);
    }
    EACH_BLOCK
    {
        swap_qword(&X[b], &Y[b]);
        const Tw64 w = tw64_read(tw, b0 + b, 2);
        inv64_bfly(&X[b], &Y[b], &w, r2, kq[1], k);
    }
    EACH_BLOCK
    {
        swap_quarter(&X[b], &Y[b]);
        const Tw64 w = tw64_read(tw, b0 + b, 4);
        inv64_bfly(&X[b], &Y[b], &w, r4, kq[2], k);
        swap_half(&X[b], &Y[b]);
        x[2 * b] = X[b];
        x[2 * b + 1] = Y[b];
    }
}

static void inv64_tails(__m512i *x, NTT_Plan plan, const uint64_t *multiples, size_t first,
                        size_t pairs)
{
    const NTT_PlanRanges *r = plan_ranges(plan);
    const __m512i *tw = t52_group((const __m512i *)plan->ws_inv[0], first);
    const K64 k = k64_load(plan, multiples, 0);
    __m512i kq[3];
    for (int s = 0; s < 3; s++)
        kq[s] = _mm512_set1_epi64((long long)r->inv52.kq[s]);
    const __m512i even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    size_t i = 0;
    /* t = 4 always reduces; t = 2 where there is room for less than 16 q. */
#define TAIL(a)                                                                                    \
    {                                                                                              \
        for (; i + 4 <= pairs; i += 4)                                                             \
            inv64_blocks(x + 2 * i, t52_group(tw, i), 0, 4, a, 1, kq, &k, even, odd);              \
        for (; i < pairs; i++)                                                                     \
            inv64_blocks(x + 2 * i, t52_group(tw, i), (int)(i % T52_BLOCKS), 1, a, 1, kq, &k,      \
                         even, odd);                                                               \
    }
    if (r->inv52.b[1])
        TAIL(1)
    else
        TAIL(0)
#undef TAIL
}

static void inv64(__m512i *x, NTT_Plan plan, const uint64_t *multiples, uint64_t sub_n,
                  size_t level, size_t offset, bool top)
{
    if (sub_n > NTT_LEAF_ELEMENTS)
    {
        const size_t h = sub_n >> 5;
        for (size_t i = 0; i < 4; i++)
            inv64(x + i * h, plan, multiples, sub_n / 4, level - 2, 4 * offset + i, false);
        inv64_pass(x, plan, multiples, level - 1, offset, 1, h, top);
        return;
    }
    const size_t pairs = sub_n / 16;
    size_t l = 3;
    inv64_tails(x, plan, multiples, offset * pairs, pairs);
    for (size_t m = pairs / 2, h = 1; m > 0; m /= 4, h *= 4, l += 2)
        inv64_pass(x, plan, multiples, l, offset * m, m, h, m == 1 && top);
    if (log2_64(pairs) % 2 == 0)
        inv64_stage(x, plan, multiples, l, offset, pairs, top);
}

#endif

#if VFHE_HAVE_AVX512IFMA
/* From `in` to another `out` without copying first: the first pass reads s and writes x. Functions
 * named
 * *_from are the passes above with the row's loads from s. `in` and `out` may be the same row (then
 * the in-place passes run) or must not overlap. */

NTT_INLINE void fwd64_pass_of_from(__m512i *x, const __m512i *s, const uint64_t *w,
                                   const uint64_t *wp, const uint64_t *v, const uint64_t *vp,
                                   size_t m, size_t h, const int r1, const int r2, const K64 *kp)
{
    const K64 k = *kp;
    for (size_t g = 0; g < m; g++, x += 4 * h, s += 4 * h)
    {
        const Tw64 W = tw64_set1(w[g], wp[g]), V0 = tw64_set1(v[2 * g], vp[2 * g]);
        const Tw64 V1 = tw64_set1(v[2 * g + 1], vp[2 * g + 1]);
        for (size_t j = 0; j < h; j++)
        {
            NTT_PREFETCH_ROW(&s[j]), NTT_PREFETCH_ROW(&s[j + h]), NTT_PREFETCH_ROW(&s[j + 2 * h]),
                NTT_PREFETCH_ROW(&s[j + 3 * h]);
            __m512i x0 = s[j], x1 = s[j + h], x2 = s[j + 2 * h], x3 = s[j + 3 * h];
            fwd64_bfly(&x0, &x2, high_half_load(&s[j + 2 * h]), &W, r1, &k);
            fwd64_bfly(&x1, &x3, high_half_load(&s[j + 3 * h]), &W, r1, &k);
            fwd64_bfly(&x0, &x1, high_half(x1), &V0, r2, &k);
            fwd64_bfly(&x2, &x3, high_half(x3), &V1, r2, &k);
            x[j] = x0;
            x[j + h] = x1;
            x[j + 2 * h] = x2;
            x[j + 3 * h] = x3;
        }
    }
}

static void fwd64_pass_from(__m512i *x, const __m512i *s, NTT_Plan plan, const uint64_t *multiples,
                            size_t level, size_t first, size_t m, size_t h)
{
    const uint8_t *type = plan_ranges(plan)->fwd52.type;
    const uint64_t *w = (const uint64_t *)plan->ws_fwd[level] + first;
    const uint64_t *wp = (const uint64_t *)plan->w_precon_fwd[level] + first;
    const uint64_t *v = (const uint64_t *)plan->ws_fwd[level + 1] + 2 * first;
    const uint64_t *vp = (const uint64_t *)plan->w_precon_fwd[level + 1] + 2 * first;
    const K64 k = k64_load(plan, multiples, 0);
    /* Stage 0 has canonical inputs: nothing to reduce. */
#define PASS(a, b)                                                                                 \
    if (type[level] == a && type[level + 1] == b)                                                  \
        fwd64_pass_of_from(x, s, w, wp, v, vp, m, h, a, b, &k);
    PASS(0, 0)
    PASS(0, 1)
#undef PASS
}

static void fwd64_from(__m512i *x, const __m512i *s, NTT_Plan plan, const uint64_t *multiples)
{
    const size_t n = plan->n, pairs = n / 16;
    if (n > NTT_LEAF_ELEMENTS)
    {
        const size_t h = n >> 5;
        fwd64_pass_from(x, s, plan, multiples, 0, 0, 1, h);
        for (size_t i = 0; i < 4; i++)
            fwd64(x + i * h, plan, multiples, n / 4, 2, i);
        return;
    }
    size_t level = 1, m = 2;
    if (log2_64(pairs) % 2 == 0)
    {
        const Tw64 W = tw64_set1(((const uint64_t *)plan->ws_fwd[0])[0],
                                 ((const uint64_t *)plan->w_precon_fwd[0])[0]);
        const K64 k = k64_load(plan, multiples, 0);
        for (size_t j = 0; j < pairs; j++)
        {
            NTT_PREFETCH_ROW(&s[j]), NTT_PREFETCH_ROW(&s[j + pairs]);
            __m512i X = s[j], Y = s[j + pairs];
            fwd64_bfly(&X, &Y, high_half_load(&s[j + pairs]), &W, 0, &k);
            x[j] = X;
            x[j + pairs] = Y;
        }
    }
    else
    {
        fwd64_pass_from(x, s, plan, multiples, 0, 0, 1, pairs / 2);
        level = 2;
        m = 4;
    }
    for (; m <= pairs; m *= 4, level += 2)
        fwd64_pass(x, plan, multiples, level, 0, m, pairs / (2 * m));
    fwd64_tails(x, plan, multiples, level, 0, pairs);
}

NTT_INLINE void inv64_blocks_from(__m512i *x, const __m512i *s, const __m512i *tw, const int b0,
                                  const int nb, const int r2, const int r4, const __m512i *kq,
                                  const K64 *k, __m512i even, __m512i odd)
{
    __m512i X[4], Y[4];
    EACH_BLOCK
    {
        NTT_PREFETCH_ROW(&s[2 * b]), NTT_PREFETCH_ROW(&s[2 * b + 1]);
        X[b] = _mm512_permutex2var_epi64(s[2 * b], even, s[2 * b + 1]);
        Y[b] = _mm512_permutex2var_epi64(s[2 * b], odd, s[2 * b + 1]);
        const Tw64 w = tw64_read(tw, b0 + b, 1);
        inv64_bfly(&X[b], &Y[b], &w, 0, kq[0], k);
    }
    EACH_BLOCK
    {
        swap_qword(&X[b], &Y[b]);
        const Tw64 w = tw64_read(tw, b0 + b, 2);
        inv64_bfly(&X[b], &Y[b], &w, r2, kq[1], k);
    }
    EACH_BLOCK
    {
        swap_quarter(&X[b], &Y[b]);
        const Tw64 w = tw64_read(tw, b0 + b, 4);
        inv64_bfly(&X[b], &Y[b], &w, r4, kq[2], k);
        swap_half(&X[b], &Y[b]);
        x[2 * b] = X[b];
        x[2 * b + 1] = Y[b];
    }
}

static void inv64_tails_from(__m512i *x, const __m512i *s, NTT_Plan plan, const uint64_t *multiples,
                             size_t first, size_t pairs)
{
    const NTT_PlanRanges *r = plan_ranges(plan);
    const __m512i *tw = t52_group((const __m512i *)plan->ws_inv[0], first);
    const K64 k = k64_load(plan, multiples, 0);
    __m512i kq[3];
    for (int l = 0; l < 3; l++)
        kq[l] = _mm512_set1_epi64((long long)r->inv52.kq[l]);
    const __m512i even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    size_t i = 0;
    /* t = 4 always reduces; t = 2 where there is room for less than 16 q. */
#define TAIL(a)                                                                                    \
    {                                                                                              \
        for (; i + 4 <= pairs; i += 4)                                                             \
            inv64_blocks_from(x + 2 * i, s + 2 * i, t52_group(tw, i), 0, 4, a, 1, kq, &k, even,    \
                              odd);                                                                \
        for (; i < pairs; i++)                                                                     \
            inv64_blocks_from(x + 2 * i, s + 2 * i, t52_group(tw, i), (int)(i % T52_BLOCKS), 1, a, \
                              1, kq, &k, even, odd);                                               \
    }
    if (r->inv52.b[1])
        TAIL(1)
    else
        TAIL(0)
#undef TAIL
}

/* inv64, whose tails read s. */
static void inv64_from(__m512i *x, const __m512i *s, NTT_Plan plan, const uint64_t *multiples,
                       uint64_t sub_n, size_t level, size_t offset, bool top)
{
    if (sub_n > NTT_LEAF_ELEMENTS)
    {
        const size_t h = sub_n >> 5;
        for (size_t i = 0; i < 4; i++)
            inv64_from(x + i * h, s + i * h, plan, multiples, sub_n / 4, level - 2, 4 * offset + i,
                       false);
        inv64_pass(x, plan, multiples, level - 1, offset, 1, h, top);
        return;
    }
    const size_t pairs = sub_n / 16;
    size_t l = 3;
    inv64_tails_from(x, s, plan, multiples, offset * pairs, pairs);
    for (size_t m = pairs / 2, h = 1; m > 0; m /= 4, h *= 4, l += 2)
        inv64_pass(x, plan, multiples, l, offset * m, m, h, m == 1 && top);
    if (log2_64(pairs) % 2 == 0)
        inv64_stage(x, plan, multiples, l, offset, pairs, top);
}

void ntt_forward_64(uint64_t *out, uint64_t *in, NTT_Plan plan)
{
    if (!w64_has_room(plan->mod->q))
    {
        w64_forward_no_room(out, in, plan);
        return;
    }
    const uint64_t *multiples = (const uint64_t *)plan->w_precon_fwd[log2_64(plan->n) - 3];
    if (out == in && !NTT_ROW_FIRST_PASS)
        fwd64((__m512i *)out, plan, multiples, plan->n, 0, 0);
    else
        fwd64_from((__m512i *)out, (const __m512i *)in, plan, multiples);
}

void ntt_reverse_64(uint64_t *out, uint64_t *in, NTT_Plan plan)
{
    if (!w64_has_room(plan->mod->q))
    {
        w64_reverse_no_room(out, in, plan);
        return;
    }
    const size_t stages = log2_64(plan->n);
    const uint64_t *multiples = (const uint64_t *)plan->w_precon_fwd[stages - 3];
    if (out == in && !NTT_ROW_FIRST_PASS)
        inv64((__m512i *)out, plan, multiples, plan->n, stages - 1, 0, true);
    else
        inv64_from((__m512i *)out, (const __m512i *)in, plan, multiples, plan->n, stages - 1, 0,
                   true);
}
#endif
#if VFHE_HAVE_AVX512IFMA
/* As in ntt50.c: the first pass on centered residues mod q_in, below q_in + q. Up to q_in = q that
 * is 2q, more is brought below 3q by the look-up; the schedule is walked with that start. */
NTT_INLINE void fwd64_lift_pass_of(__m512i *x, const __m512i *s, const uint64_t *w,
                                   const uint64_t *wp, const uint64_t *v, const uint64_t *vp,
                                   size_t m, size_t h, const int r1, const int r2, const K64 *kp,
                                   __m512i half, __m512i neg)
{
    const K64 k = *kp;
    for (size_t g = 0; g < m; g++, x += 4 * h, s += 4 * h)
    {
        const Tw64 W = tw64_set1(w[g], wp[g]), V0 = tw64_set1(v[2 * g], vp[2 * g]);
        const Tw64 V1 = tw64_set1(v[2 * g + 1], vp[2 * g + 1]);
        for (size_t j = 0; j < h; j++)
        {
            NTT_PREFETCH_ROW(&s[j]), NTT_PREFETCH_ROW(&s[j + h]), NTT_PREFETCH_ROW(&s[j + 2 * h]),
                NTT_PREFETCH_ROW(&s[j + 3 * h]);
            __m512i x0 = centered_shift(s[j], half, neg), x1 = centered_shift(s[j + h], half, neg);
            __m512i x2 = centered_shift(s[j + 2 * h], half, neg),
                    x3 = centered_shift(s[j + 3 * h], half, neg);
            fwd64_bfly(&x0, &x2, high_half(x2), &W, r1, &k);
            fwd64_bfly(&x1, &x3, high_half(x3), &W, r1, &k);
            fwd64_bfly(&x0, &x1, high_half(x1), &V0, r2, &k);
            fwd64_bfly(&x2, &x3, high_half(x3), &V1, r2, &k);
            x[j] = x0;
            x[j + h] = x1;
            x[j + 2 * h] = x2;
            x[j + 3 * h] = x3;
        }
    }
}

bool fwd64_lift_fits(uint64_t q_in, NTT_Plan plan)
{
    const uint64_t q = plan->mod->q;
    const int stages = (int)log2_64(plan->n), bits = 64 - __builtin_clzll(q);
    if (!w64_has_room(q) || (q_in > q && (q_in + q - 1) >> bits >= 16))
        return false;
    uint64_t m = UINT64_MAX / q, hi = q_in <= q ? 2 : 3;
    m = m > 16 ? 16 : m;
    for (int s = 0; s < stages; s++)
    {
        hi = (plan_ranges(plan)->fwd52.type[s] == FWD_REDUCE ? 3 : hi) + 4;
        if (hi > m)
            return false;
    }
    return true;
}

void fwd64_lift(__m512i *x, const __m512i *s, uint64_t q_in, NTT_Plan plan)
{
    const uint64_t q = plan->mod->q;
    const uint64_t *multiples = (const uint64_t *)plan->w_precon_fwd[log2_64(plan->n) - 3];
    const size_t n = plan->n, pairs = n / 16;
    const uint64_t *w = (const uint64_t *)plan->ws_fwd[0],
                   *wp = (const uint64_t *)plan->w_precon_fwd[0];
    const __m512i half = _mm512_set1_epi64((long long)(q_in >> 1));
    const __m512i neg = _mm512_set1_epi64((long long)negate_modq(modq(q_in, plan->mod), q));
    const K64 k = k64_load(plan, multiples, 0);
    const bool wide = q_in > q;
    size_t level = 1, m = 2;
    if (n <= NTT_LEAF_ELEMENTS && log2_64(pairs) % 2 == 0)
    {
        const Tw64 W = tw64_set1(w[0], wp[0]);
        for (size_t j = 0; j < pairs; j++)
        {
            NTT_PREFETCH_ROW(&s[j]), NTT_PREFETCH_ROW(&s[j + pairs]);
            __m512i X = centered_shift(s[j], half, neg),
                    Y = centered_shift(s[j + pairs], half, neg);
            if (wide)
                fwd64_bfly(&X, &Y, high_half(Y), &W, 1, &k);
            else
                fwd64_bfly(&X, &Y, high_half(Y), &W, 0, &k);
            x[j] = X;
            x[j + pairs] = Y;
        }
    }
    else
    {
        const uint64_t *v = (const uint64_t *)plan->ws_fwd[1],
                       *vp = (const uint64_t *)plan->w_precon_fwd[1];
        const size_t h = n >> 5;
        const int second = plan_ranges(plan)->fwd52.type[1];
#define PASS(t1, t2)                                                                               \
    if (wide == t1 && second == t2)                                                                \
        fwd64_lift_pass_of(x, s, w, wp, v, vp, 1, h, t1, t2, &k, half, neg);
        PASS(0, 0)
        PASS(0, 1)
        PASS(1, 0)
        PASS(1, 1)
#undef PASS
        level = 2;
        m = 4;
        if (n > NTT_LEAF_ELEMENTS)
        {
            for (size_t i = 0; i < 4; i++)
                fwd64(x + i * h, plan, multiples, n / 4, 2, i);
            return;
        }
    }
    for (; m <= pairs; m *= 4, level += 2)
        fwd64_pass(x, plan, multiples, level, 0, m, pairs / (2 * m));
    fwd64_tails(x, plan, multiples, level, 0, pairs);
}
#endif
#if VFHE_HAVE_AVX512IFMA
/* fwd64, with the products of each leaf after it. */
static void fwd64_then(__m512i *x, NTT_Plan plan, const uint64_t *multiples, uint64_t sub_n,
                       size_t level, size_t offset, const LeafProducts *p)
{
    if (sub_n <= NTT_LEAF_ELEMENTS)
    {
        fwd64(x, plan, multiples, sub_n, level, offset);
        leaf_products(p, offset * sub_n, sub_n);
        return;
    }
    const size_t h = sub_n >> 5;
    fwd64_pass(x, plan, multiples, level, offset, 1, h);
    for (size_t i = 0; i < 4; i++)
        fwd64_then(x + i * h, plan, multiples, sub_n / 4, level + 2, 4 * offset + i, p);
}

void fwd64_lift_products(__m512i *x, const __m512i *s, uint64_t q_in, NTT_Plan plan,
                         const LeafProducts *p)
{
    const uint64_t q = plan->mod->q;
    const uint64_t *multiples = (const uint64_t *)plan->w_precon_fwd[log2_64(plan->n) - 3];
    const size_t n = plan->n, pairs = n / 16;
    const uint64_t *w = (const uint64_t *)plan->ws_fwd[0],
                   *wp = (const uint64_t *)plan->w_precon_fwd[0];
    const __m512i half = _mm512_set1_epi64((long long)(q_in >> 1));
    const __m512i neg = _mm512_set1_epi64((long long)negate_modq(modq(q_in, plan->mod), q));
    const K64 k = k64_load(plan, multiples, 0);
    const bool wide = q_in > q;
    size_t level = 1, m = 2;
    if (n <= NTT_LEAF_ELEMENTS && log2_64(pairs) % 2 == 0)
    {
        const Tw64 W = tw64_set1(w[0], wp[0]);
        for (size_t j = 0; j < pairs; j++)
        {
            __m512i X = centered_shift(s[j], half, neg),
                    Y = centered_shift(s[j + pairs], half, neg);
            if (wide)
                fwd64_bfly(&X, &Y, high_half(Y), &W, 1, &k);
            else
                fwd64_bfly(&X, &Y, high_half(Y), &W, 0, &k);
            x[j] = X;
            x[j + pairs] = Y;
        }
    }
    else
    {
        const uint64_t *v = (const uint64_t *)plan->ws_fwd[1],
                       *vp = (const uint64_t *)plan->w_precon_fwd[1];
        const size_t h = n >> 5;
        const int second = plan_ranges(plan)->fwd52.type[1];
#define PASS(t1, t2)                                                                               \
    if (wide == t1 && second == t2)                                                                \
        fwd64_lift_pass_of(x, s, w, wp, v, vp, 1, h, t1, t2, &k, half, neg);
        PASS(0, 0)
        PASS(0, 1)
        PASS(1, 0)
        PASS(1, 1)
#undef PASS
        level = 2;
        m = 4;
        if (n > NTT_LEAF_ELEMENTS)
        {
            for (size_t i = 0; i < 4; i++)
                fwd64_then(x + i * h, plan, multiples, n / 4, 2, i, p);
            return;
        }
    }
    for (; m <= pairs; m *= 4, level += 2)
        fwd64_pass(x, plan, multiples, level, 0, m, pairs / (2 * m));
    fwd64_tails(x, plan, multiples, level, 0, pairs);
    leaf_products(p, 0, plan->n);
}
#endif
