// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
#include <alloc.h>
#include <arith.h>
#include <assert.h>
#include <inttypes.h>
#include <string.h>

#include "arith_internal.h"
#include "ntt_plan64.h"
#include "ntt_ranges.h"
#include "ntt_products.h"

#define NTT_PLAN_HOOK ntt_plan64_init

#if VFHE_HAVE_AVX512IFMA

static uint64_t reverse_bits(uint64_t x, int bits)
{
    uint64_t res = 0;
    for (int i = 0; i < bits; i++)
    {
        res = (res << 1) | (x & 1);
        x >>= 1;
    }
    return res;
}

// The per-twiddle Shoup constant floor(val * 2^shift / q). A real division on
// purpose: this is what a Barrett-style reduction is built *from*, so it cannot
// be computed with one -- same reason mod_new divides.
static uint64_t barrett_factor(uint64_t val, uint64_t q, uint64_t shift)
{
    unsigned __int128 num = (unsigned __int128)val << shift;
    return (uint64_t)(num / q);
}

void ntt_precompute_fwd(uint64_t n, Modulus mod, uint64_t root_of_unity, uint64_t shift,
                        __m512i ***out_ws, __m512i ***out_w_precon)
{
    const uint64_t q = mod->q;
    size_t logn = 0;
    while ((1ULL << logn) < n)
        logn++;

    uint64_t *rou = (uint64_t *)safe_malloc(n * sizeof(uint64_t));
    rou[0] = 1;
    uint64_t idx = 0, prev_idx = 0;
    for (size_t i = 1; i < n; i++)
    {
        idx = reverse_bits(i, logn);
        rou[idx] = mul_modq(rou[prev_idx], root_of_unity, mod);
        prev_idx = idx;
    }
    __m512i **ws = (__m512i **)safe_malloc(logn * sizeof(__m512i *));
    __m512i **w_precon = (__m512i **)safe_malloc(logn * sizeof(__m512i *));
    size_t level = 0;
    size_t w_idx = 1;
    /* Broadcast levels: one twiddle per butterfly group, so the level holds
       `m` scalars and the kernel broadcasts each as it loads it. Storing the
       eight-lane splat instead would cost 8x the bytes for nothing --
       vpbroadcastq from an 8-byte slot is the same single uop as the 64-byte
       load. The twiddle tables dominate the forward's working set, so this is
       what keeps it near the L2 boundary at the top sizes.

       Still 64-byte aligned: in a change whose whole subject is layout, the
       allocation's alignment is part of the change. */
    for (; (1ULL << (level + 3)) < n; level++)
    {
        size_t m = 1ULL << level;
        uint64_t *wsb = (uint64_t *)safe_aligned_malloc(m * sizeof(uint64_t));
        uint64_t *wpb = (uint64_t *)safe_aligned_malloc(m * sizeof(uint64_t));
        for (size_t i = 0; i < m; i++)
        {
            wsb[i] = rou[w_idx + i];
            wpb[i] = barrett_factor(wsb[i], q, shift);
        }
        ws[level] = (__m512i *)wsb;
        w_precon[level] = (__m512i *)wpb;
        w_idx += m;
    }
    if (level < logn)
    {
        size_t m = 1ULL << level;
        size_t num_vectors = n / 16;
        ws[level] = (__m512i *)safe_aligned_malloc(num_vectors * sizeof(__m512i));
        w_precon[level] = (__m512i *)safe_aligned_malloc(num_vectors * sizeof(__m512i));
        for (size_t i = 0; i < num_vectors; i++)
        {
            uint64_t w_0 = rou[w_idx + 2 * i];
            uint64_t w_1 = rou[w_idx + 2 * i + 1];
            ws[level][i] = _mm512_set_epi64(w_1, w_1, w_1, w_1, w_0, w_0, w_0, w_0);
            w_precon[level][i] =
                _mm512_set_epi64(barrett_factor(w_1, q, shift), barrett_factor(w_1, q, shift),
                                 barrett_factor(w_1, q, shift), barrett_factor(w_1, q, shift),
                                 barrett_factor(w_0, q, shift), barrett_factor(w_0, q, shift),
                                 barrett_factor(w_0, q, shift), barrett_factor(w_0, q, shift));
        }
        w_idx += m;
        level++;
    }
    if (level < logn)
    {
        size_t m = 1ULL << level;
        size_t num_vectors = n / 16;
        ws[level] = (__m512i *)safe_aligned_malloc(num_vectors * sizeof(__m512i));
        w_precon[level] = (__m512i *)safe_aligned_malloc(num_vectors * sizeof(__m512i));
        for (size_t i = 0; i < num_vectors; i++)
        {
            uint64_t w_0 = rou[w_idx + 4 * i];
            uint64_t w_1 = rou[w_idx + 4 * i + 1];
            uint64_t w_2 = rou[w_idx + 4 * i + 2];
            uint64_t w_3 = rou[w_idx + 4 * i + 3];
            ws[level][i] = _mm512_set_epi64(w_3, w_3, w_2, w_2, w_1, w_1, w_0, w_0);
            w_precon[level][i] =
                _mm512_set_epi64(barrett_factor(w_3, q, shift), barrett_factor(w_3, q, shift),
                                 barrett_factor(w_2, q, shift), barrett_factor(w_2, q, shift),
                                 barrett_factor(w_1, q, shift), barrett_factor(w_1, q, shift),
                                 barrett_factor(w_0, q, shift), barrett_factor(w_0, q, shift));
        }
        w_idx += m;
        level++;
    }
    if (level < logn)
    {
        size_t m = 1ULL << level;
        size_t num_vectors = n / 16;
        ws[level] = (__m512i *)safe_aligned_malloc(num_vectors * sizeof(__m512i));
        w_precon[level] = (__m512i *)safe_aligned_malloc(num_vectors * sizeof(__m512i));
        for (size_t i = 0; i < num_vectors; i++)
        {
            ws[level][i] = _mm512_set_epi64(rou[w_idx + 8 * i + 7], rou[w_idx + 8 * i + 6],
                                            rou[w_idx + 8 * i + 5], rou[w_idx + 8 * i + 4],
                                            rou[w_idx + 8 * i + 3], rou[w_idx + 8 * i + 2],
                                            rou[w_idx + 8 * i + 1], rou[w_idx + 8 * i + 0]);
            w_precon[level][i] = _mm512_set_epi64(barrett_factor(rou[w_idx + 8 * i + 7], q, shift),
                                                  barrett_factor(rou[w_idx + 8 * i + 6], q, shift),
                                                  barrett_factor(rou[w_idx + 8 * i + 5], q, shift),
                                                  barrett_factor(rou[w_idx + 8 * i + 4], q, shift),
                                                  barrett_factor(rou[w_idx + 8 * i + 3], q, shift),
                                                  barrett_factor(rou[w_idx + 8 * i + 2], q, shift),
                                                  barrett_factor(rou[w_idx + 8 * i + 1], q, shift),
                                                  barrett_factor(rou[w_idx + 8 * i + 0], q, shift));
        }
        w_idx += m;
        level++;
    }
    free(rou);
    *out_ws = ws;
    *out_w_precon = w_precon;
}

void ntt_precompute_inv(uint64_t n, Modulus mod, uint64_t inv_root_of_unity, uint64_t shift,
                        __m512i ***out_ws, __m512i ***out_w_precon)
{
    const uint64_t q = mod->q;
    size_t logn = 0;
    while ((1ULL << logn) < n)
        logn++;

    uint64_t *rou = (uint64_t *)safe_malloc(n * sizeof(uint64_t));
    rou[0] = 1;
    uint64_t idx = 0, prev_idx = 0;
    for (size_t i = 1; i < n; i++)
    {
        idx = reverse_bits(i, logn);
        rou[idx] = mul_modq(rou[prev_idx], inv_root_of_unity, mod);
        prev_idx = idx;
    }
    uint64_t *temp = (uint64_t *)safe_malloc(n * sizeof(uint64_t));
    temp[0] = 1;
    idx = 1;
    for (size_t m = (n >> 1); m > 0; m >>= 1)
    {
        for (size_t i = 0; i < m; i++)
        {
            temp[idx++] = rou[m + i];
        }
    }
    __m512i **ws = (__m512i **)safe_malloc(logn * sizeof(__m512i *));
    __m512i **w_precon = (__m512i **)safe_malloc(logn * sizeof(__m512i *));
    size_t level = 0;
    size_t w_idx = 1;
    if (level < logn)
    {
        size_t m = n >> 1;
        size_t num_vectors = n / 16;
        ws[level] = (__m512i *)safe_aligned_malloc(num_vectors * sizeof(__m512i));
        w_precon[level] = (__m512i *)safe_aligned_malloc(num_vectors * sizeof(__m512i));
        for (size_t i = 0; i < num_vectors; i++)
        {
            ws[level][i] = _mm512_set_epi64(temp[w_idx + 8 * i + 7], temp[w_idx + 8 * i + 6],
                                            temp[w_idx + 8 * i + 5], temp[w_idx + 8 * i + 4],
                                            temp[w_idx + 8 * i + 3], temp[w_idx + 8 * i + 2],
                                            temp[w_idx + 8 * i + 1], temp[w_idx + 8 * i + 0]);
            w_precon[level][i] =
                _mm512_set_epi64(barrett_factor(temp[w_idx + 8 * i + 7], q, shift),
                                 barrett_factor(temp[w_idx + 8 * i + 6], q, shift),
                                 barrett_factor(temp[w_idx + 8 * i + 5], q, shift),
                                 barrett_factor(temp[w_idx + 8 * i + 4], q, shift),
                                 barrett_factor(temp[w_idx + 8 * i + 3], q, shift),
                                 barrett_factor(temp[w_idx + 8 * i + 2], q, shift),
                                 barrett_factor(temp[w_idx + 8 * i + 1], q, shift),
                                 barrett_factor(temp[w_idx + 8 * i + 0], q, shift));
        }
        w_idx += m;
        level++;
    }
    if (level < logn)
    {
        size_t m = n >> 2;
        size_t num_vectors = n / 16;
        ws[level] = (__m512i *)safe_aligned_malloc(num_vectors * sizeof(__m512i));
        w_precon[level] = (__m512i *)safe_aligned_malloc(num_vectors * sizeof(__m512i));
        for (size_t i = 0; i < num_vectors; i++)
        {
            uint64_t w_0 = temp[w_idx + 4 * i];
            uint64_t w_1 = temp[w_idx + 4 * i + 1];
            uint64_t w_2 = temp[w_idx + 4 * i + 2];
            uint64_t w_3 = temp[w_idx + 4 * i + 3];
            ws[level][i] = _mm512_set_epi64(w_3, w_3, w_2, w_2, w_1, w_1, w_0, w_0);
            w_precon[level][i] =
                _mm512_set_epi64(barrett_factor(w_3, q, shift), barrett_factor(w_3, q, shift),
                                 barrett_factor(w_2, q, shift), barrett_factor(w_2, q, shift),
                                 barrett_factor(w_1, q, shift), barrett_factor(w_1, q, shift),
                                 barrett_factor(w_0, q, shift), barrett_factor(w_0, q, shift));
        }
        w_idx += m;
        level++;
    }
    if (level < logn)
    {
        size_t m = n >> 3;
        size_t num_vectors = n / 16;
        ws[level] = (__m512i *)safe_aligned_malloc(num_vectors * sizeof(__m512i));
        w_precon[level] = (__m512i *)safe_aligned_malloc(num_vectors * sizeof(__m512i));
        for (size_t i = 0; i < num_vectors; i++)
        {
            uint64_t w_0 = temp[w_idx + 2 * i];
            uint64_t w_1 = temp[w_idx + 2 * i + 1];
            ws[level][i] = _mm512_set_epi64(w_1, w_1, w_1, w_1, w_0, w_0, w_0, w_0);
            w_precon[level][i] =
                _mm512_set_epi64(barrett_factor(w_1, q, shift), barrett_factor(w_1, q, shift),
                                 barrett_factor(w_1, q, shift), barrett_factor(w_1, q, shift),
                                 barrett_factor(w_0, q, shift), barrett_factor(w_0, q, shift),
                                 barrett_factor(w_0, q, shift), barrett_factor(w_0, q, shift));
        }
        w_idx += m;
        level++;
    }
    // Broadcast levels, stored as scalars -- see ntt_precompute_fwd.
    for (; level < logn; level++)
    {
        size_t m = n >> (level + 1);
        uint64_t *wsb = (uint64_t *)safe_aligned_malloc(m * sizeof(uint64_t));
        uint64_t *wpb = (uint64_t *)safe_aligned_malloc(m * sizeof(uint64_t));
        for (size_t i = 0; i < m; i++)
        {
            wsb[i] = temp[w_idx + i];
            wpb[i] = barrett_factor(wsb[i], q, shift);
        }
        ws[level] = (__m512i *)wsb;
        w_precon[level] = (__m512i *)wpb;
        w_idx += m;
    }
    free(rou);
    free(temp);
    *out_ws = ws;
    *out_w_precon = w_precon;
}

void ntt_free_precompute(__m512i **ws, __m512i **w_precon, uint64_t n)
{
    int logn = 0;
    while ((1ULL << logn) < n)
        logn++;
    for (int i = 0; i < logn; i++)
    {
        free(ws[i]);
        free(w_precon[i]);
    }
    free(ws);
    free(w_precon);
}

NTT_Plan ntt_new_plan(uint64_t n, Modulus mod)
{
    return ntt_new_plan_at_shift(n, mod, mod_shoup_shift(mod->q));
}

NTT_Plan ntt_new_plan_at_shift(uint64_t n, Modulus mod, uint64_t shoup_shift)
{
    const uint64_t q = mod->q;

    // Deterministic search for a primitive 2n-th root of unity, identical to the
    // portable kernel's so both builds agree on the transform basis. Raise
    // successive candidates g = 2, 3, 4, ... to the (q-1)/2n power and keep the
    // first whose n-th power is -1 (order exactly 2n).
    // The twiddle tables are indexed by bit-reversed positions over log2(n)
    // bits, so the length is a power of two.
    if (n == 0 || (n & (n - 1)) != 0)
    {
        fprintf(stderr, "ntt_new_plan: length %" PRIu64 " is not a power of two\n", n);
        return NULL;
    }
    // Without 2n | q - 1 no such root exists and the search below would visit
    // every residue of a 61-bit prime before giving up.
    if ((q - 1) % (2 * n) != 0)
    {
        fprintf(stderr,
                "ntt_new_plan: no primitive %" PRIu64 "-th root of unity modulo %" PRIu64
                " (2n does not divide q - 1)\n",
                2 * n, q);
        return NULL;
    }
    uint64_t root_of_unity = 0;
    for (uint64_t g = 2; g < q; g++)
    {
        uint64_t candidate = power_mod(g, (q - 1) / (2 * n), q);
        if (power_mod(candidate, n, q) == q - 1)
        {
            root_of_unity = candidate;
            break;
        }
    }
    uint64_t inv_root_of_unity = inverse_mod(root_of_unity, q);

    /* The plan sits at the head of a larger struct, with the stages' ranges behind it. */
    NTT_PlanRanges *whole = (NTT_PlanRanges *)safe_malloc(sizeof *whole);
    memset(whole, 0, sizeof *whole);
    NTT_Plan res = &whole->plan;
    res->mod = mod; // borrowed; ntt_free_plan leaves it alone
    res->n = n;
    res->root_of_unity = root_of_unity;
    res->inv_root_of_unity = inv_root_of_unity;
    res->shoup_shift = shoup_shift;

    res->ws_fwd32 = NULL;
    res->w_precon_fwd32 = NULL;
    res->ws_inv32 = NULL;
    res->w_precon_inv32 = NULL;

    if (n < NTT_MIN_VECTOR_LEN)
    {
        // No vectorized stage can run at this length, and the tables below would
        // be empty (they are sized n / 16). Build the scalar ones instead; the
        // transforms and the free path branch on plan->n the same way. They
        // carry no Shoup constants, which is what shift 0 records.
        res->shoup_shift = 0;
        ntt_scalar_precompute(n, mod, root_of_unity, (uint64_t ***)&res->ws_fwd);
        ntt_scalar_precompute(n, mod, inv_root_of_unity, (uint64_t ***)&res->ws_inv);
        res->w_precon_fwd = NULL;
        res->w_precon_inv = NULL;
        if (!ntt_w16_precompute(res))
        {
            ntt_free_plan(res);
            return NULL;
        }
        return res;
    }

    ntt_precompute_fwd(n, mod, root_of_unity, shoup_shift, (__m512i ***)&res->ws_fwd,
                       (__m512i ***)&res->w_precon_fwd);
    ntt_precompute_inv(n, mod, inv_root_of_unity, shoup_shift, (__m512i ***)&res->ws_inv,
                       (__m512i ***)&res->w_precon_inv);
    /* A narrow prime gets the 32-bit-word tables as well as the 64-bit ones:
       which of the two a call uses is decided by the buffer it is handed. */
    if (ntt_w32_applies(n, q))
        ntt_w32_precompute(res);
    ntt_ranges_init(res);
    if (!ntt_w16_precompute(res))
    {
        ntt_free_plan(res);
        return NULL;
    }
    NTT_PLAN_HOOK(res);
    return res;
}

void ntt_forward(uint64_t *out, uint64_t *in, NTT_Plan plan)
{
    if (plan->n < NTT_MIN_VECTOR_LEN)
    {
        if (out != in)
        {
            for (size_t i = 0; i < plan->n; i++)
            {
                out[i] = in[i];
            }
        }
        ntt_CT_NR_gen(out, ((uint64_t **)plan->ws_fwd)[0], plan);
        return;
    }
    // The tables decide, not the modulus: plan->shoup_shift is the radix they
    // were built at.
    switch (plan->shoup_shift)
    {
    case MOD_SHIFT_32:
        ntt_forward_32(out, in, plan);
        break;
    case MOD_SHIFT_50:
        ntt_forward_50(out, in, plan);
        break;
    default:
        ntt_forward_64(out, in, plan);
        break;
    }
}

void ntt_reverse(uint64_t *out, uint64_t *in, NTT_Plan plan)
{
    if (plan->n < NTT_MIN_VECTOR_LEN)
    {
        if (out != in)
        {
            for (size_t i = 0; i < plan->n; i++)
            {
                out[i] = in[i];
            }
        }
        ntt_GS_RN_gen(out, ((uint64_t **)plan->ws_inv)[0], plan);
        return;
    }
    // The tables decide, not the modulus: plan->shoup_shift is the radix they
    // were built at.
    switch (plan->shoup_shift)
    {
    case MOD_SHIFT_32:
        ntt_reverse_32(out, in, plan);
        break;
    case MOD_SHIFT_50:
        ntt_reverse_50(out, in, plan);
        break;
    default:
        ntt_reverse_64(out, in, plan);
        break;
    }
}

void ntt_free_plan(NTT_Plan plan)
{
    ntt_w16_free(plan);
    if (plan->n < NTT_MIN_VECTOR_LEN)
    {
        ntt_scalar_free_precompute((uint64_t **)plan->ws_fwd);
        ntt_scalar_free_precompute((uint64_t **)plan->ws_inv);
        free(plan);
        return;
    }
    ntt_free_precompute((__m512i **)plan->ws_fwd, (__m512i **)plan->w_precon_fwd, plan->n);
    ntt_free_precompute((__m512i **)plan->ws_inv, (__m512i **)plan->w_precon_inv, plan->n);
    ntt_w32_free(plan);
    free(plan);
}

#endif
void ntt_forward_centered(uint64_t *out, uint64_t *in, uint64_t q_in, NTT_Plan plan)
{
#if VFHE_HAVE_AVX512IFMA
    if (plan->shoup_shift == MOD_SHIFT_50 && fwd52_lift_fits(q_in, plan))
    {
        fwd52_lift((__m512i *)out, (const __m512i *)in, q_in, plan);
        return;
    }
    if (plan->shoup_shift == MOD_SHIFT_64 && fwd64_lift_fits(q_in, plan))
    {
        fwd64_lift((__m512i *)out, (const __m512i *)in, q_in, plan);
        return;
    }
#endif
    mod_eltwise_reduce_centered(out, in, q_in, plan->n, plan->mod);
    ntt_forward(out, out, plan);
}

void ntt_forward_centered_w32(uint32_t *out, uint32_t *in, uint64_t q_in, NTT_Plan plan)
{
#if VFHE_HAVE_AVX512IFMA
    if (w32_fwd_lift_fits(q_in, plan))
    {
        w32_fwd_lift((__m512i *)out, (const __m512i *)in, q_in, plan);
        return;
    }
#endif
    mod_eltwise_reduce_centered_w32(out, in, q_in, plan->n, plan->mod);
    ntt_forward_w32(out, out, plan);
}
void ntt_forward_centered_mul_subto(uint64_t *const *out, uint64_t *const *key, uint64_t count,
                                    uint64_t *t, uint64_t *in, uint64_t q_in, NTT_Plan plan)
{
    const LeafProducts p = {out, key, NULL, NULL, count, t, NULL, plan->mod};
#if VFHE_HAVE_AVX512IFMA
    if (plan->shoup_shift == MOD_SHIFT_50 && fwd52_lift_fits(q_in, plan))
    {
        fwd52_lift_products((__m512i *)t, (const __m512i *)in, q_in, plan, &p);
        return;
    }
    if (plan->shoup_shift == MOD_SHIFT_64 && fwd64_lift_fits(q_in, plan))
    {
        fwd64_lift_products((__m512i *)t, (const __m512i *)in, q_in, plan, &p);
        return;
    }
#endif
    ntt_forward_centered(t, in, q_in, plan);
    leaf_products(&p, 0, plan->n);
}

void ntt_forward_centered_mul_subto_w32(uint32_t *const *out, uint32_t *const *key, uint64_t count,
                                        uint32_t *t, uint32_t *in, uint64_t q_in, NTT_Plan plan)
{
    const LeafProducts p = {NULL, NULL, out, key, count, NULL, t, plan->mod};
#if VFHE_HAVE_AVX512IFMA
    if (w32_fwd_lift_fits(q_in, plan))
    {
        w32_fwd_lift_products((__m512i *)t, (const __m512i *)in, q_in, plan, &p);
        return;
    }
#endif
    ntt_forward_centered_w32(t, in, q_in, plan);
    leaf_products(&p, 0, plan->n);
}
