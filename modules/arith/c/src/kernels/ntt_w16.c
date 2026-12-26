// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
//
// The negacyclic transform on `uint16_t` residues, for a prime below 2^14: the
// words ntt_forward and ntt_reverse give, on planes a quarter of the size.
//
// A prime below 2^14 has roots for at most 4096 points, 8 KiB of residues, so a
// transform always runs in L1 and there is no cache blocking. Its stages are:
//
// - butterflies at a distance of 64 or more: a pass over whole words per stage,
//   with one twiddle per block;
// - the last six stages (the inverse's first six), together called the tail: one
//   pass over blocks of 64 residues, two registers each, all six stages in
//   registers. Between stages the two registers are rearranged so that partners
//   sit in the same lane of both; from distance 16 down a stage has its own
//   twiddle in every lane, read from a table in the stage's lane order. Four
//   blocks go through the tail side by side, because one block alone is a
//   single chain of dependent stages.
//
// Butterflies are Harvey's, with twiddles in Shoup form at radix 2^16. The
// forward ones keep values in [0, 4q), the inverse ones in [0, 2q); 1/n is
// folded into the inverse's last stage.
//
// Shorter transforms, and engines without AVX-512BW, run a scalar loop.
#include <arith.h>
#include <stdio.h>
#include "alloc.h"
#include "arith_internal.h"
#include "mod_w16.h"

// The stages of the tail with a twiddle per lane: distances 16, 8, 4, 2, 1.
#define TAIL_STAGES 5
// Residues in a tail block.
#define TAIL_BLOCK 64

struct _NTT_W16_Tables
{
    // Twiddle of node k of the transform's tree (1 <= k < n), psi^brv(k), its
    // inverse, and the Shoup constants of both.
    uint16_t *w, *w_shoup, *w_inv, *w_inv_shoup;
    // Tail tables: 2 * TAIL_STAGES words per block, the stages in order, each a
    // word of twiddles and a word of their Shoup constants. NULL where the
    // vector transform does not run.
    uint16_t *tail, *tail_inv;
    // The lane arrangement after the tail's last stage as indices of a two-word
    // permute: `order` puts a block back in order and `scramble` undoes that.
    uint16_t order[TAIL_BLOCK], scramble[TAIL_BLOCK];
    uint16_t n_inv;
};

static void ntt_w16_free_tables(NTT_W16_Tables T)
{
    if (T == NULL)
        return;
    free(T->w);
    free(T->w_shoup);
    free(T->w_inv);
    free(T->w_inv_shoup);
    free(T->tail);
    free(T->tail_inv);
    free(T);
}

void ntt_w16_free(NTT_Plan plan) { ntt_w16_free_tables(plan->w16); }

// --- scalar transform -----------------------------------------------------------

static void ntt_w16_forward_scalar(uint16_t *x, NTT_Plan plan)
{
    const Modulus mod = plan->mod;
    const uint32_t q = (uint32_t)mod->q;
    for (uint64_t m = 1, t = plan->n / 2; m < plan->n; m *= 2, t /= 2)
        for (uint64_t i = 0; i < m; i++)
        {
            const uint32_t w = plan->w16->w[m + i];
            uint16_t *lo = x + 2 * i * t, *hi = lo + t;
            for (uint64_t j = 0; j < t; j++)
            {
                const uint32_t u = lo[j], v = mod_w16_reduce(hi[j] * w, mod);
                lo[j] = (uint16_t)add_modq(u, v, q);
                hi[j] = (uint16_t)sub_modq(u, v, q);
            }
        }
}

static void ntt_w16_reverse_scalar(uint16_t *x, NTT_Plan plan)
{
    const Modulus mod = plan->mod;
    const uint32_t q = (uint32_t)mod->q;
    for (uint64_t m = plan->n / 2, t = 1; m >= 1; m /= 2, t *= 2)
        for (uint64_t i = 0; i < m; i++)
        {
            const uint32_t w = plan->w16->w_inv[m + i];
            uint16_t *lo = x + 2 * i * t, *hi = lo + t;
            for (uint64_t j = 0; j < t; j++)
            {
                const uint32_t u = lo[j], v = hi[j];
                lo[j] = (uint16_t)add_modq(u, v, q);
                hi[j] = (uint16_t)mod_w16_reduce((u + q - v) * w, mod);
            }
        }
    for (uint64_t j = 0; j < plan->n; j++)
        x[j] = (uint16_t)mod_w16_reduce((uint32_t)x[j] * plan->w16->n_inv, mod);
}

#if VFHE_HAVE_AVX512BW

// --- the tail's rearrangements ----------------------------------------------------

// The 16 bytes of (low, high) in each 128-bit lane.
W16_INLINE W16 bytes_per_128(uint64_t low, uint64_t high)
{
    return _mm512_set_epi64((long long)high, (long long)low, (long long)high, (long long)low,
                            (long long)high, (long long)low, (long long)high, (long long)low);
}

// Before stage k of the tail's table stages (distance 16 >> k): bring that
// stage's partners into the same lanes of A and B.
W16_INLINE void forward_rearrange(const int k, W16 *A, W16 *B)
{
    const W16 a = *A, b = *B;
    if (k == 0) // 256-bit halves
    {
        *A = _mm512_shuffle_i64x2(a, b, 0x44);
        *B = _mm512_shuffle_i64x2(a, b, 0xEE);
    }
    else if (k == 1) // 128-bit halves
    {
        *A = _mm512_shuffle_i64x2(a, b, 0x88);
        *B = _mm512_shuffle_i64x2(a, b, 0xDD);
    }
    else if (k == 2) // 64-bit halves
    {
        *A = _mm512_unpacklo_epi64(a, b);
        *B = _mm512_unpackhi_epi64(a, b);
    }
    else if (k == 3) // 32-bit halves
    {
        const __m512i even =
            _mm512_setr_epi32(0, 2, 16, 18, 4, 6, 20, 22, 8, 10, 24, 26, 12, 14, 28, 30);
        *A = _mm512_permutex2var_epi32(a, even, b);
        *B = _mm512_permutex2var_epi32(a, _mm512_add_epi32(even, _mm512_set1_epi32(1)), b);
    }
    else // the two residues of each 32-bit lane
    {
        const W16 split = bytes_per_128(0x0d0c090805040100ULL, 0x0f0e0b0a07060302ULL);
        const W16 pa = _mm512_shuffle_epi8(a, split), pb = _mm512_shuffle_epi8(b, split);
        *A = _mm512_unpacklo_epi64(pa, pb);
        *B = _mm512_unpackhi_epi64(pa, pb);
    }
}

// The inverse of forward_rearrange(k).
W16_INLINE void reverse_rearrange(const int k, W16 *A, W16 *B)
{
    const W16 a = *A, b = *B;
    if (k == 0)
    {
        *A = _mm512_shuffle_i64x2(a, b, 0x44);
        *B = _mm512_shuffle_i64x2(a, b, 0xEE);
    }
    else if (k == 1)
    {
        *A = _mm512_permutex2var_epi64(a, _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11), b);
        *B = _mm512_permutex2var_epi64(a, _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15), b);
    }
    else if (k == 2)
    {
        *A = _mm512_unpacklo_epi64(a, b);
        *B = _mm512_unpackhi_epi64(a, b);
    }
    else if (k == 3)
    {
        *A = _mm512_unpacklo_epi32(a, b);
        *B = _mm512_unpackhi_epi32(a, b);
    }
    else
    {
        const W16 join = bytes_per_128(0x0b0a030209080100ULL, 0x0f0e07060d0c0504ULL);
        *A = _mm512_shuffle_epi8(_mm512_unpacklo_epi64(a, b), join);
        *B = _mm512_shuffle_epi8(_mm512_unpackhi_epi64(a, b), join);
    }
}

// --- butterflies --------------------------------------------------------------------

// X, Y in [0, 4q) to X + w Y, X - w Y in [0, 4q).
W16_INLINE void forward_butterfly(W16 *X, W16 *Y, W16 w, W16 shoup, W16 q, W16 q2)
{
    const W16 x = w16_reduce_once(*X, q2);
    const W16 t = w16_shoup_lazy(*Y, w, shoup, q);
    *X = _mm512_add_epi16(x, t);
    *Y = _mm512_add_epi16(_mm512_sub_epi16(x, t), q2);
}

// X, Y in [0, 2q) to X + Y, w (X - Y) in [0, 2q).
W16_INLINE void reverse_butterfly(W16 *X, W16 *Y, W16 w, W16 shoup, W16 q, W16 q2)
{
    const W16 x = *X, y = *Y;
    *X = w16_reduce_once(_mm512_add_epi16(x, y), q2);
    *Y = w16_shoup_lazy(_mm512_add_epi16(_mm512_sub_epi16(x, y), q2), w, shoup, q);
}

// The inverse's last stage, canonical: (X + Y) / n and w (X - Y) / n.
typedef struct
{
    W16 n, n_shoup, wn, wn_shoup;
} LastStage;

W16_INLINE void reverse_butterfly_last(W16 *X, W16 *Y, const LastStage *L, W16 q, W16 q2)
{
    const W16 x = *X, y = *Y;
    *X = w16_reduce_once(w16_shoup_lazy(_mm512_add_epi16(x, y), L->n, L->n_shoup, q), q);
    *Y = w16_reduce_once(
        w16_shoup_lazy(_mm512_add_epi16(_mm512_sub_epi16(x, y), q2), L->wn, L->wn_shoup, q), q);
}

// --- the tail -------------------------------------------------------------------------

#define TAIL_WORD(table, b, k, j)                                                                  \
    _mm512_load_si512((const void *)((table) + (((b) * TAIL_STAGES + (k)) * 2 + (j)) * W16_LANES))

// Blocks b .. b + G - 1 of the forward tail: `m` is the number of blocks, whose
// distance-32 stage reads nodes m .. 2m - 1.
W16_INLINE void forward_tail(uint16_t *out, const uint16_t *in, NTT_W16_Tables T, uint64_t m,
                             uint64_t b, const int G, W16 q, W16 q2)
{
    W16 A[4], B[4];
    const W16 order0 = _mm512_loadu_si512((const void *)T->order);
    const W16 order1 = _mm512_loadu_si512((const void *)(T->order + W16_LANES));
    W16_UNROLL
    for (int g = 0; g < G; g++)
    {
        A[g] = w16_load(in + TAIL_BLOCK * (b + (uint64_t)g), W16_LANES);
        B[g] = w16_load(in + TAIL_BLOCK * (b + (uint64_t)g) + W16_LANES, W16_LANES);
        forward_butterfly(&A[g], &B[g], w16_set1(T->w[m + b + (uint64_t)g]),
                          w16_set1(T->w_shoup[m + b + (uint64_t)g]), q, q2);
    }
    W16_UNROLL
    for (int k = 0; k < TAIL_STAGES; k++)
        W16_UNROLL
    for (int g = 0; g < G; g++)
    {
        forward_rearrange(k, &A[g], &B[g]);
        forward_butterfly(&A[g], &B[g], TAIL_WORD(T->tail, b + (uint64_t)g, (uint64_t)k, 0),
                          TAIL_WORD(T->tail, b + (uint64_t)g, (uint64_t)k, 1), q, q2);
    }
    W16_UNROLL
    for (int g = 0; g < G; g++)
    {
        const W16 a = w16_reduce_once(w16_reduce_once(A[g], q2), q);
        const W16 c = w16_reduce_once(w16_reduce_once(B[g], q2), q);
        w16_store(out + TAIL_BLOCK * (b + (uint64_t)g), W16_LANES,
                  _mm512_permutex2var_epi16(a, order0, c));
        w16_store(out + TAIL_BLOCK * (b + (uint64_t)g) + W16_LANES, W16_LANES,
                  _mm512_permutex2var_epi16(a, order1, c));
    }
}

W16_INLINE void reverse_tail(uint16_t *out, const uint16_t *in, NTT_W16_Tables T, uint64_t m,
                             uint64_t b, const int G, const LastStage *L, W16 q, W16 q2)
{
    W16 A[4], B[4];
    const W16 scramble0 = _mm512_loadu_si512((const void *)T->scramble);
    const W16 scramble1 = _mm512_loadu_si512((const void *)(T->scramble + W16_LANES));
    W16_UNROLL
    for (int g = 0; g < G; g++)
    {
        const W16 x0 = w16_load(in + TAIL_BLOCK * (b + (uint64_t)g), W16_LANES);
        const W16 x1 = w16_load(in + TAIL_BLOCK * (b + (uint64_t)g) + W16_LANES, W16_LANES);
        A[g] = _mm512_permutex2var_epi16(x0, scramble0, x1);
        B[g] = _mm512_permutex2var_epi16(x0, scramble1, x1);
    }
    W16_UNROLL
    for (int s = 0; s < TAIL_STAGES; s++)
        W16_UNROLL
    for (int g = 0; g < G; g++)
    {
        const int k = TAIL_STAGES - 1 - s;
        reverse_butterfly(&A[g], &B[g], TAIL_WORD(T->tail_inv, b + (uint64_t)g, (uint64_t)k, 0),
                          TAIL_WORD(T->tail_inv, b + (uint64_t)g, (uint64_t)k, 1), q, q2);
        reverse_rearrange(k, &A[g], &B[g]);
    }
    W16_UNROLL
    for (int g = 0; g < G; g++)
    {
        if (m == 1)
            reverse_butterfly_last(&A[g], &B[g], L, q, q2);
        else
            reverse_butterfly(&A[g], &B[g], w16_set1(T->w_inv[m + b + (uint64_t)g]),
                              w16_set1(T->w_inv_shoup[m + b + (uint64_t)g]), q, q2);
        w16_store(out + TAIL_BLOCK * (b + (uint64_t)g), W16_LANES, A[g]);
        w16_store(out + TAIL_BLOCK * (b + (uint64_t)g) + W16_LANES, W16_LANES, B[g]);
    }
}

// Fills the tail's tables by running the rearrangements on positions, so that a
// table's lane order is read off the shuffles themselves. Returns false when
// some lane does not hold a butterfly of its stage.
static bool ntt_w16_tail_tables(NTT_W16_Tables T, uint64_t n)
{
    const uint64_t blocks = n / TAIL_BLOCK;
    uint16_t at[TAIL_BLOCK];
    for (uint16_t l = 0; l < TAIL_BLOCK; l++)
        at[l] = l;
    W16 A = w16_load(at, W16_LANES), B = w16_load(at + W16_LANES, W16_LANES);
    bool ok = true;
#define TAIL_TABLE_STAGE(k)                                                                        \
    do                                                                                             \
    {                                                                                              \
        const uint64_t t = 16 >> (k), m = n / (2 * t);                                             \
        forward_rearrange(k, &A, &B);                                                              \
        w16_store(at, W16_LANES, A);                                                               \
        w16_store(at + W16_LANES, W16_LANES, B);                                                   \
        for (uint64_t l = 0; l < W16_LANES; l++)                                                   \
            ok = ok && at[W16_LANES + l] == at[l] + t && at[l] % (2 * t) < t;                      \
        for (uint64_t b = 0; ok && b < blocks; b++)                                                \
        {                                                                                          \
            uint16_t *f = T->tail + (b * TAIL_STAGES + (k)) * 2 * W16_LANES;                       \
            uint16_t *r = T->tail_inv + (b * TAIL_STAGES + (k)) * 2 * W16_LANES;                   \
            for (uint64_t l = 0; l < W16_LANES; l++)                                               \
            {                                                                                      \
                const uint64_t node = m + (TAIL_BLOCK * b + at[l]) / (2 * t);                      \
                f[l] = T->w[node];                                                                 \
                f[W16_LANES + l] = T->w_shoup[node];                                               \
                r[l] = T->w_inv[node];                                                             \
                r[W16_LANES + l] = T->w_inv_shoup[node];                                           \
            }                                                                                      \
        }                                                                                          \
    } while (0)
    TAIL_TABLE_STAGE(0);
    TAIL_TABLE_STAGE(1);
    TAIL_TABLE_STAGE(2);
    TAIL_TABLE_STAGE(3);
    TAIL_TABLE_STAGE(4);
#undef TAIL_TABLE_STAGE
    if (!ok)
        return false;
    memcpy(T->scramble, at, sizeof(at));
    for (uint16_t l = 0; l < TAIL_BLOCK; l++)
        T->order[at[l]] = l;
    // The inverse's rearrangements have to undo these.
    reverse_rearrange(4, &A, &B);
    reverse_rearrange(3, &A, &B);
    reverse_rearrange(2, &A, &B);
    reverse_rearrange(1, &A, &B);
    reverse_rearrange(0, &A, &B);
    w16_store(at, W16_LANES, A);
    w16_store(at + W16_LANES, W16_LANES, B);
    for (uint16_t l = 0; l < TAIL_BLOCK; l++)
        ok = ok && at[l] == l;
    return ok;
}

static void ntt_w16_forward_vector(uint16_t *out, const uint16_t *in, NTT_Plan plan)
{
    const NTT_W16_Tables T = plan->w16;
    const uint64_t n = plan->n;
    const W16 q = w16_set1((uint32_t)plan->mod->q), q2 = w16_set1((uint32_t)(2 * plan->mod->q));
    uint64_t m = 1;
    for (uint64_t t = n / 2; t >= TAIL_BLOCK; m *= 2, t /= 2)
    {
        for (uint64_t i = 0; i < m; i++)
        {
            const W16 w = w16_set1(T->w[m + i]), shoup = w16_set1(T->w_shoup[m + i]);
            const uint64_t lo = 2 * i * t, hi = lo + t;
            for (uint64_t j = 0; j < t; j += W16_LANES)
            {
                W16 X = w16_load(in + lo + j, W16_LANES), Y = w16_load(in + hi + j, W16_LANES);
                forward_butterfly(&X, &Y, w, shoup, q, q2);
                w16_store(out + lo + j, W16_LANES, X);
                w16_store(out + hi + j, W16_LANES, Y);
            }
        }
        in = out; // the first stage moved the data
    }
    uint64_t b = 0;
    for (; b + 4 <= m; b += 4)
        forward_tail(out, in, T, m, b, 4, q, q2);
    for (; b + 2 <= m; b += 2)
        forward_tail(out, in, T, m, b, 2, q, q2);
    for (; b < m; b++)
        forward_tail(out, in, T, m, b, 1, q, q2);
}

static void ntt_w16_reverse_vector(uint16_t *out, const uint16_t *in, NTT_Plan plan)
{
    const NTT_W16_Tables T = plan->w16;
    const Modulus mod = plan->mod;
    const uint64_t n = plan->n, blocks = n / TAIL_BLOCK;
    const W16 q = w16_set1((uint32_t)mod->q), q2 = w16_set1((uint32_t)(2 * mod->q));
    const uint32_t wn = mod_w16_reduce((uint32_t)T->w_inv[1] * T->n_inv, mod);
    const LastStage L = {w16_set1(T->n_inv), w16_set1(mod_w16_shoup(T->n_inv, mod)), w16_set1(wn),
                         w16_set1(mod_w16_shoup(wn, mod))};
    uint64_t b = 0;
    for (; b + 4 <= blocks; b += 4)
        reverse_tail(out, in, T, blocks, b, 4, &L, q, q2);
    for (; b + 2 <= blocks; b += 2)
        reverse_tail(out, in, T, blocks, b, 2, &L, q, q2);
    for (; b < blocks; b++)
        reverse_tail(out, in, T, blocks, b, 1, &L, q, q2);
    for (uint64_t t = TAIL_BLOCK, m = blocks / 2; m >= 1; t *= 2, m /= 2)
        for (uint64_t i = 0; i < m; i++)
        {
            const W16 w = w16_set1(T->w_inv[m + i]), shoup = w16_set1(T->w_inv_shoup[m + i]);
            uint16_t *lo = out + 2 * i * t, *hi = lo + t;
            if (m == 1)
                for (uint64_t j = 0; j < t; j += W16_LANES)
                {
                    W16 X = w16_load(lo + j, W16_LANES), Y = w16_load(hi + j, W16_LANES);
                    reverse_butterfly_last(&X, &Y, &L, q, q2);
                    w16_store(lo + j, W16_LANES, X);
                    w16_store(hi + j, W16_LANES, Y);
                }
            else
                for (uint64_t j = 0; j < t; j += W16_LANES)
                {
                    W16 X = w16_load(lo + j, W16_LANES), Y = w16_load(hi + j, W16_LANES);
                    reverse_butterfly(&X, &Y, w, shoup, q, q2);
                    w16_store(lo + j, W16_LANES, X);
                    w16_store(hi + j, W16_LANES, Y);
                }
        }
}

#endif // VFHE_HAVE_AVX512BW

// --- the plan's tables and the entry points -------------------------------------------

bool ntt_w16_precompute(NTT_Plan plan)
{
    const uint64_t n = plan->n;
    const Modulus mod = plan->mod;
    plan->w16 = NULL;
    if (mod_word(mod->q) != MOD_WORD_16)
        return true;
    NTT_W16_Tables T = (NTT_W16_Tables)safe_malloc(sizeof(*T));
    memset(T, 0, sizeof(*T));
    T->w = (uint16_t *)safe_malloc(n * sizeof(uint16_t));
    T->w_shoup = (uint16_t *)safe_malloc(n * sizeof(uint16_t));
    T->w_inv = (uint16_t *)safe_malloc(n * sizeof(uint16_t));
    T->w_inv_shoup = (uint16_t *)safe_malloc(n * sizeof(uint16_t));
    T->n_inv = (uint16_t)inverse_mod(n % mod->q, mod->q);
    const uint64_t log_n = (uint64_t)__builtin_ctzll(n);
    uint32_t w = 1, w_inv = 1;
    for (uint64_t i = 0; i < n; i++)
    {
        const uint64_t k = arith_bit_reverse(i, log_n);
        T->w[k] = (uint16_t)w;
        T->w_shoup[k] = (uint16_t)mod_w16_shoup(w, mod);
        T->w_inv[k] = (uint16_t)w_inv;
        T->w_inv_shoup[k] = (uint16_t)mod_w16_shoup(w_inv, mod);
        w = mod_w16_reduce(w * (uint32_t)plan->root_of_unity, mod);
        w_inv = mod_w16_reduce(w_inv * (uint32_t)plan->inv_root_of_unity, mod);
    }
#if VFHE_HAVE_AVX512BW
    if (n >= TAIL_BLOCK)
    {
        const uint64_t words = n / TAIL_BLOCK * TAIL_STAGES * 2 * W16_LANES;
        T->tail = (uint16_t *)safe_aligned_malloc(words * sizeof(uint16_t));
        T->tail_inv = (uint16_t *)safe_aligned_malloc(words * sizeof(uint16_t));
        if (!ntt_w16_tail_tables(T, n))
        {
            fprintf(stderr, "ntt_w16_precompute: the tail's shuffles do not pair butterflies\n");
            ntt_w16_free_tables(T);
            return false;
        }
    }
#endif
    plan->w16 = T;
    return true;
}

void ntt_forward_w16(uint16_t *out, const uint16_t *in, NTT_Plan plan)
{
    assert(plan->w16 != NULL);
#if VFHE_HAVE_AVX512BW
    if (plan->n >= TAIL_BLOCK)
    {
        ntt_w16_forward_vector(out, in, plan);
        return;
    }
#endif
    if (out != in)
        memcpy(out, in, plan->n * sizeof(uint16_t));
    ntt_w16_forward_scalar(out, plan);
}

void ntt_reverse_w16(uint16_t *out, const uint16_t *in, NTT_Plan plan)
{
    assert(plan->w16 != NULL);
#if VFHE_HAVE_AVX512BW
    if (plan->n >= TAIL_BLOCK)
    {
        ntt_w16_reverse_vector(out, in, plan);
        return;
    }
#endif
    if (out != in)
        memcpy(out, in, plan->n * sizeof(uint16_t));
    ntt_w16_reverse_scalar(out, plan);
}
