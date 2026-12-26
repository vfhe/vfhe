// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
#include <alloc.h>
#include <arith.h>
#include <assert.h>
#include <inttypes.h>
#include <string.h>

#include "arith_internal.h"
#include "w32_lanes.h"
#include "ntt_ranges.h"
#include "ntt_tail.h"
#include "ntt_tables.h"
#include "ntt_products.h"

/* The quotient's high halves come from two vpmuludq, of the even lanes and of the odd ones.
 *
 * One shuffle under a mask joins them: the odd lanes of pe go down into the even lanes of po. Where
 * Y is in memory (the forward's broadcast stages) a duplicating load brings its odd lanes down, on
 * a load port. */
#define W32_JOIN(pe, po) _mm512_mask_shuffle_epi32(po, 0x5555, pe, (_MM_PERM_ENUM)0xF5)
#define NTT_OWN_FWD32_LEVEL
#if VFHE_HAVE_AVX512IFMA
static inline __attribute__((always_inline)) void
w32_fwd_level_of(__m512i *x, const uint32_t *w, const uint32_t *wp, size_t m, size_t t,
                 const int type, const int y2q, __m512i c, __m512i q, __m512i q2);
#endif

/* The negacyclic transform on coefficients held as `uint32_t`: 16 to a vector
 * instead of 8.
 *
 * Applies when the prime is narrow (q <= 2^30) and the transform length is at
 * least 32. Values live lazily in [0, 4q) between stages and 4q <= 2^32
 * exactly at that bound, so the lazy range precisely fills a 32-bit lane --
 * the word width costs no modulus range that the radix-2^32 Shoup form did not
 * already require.
 *
 * Against the 8 x u64 IFMA transform it halves the bytes and the number of
 * load/store instructions, and puts the last *four* stages in registers rather
 * than three. It pays in ALU: the high half of a 32x32 product needs two
 * `vpmuludq` -- which read only the even 32-bit half of each 64-bit lane --
 * plus a shift and a blend to rebuild it packed. The trade is a win from
 * n = 256 up and a loss at n = 64, which is why the length floor is a floor
 * and not merely a convenience.
 *
 * A plan over a narrow prime carries these tables *in addition to* its 64-bit
 * ones, because the transform's word width is a property of the buffer and not
 * of the modulus: a caller may hold 64-bit words over a narrow prime and
 * transform those over the same plan.
 */

/* A narrow row whose plan has no 32-bit-word tables -- a transform shorter
 * than NTT_W32_MIN_LEN, or an engine without the kernels -- still has to
 * transform, because storage width is derived from the prime and must not
 * depend on the length or on which engine is loaded. Those rows are widened
 * around the 64-bit transform and narrowed back. Keeping that here rather than
 * at the call site is the same contract every other w32 entry point has: the
 * caller asks for the row's width and the kernel decides what it can do. */
static void ntt_w32_via_wide(uint32_t *out, uint32_t *in, NTT_Plan plan, bool inverse)
{
    const uint64_t n = plan->n;
    uint64_t *wide = (uint64_t *)safe_aligned_malloc(n * sizeof(uint64_t));
    for (uint64_t i = 0; i < n; i++)
        wide[i] = in[i];
    if (inverse)
        ntt_reverse(wide, wide, plan);
    else
        ntt_forward(wide, wide, plan);
    for (uint64_t i = 0; i < n; i++)
    {
        assert(wide[i] <= UINT32_MAX);
        out[i] = (uint32_t)wide[i];
    }
    free(wide);
}

#if VFHE_HAVE_AVX512IFMA

// A 32-coefficient block is two vectors; the tail works inside that pair.
#define W32_BLOCK 32
// Below this there is no block to hold the four tail stages.
#define NTT_W32_MIN_LEN 32
// The tail is four stages, so the last four levels hold per-lane twiddles.
#define W32_TAIL_LEVELS 4

/* The in-register tail's lane permutations. `ia`/`ib` bring the partners of
   one stage into matching lanes of two vectors; `oa`/`ob` put them back. */
typedef struct
{
    __m512i ia, ib, oa, ob;
} W32Perm;

static W32Perm w32_perm[W32_TAIL_LEVELS];
static pthread_once_t w32_perm_once = PTHREAD_ONCE_INIT;

/* Derived from the definition of the stage rather than written as constants.
   A 32-coefficient block sits in two vectors; at stage distance t, butterfly g
   pairs coefficients lo = (g/t)*2t + (g%t) and lo+t, and we want butterfly g in
   lane g of both halves. Hand-written 32-bit shuffle indices are exactly the
   sort of thing that is quietly wrong at one size, so this asserts the indices
   are an exact cover of the block before using them. */
static void w32_build_perms(void)
{
    for (int s = 0; s < W32_TAIL_LEVELS; s++)
    {
        const int t = 8 >> s; // 8, 4, 2, 1
        uint32_t ia[16], ib[16], oa[16], ob[16];
        int seen[W32_BLOCK] = {0};
        for (int g = 0; g < 16; g++)
        {
            const int lo = (g / t) * 2 * t + (g % t);
            ia[g] = (uint32_t)lo;
            ib[g] = (uint32_t)(lo + t);
            seen[lo]++;
            seen[lo + t]++;
        }
        for (int k = 0; k < W32_BLOCK; k++)
            assert(seen[k] == 1);
        // invert: coefficient ia[g] comes back from lane g of the first result
        // vector, ib[g] from lane g of the second (index 16 + g)
        for (int g = 0; g < 16; g++)
        {
            const uint32_t k1 = ia[g], k2 = ib[g];
            if (k1 < 16)
                oa[k1] = (uint32_t)g;
            else
                ob[k1 - 16] = (uint32_t)g;
            if (k2 < 16)
                oa[k2] = (uint32_t)(16 + g);
            else
                ob[k2 - 16] = (uint32_t)(16 + g);
        }
        w32_perm[s].ia = _mm512_loadu_si512(ia);
        w32_perm[s].ib = _mm512_loadu_si512(ib);
        w32_perm[s].oa = _mm512_loadu_si512(oa);
        w32_perm[s].ob = _mm512_loadu_si512(ob);
    }
}

// floor(w * 2^32 / q), which fits a u32 because w < q.
static uint32_t shoup32(uint32_t w, uint32_t q) { return (uint32_t)(((uint64_t)w << 32) / q); }

/* The high halves of the even products and of the odd ones, in one vector */

// Q = the high 32 bits of W' * Y, for all 16 lanes, packed.
static inline __m512i w32_shoup_q(__m512i WP, __m512i Y)
{
    const __m512i pe = _mm512_mul_epu32(WP, Y); // even 32-bit positions
    const __m512i po = _mm512_mul_epu32(_mm512_srli_epi64(WP, 32), _mm512_srli_epi64(Y, 32)); // odd
    return W32_JOIN(pe, po);
}

/* W Y mod q in [0, 2q), for any Y. */
NTT_INLINE __m512i w32_shoup(__m512i W, __m512i WP, __m512i Y, __m512i q)
{
    const __m512i Q = w32_shoup_q(WP, Y);
    return _mm512_sub_epi32(_mm512_mullo_epi32(W, Y), _mm512_mullo_epi32(Q, q));
}

/* Lanes are in [0, 2^32) throughout; what each stage corrects is in ntt_ranges.h. */
NTT_INLINE void w32_fwd_bfly(__m512i *X, __m512i *Y, __m512i W, __m512i WP, const int type,
                             const int y2q, __m512i c, __m512i q, __m512i q2)
{
    __m512i x = *X;
    if (type == FWD_REDUCE)
        x = _mm512_min_epu32(x, _mm512_sub_epi32(x, c));
    if (type == FWD_OFFSET)
        x = _mm512_add_epi32(x, c);
    const __m512i T = w32_shoup(W, WP, *Y, q);
    *Y = y2q ? _mm512_add_epi32(x, _mm512_sub_epi32(q2, T)) : _mm512_sub_epi32(x, T);
    *X = _mm512_add_epi32(x, T);
}

/* The last forward butterfly, from X in [0, top q) and any Y to canonical words. X and T are
   brought into [0, q) first, which leaves one correction for each output. */
NTT_INLINE void w32_fwd_bfly_last(__m512i *X, __m512i *Y, __m512i W, __m512i WP, const int far,
                                  __m512i mu, __m512i q, __m512i q2)
{
    __m512i x = *X;
    if (far)
        x = _mm512_sub_epi32(x, _mm512_mullo_epi32(w32_shoup_q(mu, x), q));
    else
        x = _mm512_min_epu32(x, _mm512_sub_epi32(x, q2));
    x = _mm512_min_epu32(x, _mm512_sub_epi32(x, q));
    __m512i T = w32_shoup(W, WP, *Y, q);
    T = _mm512_min_epu32(T, _mm512_sub_epi32(T, q));
    const __m512i s = _mm512_add_epi32(x, T), d = _mm512_sub_epi32(x, T);
    *X = _mm512_min_epu32(s, _mm512_sub_epi32(s, q));
    *Y = _mm512_min_epu32(d, _mm512_add_epi32(d, q));
}

/* X + Y, brought down by pq if `reduce`; W (X - Y + kq) in [0, 2q). */
NTT_INLINE void w32_inv_bfly(__m512i *X, __m512i *Y, __m512i W, __m512i WP, const int reduce,
                             __m512i kq, __m512i pq, __m512i q)
{
    const __m512i D = _mm512_sub_epi32(_mm512_add_epi32(*X, kq), *Y);
    const __m512i S = _mm512_add_epi32(*X, *Y);
    *X = reduce ? _mm512_min_epu32(S, _mm512_sub_epi32(S, pq)) : S;
    *Y = w32_shoup(W, WP, D, q);
}

/* The last GS butterfly of the transform, with 1/n folded into its twiddles:
   X' = (X + Y) * inv_n and Y' = (X - Y + kq) * (inv_n * w), both by Shoup and
   both finishing in [0, q). X + Y is multiplied, so it is not reduced. */
NTT_INLINE void w32_inv_bfly_final(__m512i *X, __m512i *Y, __m512i inv_n, __m512i inv_n_p,
                                   __m512i inv_n_w, __m512i inv_n_w_p, __m512i kq, __m512i q)
{
    const __m512i D = _mm512_sub_epi32(_mm512_add_epi32(*X, kq), *Y);
    const __m512i S = _mm512_add_epi32(*X, *Y);
    const __m512i x = w32_shoup(inv_n, inv_n_p, S, q);
    const __m512i y = w32_shoup(inv_n_w, inv_n_w_p, D, q);
    *X = _mm512_min_epu32(x, _mm512_sub_epi32(x, q));
    *Y = _mm512_min_epu32(y, _mm512_sub_epi32(y, q));
}

static inline void w32_pair_in(const W32Perm *pm, __m512i A, __m512i B, __m512i *VA, __m512i *VB)
{
    *VA = _mm512_permutex2var_epi32(A, pm->ia, B);
    *VB = _mm512_permutex2var_epi32(A, pm->ib, B);
}

static inline void w32_pair_out(const W32Perm *pm, __m512i VA, __m512i VB, __m512i *A, __m512i *B)
{
    *A = _mm512_permutex2var_epi32(VA, pm->oa, VB);
    *B = _mm512_permutex2var_epi32(VA, pm->ob, VB);
}

/* --- the tables ------------------------------------------------------- */

/* Level l has stage distance t = n / 2^(l+1) elements. The tail levels hold
   one vector of 16 per-lane twiddles per 32-element block; every other level
   holds one scalar per butterfly group, broadcast on load. Lane j of block b
   at distance t belongs to group 16b/t + j/t, which is what makes the tail's
   table a plain gather. `src` is the bit-reversed power table for the forward
   direction and the stage-major flattening for the inverse -- the same two
   orderings the 64-bit side builds. */
static void w32_precompute(uint64_t n, uint32_t q, const uint64_t *src, int inverse, void ***out_ws,
                           void ***out_wp)
{
    int logn = 0;
    while ((1ULL << logn) < n)
        logn++;
    void **ws = (void **)safe_malloc((size_t)logn * sizeof(void *));
    void **wp = (void **)safe_malloc((size_t)logn * sizeof(void *));
    const size_t nv = n / W32_BLOCK;

    for (int l = 0; l < logn; l++)
    {
        const int is_tail = inverse ? (l < W32_TAIL_LEVELS) : (l >= logn - W32_TAIL_LEVELS);
        const size_t t = inverse ? ((size_t)1 << l) : (n >> (l + 1));
        const size_t ngroups = n / (2 * t);
        size_t base = 1;
        if (inverse)
        {
            for (int k = 0; k < l; k++)
                base += n >> (k + 1);
        }
        else
        {
            base = (size_t)1 << l;
        }

        if (is_tail)
        {
            __m512i *tsl = (__m512i *)_mm_malloc(nv * sizeof(__m512i), 64);
            __m512i *tpl = (__m512i *)_mm_malloc(nv * sizeof(__m512i), 64);
            for (size_t b = 0; b < nv; b++)
            {
                uint32_t lw[16], lp[16];
                for (int j = 0; j < 16; j++)
                {
                    const size_t g = (16 * b) / t + (size_t)j / t;
                    const uint32_t w = (uint32_t)src[base + g];
                    lw[j] = w;
                    lp[j] = shoup32(w, q);
                }
                tsl[b] = _mm512_loadu_si512(lw);
                tpl[b] = _mm512_loadu_si512(lp);
            }
            ws[l] = tsl;
            wp[l] = tpl;
        }
        else
        {
            uint32_t *bsl = (uint32_t *)_mm_malloc(ngroups * sizeof(uint32_t), 64);
            uint32_t *bpl = (uint32_t *)_mm_malloc(ngroups * sizeof(uint32_t), 64);
            for (size_t i = 0; i < ngroups; i++)
            {
                const uint32_t w = (uint32_t)src[base + i];
                bsl[i] = w;
                bpl[i] = shoup32(w, q);
            }
            ws[l] = bsl;
            wp[l] = bpl;
        }
    }
    *out_ws = ws;
    *out_wp = wp;
}

static uint64_t w32_reverse_bits(uint64_t x, int bits)
{
    uint64_t res = 0;
    for (int i = 0; i < bits; i++)
    {
        res = (res << 1) | (x & 1);
        x >>= 1;
    }
    return res;
}

static void w32_bitrev_powers(uint64_t *out, Modulus mod, uint64_t root, uint64_t n, int logn)
{
    out[0] = 1;
    uint64_t idx = 0, prev = 0;
    for (uint64_t i = 1; i < n; i++)
    {
        idx = w32_reverse_bits(i, logn);
        out[idx] = mul_modq(out[prev], root, mod);
        prev = idx;
    }
}

bool ntt_w32_applies(uint64_t n, uint64_t q)
{
    return mod_word(q) == MOD_WORD_32 && n >= NTT_W32_MIN_LEN;
}

void ntt_w32_precompute(NTT_Plan plan)
{
    const uint64_t n = plan->n;
    const uint32_t q = (uint32_t)plan->mod->q;
    int logn = 0;
    while ((1ULL << logn) < n)
        logn++;

    pthread_once(&w32_perm_once, w32_build_perms);

    uint64_t *rou = (uint64_t *)safe_malloc(n * sizeof(uint64_t));
    uint64_t *tmp = (uint64_t *)safe_malloc(n * sizeof(uint64_t));

    w32_bitrev_powers(rou, plan->mod, plan->root_of_unity, n, logn);
    w32_precompute(n, q, rou, 0, &plan->ws_fwd32, &plan->w_precon_fwd32);

    w32_bitrev_powers(rou, plan->mod, plan->inv_root_of_unity, n, logn);
    tmp[0] = 1;
    {
        size_t idx = 1;
        for (uint64_t m = n >> 1; m > 0; m >>= 1)
            for (uint64_t i = 0; i < m; i++)
                tmp[idx++] = rou[m + i];
    }
    w32_precompute(n, q, tmp, 1, &plan->ws_inv32, &plan->w_precon_inv32);

    /* 1/n and (1/n) * w for the folded final butterfly. The last GS stage is
       the single group at inverse level logn-1, so its twiddle is there
       whether or not the depth-first recursion fired. */
    const uint64_t inv_n = inverse_mod(n, plan->mod->q);
    plan->inv_n32 = (uint32_t)inv_n;
    plan->inv_n32p = shoup32(plan->inv_n32, q);
    const uint32_t topw = ((const uint32_t *)plan->ws_inv32[logn - 1])[0];
    plan->inv_nw32 = (uint32_t)(((uint64_t)plan->inv_n32 * topw) % q);
    plan->inv_nw32p = shoup32(plan->inv_nw32, q);

    free(rou);
    free(tmp);
}

void ntt_w32_free(NTT_Plan plan)
{
    if (plan->ws_fwd32 == NULL)
        return;
    int logn = 0;
    while ((1ULL << logn) < plan->n)
        logn++;
    for (int l = 0; l < logn; l++)
    {
        _mm_free(plan->ws_fwd32[l]);
        _mm_free(plan->w_precon_fwd32[l]);
        _mm_free(plan->ws_inv32[l]);
        _mm_free(plan->w_precon_inv32[l]);
    }
    free(plan->ws_fwd32);
    free(plan->w_precon_fwd32);
    free(plan->ws_inv32);
    free(plan->w_precon_inv32);
}

/* --- forward: CT_NR ---------------------------------------------------- */

/* A broadcast stage: m groups of 2t vectors, one scalar twiddle each. */
static void w32_fwd_level(__m512i *x, NTT_Plan plan, size_t level, size_t first, size_t m, size_t t)
{
    const FwdRanges32 *r = &plan_ranges(plan)->fwd32;
    const uint32_t *w = (const uint32_t *)plan->ws_fwd32[level] + first;
    const uint32_t *wp = (const uint32_t *)plan->w_precon_fwd32[level] + first;
    const __m512i q = _mm512_set1_epi32((int)plan->mod->q);
    const __m512i q2 = _mm512_add_epi32(q, q), c = _mm512_set1_epi32((int)r->c[level]);
    if (r->type[level] == FWD_REDUCE)
        w32_fwd_level_of(x, w, wp, m, t, FWD_REDUCE, 1, c, q, q2);
    else if (r->type[level] == FWD_OFFSET)
        w32_fwd_level_of(x, w, wp, m, t, FWD_OFFSET, 0, c, q, q2);
    else if (r->y2q[level])
        w32_fwd_level_of(x, w, wp, m, t, FWD_PLAIN, 1, c, q, q2);
    else
        w32_fwd_level_of(x, w, wp, m, t, FWD_PLAIN, 0, c, q, q2);
}

/* The four in-register stages of a leaf. */
static void w32_fwd_tails(__m512i *x, NTT_Plan plan, size_t level, size_t first, size_t blocks);
static void w32_inv_tails(__m512i *x, NTT_Plan plan, size_t first, size_t blocks);

static void ntt_w32_ct_nr(__m512i *x, NTT_Plan plan, uint64_t sub_n, size_t level, size_t offset)
{
    if (sub_n > NTT_LEAF_ELEMENTS_W32)
    {
        const size_t t = sub_n >> 5; // in vectors of 16
        w32_fwd_level(x, plan, level, offset, 1, t);
        ntt_w32_ct_nr(x, plan, sub_n / 2, level + 1, 2 * offset);
        ntt_w32_ct_nr(x + t, plan, sub_n / 2, level + 1, 2 * offset + 1);
        return;
    }
    const size_t blocks = sub_n / W32_BLOCK;
    for (size_t m = 1; m <= blocks; m *= 2, level++)
        w32_fwd_level(x, plan, level, offset * m, m, blocks / m);
    w32_fwd_tails(x, plan, level, offset * blocks, blocks);
}

/* --- inverse: GS_RN ---------------------------------------------------- */

static void w32_inv_level(__m512i *x, NTT_Plan plan, size_t level, size_t first, size_t m, size_t t)
{
    const InvRanges *r = &plan_ranges(plan)->inv32;
    const uint32_t *w = (const uint32_t *)plan->ws_inv32[level] + first;
    const uint32_t *wp = (const uint32_t *)plan->w_precon_inv32[level] + first;
    const size_t a = r->a[level], b = r->b[level];
    const __m512i q = _mm512_set1_epi32((int)plan->mod->q);
    const __m512i kq = _mm512_set1_epi32((int)r->kq[level]), pq = _mm512_set1_epi32((int)r->pq);
    for (size_t i = 0; i < m; i++, x += 2 * t)
    {
        const __m512i W = _mm512_set1_epi32((int)w[i]), WP = _mm512_set1_epi32((int)wp[i]);
        size_t j = 0;
        for (; j < a; j++)
            w32_inv_bfly(&x[j], &x[j + t], W, WP, 0, kq, pq, q);
        for (; j < b; j++)
            w32_inv_bfly(&x[j], &x[j + t], W, WP, 1, kq, pq, q);
        for (; j < t; j++)
            w32_inv_bfly(&x[j], &x[j + t], W, WP, 0, kq, pq, q);
    }
}

static void w32_inv_last(__m512i *x, NTT_Plan plan, size_t level, size_t t)
{
    const __m512i q = _mm512_set1_epi32((int)plan->mod->q);
    const __m512i kq = _mm512_set1_epi32((int)plan_ranges(plan)->inv32.kq[level]);
    const __m512i N = _mm512_set1_epi32((int)plan->inv_n32);
    const __m512i Np = _mm512_set1_epi32((int)plan->inv_n32p);
    const __m512i NW = _mm512_set1_epi32((int)plan->inv_nw32);
    const __m512i NWp = _mm512_set1_epi32((int)plan->inv_nw32p);
    for (size_t j = 0; j < t; j++)
        w32_inv_bfly_final(&x[j], &x[j + t], N, Np, NW, NWp, kq, q);
}

/* `level` is this block's last stage; `top`: the block is the whole transform. */
static void ntt_w32_gs_rn(__m512i *x, NTT_Plan plan, uint64_t sub_n, size_t level, size_t offset,
                          bool top)
{
    if (sub_n > NTT_LEAF_ELEMENTS_W32)
    {
        const size_t t = sub_n >> 5;
        ntt_w32_gs_rn(x, plan, sub_n / 2, level - 1, 2 * offset, false);
        ntt_w32_gs_rn(x + t, plan, sub_n / 2, level - 1, 2 * offset + 1, false);
        if (top)
            w32_inv_last(x, plan, level, t);
        else
            w32_inv_level(x, plan, level, offset, 1, t);
        return;
    }
    const size_t blocks = sub_n / W32_BLOCK;
    size_t l = W32_TAIL_LEVELS;
    w32_inv_tails(x, plan, offset * blocks, blocks);
    for (size_t m = blocks, t = 1; m > 0; m /= 2, t *= 2, l++)
    {
        if (m == 1 && top)
            w32_inv_last(x, plan, l, t);
        else
            w32_inv_level(x, plan, l, offset * m, m, t);
    }
}

#else // !VFHE_HAVE_AVX512IFMA

// This engine has no vectorized transform of either width, so every narrow row
// goes through the widening path above.
bool ntt_w32_applies(uint64_t n, uint64_t q)
{
    (void)n;
    (void)q;
    return false;
}

void ntt_forward_w32(uint32_t *out, uint32_t *in, NTT_Plan plan)
{
    ntt_w32_via_wide(out, in, plan, false);
}

void ntt_reverse_w32(uint32_t *out, uint32_t *in, NTT_Plan plan)
{
    ntt_w32_via_wide(out, in, plan, true);
}

#endif // VFHE_HAVE_AVX512IFMA

#if VFHE_HAVE_AVX512IFMA

/* w32_shoup for a twiddle that each pair of neighbouring lanes shares: P is then the same in both
   halves of a 64-bit lane, and the odd products need no shift of it. */
NTT_INLINE __m512i w32_shoup_pair(__m512i W, __m512i P, __m512i Y, __m512i q)
{
    const __m512i pe = _mm512_mul_epu32(P, Y);
    const __m512i po = _mm512_mul_epu32(P, _mm512_srli_epi64(Y, 32));
    const __m512i Q = W32_JOIN(pe, po);
    return _mm512_sub_epi32(_mm512_mullo_epi32(W, Y), _mm512_mullo_epi32(Q, q));
}

/* w32_fwd_bfly and w32_inv_bfly with that product. */
NTT_INLINE void w32_fwd_pair(__m512i *X, __m512i *Y, __m512i W, __m512i P, const int reduce,
                             const int y2q, __m512i c, __m512i q, __m512i d)
{
    const __m512i x = reduce ? _mm512_min_epu32(*X, _mm512_sub_epi32(*X, c)) : *X;
    const __m512i T = w32_shoup_pair(W, P, *Y, q);
    *Y = y2q ? _mm512_add_epi32(x, _mm512_sub_epi32(d, T)) : _mm512_sub_epi32(x, T);
    *X = _mm512_add_epi32(x, T);
}
NTT_INLINE void w32_inv_pair(__m512i *X, __m512i *Y, __m512i W, __m512i P, const int reduce,
                             __m512i kq, __m512i pq, __m512i q)
{
    const __m512i D = _mm512_sub_epi32(_mm512_add_epi32(*X, kq), *Y);
    const __m512i S = _mm512_add_epi32(*X, *Y);
    *X = reduce ? _mm512_min_epu32(S, _mm512_sub_epi32(S, pq)) : S;
    *Y = w32_shoup_pair(W, P, D, q);
}

/* Stages t = 8, 4, 2, 1 of nb blocks. r8, r4, r2: whether X is reduced first, by c. y2q: whether
   d - T is added rather than T subtracted; d is 2q, or 0 in a stage that lives on the offset.
   far: the last stage's X can be above 4q. tw: the twiddles' group of these blocks, the first being
   number b0 in it (nb > 1: b0 + nb <= T32_BLOCKS). */
NTT_INLINE void w32_fwd_blocks(__m512i *x, const __m512i *tw, const int b0, const int nb,
                               const int r8, const int r4, const int r2, const int y2q,
                               const int far, const __m512i *c, const __m512i *d, __m512i mu,
                               __m512i q, __m512i q2, __m512i lo, __m512i hi)
{
    __m512i X[4], Y[4], W, P;
    EACH_BLOCK
    {
        X[b] = x[2 * b];
        Y[b] = x[2 * b + 1];
        swap_half(&X[b], &Y[b]);
        t32_t8(tw, b0 + b, &W, &P);
        w32_fwd_pair(&X[b], &Y[b], W, P, r8, y2q, c[0], q, d[0]);
    }
    EACH_BLOCK
    {
        swap_quarter(&X[b], &Y[b]);
        t32_t4(tw, b0 + b, &W, &P);
        w32_fwd_pair(&X[b], &Y[b], W, P, r4, y2q, c[1], q, d[1]);
    }
    EACH_BLOCK
    {
        swap_qword(&X[b], &Y[b]);
        t32_t2(tw, b0 + b, &W, &P);
        w32_fwd_pair(&X[b], &Y[b], W, P, r2, y2q, c[2], q, d[2]);
    }
    EACH_BLOCK
    {
        swap_dword(&X[b], &Y[b]);
        t32_t1(tw, b0 + b, &W, &P);
        w32_fwd_bfly_last(&X[b], &Y[b], W, P, far, mu, q, q2);
        x[2 * b] = _mm512_permutex2var_epi32(X[b], lo, Y[b]);
        x[2 * b + 1] = _mm512_permutex2var_epi32(X[b], hi, Y[b]);
    }
}

static void w32_fwd_tails(__m512i *x, NTT_Plan plan, size_t level, size_t first, size_t blocks)
{
    const FwdRanges32 *r = &plan_ranges(plan)->fwd32;
    const __m512i *tw = t32_group((const __m512i *)plan->ws_fwd32[level], first);
    const __m512i q = _mm512_set1_epi32((int)plan->mod->q), q2 = _mm512_add_epi32(q, q);
    const __m512i mu = _mm512_set1_epi32((int)plan_ranges(plan)->mu32);
    __m512i c[3], d[3];
    int pattern = 0, y2q = 0;
    for (size_t s = 0; s < 3; s++)
    {
        c[s] = _mm512_set1_epi32((int)r->c[level + s]);
        d[s] = r->y2q[level + s] ? q2 : _mm512_setzero_si512();
        pattern = 2 * pattern + (r->type[level + s] == FWD_REDUCE);
        y2q |= r->y2q[level + s];
    }
    if (!y2q)
        pattern = 8;
    else if (r->top <= 4)
        pattern = 9;
    const __m512i lo = _mm512_set_epi32(23, 7, 22, 6, 21, 5, 20, 4, 19, 3, 18, 2, 17, 1, 16, 0);
    const __m512i hi =
        _mm512_set_epi32(31, 15, 30, 14, 29, 13, 28, 12, 27, 11, 26, 10, 25, 9, 24, 8);
    size_t i = 0;
#define TAIL(k, r8, r4, r2, y, far)                                                                \
    case k:                                                                                        \
        for (; i + NTT_TAIL_BLOCKS <= blocks; i += NTT_TAIL_BLOCKS)                                \
            w32_fwd_blocks(x + 2 * i, t32_group(tw, i), NTT_TAIL_BLOCKS == 4 ? 0 : (int)(i % 4),   \
                           NTT_TAIL_BLOCKS, r8, r4, r2, y, far, c, d, mu, q, q2, lo, hi);          \
        for (; i < blocks; i++)                                                                    \
            w32_fwd_blocks(x + 2 * i, t32_group(tw, i), (int)(i % T32_BLOCKS), 1, r8, r4, r2, y,   \
                           far, c, d, mu, q, q2, lo, hi);                                          \
        break;
    switch (pattern)
    {
        TAIL(0, 0, 0, 0, 1, 1)
        TAIL(1, 0, 0, 1, 1, 1)
        TAIL(2, 0, 1, 0, 1, 1)
        TAIL(3, 0, 1, 1, 1, 1)
        TAIL(4, 1, 0, 0, 1, 1)
        TAIL(5, 1, 0, 1, 1, 1)
        TAIL(6, 1, 1, 0, 1, 1)
        TAIL(7, 1, 1, 1, 1, 1)
        TAIL(8, 0, 0, 0, 0, 1) /* up to 26 bits */
        TAIL(9, 1, 1, 1, 1, 0) /* 30 bits */
    }
#undef TAIL
}

/* Stages t = 1, 2, 4, 8. r2, r4, r8: whether X + Y is brought down. */
NTT_INLINE void w32_inv_blocks(__m512i *x, const __m512i *tw, const int b0, const int nb,
                               const int r2, const int r4, const int r8, const __m512i *kq,
                               __m512i pq, __m512i q, __m512i even, __m512i odd)
{
    __m512i X[4], Y[4], W, P;
    EACH_BLOCK
    {
        X[b] = _mm512_permutex2var_epi32(x[2 * b], even, x[2 * b + 1]);
        Y[b] = _mm512_permutex2var_epi32(x[2 * b], odd, x[2 * b + 1]);
        t32_t1(tw, b0 + b, &W, &P);
        w32_inv_bfly(&X[b], &Y[b], W, P, 0, kq[0], pq, q);
    }
    EACH_BLOCK
    {
        swap_dword(&X[b], &Y[b]);
        t32_t2(tw, b0 + b, &W, &P);
        w32_inv_pair(&X[b], &Y[b], W, P, r2, kq[1], pq, q);
    }
    EACH_BLOCK
    {
        swap_qword(&X[b], &Y[b]);
        t32_t4(tw, b0 + b, &W, &P);
        w32_inv_pair(&X[b], &Y[b], W, P, r4, kq[2], pq, q);
    }
    EACH_BLOCK
    {
        swap_quarter(&X[b], &Y[b]);
        t32_t8(tw, b0 + b, &W, &P);
        w32_inv_pair(&X[b], &Y[b], W, P, r8, kq[3], pq, q);
        swap_half(&X[b], &Y[b]);
        x[2 * b] = X[b];
        x[2 * b + 1] = Y[b];
    }
}

static void w32_inv_tails(__m512i *x, NTT_Plan plan, size_t first, size_t blocks)
{
    const InvRanges *r = &plan_ranges(plan)->inv32;
    const __m512i *tw = t32_group((const __m512i *)plan->ws_inv32[0], first);
    __m512i kq[4];
    for (int s = 0; s < 4; s++)
        kq[s] = _mm512_set1_epi32((int)r->kq[s]);
    const __m512i q = _mm512_set1_epi32((int)plan->mod->q), pq = _mm512_set1_epi32((int)r->pq);
    const __m512i even =
        _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i odd = _mm512_set_epi32(31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1);
    size_t i = 0;
#define TAIL(r2, r4, r8)                                                                           \
    {                                                                                              \
        for (; i + NTT_TAIL_BLOCKS <= blocks; i += NTT_TAIL_BLOCKS)                                \
            w32_inv_blocks(x + 2 * i, t32_group(tw, i), NTT_TAIL_BLOCKS == 4 ? 0 : (int)(i % 4),   \
                           NTT_TAIL_BLOCKS, r2, r4, r8, kq, pq, q, even, odd);                     \
        for (; i < blocks; i++)                                                                    \
            w32_inv_blocks(x + 2 * i, t32_group(tw, i), (int)(i % T32_BLOCKS), 1, r2, r4, r8, kq,  \
                           pq, q, even, odd);                                                      \
    }
    /* The bounds grow 2, 4, 8, 16 from canonical inputs, and stay at the limit once there. */
    if (r->b[1])
        TAIL(1, 1, 1)
    else if (r->b[2])
        TAIL(0, 1, 1)
    else if (r->b[3])
        TAIL(0, 0, 1)
    else
        TAIL(0, 0, 0)
#undef TAIL
}
#endif

#if defined(NTT_OWN_FWD32_LEVEL) && VFHE_HAVE_AVX512IFMA
/* The odd lanes of *p, in both halves of each pair. In assembly because the compiler, having loaded
 *p already, would shuffle the register instead, which is the uop this is here to save. */
NTT_INLINE __m512i w32_load_odd(const __m512i *p)
{
    __m512i r;
    __asm__("vmovshdup %1, %0" : "=v"(r) : "m"(*p));
    return r;
}

NTT_INLINE void w32_fwd_level_of(__m512i *x, const uint32_t *w, const uint32_t *wp, size_t m,
                                 size_t t, const int type, const int y2q, __m512i c, __m512i q,
                                 __m512i q2)
{
    for (size_t i = 0; i < m; i++, x += 2 * t)
    {
        const __m512i W = _mm512_set1_epi32((int)w[i]), WP = _mm512_set1_epi32((int)wp[i]);
        for (size_t j = 0; j < t; j++)
        {
            const __m512i Y = x[j + t];
            __m512i X = x[j];
            if (type == FWD_REDUCE)
                X = _mm512_min_epu32(X, _mm512_sub_epi32(X, c));
            if (type == FWD_OFFSET)
                X = _mm512_add_epi32(X, c);
            const __m512i pe = _mm512_mul_epu32(WP, Y);
            const __m512i po = _mm512_mul_epu32(WP, w32_load_odd(&x[j + t]));
            const __m512i Q = W32_JOIN(pe, po);
            const __m512i T = _mm512_sub_epi32(_mm512_mullo_epi32(W, Y), _mm512_mullo_epi32(Q, q));
            x[j + t] = y2q ? _mm512_add_epi32(X, _mm512_sub_epi32(q2, T)) : _mm512_sub_epi32(X, T);
            x[j] = _mm512_add_epi32(X, T);
        }
    }
}
#endif

#if VFHE_HAVE_AVX512IFMA
/* From `in` to another `out` without copying first: the first pass reads s and writes x. Functions
 * named
 * *_from are the passes above with the row's loads from s. `in` and `out` may be the same row (then
 * the in-place passes run) or must not overlap. */

NTT_INLINE void w32_fwd_level_of_from(__m512i *x, const __m512i *s, const uint32_t *w,
                                      const uint32_t *wp, size_t m, size_t t, const int type,
                                      const int y2q, __m512i c, __m512i q, __m512i q2)
{
    for (size_t i = 0; i < m; i++, x += 2 * t, s += 2 * t)
    {
        const __m512i W = _mm512_set1_epi32((int)w[i]), WP = _mm512_set1_epi32((int)wp[i]);
        for (size_t j = 0; j < t; j++)
        {
            NTT_PREFETCH_ROW(&s[j]), NTT_PREFETCH_ROW(&s[j + t]);
            const __m512i Y = s[j + t];
            __m512i X = s[j];
            if (type == FWD_REDUCE)
                X = _mm512_min_epu32(X, _mm512_sub_epi32(X, c));
            if (type == FWD_OFFSET)
                X = _mm512_add_epi32(X, c);
            const __m512i pe = _mm512_mul_epu32(WP, Y);
            const __m512i po = _mm512_mul_epu32(WP, w32_load_odd(&s[j + t]));
            const __m512i Q = W32_JOIN(pe, po);
            const __m512i T = _mm512_sub_epi32(_mm512_mullo_epi32(W, Y), _mm512_mullo_epi32(Q, q));
            x[j + t] = y2q ? _mm512_add_epi32(X, _mm512_sub_epi32(q2, T)) : _mm512_sub_epi32(X, T);
            x[j] = _mm512_add_epi32(X, T);
        }
    }
}

/* Stage 0, whose inputs are canonical: it has the offset, or adds 2q, and never subtracts first. */
static void w32_fwd_stage0_from(__m512i *x, const __m512i *s, NTT_Plan plan)
{
    const FwdRanges32 *r = &plan_ranges(plan)->fwd32;
    const uint32_t *w = (const uint32_t *)plan->ws_fwd32[0],
                   *wp = (const uint32_t *)plan->w_precon_fwd32[0];
    const __m512i q = _mm512_set1_epi32((int)plan->mod->q);
    const __m512i q2 = _mm512_add_epi32(q, q), c = _mm512_set1_epi32((int)r->c[0]);
    if (r->type[0] == FWD_OFFSET)
        w32_fwd_level_of_from(x, s, w, wp, 1, plan->n / W32_BLOCK, FWD_OFFSET, 0, c, q, q2);
    else
        w32_fwd_level_of_from(x, s, w, wp, 1, plan->n / W32_BLOCK, FWD_PLAIN, 1, c, q, q2);
}

static void w32_fwd_from(__m512i *x, const __m512i *s, NTT_Plan plan)
{
    const size_t blocks = plan->n / W32_BLOCK;
    size_t level = 1;
    w32_fwd_stage0_from(x, s, plan);
    if (plan->n > NTT_LEAF_ELEMENTS_W32)
    {
        ntt_w32_ct_nr(x, plan, plan->n / 2, 1, 0);
        ntt_w32_ct_nr(x + blocks, plan, plan->n / 2, 1, 1);
        return;
    }
    for (size_t m = 2; m <= blocks; m *= 2, level++)
        w32_fwd_level(x, plan, level, 0, m, blocks / m);
    w32_fwd_tails(x, plan, level, 0, blocks);
}

NTT_INLINE void w32_inv_blocks_from(__m512i *x, const __m512i *s, const __m512i *tw, const int b0,
                                    const int nb, const int r2, const int r4, const int r8,
                                    const __m512i *kq, __m512i pq, __m512i q, __m512i even,
                                    __m512i odd)
{
    __m512i X[4], Y[4], W, P;
    EACH_BLOCK
    {
        NTT_PREFETCH_ROW(&s[2 * b]), NTT_PREFETCH_ROW(&s[2 * b + 1]);
        X[b] = _mm512_permutex2var_epi32(s[2 * b], even, s[2 * b + 1]);
        Y[b] = _mm512_permutex2var_epi32(s[2 * b], odd, s[2 * b + 1]);
        t32_t1(tw, b0 + b, &W, &P);
        w32_inv_bfly(&X[b], &Y[b], W, P, 0, kq[0], pq, q);
    }
    EACH_BLOCK
    {
        swap_dword(&X[b], &Y[b]);
        t32_t2(tw, b0 + b, &W, &P);
        w32_inv_pair(&X[b], &Y[b], W, P, r2, kq[1], pq, q);
    }
    EACH_BLOCK
    {
        swap_qword(&X[b], &Y[b]);
        t32_t4(tw, b0 + b, &W, &P);
        w32_inv_pair(&X[b], &Y[b], W, P, r4, kq[2], pq, q);
    }
    EACH_BLOCK
    {
        swap_quarter(&X[b], &Y[b]);
        t32_t8(tw, b0 + b, &W, &P);
        w32_inv_pair(&X[b], &Y[b], W, P, r8, kq[3], pq, q);
        swap_half(&X[b], &Y[b]);
        x[2 * b] = X[b];
        x[2 * b + 1] = Y[b];
    }
}

static void w32_inv_tails_from(__m512i *x, const __m512i *s, NTT_Plan plan, size_t first,
                               size_t blocks)
{
    const InvRanges *r = &plan_ranges(plan)->inv32;
    const __m512i *tw = t32_group((const __m512i *)plan->ws_inv32[0], first);
    __m512i kq[4];
    for (int l = 0; l < 4; l++)
        kq[l] = _mm512_set1_epi32((int)r->kq[l]);
    const __m512i q = _mm512_set1_epi32((int)plan->mod->q), pq = _mm512_set1_epi32((int)r->pq);
    const __m512i even =
        _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i odd = _mm512_set_epi32(31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1);
    size_t i = 0;
#define TAIL(r2, r4, r8)                                                                           \
    {                                                                                              \
        for (; i + NTT_TAIL_BLOCKS <= blocks; i += NTT_TAIL_BLOCKS)                                \
            w32_inv_blocks_from(x + 2 * i, s + 2 * i, t32_group(tw, i),                            \
                                NTT_TAIL_BLOCKS == 4 ? 0 : (int)(i % 4), NTT_TAIL_BLOCKS, r2, r4,  \
                                r8, kq, pq, q, even, odd);                                         \
        for (; i < blocks; i++)                                                                    \
            w32_inv_blocks_from(x + 2 * i, s + 2 * i, t32_group(tw, i), (int)(i % T32_BLOCKS), 1,  \
                                r2, r4, r8, kq, pq, q, even, odd);                                 \
    }
    /* The bounds grow 2, 4, 8, 16 from canonical inputs, and stay at the limit once there. */
    if (r->b[1])
        TAIL(1, 1, 1)
    else if (r->b[2])
        TAIL(0, 1, 1)
    else if (r->b[3])
        TAIL(0, 0, 1)
    else
        TAIL(0, 0, 0)
#undef TAIL
}

/* ntt_w32_gs_rn, whose tails read s. */
static void w32_inv_from(__m512i *x, const __m512i *s, NTT_Plan plan, uint64_t sub_n, size_t level,
                         size_t offset, bool top)
{
    if (sub_n > NTT_LEAF_ELEMENTS_W32)
    {
        const size_t t = sub_n >> 5;
        w32_inv_from(x, s, plan, sub_n / 2, level - 1, 2 * offset, false);
        w32_inv_from(x + t, s + t, plan, sub_n / 2, level - 1, 2 * offset + 1, false);
        if (top)
            w32_inv_last(x, plan, level, t);
        else
            w32_inv_level(x, plan, level, offset, 1, t);
        return;
    }
    const size_t blocks = sub_n / W32_BLOCK;
    size_t l = W32_TAIL_LEVELS;
    w32_inv_tails_from(x, s, plan, offset * blocks, blocks);
    for (size_t m = blocks, t = 1; m > 0; m /= 2, t *= 2, l++)
    {
        if (m == 1 && top)
            w32_inv_last(x, plan, l, t);
        else
            w32_inv_level(x, plan, l, offset * m, m, t);
    }
}

void ntt_forward_w32(uint32_t *out, uint32_t *in, NTT_Plan plan)
{
    if (plan->ws_fwd32 == NULL)
        ntt_w32_via_wide(out, in, plan, false);
    else if (out == in && !NTT_ROW_FIRST_PASS)
        ntt_w32_ct_nr((__m512i *)out, plan, plan->n, 0, 0);
    else
        w32_fwd_from((__m512i *)out, (const __m512i *)in, plan);
}

void ntt_reverse_w32(uint32_t *out, uint32_t *in, NTT_Plan plan)
{
    const size_t stages = (size_t)__builtin_ctzll(plan->n);
    if (plan->ws_inv32 == NULL)
        ntt_w32_via_wide(out, in, plan, true);
    else if (out == in && !NTT_ROW_FIRST_PASS)
        ntt_w32_gs_rn((__m512i *)out, plan, plan->n, stages - 1, 0, true);
    else
        w32_inv_from((__m512i *)out, (const __m512i *)in, plan, plan->n, stages - 1, 0, true);
}
#endif
#if VFHE_HAVE_AVX512IFMA
/* As in ntt50.c: stage 0 on centered residues mod q_in, below q_in + q <= 2^32. Above q_in = q, X
 * is first brought below 2q. */
NTT_INLINE void w32_fwd_lift_stage(__m512i *x, const __m512i *s, size_t t, __m512i W, __m512i WP,
                                   const int offset, const int wide, __m512i c, __m512i q,
                                   __m512i q2, __m512i mu, __m512i half, __m512i neg)
{
    for (size_t j = 0; j < t; j++)
    {
        NTT_PREFETCH_ROW(&s[j]), NTT_PREFETCH_ROW(&s[j + t]);
        const __m512i Y =
            _mm512_mask_add_epi32(s[j + t], _mm512_cmpgt_epu32_mask(s[j + t], half), s[j + t], neg);
        __m512i X = _mm512_mask_add_epi32(s[j], _mm512_cmpgt_epu32_mask(s[j], half), s[j], neg);
        if (wide)
            X = e32_barrett(X, _mm512_srli_epi64(X, 32), mu, q);
        if (offset)
            X = _mm512_add_epi32(X, c);
        const __m512i T = e32_shoup(Y, _mm512_srli_epi64(Y, 32), W, WP, q);
        x[j + t] = offset ? _mm512_sub_epi32(X, T) : _mm512_add_epi32(X, _mm512_sub_epi32(q2, T));
        x[j] = _mm512_add_epi32(X, T);
    }
}

bool w32_fwd_lift_fits(uint64_t q_in, NTT_Plan plan)
{
    const FwdRanges32 *r = &plan_ranges(plan)->fwd32;
    const uint64_t q = plan->mod->q, m = (1ULL << 32) / q;
    const int stages = __builtin_ctzll(plan->n);
    uint64_t hi = 2;
    if (plan->ws_fwd32 == NULL || q_in + q > 1ULL << 32)
        return false;
    for (int s = 0; s < stages - 1; s++)
    {
        const uint64_t c = r->c[s] / q;
        if (r->type[s] == FWD_REDUCE)
        {
            if (2 * c < hi)
                return false;
            hi = c;
        }
        hi += (r->type[s] == FWD_OFFSET ? c : 0) + 2;
        if (hi > m)
            return false;
    }
    return r->top > 4 || hi <= 4;
}

void w32_fwd_lift(__m512i *x, const __m512i *s, uint64_t q_in, NTT_Plan plan)
{
    const FwdRanges32 *r = &plan_ranges(plan)->fwd32;
    const uint64_t n = plan->n, q = plan->mod->q;
    const size_t blocks = n / W32_BLOCK;
    const __m512i W = _mm512_set1_epi32((int)((const uint32_t *)plan->ws_fwd32[0])[0]);
    const __m512i WP = _mm512_set1_epi32((int)((const uint32_t *)plan->w_precon_fwd32[0])[0]);
    const __m512i qv = _mm512_set1_epi32((int)q), q2 = _mm512_add_epi32(qv, qv),
                  c = _mm512_set1_epi32((int)r->c[0]);
    const __m512i mu = _mm512_set1_epi32((int)plan_ranges(plan)->mu32),
                  half = _mm512_set1_epi32((int)(q_in >> 1));
    const __m512i neg = _mm512_set1_epi32((int)negate_modq(modq(q_in, plan->mod), q));
    const bool wide = q_in > q, offset = r->type[0] == FWD_OFFSET;
#define STAGE(o, w)                                                                                \
    if (offset == o && wide == w)                                                                  \
        w32_fwd_lift_stage(x, s, blocks, W, WP, o, w, c, qv, q2, mu, half, neg);
    STAGE(0, 0)
    STAGE(0, 1)
    STAGE(1, 0)
    STAGE(1, 1)
#undef STAGE
    if (n > NTT_LEAF_ELEMENTS_W32)
    {
        ntt_w32_ct_nr(x, plan, n / 2, 1, 0);
        ntt_w32_ct_nr(x + blocks, plan, n / 2, 1, 1);
        return;
    }
    size_t level = 1;
    for (size_t m = 2; m <= blocks; m *= 2, level++)
        w32_fwd_level(x, plan, level, 0, m, blocks / m);
    w32_fwd_tails(x, plan, level, 0, blocks);
}
#endif
#if VFHE_HAVE_AVX512IFMA
/* ntt_w32_ct_nr, with the products of each leaf after it. */
static void w32_fwd_then(__m512i *x, NTT_Plan plan, uint64_t sub_n, size_t level, size_t offset,
                         const LeafProducts *p)
{
    if (sub_n <= NTT_LEAF_ELEMENTS_W32)
    {
        ntt_w32_ct_nr(x, plan, sub_n, level, offset);
        leaf_products(p, offset * sub_n, sub_n);
        return;
    }
    const size_t t = sub_n >> 5;
    w32_fwd_level(x, plan, level, offset, 1, t);
    w32_fwd_then(x, plan, sub_n / 2, level + 1, 2 * offset, p);
    w32_fwd_then(x + t, plan, sub_n / 2, level + 1, 2 * offset + 1, p);
}

void w32_fwd_lift_products(__m512i *x, const __m512i *s, uint64_t q_in, NTT_Plan plan,
                           const LeafProducts *p)
{
    const FwdRanges32 *r = &plan_ranges(plan)->fwd32;
    const uint64_t n = plan->n, q = plan->mod->q;
    const size_t blocks = n / W32_BLOCK;
    const __m512i W = _mm512_set1_epi32((int)((const uint32_t *)plan->ws_fwd32[0])[0]);
    const __m512i WP = _mm512_set1_epi32((int)((const uint32_t *)plan->w_precon_fwd32[0])[0]);
    const __m512i qv = _mm512_set1_epi32((int)q), q2 = _mm512_add_epi32(qv, qv),
                  c = _mm512_set1_epi32((int)r->c[0]);
    const __m512i mu = _mm512_set1_epi32((int)plan_ranges(plan)->mu32),
                  half = _mm512_set1_epi32((int)(q_in >> 1));
    const __m512i neg = _mm512_set1_epi32((int)negate_modq(modq(q_in, plan->mod), q));
    const bool wide = q_in > q, offset = r->type[0] == FWD_OFFSET;
#define STAGE(o, w)                                                                                \
    if (offset == o && wide == w)                                                                  \
        w32_fwd_lift_stage(x, s, blocks, W, WP, o, w, c, qv, q2, mu, half, neg);
    STAGE(0, 0)
    STAGE(0, 1)
    STAGE(1, 0)
    STAGE(1, 1)
#undef STAGE
    if (n > NTT_LEAF_ELEMENTS_W32)
    {
        w32_fwd_then(x, plan, n / 2, 1, 0, p);
        w32_fwd_then(x + blocks, plan, n / 2, 1, 1, p);
        return;
    }
    size_t level = 1;
    for (size_t m = 2; m <= blocks; m *= 2, level++)
        w32_fwd_level(x, plan, level, 0, m, blocks / m);
    w32_fwd_tails(x, plan, level, 0, blocks);
    leaf_products(p, 0, plan->n);
}
#endif
