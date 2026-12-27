// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
#include "arith.h"
#include <arith_trace.h>
#include "alloc.h"
#include "memory_pool.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <parallel.h>
#include <crypto.h>
#include <blake3.h>

// Row width, the row accessors and the per-row operation macros.
#include "arith_internal.h"
#if VFHE_HAVE_AVX512IFMA
#include <immintrin.h>
#endif

// How the block product writes its destination.
typedef enum
{
    RNS_BLOCK_SET = 0,
    RNS_BLOCK_ADDTO,
    RNS_BLOCK_SUBTO
} RnsBlockAcc;

/* The row bodies, once per word. Everything below looks a row's word up once and
   then calls the matching instantiation (RNS_ROW_BODY), so no coefficient loop
   tests a width and no row is converted to reuse a body. */
#define RNS_W uint16_t
#define RNS_SW int16_t
#define RNS_SFX _w16
#define RNS_KERNEL_STEP 1
#define RNS_ADD mod_eltwise_add_w16
#define RNS_SUB mod_eltwise_sub_w16
#define RNS_MUL mod_eltwise_mul_w16
#define RNS_MULADDTO mod_eltwise_mul_addto_w16
#define RNS_NEGATE mod_eltwise_negate_w16
#include "rns_row_ops.inc"

#define RNS_W uint32_t
#define RNS_SW int32_t
#define RNS_SFX _w32
#define RNS_KERNEL_STEP 8
#define RNS_ADD mod_eltwise_add_w32
#define RNS_SUB mod_eltwise_sub_w32
#define RNS_MUL mod_eltwise_mul_w32
#define RNS_MULADDTO mod_eltwise_mul_addto_w32
#define RNS_NEGATE mod_eltwise_negate_w32
#include "rns_row_ops.inc"

#define RNS_W uint64_t
#define RNS_SW int64_t
#define RNS_SFX _w64
#define RNS_KERNEL_STEP 8
#define RNS_ADD mod_eltwise_add
#define RNS_SUB mod_eltwise_sub
#define RNS_MUL mod_eltwise_mul
#define RNS_MULADDTO mod_eltwise_mul_addto
#define RNS_NEGATE mod_eltwise_negate
#include "rns_row_ops.inc"

// Calls the instantiation of a body of rns_row_ops.inc for a row's word.
#define RNS_ROW_BODY(word, body, ...)                                                              \
    do                                                                                             \
    {                                                                                              \
        switch (word)                                                                              \
        {                                                                                          \
        case MOD_WORD_16:                                                                          \
            body##_w16(__VA_ARGS__);                                                               \
            break;                                                                                 \
        case MOD_WORD_32:                                                                          \
            body##_w32(__VA_ARGS__);                                                               \
            break;                                                                                 \
        default:                                                                                   \
            body##_w64(__VA_ARGS__);                                                               \
            break;                                                                                 \
        }                                                                                          \
    } while (0)

/* Reduces words of one row modulo the prime of another, `mod`: only a move to
   another modulus changes the word, so this and the stores of small values
   (convert_words, store_small_signed) are the only places in this file that do. */
static void reduce_words(void *out, ModWord out_word, const void *in, ModWord in_word, uint64_t n,
                         Modulus mod)
{
    if (out_word == MOD_WORD_16)
    {
        if (in_word == MOD_WORD_16)
            mod_eltwise_reduce_w16(out, in, n, mod);
        else if (in_word == MOD_WORD_32)
            mod_eltwise_reduce_w16_from_u32(out, in, n, mod);
        else
            mod_eltwise_reduce_w16_from_u64(out, in, n, mod);
    }
    else if (out_word == MOD_WORD_32)
    {
        // A 16-bit row's values are below the prime of any wider row.
        if (in_word == MOD_WORD_16)
            vec_widen_u32_from_u16(out, in, n);
        else if (in_word == MOD_WORD_32)
            mod_eltwise_reduce_w32(out, (void *)in, n, mod);
        else
            mod_eltwise_reduce_w32_from_u64(out, (void *)in, n, mod);
    }
    else
    {
        if (in_word == MOD_WORD_16)
            vec_widen_u64_from_u16(out, in, n);
        else if (in_word == MOD_WORD_32)
            mod_eltwise_reduce_from_u32(out, (void *)in, n, mod);
        else
            mod_eltwise_reduce(out, (void *)in, n, mod);
    }
}

// reduce_words with the source read as centered residues modulo `q_in`.
static void reduce_centered_words(void *out, ModWord out_word, const void *in, ModWord in_word,
                                  uint64_t q_in, uint64_t n, Modulus mod)
{
    if (out_word == MOD_WORD_16)
    {
        if (in_word == MOD_WORD_16)
            mod_eltwise_reduce_centered_w16(out, in, q_in, n, mod);
        else if (in_word == MOD_WORD_32)
            mod_eltwise_reduce_centered_w16_from_u32(out, in, q_in, n, mod);
        else
            mod_eltwise_reduce_centered_w16_from_u64(out, in, q_in, n, mod);
    }
    else if (out_word == MOD_WORD_32)
    {
        if (in_word == MOD_WORD_16)
            mod_eltwise_reduce_centered_w32_from_u16(out, in, q_in, n, mod);
        else if (in_word == MOD_WORD_32)
            mod_eltwise_reduce_centered_w32(out, (void *)in, q_in, n, mod);
        else
            mod_eltwise_reduce_centered_w32_from_u64(out, (void *)in, q_in, n, mod);
    }
    else
    {
        if (in_word == MOD_WORD_16)
            mod_eltwise_reduce_centered_from_u16(out, in, q_in, n, mod);
        else if (in_word == MOD_WORD_32)
            mod_eltwise_reduce_centered_from_u32(out, (void *)in, q_in, n, mod);
        else
            mod_eltwise_reduce_centered(out, (void *)in, q_in, n, mod);
    }
}

// Values that fit both words, from one to the other.
static void convert_words(void *out, ModWord out_word, const void *in, ModWord in_word, uint64_t n)
{
    if (out_word == in_word)
    {
        memcpy(out, in, n * out_word);
        return;
    }
    RNS_WITH_WORD(out_word, Out, RNS_WITH_WORD(in_word, In, {
                      Out *o = out;
                      const In *x = in;
                      for (uint64_t i = 0; i < n; i++)
                          o[i] = (Out)x[i];
                  }););
}

// Signed values of magnitude below q, held in the signed type of `in_word`, stored
// as residues mod q: one conditional add each.
static void store_small_signed(void *out, ModWord out_word, const void *in, ModWord in_word,
                               uint64_t q, uint64_t n)
{
#define STORE_SMALL_SIGNED(In)                                                                     \
    RNS_WITH_WORD(out_word, Out, {                                                                 \
        Out *o = out;                                                                              \
        const In *x = in;                                                                          \
        for (uint64_t i = 0; i < n; i++)                                                           \
            o[i] = (Out)((Out)x[i] + (x[i] < 0 ? (Out)q : (Out)0));                                \
    })
    if (in_word == MOD_WORD_16)
        STORE_SMALL_SIGNED(int16_t);
    else if (in_word == MOD_WORD_32)
        STORE_SMALL_SIGNED(int32_t);
    else
        STORE_SMALL_SIGNED(int64_t);
#undef STORE_SMALL_SIGNED
}

// Coefficients in natural order into the split layout of row `i` of `out`; the
// values are below its prime.
static void scatter_split(RNS_Polynomial out, size_t i, const void *in, ModWord in_word)
{
    const RNS_Base base = out->base;
    const ModWord word = rns_row_word(base, i);
    const uint64_t N = base->N, sd = base->split_degree, poly_size = N / sd;
    if (sd == 1)
    {
        convert_words(rns_row(out, i), word, in, in_word, N);
        return;
    }
    RNS_WITH_WORD(word, Out, RNS_WITH_WORD(in_word, In, {
                      Out *o = rns_row(out, i);
                      const In *x = in;
                      for (uint64_t u = 0; u < sd; u++)
                          for (uint64_t k = 0; k < poly_size; k++)
                              o[u * poly_size + k] = (Out)x[u + sd * k];
                  }););
}

static bool rns_row_zero(RNS_Polynomial p, size_t i, uint64_t n)
{
    const void *row = rns_row(p, i);
    switch (rns_row_word(p->base, i))
    {
    case MOD_WORD_16:
        return rns_row_is_zero_w16(row, n);
    case MOD_WORD_32:
        return rns_row_is_zero_w32(row, n);
    default:
        return rns_row_is_zero_w64(row, n);
    }
}

// Computes (Z_q[i](Q/q[i]))**-1, for i in [0,l)
void compute_RNS_Qhat_array(uint64_t *out, uint64_t *p, uint64_t l)
{
    for (size_t i = 0; i < l; i++)
    {
        out[i] = 1;
        for (size_t j = 0; j < l; j++)
        {
            if (i != j)
            {
                const uint64_t inv = inverse_mod(p[j], p[i]);
                out[i] = (uint64_t)(((unsigned __int128)out[i] * inv) % p[i]);
            }
        }
    }
}

// A base holds at most as many primes as its masks have bits.
#define RNS_MAX_PRIMES 64

// Exits the process, naming `prime`, when `made` is NULL. mod_new and
// ntt_new_plan return NULL for a modulus they refuse, after printing why, and a
// base needs both for every prime.
static void require(const void *made, const char *what, uint64_t prime)
{
    if (made == NULL)
    {
        fprintf(stderr, "rns base: no %s for modulus %" PRIu64 "\n", what, prime);
        exit(EXIT_FAILURE);
    }
}

// Exits the process when a base would hold more than RNS_MAX_PRIMES primes: a
// mask has one bit per prime.
static void require_mask_width(uint64_t l)
{
    if (l > RNS_MAX_PRIMES)
    {
        fprintf(stderr, "rns base: %" PRIu64 " primes exceed the %d a mask selects\n", l,
                RNS_MAX_PRIMES);
        exit(EXIT_FAILURE);
    }
}

static Modulus *new_modulus_list(uint64_t *primes, uint64_t l)
{
    Modulus *mods = (Modulus *)safe_malloc(sizeof(Modulus) * l);
    for (size_t i = 0; i < l; i++)
    {
        mods[i] = mod_new(primes[i]);
        require(mods[i], "modulus", primes[i]);
    }
    return mods;
}

// The plans borrow `mods`, so the caller keeps owning it and must outlive them.
static NTT_Plan *new_ntt_plan_list(Modulus *mods, uint64_t N, uint64_t l)
{
    NTT_Plan *plans = (NTT_Plan *)safe_malloc(sizeof(NTT_Plan) * l);
    for (size_t i = 0; i < l; i++)
    {
        plans[i] = ntt_new_plan(N, mods[i]);
        require(plans[i], "NTT plan", mods[i]->q);
    }
    return plans;
}

/* Records the word of prime i's rows and copies its twiddle row w[i] at that word:
   the block product multiplies a row by these, so it never converts. */
static void set_row_word(RNS_Base base, size_t i, uint64_t poly_size)
{
    const uint64_t q = base->mods[i]->q;
    base->w32[i] = NULL;
    base->w16[i] = NULL;
    switch (mod_word(q))
    {
    case MOD_WORD_16:
        base->w16_mask |= 1ULL << i;
        base->w16[i] = (uint16_t *)safe_aligned_malloc(poly_size * sizeof(uint16_t));
        vec_narrow_u16_from_u64(base->w16[i], base->w[i], poly_size);
        break;
    case MOD_WORD_32:
        base->w32_mask |= 1ULL << i;
        base->w32[i] = (uint32_t *)safe_aligned_malloc(poly_size * sizeof(uint32_t));
        vec_narrow_u32_from_u64(base->w32[i], base->w[i], poly_size);
        break;
    case MOD_WORD_64:
        break;
    }
}

// Prime i's twiddle row at the word of its rows.
static void *row_twiddles(RNS_Base base, size_t i)
{
    return rns_row_of(base, base->w16, base->w32, base->w, i);
}

RNS_Base new_rns_base(uint64_t *primes, uint64_t split_degree, uint64_t N, uint64_t l)
{
    require_mask_width(l);
    const uint64_t poly_size = N / split_degree;
    const uint64_t log_poly_size = (uint64_t)log2(poly_size);
    uint64_t *w_p = (uint64_t *)safe_malloc(2 * poly_size * sizeof(uint64_t));
    RNS_Base base = (RNS_Base)safe_malloc(sizeof(*base));
    base->N = N;
    base->l = l;
    base->w32_mask = 0;
    base->w16_mask = 0;
    // The moduli first: the plans borrow them, so they must outlive the plans.
    base->mods = new_modulus_list(primes, l);
    base->plans = new_ntt_plan_list(base->mods, poly_size, l);
    base->split_degree = split_degree;
    base->w = (uint64_t **)safe_malloc(sizeof(uint64_t *) * l);
    base->w32 = (uint32_t **)safe_malloc(sizeof(uint32_t *) * l);
    base->w16 = (uint16_t **)safe_malloc(sizeof(uint16_t *) * l);
    for (size_t i = 0; i < l; i++)
    {
        base->w[i] = (uint64_t *)safe_aligned_malloc(poly_size * sizeof(uint64_t));
        uint64_t w1 = base->plans[i]->root_of_unity;
        w_p[0] = w1;
        for (size_t j = 1; j < 2 * poly_size; j++)
        {
            w_p[j] = mul_modq(w_p[j - 1], w1, base->mods[i]);
        }
        bit_rev(base->w[i], w_p, poly_size, log_poly_size + 1);
        set_row_word(base, i, poly_size);
    }
    free(w_p);
    return base;
}

void rns_base_extend_with_primes(RNS_Base base, uint64_t *new_primes, uint64_t count)
{
    if (count == 0)
        return;
    uint64_t new_l = base->l + count;
    require_mask_width(new_l);
    const uint64_t poly_size = base->N / base->split_degree;
    const uint64_t log_poly_size = (uint64_t)log2(poly_size);
    uint64_t *w_p = (uint64_t *)safe_malloc(2 * poly_size * sizeof(uint64_t));

    base->mods = (Modulus *)safe_realloc(base->mods, sizeof(Modulus) * new_l);
    base->plans = (NTT_Plan *)safe_realloc(base->plans, sizeof(NTT_Plan) * new_l);
    base->w = (uint64_t **)safe_realloc(base->w, sizeof(uint64_t *) * new_l);
    base->w32 = (uint32_t **)safe_realloc(base->w32, sizeof(uint32_t *) * new_l);
    base->w16 = (uint16_t **)safe_realloc(base->w16, sizeof(uint16_t *) * new_l);

    for (size_t i = base->l; i < new_l; i++)
    {
        uint64_t prime = new_primes[i - base->l];
        base->mods[i] = mod_new(prime);
        require(base->mods[i], "modulus", prime);
        base->plans[i] = ntt_new_plan(poly_size, base->mods[i]);
        require(base->plans[i], "NTT plan", prime);
        base->w[i] = (uint64_t *)safe_aligned_malloc(poly_size * sizeof(uint64_t));
        uint64_t w1 = base->plans[i]->root_of_unity;
        w_p[0] = w1;
        for (size_t j = 1; j < 2 * poly_size; j++)
        {
            w_p[j] = mul_modq(w_p[j - 1], w1, base->mods[i]);
        }
        bit_rev(base->w[i], w_p, poly_size, log_poly_size + 1);
        set_row_word(base, i, poly_size);
    }

    base->l = new_l;
    free(w_p);
}

void rns_base_free(RNS_Base base)
{
    if (!base)
        return;
    for (size_t i = 0; i < base->l; i++)
    {
        ntt_free_plan(base->plans[i]);
        mod_free(base->mods[i]);
        free(base->w[i]);
        free(base->w32[i]);
        free(base->w16[i]);
    }
    free(base->plans);
    free(base->mods);
    free(base->w);
    free(base->w32);
    free(base->w16);
    free(base);
}

uint64_t **rns_base_get_rou_matrix(RNS_Base base) { return base->w; }

// A polynomial with rows for the primes in `rows`, each at its prime's word.
static RNS_Polynomial new_polynomial_with_rows(uint64_t rns_mask, RNS_Base base, uint64_t rows)
{
    RNS_Polynomial res = (RNS_Polynomial)safe_malloc(sizeof(*res));
    res->rows64 = (uint64_t **)safe_malloc(sizeof(uint64_t *) * base->l);
    res->rows32 = (uint32_t **)safe_malloc(sizeof(uint32_t *) * base->l);
    res->rows16 = (uint16_t **)safe_malloc(sizeof(uint16_t *) * base->l);
    for (size_t i = 0; i < base->l; i++)
    {
        res->rows64[i] = NULL;
        res->rows32[i] = NULL;
        res->rows16[i] = NULL;
        if (!(rows & (1ULL << i)))
            continue;
        const ModWord word = rns_row_word(base, i);
        void *row = mempool_aligned_malloc(word * base->N);
        if (word == MOD_WORD_16)
            res->rows16[i] = (uint16_t *)row;
        else if (word == MOD_WORD_32)
            res->rows32[i] = (uint32_t *)row;
        else
            res->rows64[i] = (uint64_t *)row;
    }
    res->base = base;
    res->rns_mask = rns_mask;
    res->allocated_l = base->l;
    return res;
}

RNS_Polynomial polynomial_new_RNS_polynomial(uint64_t N, uint64_t rns_mask, RNS_Base base)
{
    (void)N;
    return new_polynomial_with_rows(rns_mask, base, UINT64_MAX);
}

RNS_Polynomial *polynomial_new_RNS_polynomial_array(uint64_t size, uint64_t N, uint64_t rns_mask,
                                                    RNS_Base base)
{
    RNS_Polynomial *res;
    res = (RNS_Polynomial *)safe_malloc(sizeof(RNS_Polynomial) * size);
    for (size_t i = 0; i < size; i++)
    {
        res[i] = polynomial_new_RNS_polynomial(N, rns_mask, base);
    }
    return res;
}

bool polynomial_eq(RNS_Polynomial a, RNS_Polynomial b)
{
    // Polynomials of different degree or split degree are different
    // polynomials; their rows have different lengths and are not compared.
    if (a->base->N != b->base->N || a->base->split_degree != b->base->split_degree)
        return false;
    const uint64_t max_l = a->base->l > b->base->l ? a->base->l : b->base->l;
    for (size_t i = 0; i < max_l; i++)
    {
        bool active_a = (i < a->base->l) && (a->rns_mask & (1ULL << i));
        bool active_b = (i < b->base->l) && (b->rns_mask & (1ULL << i));
        if (active_a && active_b)
        {
            if (!RNS_ROW_EQ(a, b, i, a->base->N))
                return false;
        }
        else if (active_a)
        {
            if (!rns_row_zero(a, i, a->base->N))
                return false;
        }
        else if (active_b)
        {
            if (!rns_row_zero(b, i, b->base->N))
                return false;
        }
    }
    return true;
}

void polynomial_copy_RNS_polynomial(RNS_Polynomial out, RNS_Polynomial in)
{
    out->rns_mask = in->rns_mask;
    for (size_t i = 0; i < out->base->l; i++)
    {
        if (out->rns_mask & (1ULL << i))
        {
            RNS_ROW_COPY(out, in, i, out->base->N);
        }
    }
}

void polynomial_copy_RNSc_polynomial(RNSc_Polynomial out, RNSc_Polynomial in)
{
    polynomial_copy_RNS_polynomial((RNS_Polynomial)out, (RNS_Polynomial)in);
}

void polynomial_RNS_zero(RNS_Polynomial p)
{
    for (size_t i = 0; i < p->base->l; i++)
    {
        if (p->rns_mask & (1ULL << i))
        {
            RNS_ROW_ZERO(p, i, p->base->N);
        }
    }
}

void free_RNS_polynomial(void *p)
{
    RNS_Polynomial pp = (RNS_Polynomial)p;
    // The tape keys values by this storage; an element allocated here later
    // must start unknown to it.
    if (arith_trace_tape != NULL)
        arith_trace_forget(p);
    // All but one are NULL for each row, and releasing NULL is a no-op, so
    // this needs no width test and cannot go wrong if the base grew meanwhile.
    for (size_t i = 0; i < pp->allocated_l; i++)
    {
        mempool_free(pp->rows64[i], sizeof(uint64_t) * pp->base->N);
        mempool_free(pp->rows32[i], sizeof(uint32_t) * pp->base->N);
        mempool_free(pp->rows16[i], sizeof(uint16_t) * pp->base->N);
    }
    free(pp->rows64);
    free(pp->rows32);
    free(pp->rows16);
    free(pp);
}

void free_RNS_polynomial_array(uint64_t size, RNS_Polynomial *p)
{
    for (size_t i = 0; i < size; i++)
    {
        free_RNS_polynomial(p[i]);
    }
    free(p);
}

RNS_Polynomial *polynomial_new_array_of_RNS_polynomials(uint64_t N, uint64_t rns_mask,
                                                        uint64_t size, RNS_Base base)
{
    RNS_Polynomial *res = (RNS_Polynomial *)safe_malloc(sizeof(RNS_Polynomial) * size);
    for (size_t i = 0; i < size; i++)
        res[i] = polynomial_new_RNS_polynomial(N, rns_mask, base);
    return res;
}

void polynomial_to_RNS(RNS_Polynomial out, IntPolynomial in)
{
    int64_t *limbs[1] = {(int64_t *)in->coeffs};
    int_limbs_to_RNS(out, limbs, 1, 0);
}

void int_array_to_RNS(RNS_Polynomial out, uint64_t *in)
{
    int64_t *limbs[1] = {(int64_t *)in};
    int_limbs_to_RNS(out, limbs, 1, 0);
}

void int_limbs_to_RNS(RNS_Polynomial out, int64_t *const *limbs, uint64_t count, uint64_t limb_bits)
{
    const uint64_t N = out->base->N;
    void *acc = safe_aligned_malloc(N * sizeof(uint64_t));
    void *next = count > 1 ? safe_aligned_malloc(N * sizeof(uint64_t)) : NULL;
    for (size_t i = 0; i < out->base->l; i++)
    {
        if (out->rns_mask & (1ULL << i))
        {
            Modulus mod = out->base->mods[i];
            const ModWord word = rns_row_word(out->base, i);
            // Horner from the top limb: acc = acc 2^limb_bits + limbs[j].
            RNS_KERNEL(word, mod_eltwise_reduce_signed, acc, limbs[count - 1], N, mod);
            const uint64_t radix = count > 1 ? power_mod(2, limb_bits, mod->q) : 0;
            for (uint64_t j = count - 1; j-- > 0;)
            {
                RNS_KERNEL(word, mod_eltwise_reduce_signed, next, limbs[j], N, mod);
                RNS_KERNEL(word, mod_eltwise_fma, next, acc, radix, N, mod);
                void *t = acc;
                acc = next;
                next = t;
            }
            scatter_split(out, i, acc, word);
        }
    }
    free(next);
    free(acc);
    polynomial_RNSc_to_RNS(out, (RNSc_Polynomial)out);
}

void array_to_RNS(RNS_Polynomial out, uint64_t **in)
{
    for (size_t i = 0; i < out->base->l; i++)
    {
        if (out->rns_mask & (1ULL << i))
            scatter_split(out, i, in[i], MOD_WORD_64);
    }
    polynomial_RNSc_to_RNS(out, (RNSc_Polynomial)out);
}

void polynomial_gen_random_RNSc_polynomial(RNSc_Polynomial out)
{
    // The sampler writes 64-bit words, so a row of another word is drawn into a
    // scratch row and converted after.
    uint64_t *scratch = (uint64_t *)safe_aligned_malloc(out->base->N * sizeof(uint64_t));
    for (size_t i = 0; i < out->base->l; i++)
    {
        if (out->rns_mask & (1ULL << i))
        {
            const uint64_t p = out->base->mods[i]->q;
            const ModWord word = rns_row_word(out->base, i);
            uint64_t *dst = word == MOD_WORD_64 ? out->rows64[i] : scratch;
            generate_uniform_below(dst, out->base->N, p);
            if (word != MOD_WORD_64)
                convert_words(rns_row(out, i), word, scratch, MOD_WORD_64, out->base->N);
        }
    }
    free(scratch);
}

/* A vector of the k = N / d CRT components of one row (see
   polynomial_RNS_crt_components) over memory of the caller's. */

// Bytes of its d planes, at the wider of the two word sizes a row can need.
static uint64_t components_bytes(uint64_t d, uint64_t k)
{
    return d * ((k + MOD_MIN_VECTOR_LEN - 1) / MOD_MIN_VECTOR_LEN) * MOD_MIN_VECTOR_LEN *
           sizeof(uint64_t);
}

// The vector for row i, its planes laid in `block` and their d pointers in `planes`.
static struct _FieldVector components_vector(RNS_Base base, uint64_t i, void *block, void **planes)
{
    const uint64_t d = base->split_degree, k = base->N / d;
    const uint64_t padded = field_vec_padded_length(k, base->mods[i]);
    struct _FieldVector v = {
        .n = k, .allocated_n = padded, .d = d, .w = base->w[i][0], .mod = base->mods[i]};
    if (field_vec_word_bytes(v.mod) == sizeof(uint16_t))
    {
        v.coeffs16 = (uint16_t **)planes;
        for (uint64_t j = 0; j < d; j++)
            v.coeffs16[j] = (uint16_t *)block + j * padded;
    }
    else
    {
        v.coeffs = (uint64_t **)planes;
        for (uint64_t j = 0; j < d; j++)
            v.coeffs[j] = (uint64_t *)block + j * padded;
    }
    return v;
}

void polynomial_RNS_sample_exceptional(RNS_Polynomial out, const uint8_t *seed, uint64_t seed_len,
                                       RNS_CrtMaps const *maps)
{
    const uint64_t d = out->base->split_degree;
    const uint64_t k = out->base->N / d;
    uint64_t bound = UINT64_MAX;
    for (size_t i = 0; i < out->base->l; i++)
        if ((out->rns_mask & (1ULL << i)) && out->base->mods[i]->q < bound)
            bound = out->base->mods[i]->q;
    uint64_t a[d];
    if (seed == NULL)
        generate_uniform_below(a, d, bound);
    else
        prng_sample_below(a, d, bound, "exceptional", seed, seed_len);
    // k copies of beta, one per component; every a_j is below every prime,
    // so the same planes serve every row whose vectors have the same words.
    uint64_t *block = (uint64_t *)safe_aligned_malloc(components_bytes(d, k));
    void *planes[d];
    uint64_t filled = 0; // the word size the planes hold copies at
    for (size_t i = 0; i < out->base->l; i++)
    {
        if (!(out->rns_mask & (1ULL << i)))
            continue;
        struct _FieldVector copies = components_vector(out->base, i, block, planes);
        if (filled != field_vec_word_bytes(copies.mod))
        {
            filled = field_vec_word_bytes(copies.mod);
            for (uint64_t s = 0; s < k; s++)
                field_vec_set_element(&copies, s, a);
            field_vec_clear_padding(&copies);
        }
        polynomial_RNS_from_crt_components(&out, &copies, 1, maps[i]);
    }
    free(block);
}

void polynomial_gen_gaussian_RNSc_polynomial(RNSc_Polynomial out, double sigma)
{
    int64_t *noise_arr = (int64_t *)safe_aligned_malloc(out->base->N * sizeof(int64_t));
    for (size_t j = 0; j < out->base->N; j++)
    {
        noise_arr[j] = (int64_t)round(generate_normal_random(sigma));
    }
    for (size_t i = 0; i < out->base->l; i++)
    {
        if (out->rns_mask & (1ULL << i))
        {
            Modulus mod = out->base->mods[i];
            RNS_ROW_REDUCE_SIGNED(out, noise_arr, i, out->base->N, mod);
        }
    }
    free(noise_arr);
}

/* The per-prime product. `split_degree == 1` is not a fast path bolted on: it
   is the whole incomplete-NTT product when the ring is not split, and there a
   row is one element-wise multiply at its own width. Above 1 the blocks are
   convolved and the wrap-around terms scaled by the base's twiddle row, which
   is held in the row's words for exactly this reason: a row runs the whole
   product in its own word and nothing is converted. */
static void rns_product(RNS_Polynomial out, RNS_Polynomial in1, RNS_Polynomial in2, RnsBlockAcc acc)
{
    RNS_Base b = out->base;
    const uint64_t sd = b->split_degree, N = b->N, ps = N / sd;

    if (sd == 1)
    {
        for (size_t i = 0; i < b->l; i++)
        {
            if (!(out->rns_mask & (1ULL << i)))
                continue;
            Modulus mod = b->mods[i];
            const ModWord word = rns_row_word(b, i);
            void *o = rns_row(out, i), *x = rns_row(in1, i), *y = rns_row(in2, i);
            if (acc == RNS_BLOCK_ADDTO)
                RNS_KERNEL(word, mod_eltwise_mul_addto, o, x, y, N, mod);
            else if (acc == RNS_BLOCK_SUBTO)
                RNS_KERNEL(word, mod_eltwise_mul_subto, o, x, y, N, mod);
            else
                RNS_KERNEL(word, mod_eltwise_mul, o, x, y, N, mod);
        }
        return;
    }

    void *tmp = mempool_aligned_malloc(ps * sizeof(uint64_t));
    for (size_t i = 0; i < b->l; i++)
    {
        if (!(out->rns_mask & (1ULL << i)))
            continue;
        RNS_ROW_BODY(rns_row_word(b, i), rns_row_block_mul, rns_row(out, i), rns_row(in1, i),
                     rns_row(in2, i), tmp, row_twiddles(b, i), sd, ps, b->mods[i], acc);
    }
    mempool_free(tmp, ps * sizeof(uint64_t));
}

void polynomial_mul_RNS_polynomial(RNS_Polynomial out, RNS_Polynomial in1, RNS_Polynomial in2)
{
    assert(out != in1);
    assert(out != in2);
    out->rns_mask = in1->rns_mask & in2->rns_mask;
    rns_product(out, in1, in2, RNS_BLOCK_SET);
}

void polynomial_mul_addto_RNS_polynomial(RNS_Polynomial out, RNS_Polynomial in1, RNS_Polynomial in2)
{
    assert(out != in1);
    assert(out != in2);
    out->rns_mask = in1->rns_mask & in2->rns_mask;
    rns_product(out, in1, in2, RNS_BLOCK_ADDTO);
}

void polynomial_mul_subto_RNS_polynomial(RNS_Polynomial out, RNS_Polynomial in1, RNS_Polynomial in2)
{
    assert(out != in1);
    assert(out != in2);
    out->rns_mask = in1->rns_mask & in2->rns_mask;
    rns_product(out, in1, in2, RNS_BLOCK_SUBTO);
}

// The size of one tile of all the b operands of polynomial_matrix_mul_addto_RNS_polynomial,
// small enough to stay in cache while every row of a uses it.
#define MATRIX_TILE_BYTES (1 << 17)

void polynomial_matrix_mul_addto_RNS_polynomial(RNS_Polynomial *out, RNS_Polynomial const *a,
                                                RNS_Polynomial const *b, uint64_t rows,
                                                uint64_t inner, uint64_t cols)
{
    if (rows == 0 || cols == 0 || inner == 0)
        return;
    RNS_Base base = out[0]->base;
    const uint64_t N = base->N, mask = out[0]->rns_mask;
    // Over a ring that does not split fully a product is a convolution of blocks: term by term.
    if (base->split_degree != 1)
    {
        for (uint64_t r = 0; r < rows; r++)
            for (uint64_t c = 0; c < cols; c++)
                for (uint64_t t = 0; t < inner; t++)
                {
                    RNS_Polynomial o = out[r * cols + c];
                    const uint64_t keep = o->rns_mask;
                    polynomial_mul_addto_RNS_polynomial(o, a[r * inner + t], b[c * inner + t]);
                    o->rns_mask = keep;
                }
        return;
    }
    uint64_t tile = MATRIX_TILE_BYTES / (cols * inner * sizeof(uint64_t));
    tile = tile < MOD_MIN_VECTOR_LEN ? MOD_MIN_VECTOR_LEN : tile - tile % MOD_MIN_VECTOR_LEN;
    void **a_rows = (void **)safe_malloc(2 * inner * sizeof(void *));
    void **b_rows = a_rows + inner;
    for (size_t i = 0; i < base->l; i++)
    {
        if (!(mask & (1ULL << i)))
            continue;
        Modulus mod = base->mods[i];
        const ModWord word = rns_row_word(base, i);
        // Tiles of the same bytes: more coefficients at the smaller word.
        const uint64_t step = tile * (sizeof(uint64_t) / word);
        for (uint64_t start = 0; start < N; start += step)
        {
            const uint64_t len = N - start < step ? N - start : step;
            for (uint64_t r = 0; r < rows; r++)
            {
                for (uint64_t t = 0; t < inner; t++)
                    a_rows[t] = (uint8_t *)rns_row(a[r * inner + t], i) + start * word;
                for (uint64_t c = 0; c < cols; c++)
                {
                    for (uint64_t t = 0; t < inner; t++)
                        b_rows[t] = (uint8_t *)rns_row(b[c * inner + t], i) + start * word;
                    void *o = (uint8_t *)rns_row(out[r * cols + c], i) + start * word;
                    RNS_KERNEL(word, mod_eltwise_inner_product_addto, o, (void *)a_rows,
                               (void *)b_rows, inner, len, mod);
                }
            }
        }
    }
    free(a_rows);
}

/* Integer linear combinations: an integer matrix M times a vector of ring elements.

   Preparation (rns_integer_matrix_new) splits M's rows into output groups of one to
   MOD_COMBINATION_ROWS consecutive rows: group g is rows group_rows[g] .. group_rows[g + 1] - 1.
   A row with at most COMBINATION_SHORT_ROW nonzero entries is a group of its own, a short row,
   which the product computes apart from the tiles, one residue row at a time and over its whole
   length, with element-wise operations: a Shoup scale or fma per entry, or a copy, add, subtract
   or negate for an entry of 1 or -1. The other rows are grouped greedily: k consecutive
   rows (three, else two) form a group when k times the number of columns where one of them is
   nonzero is at most COMBINATION_GROUP_SLACK_NUM / COMBINATION_GROUP_SLACK_DEN times the sum of
   their own nonzero counts. A group multiplies each of its rows by every column it lists, so
   rows whose nonzero columns barely overlap stay apart. Group g lists, ascending, the inputs
   (columns of M) where one of its rows has a nonzero entry: group_columns[group_start[g] ..
   group_start[g + 1] - 1]. Its entries at those columns are stored compactly, row after row: for
   the residue row of active index k, entry p of the list for the group's row r is reduced[k * S +
   entry_start[g] + r * listed + p], with S = entry_start[groups] and `listed` the group's list
   length; shoup[k] holds their Shoup factors in the same layout, or is NULL when that row's kernel
   does not use them. union_columns lists, ascending, the inputs some group lists. So storage and
   work follow the nonzero entries.

   A product splits each residue row into coefficient tiles of COMBINATION_TILE_MIN to
   COMBINATION_TILE_MAX coefficients, and the inputs into term blocks: runs of consecutive
   union_columns holding at most COMBINATION_PANEL_BYTES of a coefficient tile, so that they stay
   in L2 while every output group reads them. For each coefficient tile and term block, each
   output group runs its family's kernel on its listed inputs inside the block; the first block
   writes the outputs and the later ones add to them. The parallel unit is a run of coefficient
   tiles of one residue row, about four per thread; when there are too few tiles for the
   threads, the output groups are split into ranges as a second parallel dimension. A product
   with less than COMBINATION_SERIAL_WORK multiply-adds runs on the calling thread. */
#define COMBINATION_TILE_MAX 256
#define COMBINATION_TILE_MIN 32
#define COMBINATION_PANEL_BYTES (1 << 18)
#define COMBINATION_SERIAL_WORK (1 << 17)
#define COMBINATION_SHORT_ROW 2
#define COMBINATION_GROUP_SLACK_NUM 5
#define COMBINATION_GROUP_SLACK_DEN 4

static uint64_t group_outputs(RNS_IntegerMatrix m, uint64_t g)
{
    return m->group_rows[g + 1] - m->group_rows[g];
}

static bool is_short_row(RNS_IntegerMatrix m, uint64_t g)
{
    return group_outputs(m, g) == 1 &&
           m->group_start[g + 1] - m->group_start[g] <= COMBINATION_SHORT_ROW;
}

// The nonzero entries of rows r0 .. r1 - 1: the sum of each row's count goes to *rows_sum, and
// the number of columns where one of the rows is nonzero is returned.
static uint64_t row_supports(RNS_IntegerMatrix m, uint64_t r0, uint64_t r1, uint64_t *rows_sum)
{
    uint64_t covered = 0, sum = 0;
    for (uint64_t j = 0; j < m->n_in; j++)
    {
        int64_t any = 0;
        for (uint64_t r = r0; r < r1; r++)
        {
            const int64_t e = m->entries[r * m->n_in + j];
            sum += e != 0;
            any |= e;
        }
        covered += any != 0;
    }
    *rows_sum = sum;
    return covered;
}

// Splits the rows into output groups (see above): sets m->groups and m->group_rows.
static void choose_groups(RNS_IntegerMatrix m, const uint64_t *nonzeros)
{
    m->group_rows = (uint64_t *)safe_malloc((m->n_out + 1) * sizeof(uint64_t));
    uint64_t g = 0, r = 0;
    while (r < m->n_out)
    {
        uint64_t size = 1;
        for (uint64_t k = MOD_COMBINATION_ROWS; k > 1 && size == 1; k--)
        {
            if (r + k > m->n_out)
                continue;
            bool long_rows = true;
            for (uint64_t i = r; i < r + k; i++)
                long_rows &= nonzeros[i] > COMBINATION_SHORT_ROW;
            if (!long_rows)
                continue;
            uint64_t sum;
            const uint64_t covered = row_supports(m, r, r + k, &sum);
            if (COMBINATION_GROUP_SLACK_DEN * k * covered <= COMBINATION_GROUP_SLACK_NUM * sum)
                size = k;
        }
        m->group_rows[g++] = r;
        r += size;
    }
    m->group_rows[g] = m->n_out;
    m->groups = g;
}

typedef struct
{
    RNS_IntegerMatrix m;
    uint64_t *nonzeros;
} RowCounts;

static void count_row_job(void *ctx, uint64_t r)
{
    const RowCounts *c = (const RowCounts *)ctx;
    uint64_t sum;
    row_supports(c->m, r, r + 1, &sum);
    c->nonzeros[r] = sum;
}

static bool row_uses_shoup(RNS_Base base, uint64_t row)
{
    return rns_row_word(base, row) == MOD_WORD_64 &&
           mod_linear_combination_uses_shoup(base->mods[row]);
}

typedef struct
{
    RNS_IntegerMatrix m;
    uint64_t *listed; // per group, how many inputs it lists
} MatrixPreparation;

// The inputs group g lists: counted when `columns` is NULL, written to `columns` otherwise.
static uint64_t group_columns(RNS_IntegerMatrix m, uint64_t g, uint32_t *columns)
{
    const uint64_t r0 = m->group_rows[g], r1 = m->group_rows[g + 1];
    uint64_t found = 0;
    for (uint64_t j = 0; j < m->n_in; j++)
    {
        int64_t any = 0;
        for (uint64_t r = r0; r < r1; r++)
            any |= m->entries[r * m->n_in + j];
        if (any != 0)
        {
            if (columns)
                columns[found] = (uint32_t)j;
            found++;
        }
    }
    return found;
}

static void count_group_job(void *ctx, uint64_t g)
{
    MatrixPreparation *p = (MatrixPreparation *)ctx;
    p->listed[g] = group_columns(p->m, g, NULL);
}

static void list_group_job(void *ctx, uint64_t g)
{
    const RNS_IntegerMatrix m = ((const MatrixPreparation *)ctx)->m;
    group_columns(m, g, m->group_columns + m->group_start[g]);
}

// The listed entries of group g at residue row k, reduced modulo its prime, with their Shoup
// factors where the row uses them; item = k * groups + g.
static void reduce_group_job(void *ctx, uint64_t item)
{
    const RNS_IntegerMatrix m = ((const MatrixPreparation *)ctx)->m;
    const uint64_t groups = m->groups;
    const uint64_t k = item / groups, g = item % groups;
    const Modulus mod = m->base->mods[m->rows[k]];
    const uint64_t listed = m->group_start[g + 1] - m->group_start[g];
    const uint32_t *columns = m->group_columns + m->group_start[g];
    const uint64_t at = k * m->entry_start[groups] + m->entry_start[g];
    for (uint64_t r = 0; r < group_outputs(m, g); r++)
    {
        const int64_t *row = m->entries + (m->group_rows[g] + r) * m->n_in;
        uint64_t *out = m->reduced + at + r * listed;
        for (uint64_t p = 0; p < listed; p++)
        {
            const int64_t e = row[columns[p]];
            // |e| as uint64_t, which holds |INT64_MIN| too.
            const uint64_t v = modq(e < 0 ? (uint64_t)(-(e + 1)) + 1 : (uint64_t)e, mod);
            out[p] = e < 0 && v != 0 ? mod->q - v : v;
        }
        if (m->shoup[k])
            for (uint64_t p = 0; p < listed; p++)
                m->shoup[k][m->entry_start[g] + r * listed + p] =
                    (uint64_t)(((unsigned __int128)out[p] << 64) / mod->q);
    }
}

RNS_IntegerMatrix rns_integer_matrix_new(RNS_Base base, uint64_t mask, const int64_t *matrix,
                                         uint64_t n_out, uint64_t n_in)
{
    assert(n_in < (1ULL << 32));
    RNS_IntegerMatrix m = (RNS_IntegerMatrix)safe_malloc(sizeof(*m));
    m->base = base;
    m->mask = mask;
    m->n_out = n_out;
    m->n_in = n_in;
    m->count = 0;
    for (uint64_t i = 0; i < 64; i++)
        m->row_index[i] = -1;
    for (uint64_t i = 0; i < base->l; i++)
        if (mask & (1ULL << i))
        {
            m->row_index[i] = (int64_t)m->count;
            m->rows[m->count++] = i;
        }
    const uint64_t size = n_out * n_in;
    // The prepared matrix lives as long as its owner keeps it and may be freed on another
    // thread, so its tables come from the allocator, not the per-thread pool.
    m->entries = (int64_t *)safe_malloc((size > 0 ? size : 1) * sizeof(int64_t));
    if (size > 0)
        memcpy(m->entries, matrix, size * sizeof(int64_t));
    RowCounts counts = {m, (uint64_t *)safe_malloc((n_out > 0 ? n_out : 1) * sizeof(uint64_t))};
    vfhe_parallel_for(n_out, 0, count_row_job, &counts);
    choose_groups(m, counts.nonzeros);
    free(counts.nonzeros);
    const uint64_t groups = m->groups;

    MatrixPreparation p = {m,
                           (uint64_t *)safe_malloc((groups > 0 ? groups : 1) * sizeof(uint64_t))};
    vfhe_parallel_for(groups, 0, count_group_job, &p);
    m->group_start = (uint64_t *)safe_malloc((groups + 1) * sizeof(uint64_t));
    m->entry_start = (uint64_t *)safe_malloc((groups + 1) * sizeof(uint64_t));
    m->group_start[0] = m->entry_start[0] = 0;
    for (uint64_t g = 0; g < groups; g++)
    {
        m->group_start[g + 1] = m->group_start[g] + p.listed[g];
        m->entry_start[g + 1] = m->entry_start[g] + group_outputs(m, g) * p.listed[g];
    }
    const uint64_t listed = m->group_start[groups], stored = m->entry_start[groups];
    m->group_columns = (uint32_t *)safe_malloc((listed > 0 ? listed : 1) * sizeof(uint32_t));
    vfhe_parallel_for(groups, 0, list_group_job, &p);

    // The union of the lists, ascending.
    uint8_t *used = (uint8_t *)safe_malloc(n_in > 0 ? n_in : 1);
    memset(used, 0, n_in > 0 ? n_in : 1);
    for (uint64_t c = 0; c < listed; c++)
        used[m->group_columns[c]] = 1;
    m->union_count = 0;
    for (uint64_t j = 0; j < n_in; j++)
        m->union_count += used[j];
    m->union_columns =
        (uint32_t *)safe_malloc((m->union_count > 0 ? m->union_count : 1) * sizeof(uint32_t));
    for (uint64_t j = 0, u = 0; j < n_in; j++)
        if (used[j])
            m->union_columns[u++] = (uint32_t)j;
    free(used);

    m->reduced =
        (uint64_t *)safe_malloc((m->count * stored > 0 ? m->count * stored : 1) * sizeof(uint64_t));
    m->shoup = (uint64_t **)safe_malloc((m->count > 0 ? m->count : 1) * sizeof(uint64_t *));
    for (uint64_t k = 0; k < m->count; k++)
        m->shoup[k] = row_uses_shoup(base, m->rows[k])
                          ? (uint64_t *)safe_malloc((stored > 0 ? stored : 1) * sizeof(uint64_t))
                          : NULL;
    vfhe_parallel_for(m->count * groups, 0, reduce_group_job, &p);
    free(p.listed);
    return m;
}

void rns_integer_matrix_free(RNS_IntegerMatrix m)
{
    if (!m)
        return;
    for (uint64_t k = 0; k < m->count; k++)
        free(m->shoup[k]);
    free(m->shoup);
    free(m->entries);
    free(m->reduced);
    free(m->group_rows);
    free(m->group_start);
    free(m->group_columns);
    free(m->entry_start);
    free(m->union_columns);
    free(m);
}

typedef struct
{
    RNS_IntegerMatrix m;
    const uint64_t *active; // the residue rows computed, as indices into m->rows
    uint64_t tile, tiles, tiles_per_unit, runs; // coefficient tiles, and units per residue row
    uint64_t ranges, groups_per_range;          // output-group ranges
    uint64_t blocks;                            // term blocks
    // Per group g and block b <= blocks, the list position where the block starts, at
    // g * (blocks + 1) + b.
    const uint64_t *offsets;
    const uint64_t *short_rows; // the groups that are short rows, short_count of them
    uint64_t short_count;
    void **x; // per active residue row, the n_in input rows
    void **o; // per active residue row, the n_out output rows
} IntegerCombinations;

// The first position in the ascending `list` of `count` columns that is at least `column`.
static uint64_t first_at_least(const uint32_t *list, uint64_t count, uint64_t column)
{
    uint64_t lo = 0, hi = count;
    while (lo < hi)
    {
        const uint64_t mid = lo + (hi - lo) / 2;
        if (list[mid] < column)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

// A short row (at most COMBINATION_SHORT_ROW listed terms) on one residue row of n
// coefficients: out = sum_k entries[k] * x[terms[k]], term by term with the
// element-wise kernels, an entry of 1 or q - 1 without a multiply.
static void short_row(void *out, ModWord word, void *const *x, const uint64_t *entries,
                      const uint32_t *terms, uint64_t count, uint64_t n, Modulus mod)
{
    if (count == 0)
        memset(out, 0, n * word);
    for (uint64_t k = 0; k < count; k++)
    {
        void *xt = x[terms[k]];
        const uint64_t e = entries[k];
        if (k == 0)
        {
            if (e == 1)
                memcpy(out, xt, n * word);
            else if (e == mod->q - 1)
                RNS_KERNEL(word, mod_eltwise_negate, out, xt, n, mod);
            else
                RNS_KERNEL(word, mod_eltwise_scale, out, xt, e, n, mod);
        }
        else if (e == 1)
            RNS_KERNEL(word, mod_eltwise_add, out, out, xt, n, mod);
        else if (e == mod->q - 1)
            RNS_KERNEL(word, mod_eltwise_sub, out, out, xt, n, mod);
        else
            RNS_KERNEL(word, mod_eltwise_fma, out, xt, e, n, mod);
    }
}

static void combination_unit_job(void *ctx, uint64_t unit)
{
    const IntegerCombinations *c = (const IntegerCombinations *)ctx;
    const RNS_IntegerMatrix m = c->m;
    const uint64_t a = unit / (c->runs * c->ranges), rest = unit % (c->runs * c->ranges);
    const uint64_t run = rest / c->ranges, range = rest % c->ranges;
    const uint64_t k = c->active[a], row = m->rows[k], groups = m->groups;
    const uint64_t g0 = range * c->groups_per_range;
    const uint64_t g1 = g0 + c->groups_per_range < groups ? g0 + c->groups_per_range : groups;
    const uint64_t t0 = run * c->tiles_per_unit;
    const uint64_t t1 = t0 + c->tiles_per_unit < c->tiles ? t0 + c->tiles_per_unit : c->tiles;
    const Modulus mod = m->base->mods[row];
    const ModWord word = rns_row_word(m->base, row);
    const uint64_t stored = m->entry_start[groups], N = m->base->N;
    void **x = c->x + a * m->n_in, **o = c->o + a * m->n_out;

    for (uint64_t t = t0; t < t1; t++)
    {
        const uint64_t start = t * c->tile, len = N - start < c->tile ? N - start : c->tile;
        for (uint64_t b = 0; b < c->blocks; b++)
            for (uint64_t g = g0; g < g1; g++)
            {
                if (is_short_row(m, g))
                    continue;
                const uint64_t lo = c->offsets[g * (c->blocks + 1) + b];
                const uint64_t count = c->offsets[g * (c->blocks + 1) + b + 1] - lo;
                if (count == 0 && b > 0)
                    continue;
                const uint64_t outputs = group_outputs(m, g);
                const uint64_t listed = m->group_start[g + 1] - m->group_start[g];
                const uint64_t at = k * stored + m->entry_start[g] + lo;
                const uint64_t *entries[MOD_COMBINATION_ROWS], *shoup[MOD_COMBINATION_ROWS];
                for (uint64_t r = 0; r < outputs; r++)
                {
                    entries[r] = m->reduced + at + r * listed;
                    shoup[r] =
                        m->shoup[k] ? m->shoup[k] + m->entry_start[g] + lo + r * listed : NULL;
                }
                const uint32_t *terms = m->group_columns + m->group_start[g] + lo;
                void **out = o + m->group_rows[g];
                if (word == MOD_WORD_16)
                    mod_eltwise_linear_combination_group_w16(
                        (uint16_t *const *)out, (uint16_t *const *)x, start, entries, terms, count,
                        outputs, len, b == 0, mod);
                else if (word == MOD_WORD_32)
                    mod_eltwise_linear_combination_group_w32(
                        (uint32_t *const *)out, (uint32_t *const *)x, start, entries, terms, count,
                        outputs, len, b == 0, mod);
                else
                    mod_eltwise_linear_combination_group(
                        (uint64_t *const *)out, (uint64_t *const *)x, start, entries, shoup, terms,
                        count, outputs, len, b == 0, mod);
            }
    }
}

// One short row on one residue row, over its whole length; item = active index * short_count +
// position in short_rows.
static void short_row_job(void *ctx, uint64_t item)
{
    const IntegerCombinations *c = (const IntegerCombinations *)ctx;
    const RNS_IntegerMatrix m = c->m;
    const uint64_t a = item / c->short_count, g = c->short_rows[item % c->short_count];
    const uint64_t k = c->active[a], row = m->rows[k];
    const uint64_t *entries = m->reduced + k * m->entry_start[m->groups] + m->entry_start[g];
    const uint32_t *terms = m->group_columns + m->group_start[g];
    const uint64_t count = m->group_start[g + 1] - m->group_start[g];
    void **x = c->x + a * m->n_in, *out = c->o[a * m->n_out + m->group_rows[g]];
    short_row(out, rns_row_word(m->base, row), x, entries, terms, count, m->base->N,
              m->base->mods[row]);
}

void polynomial_integer_linear_combinations_RNS_polynomial(RNS_Polynomial *out,
                                                           RNS_Polynomial const *in,
                                                           RNS_IntegerMatrix m)
{
    const uint64_t mask = m->n_out > 0 ? out[0]->rns_mask : 0;
    assert((mask & ~m->mask) == 0);
    uint64_t active[64], n_active = 0;
    for (uint64_t i = 0; i < 64; i++)
        if (mask & (1ULL << i))
            active[n_active++] = (uint64_t)m->row_index[i];
    if (n_active == 0)
        return;
    const uint64_t N = m->base->N, groups = m->groups;

    // Threads: none beside the caller for a small product, then coefficient tiles that leave
    // every thread two or more.
    const uint64_t work = m->entry_start[groups] * N * n_active;
    const uint64_t threads = work < COMBINATION_SERIAL_WORK ? 1 : vfhe_threads_for(0, n_active * N);
    uint64_t tile = COMBINATION_TILE_MAX;
    while (tile > COMBINATION_TILE_MIN && n_active * (N / tile) < 2 * threads)
        tile /= 2;
    IntegerCombinations c = {.m = m, .active = active};
    c.tile = tile < N ? tile : N;
    c.tiles = (N + c.tile - 1) / c.tile;
    const uint64_t all_tiles = n_active * c.tiles;
    c.tiles_per_unit = all_tiles >= 4 * threads ? all_tiles / (4 * threads) : 1;
    c.runs = (c.tiles + c.tiles_per_unit - 1) / c.tiles_per_unit;
    c.ranges = 1;
    if (all_tiles < 2 * threads && groups > 1)
    {
        c.ranges = (2 * threads + all_tiles - 1) / all_tiles;
        c.ranges = c.ranges < groups ? c.ranges : groups;
    }
    c.groups_per_range = (groups + c.ranges - 1) / c.ranges;

    // Term blocks: runs of union columns, and where each group's list enters each block.
    uint64_t block = COMBINATION_PANEL_BYTES / (c.tile * sizeof(uint64_t));
    block = block < 1                             ? 1
            : block > MOD_INNER_PRODUCT_MAX_TERMS ? MOD_INNER_PRODUCT_MAX_TERMS
                                                  : block;
    c.blocks = m->union_count == 0 ? 1 : (m->union_count + block - 1) / block;
    const size_t offset_bytes = groups * (c.blocks + 1) * sizeof(uint64_t);
    uint64_t *offsets = (uint64_t *)mempool_aligned_malloc(offset_bytes);
    for (uint64_t g = 0; g < groups; g++)
    {
        const uint32_t *list = m->group_columns + m->group_start[g];
        const uint64_t listed = m->group_start[g + 1] - m->group_start[g];
        for (uint64_t b = 0; b < c.blocks; b++)
            offsets[g * (c.blocks + 1) + b] =
                b == 0 ? 0 : first_at_least(list, listed, m->union_columns[b * block]);
        offsets[g * (c.blocks + 1) + c.blocks] = listed;
    }
    c.offsets = offsets;

    const size_t pointer_bytes = n_active * (m->n_in + m->n_out) * sizeof(void *);
    void **pointers = (void **)mempool_aligned_malloc(pointer_bytes);
    c.x = pointers;
    c.o = pointers + n_active * m->n_in;
    for (uint64_t a = 0; a < n_active; a++)
    {
        const uint64_t row = m->rows[active[a]];
        for (uint64_t j = 0; j < m->n_in; j++)
            c.x[a * m->n_in + j] = rns_row(in[j], row);
        for (uint64_t r = 0; r < m->n_out; r++)
            c.o[a * m->n_out + r] = rns_row(out[r], row);
    }
    const size_t short_bytes = groups * sizeof(uint64_t);
    uint64_t *short_rows = (uint64_t *)mempool_aligned_malloc(short_bytes);
    c.short_count = 0;
    for (uint64_t g = 0; g < groups; g++)
        if (is_short_row(m, g))
            short_rows[c.short_count++] = g;
    c.short_rows = short_rows;
    if (c.short_count < groups)
        vfhe_parallel_for(n_active * c.runs * c.ranges, threads, combination_unit_job, &c);
    if (c.short_count > 0)
        vfhe_parallel_for(n_active * c.short_count, threads, short_row_job, &c);
    mempool_free(short_rows, short_bytes);
    mempool_free(pointers, pointer_bytes);
    mempool_free(offsets, offset_bytes);
}

RNS_Polynomial polynomial_new_RNS_polynomial_rows(uint64_t N, uint64_t rns_mask, RNS_Base base)
{
    (void)N;
    return new_polynomial_with_rows(rns_mask, base, rns_mask);
}

/* out *= in. The element-wise kernels read a lane before writing it, so the
   unsplit case aliases safely; the block product does not, and there the row
   is copied first -- at its own word. */
void polynomial_multo_RNS_polynomial(RNS_Polynomial out, RNS_Polynomial in)
{
    RNS_Base b = out->base;
    out->rns_mask = out->rns_mask & in->rns_mask;
    if (b->split_degree == 1)
    {
        rns_product(out, out, in, RNS_BLOCK_SET);
        return;
    }

    const uint64_t sd = b->split_degree, N = b->N, ps = N / sd;
    void *tmp = mempool_aligned_malloc(ps * sizeof(uint64_t));
    void *previous = mempool_aligned_malloc(N * sizeof(uint64_t));
    for (size_t i = 0; i < b->l; i++)
    {
        if (!(out->rns_mask & (1ULL << i)))
            continue;
        const ModWord word = rns_row_word(b, i);
        memcpy(previous, rns_row(out, i), N * word);
        RNS_ROW_BODY(word, rns_row_block_mul, rns_row(out, i), rns_row(in, i), previous, tmp,
                     row_twiddles(b, i), sd, ps, b->mods[i], RNS_BLOCK_SET);
    }
    mempool_free(tmp, ps * sizeof(uint64_t));
    mempool_free(previous, N * sizeof(uint64_t));
}

void polynomial_sub_RNS_polynomial(RNS_Polynomial out, RNS_Polynomial in1, RNS_Polynomial in2)
{
    out->rns_mask = in1->rns_mask & in2->rns_mask;
    for (size_t i = 0; i < out->base->l; i++)
    {
        if (out->rns_mask & (1ULL << i))
        {
            RNS_ROW_BINOP(mod_eltwise_sub, out, in1, in2, i, out->base->N, out->base->mods[i]);
        }
    }
}

void polynomial_sub_RNSc_polynomial(RNSc_Polynomial out, RNSc_Polynomial in1, RNSc_Polynomial in2)
{
    polynomial_sub_RNS_polynomial((RNS_Polynomial)out, (RNS_Polynomial)in1, (RNS_Polynomial)in2);
}

void polynomial_add_RNSc_polynomial(RNSc_Polynomial out, RNSc_Polynomial in1, RNSc_Polynomial in2)
{
    out->rns_mask = in1->rns_mask & in2->rns_mask;
    for (size_t i = 0; i < out->base->l; i++)
    {
        if (out->rns_mask & (1ULL << i))
        {
            RNS_ROW_BINOP(mod_eltwise_add, out, in1, in2, i, out->base->N, out->base->mods[i]);
        }
    }
}

void polynomial_add_RNS_polynomial(RNS_Polynomial out, RNS_Polynomial in1, RNS_Polynomial in2)
{
    polynomial_add_RNSc_polynomial((RNSc_Polynomial)out, (RNSc_Polynomial)in1,
                                   (RNSc_Polynomial)in2);
}

void polynomial_RNSc_add_integer(RNSc_Polynomial out, RNSc_Polynomial in1, uint64_t in2)
{
    out->rns_mask = in1->rns_mask;
    for (size_t i = 0; i < out->base->l; i++)
    {
        if (out->rns_mask & (1ULL << i))
        {
            if (out != in1)
                RNS_ROW_COPY(out, in1, i, out->base->N);
            const uint64_t q = out->base->mods[i]->q;
            const uint64_t in_mod_q = in2 & (1ULL << 63) ? q - ((-in2) % q) : in2 % q;
            RNS_ROW_BODY(rns_row_word(out->base, i), rns_row_add_at0, rns_row(out, i), in_mod_q, q);
        }
    }
}

void polynomial_RNS_add_integer(RNS_Polynomial out, RNS_Polynomial in1, uint64_t in2)
{
    out->rns_mask = in1->rns_mask;
    const uint64_t poly_size = out->base->N / out->base->split_degree;
    for (size_t i = 0; i < out->base->l; i++)
    {
        if (out->rns_mask & (1ULL << i))
        {
            Modulus mod = out->base->mods[i];
            if (out != in1)
                RNS_ROW_COPY(out, in1, i, out->base->N);
            const uint64_t q = mod->q;
            uint64_t in_mod_q;
            if (in2 & (1ULL << 63))
            {
                in_mod_q = negate_modq(modq(-in2, mod), q);
            }
            else
            {
                in_mod_q = modq(in2, mod);
            }
            RNS_ROW_SCALAROP(mod_eltwise_add_scalar, out, out, in_mod_q, i, poly_size, mod);
        }
    }
}

void polynomial_scale_RNSc_polynomial(RNSc_Polynomial out, RNSc_Polynomial in1, uint64_t scale)
{
    out->rns_mask = in1->rns_mask;
    for (size_t i = 0; i < out->base->l; i++)
    {
        if (out->rns_mask & (1ULL << i))
        {
            RNS_ROW_SCALAROP(mod_eltwise_scale, out, in1, scale, i, out->base->N,
                             out->base->mods[i]);
        }
    }
}

void polynomial_scale_addto_RNSc_polynomial(RNSc_Polynomial out, RNSc_Polynomial in1,
                                            uint64_t scale)
{
    out->rns_mask = in1->rns_mask;
    uint64_t mask = out->rns_mask;
    for (size_t i = 0; i < out->base->l; i++)
    {
        if (mask & (1ULL << i))
        {
            RNS_ROW_SCALAROP(mod_eltwise_fma, out, in1, scale, i, out->base->N, out->base->mods[i]);
        }
    }
}

void polynomial_scale_addto_RNS_polynomial(RNS_Polynomial out, RNS_Polynomial in1, uint64_t scale)
{
    polynomial_scale_addto_RNSc_polynomial((RNSc_Polynomial)out, (RNSc_Polynomial)in1, scale);
}

void polynomial_scale_subto_RNS_polynomial(RNS_Polynomial out, RNS_Polynomial in1, uint64_t scale)
{
    // out - scale * in1 is out + (p - scale mod p) * in1 in the row of p.
    out->rns_mask = in1->rns_mask;
    for (size_t i = 0; i < out->base->l; i++)
    {
        if (out->rns_mask & (1ULL << i))
        {
            const Modulus mod = out->base->mods[i];
            const uint64_t reduced = scale % mod->q;
            const uint64_t negated = reduced ? mod->q - reduced : 0;
            RNS_ROW_SCALAROP(mod_eltwise_fma, out, in1, negated, i, out->base->N, mod);
        }
    }
}

void polynomial_scale_RNS_polynomial(RNS_Polynomial out, RNS_Polynomial in1, uint64_t scale)
{
    polynomial_scale_RNSc_polynomial((RNSc_Polynomial)out, (RNSc_Polynomial)in1, scale);
}

void polynomial_scale_RNS_polynomial_RNS(RNS_Polynomial out, RNS_Polynomial in1, uint64_t *scale)
{
    out->rns_mask = in1->rns_mask;
    for (size_t i = 0; i < out->base->l; i++)
    {
        if (out->rns_mask & (1ULL << i))
        {
            RNS_ROW_SCALAROP(mod_eltwise_scale, out, in1, scale[i], i, out->base->N,
                             out->base->mods[i]);
        }
    }
}

void polynomial_RNSc_negate(RNSc_Polynomial out, RNSc_Polynomial in)
{
    out->rns_mask = in->rns_mask;
    for (size_t i = 0; i < out->base->l; i++)
    {
        if (out->rns_mask & (1ULL << i))
        {
            RNS_ROW_UNOP(mod_eltwise_negate, out, in, i, out->base->N, out->base->mods[i]);
        }
    }
}

void polynomial_RNS_negate(RNS_Polynomial out, RNS_Polynomial in)
{
    polynomial_RNSc_negate((RNSc_Polynomial)out, (RNSc_Polynomial)in);
}

/* A row transforms in its own word: a smaller one is more coefficients per vector
   and less memory traffic. The plan carries the tables of every word its prime
   can be stored in; a length or an engine without vector kernels for one is the
   entry point's business, not this loop's. */
void polynomial_RNSc_to_RNS(RNS_Polynomial out, RNSc_Polynomial in)
{
    out->rns_mask = in->rns_mask;
    const uint64_t split_degree = out->base->split_degree, poly_size = out->base->N / split_degree;
    for (size_t i = 0; i < out->base->l; i++)
    {
        if (!(out->rns_mask & (1ULL << i)))
            continue;
        const ModWord word = rns_row_word(out->base, i);
        for (size_t k = 0; k < split_degree; k++)
            RNS_KERNEL(word, ntt_forward, row_at(rns_row(out, i), word, k * poly_size),
                       row_at(rns_row(in, i), word, k * poly_size), out->base->plans[i]);
    }
}

void polynomial_RNS_to_RNSc(RNSc_Polynomial out, RNS_Polynomial in)
{
    out->rns_mask = in->rns_mask;
    const uint64_t split_degree = out->base->split_degree, poly_size = out->base->N / split_degree;
    for (size_t i = 0; i < out->base->l; i++)
    {
        if (!(out->rns_mask & (1ULL << i)))
            continue;
        const ModWord word = rns_row_word(out->base, i);
        for (size_t k = 0; k < split_degree; k++)
            RNS_KERNEL(word, ntt_reverse, row_at(rns_row(out, i), word, k * poly_size),
                       row_at(rns_row(in, i), word, k * poly_size), out->base->plans[i]);
    }
}

void polynomial_RNSc_add_noise(RNSc_Polynomial out, RNSc_Polynomial in, double sigma)
{
    int64_t *noise_arr = (int64_t *)safe_aligned_malloc(out->base->N * sizeof(int64_t));
    for (size_t j = 0; j < out->base->N; j++)
    {
        noise_arr[j] = (int64_t)round(generate_normal_random(sigma));
    }
    /* The noise is drawn once and reduced per prime, so it lands in a buffer
       of that row's word and the add stays there too. */
    void *reduced = safe_aligned_malloc(out->base->N * sizeof(uint64_t));
    out->rns_mask = in->rns_mask;
    for (size_t i = 0; i < out->base->l; i++)
    {
        if (!(out->rns_mask & (1ULL << i)))
            continue;
        Modulus mod = out->base->mods[i];
        const ModWord word = rns_row_word(out->base, i);
        RNS_KERNEL(word, mod_eltwise_reduce_signed, reduced, noise_arr, out->base->N, mod);
        RNS_KERNEL(word, mod_eltwise_add, rns_row(out, i), rns_row(in, i), reduced, out->base->N,
                   mod);
    }
    free(reduced);
    free(noise_arr);
}

static RNS_BaseConversionParams init_conversion_params(RNS_Base base, uint64_t in_mask,
                                                       uint64_t out_mask, int exact)
{
    RNS_BaseConversionParams params = (RNS_BaseConversionParams)safe_malloc(sizeof(*params));
    params->in_mask = in_mask;
    params->out_mask = out_mask;
    params->exact = exact;
    params->inv_q = NULL;
    params->uM_mod_p = NULL;

    params->D = (uint32_t *)safe_malloc(sizeof(uint32_t) * base->l);
    params->P = (uint32_t *)safe_malloc(sizeof(uint32_t) * base->l);
    params->w = 0;
    params->v = 0;

    for (size_t i = 0; i < base->l; i++)
    {
        if (in_mask & (1ULL << i))
        {
            params->D[params->w++] = (uint32_t)i;
        }
    }

    for (size_t i = 0; i < base->l; i++)
    {
        if ((out_mask & (1ULL << i)) && !(in_mask & (1ULL << i)))
        {
            params->P[params->v++] = (uint32_t)i;
        }
    }

    if (params->v == 0)
    {
        params->Dhat = NULL;
        params->D_mod_p = NULL;
        params->exact = 0;
        return params;
    }

    assert(params->w > 0);

    params->Dhat = (uint64_t *)safe_malloc(sizeof(uint64_t) * params->w);
    for (size_t j = 0; j < params->w; j++)
    {
        uint64_t idx_j = params->D[j];
        Modulus mod_j = base->mods[idx_j];
        uint64_t q_j = mod_j->q;
        uint64_t prod = 1;
        for (size_t k = 0; k < params->w; k++)
        {
            if (k == j)
                continue;
            uint64_t idx_k = params->D[k];
            uint64_t q_k = base->mods[idx_k]->q;
            prod = mul_modq(prod, modq(q_k, mod_j), mod_j);
        }
        params->Dhat[j] = inverse_mod(prod, q_j);
    }

    params->D_mod_p = (uint64_t **)safe_malloc(sizeof(uint64_t *) * params->v);
    for (size_t i = 0; i < params->v; i++)
    {
        params->D_mod_p[i] = (uint64_t *)safe_malloc(sizeof(uint64_t) * params->w);
        uint64_t idx_i = params->P[i];
        Modulus mod_i = base->mods[idx_i];
        for (size_t j = 0; j < params->w; j++)
        {
            uint64_t prod = 1;
            for (size_t k = 0; k < params->w; k++)
            {
                if (k == j)
                    continue;
                uint64_t idx_k = params->D[k];
                uint64_t q_k = base->mods[idx_k]->q;
                prod = mul_modq(prod, modq(q_k, mod_i), mod_i);
            }
            params->D_mod_p[i][j] = prod;
        }
    }

    if (exact)
    {
        /* `polynomial_base_conversion_RNSc` recovers u by summing r_j/q_j
           over the input primes. Storing reciprocals makes that a multiply per
           residue instead of a divide; the extra rounding is far inside the
           margin the caller has to leave anyway. */
        params->inv_q = (double *)safe_malloc(sizeof(double) * params->w);
        for (size_t j = 0; j < params->w; j++)
        {
            params->inv_q[j] = 1.0 / (double)base->mods[params->D[j]]->q;
        }
        /* u stays below w, so the multiples of M that removing it can need
           fit in a table of w+1 entries per output prime. That keeps the
           removal to a lookup and a subtraction per coefficient, with no
           u * (M mod p_i) product to overflow 64 bits. */
        params->uM_mod_p = (uint64_t **)safe_malloc(sizeof(uint64_t *) * params->v);
        for (size_t i = 0; i < params->v; i++)
        {
            Modulus mod_i = base->mods[params->P[i]];
            uint64_t m_mod_p = 1;
            for (size_t j = 0; j < params->w; j++)
            {
                m_mod_p = mul_modq(m_mod_p, modq(base->mods[params->D[j]]->q, mod_i), mod_i);
            }
            params->uM_mod_p[i] = (uint64_t *)safe_malloc(sizeof(uint64_t) * (params->w + 1));
            uint64_t acc = 0;
            for (size_t u = 0; u <= params->w; u++)
            {
                params->uM_mod_p[i][u] = acc;
                acc = add_modq(acc, m_mod_p, mod_i->q);
            }
        }
    }

    return params;
}

RNS_BaseConversionParams init_base_conversion_params(RNS_Base base, uint64_t in_mask,
                                                     uint64_t out_mask)
{
    return init_conversion_params(base, in_mask, out_mask, 0);
}

RNS_BaseConversionParams init_base_conversion_params_exact(RNS_Base base, uint64_t in_mask,
                                                           uint64_t out_mask)
{
    return init_conversion_params(base, in_mask, out_mask, 1);
}

void free_base_conversion_params(RNS_BaseConversionParams params)
{
    if (params == NULL)
        return;
    if (params->D_mod_p != NULL)
    {
        for (size_t i = 0; i < params->v; i++)
        {
            free(params->D_mod_p[i]);
        }
        free(params->D_mod_p);
    }
    if (params->uM_mod_p != NULL)
    {
        for (size_t i = 0; i < params->v; i++)
        {
            free(params->uM_mod_p[i]);
        }
        free(params->uM_mod_p);
    }
    free(params->inv_q);
    if (params->Dhat != NULL)
    {
        free(params->Dhat);
    }
    free(params->D);
    free(params->P);
    free(params);
}

void polynomial_base_conversion_RNSc(RNSc_Polynomial out, RNSc_Polynomial in,
                                     RNS_BaseConversionParams params)
{
    assert(in->base->l == out->base->l);
    assert(in->base->N == out->base->N);

    uint64_t in_mask = in->rns_mask;
    uint64_t out_mask = out->rns_mask;

    // 1. Copy matching active RNS components from in to out (if not in-place)
    for (size_t i = 0; i < out->base->l; i++)
    {
        if ((in_mask & (1ULL << i)) && (out_mask & (1ULL << i)))
        {
            if (out != in)
            {
                RNS_ROW_COPY(out, in, i, out->base->N);
            }
        }
    }

    RNS_BaseConversionParams local_params = params;
    if (local_params == NULL)
    {
        local_params = init_base_conversion_params(in->base, in_mask, out_mask);
    }
    else
    {
        assert(local_params->in_mask == in_mask);
        assert(local_params->out_mask == out_mask);
    }

    uint32_t w = local_params->w;
    uint32_t v = local_params->v;
    uint32_t *D = local_params->D;
    uint32_t *P = local_params->P;
    uint64_t *Dhat = local_params->Dhat;
    uint64_t **D_mod_p = local_params->D_mod_p;

    if (v == 0)
    {
        out->rns_mask = out_mask;
        if (params == NULL)
        {
            free_base_conversion_params(local_params);
        }
        return;
    }

    // 2. Initialize the output target polynomial coefficients to zero
    for (size_t i = 0; i < v; i++)
    {
        uint64_t idx_i = P[i];
        RNS_ROW_ZERO(out, idx_i, out->base->N);
    }

    // 3. Perform Fast Base Extension
    void *scaled = safe_aligned_malloc(out->base->N * sizeof(uint64_t));
    void *reduced = safe_aligned_malloc(out->base->N * sizeof(uint64_t));
    const uint64_t N = out->base->N;
    /* The loop below writes x + u*M, not x (see arith.h). Recovering u costs
       no extra pass: the scaled residues r_j it already computes satisfy

           sum_j (r_j / q_j) = u + x/M,

       so the integer part of that sum is u -- provided x/M cannot reach 0 or
       1, which is the caller's guarantee. */
    double *overflow = NULL;
    if (local_params->exact)
    {
        overflow = (double *)safe_aligned_malloc(N * sizeof(double));
        for (uint64_t c = 0; c < N; c++)
            overflow[c] = 0.0;
    }

    for (size_t j = 0; j < w; j++)
    {
        uint64_t idx_j = D[j];
        Modulus mod_j = in->base->mods[idx_j];
        // the scaled residue is still mod p_j, so it keeps that row's word
        const ModWord word_j = rns_row_word(in->base, idx_j);
        RNS_KERNEL(word_j, mod_eltwise_scale, scaled, rns_row(in, idx_j), Dhat[j], N, mod_j);

        /* This prime's term r_j/q_j in that sum. */
        if (overflow != NULL)
            RNS_KERNEL(word_j, mod_basecvt_accumulate, overflow, scaled, local_params->inv_q[j], N);

        for (size_t i = 0; i < v; i++)
        {
            uint64_t idx_i = P[i];
            Modulus mod_i = out->base->mods[idx_i];
            /* Here the modulus changes, and with it possibly the word: this
               reduction is the only step in the conversion that changes it. */
            const ModWord word_i = rns_row_word(out->base, idx_i);
            reduce_words(reduced, word_i, scaled, word_j, N, mod_i);
            RNS_KERNEL(word_i, mod_eltwise_fma, rns_row(out, idx_i), reduced, D_mod_p[i][j], N,
                       mod_i);
        }
    }

    /* Subtract u*M from every row the conversion wrote, leaving x. */
    if (overflow != NULL)
    {
#ifndef NDEBUG
        for (uint64_t c = 0; c < N; c++)
            assert((size_t)overflow[c] <= w);
#endif
        for (size_t i = 0; i < v; i++)
        {
            const uint64_t idx_i = P[i];
            Modulus mod_i = out->base->mods[idx_i];
            const uint64_t *uM = local_params->uM_mod_p[i];
            RNS_KERNEL(rns_row_word(out->base, idx_i), mod_basecvt_sub_indexed, rns_row(out, idx_i),
                       overflow, uM, w + 1, N, mod_i);
        }
        free(overflow);
    }

    free(scaled);
    free(reduced);

    if (params == NULL)
    {
        free_base_conversion_params(local_params);
    }

    out->rns_mask = out_mask;
}

void polynomial_RNSc_mod_reduce_lifted(RNSc_Polynomial out, RNSc_Polynomial in, uint64_t idx)
{
    for (size_t i = 0; i < out->base->l; i++)
    {
        if (!(out->rns_mask & (1ULL << i)))
            continue;
        if (i == idx)
        {
            // the source is already the residue mod p_idx, so reducing mod
            // p_i (== p_idx) is the identity: copy instead of Barrett
            if (rns_row(out, i) != rns_row(in, idx))
                RNS_ROW_COPY(out, in, i, out->base->N);
        }
        else
        {
            reduce_words(rns_row(out, i), rns_row_word(out->base, i), rns_row(in, idx),
                         rns_row_word(in->base, idx), out->base->N, out->base->mods[i]);
        }
    }
}

void polynomial_RNSc_mod_reduce_lifted_centered(RNSc_Polynomial out, RNSc_Polynomial in,
                                                uint64_t idx)
{
    const uint64_t q_in = in->base->mods[idx]->q;
    for (size_t i = 0; i < out->base->l; i++)
    {
        if (!(out->rns_mask & (1ULL << i)))
            continue;
        if (i == idx)
        {
            if (rns_row(out, i) != rns_row(in, idx))
                RNS_ROW_COPY(out, in, i, out->base->N);
        }
        else
        {
            reduce_centered_words(rns_row(out, i), rns_row_word(out->base, i), rns_row(in, idx),
                                  rns_row_word(in->base, idx), q_in, out->base->N,
                                  out->base->mods[i]);
        }
    }
}

// Row `k` of `in` reduced modulo prime `i` of `base`, read as a centered
// residue if `centered`, into `buf` in row i's word.
static void lift_row(void *buf, RNSc_Polynomial in, size_t k, RNS_Base base, size_t i,
                     bool centered)
{
    const ModWord to = rns_row_word(base, i), from = rns_row_word(in->base, k);
    if (centered)
        reduce_centered_words(buf, to, rns_row(in, k), from, in->base->mods[k]->q, base->N,
                              base->mods[i]);
    else
        reduce_words(buf, to, rns_row(in, k), from, base->N, base->mods[i]);
}

// One term of a row combination: residue `prime` of `p` times `factor`.
typedef struct
{
    RNSc_Polynomial p;
    size_t prime;
    uint64_t factor;
} RowTerm;

// Row `i` of `out` as the sum of the `m` terms, each lifted to p_i (centered
// if `centered`), by the fused kernel. Returns false, writing nothing, when a
// row involved is not of 64-bit words or the engine has no body for these moduli.
static bool combine_row(RNSc_Polynomial out, size_t i, const RowTerm *terms, uint64_t m,
                        bool centered)
{
    RNS_Base base = out->base;
    const uint64_t *rows[MOD_COMBINATION_MAX_TERMS];
    uint64_t q_in[MOD_COMBINATION_MAX_TERMS], scale[MOD_COMBINATION_MAX_TERMS];
    if (rns_row_word(base, i) != MOD_WORD_64 || m > MOD_COMBINATION_MAX_TERMS)
        return false;
    for (uint64_t t = 0; t < m; t++)
    {
        if (rns_row_word(terms[t].p->base, terms[t].prime) != MOD_WORD_64)
            return false;
        rows[t] = terms[t].p->rows64[terms[t].prime];
        q_in[t] = terms[t].p->base->mods[terms[t].prime]->q;
        scale[t] = terms[t].factor;
    }
    if (m == 0)
    {
        RNS_ROW_ZERO(out, i, base->N);
        return true;
    }
    return mod_eltwise_lifted_combination(out->rows64[i], rows, q_in, scale, m, centered, base->N,
                                          base->mods[i]);
}

// combine_row over the residues of `in` in `mask`, row i's factors in
// `factors` (as polynomial_RNSc_lifted_combination takes them).
static bool lifted_combination_row(RNSc_Polynomial out, size_t i, RNSc_Polynomial in, uint64_t mask,
                                   const uint64_t *factors, bool centered)
{
    const uint64_t l = out->base->l;
    RowTerm terms[MOD_COMBINATION_MAX_TERMS];
    uint64_t m = 0;
    for (size_t k = 0; k < l; k++)
    {
        const uint64_t factor = (mask >> k) & 1 ? factors[k * l + i] : 0;
        if (!factor)
            continue;
        if (m == MOD_COMBINATION_MAX_TERMS)
            return false;
        terms[m++] = (RowTerm){in, k, factor};
    }
    return combine_row(out, i, terms, m, centered);
}

void polynomial_RNSc_lifted_combination(RNSc_Polynomial out, RNSc_Polynomial in, uint64_t mask,
                                        const uint64_t *factors, bool centered)
{
    RNS_Base base = out->base;
    const uint64_t N = base->N, l = base->l;
    assert(out != in && (in->rns_mask & mask) == mask);
    void *lifted = NULL;
    for (size_t i = 0; i < l; i++)
    {
        if (!(out->rns_mask & (1ULL << i)))
            continue;
        if (lifted_combination_row(out, i, in, mask, factors, centered))
            continue;
        // Term by term: lift, then multiply-add.
        if (!lifted)
            lifted = mempool_aligned_malloc(N * sizeof(uint64_t));
        RNS_ROW_ZERO(out, i, N);
        for (size_t k = 0; k < l; k++)
        {
            const uint64_t factor = (mask >> k) & 1 ? factors[k * l + i] : 0;
            if (!factor)
                continue;
            // Row i of `in` already holds the residue modulo p_i, centered or not.
            void *term = rns_row(in, i);
            if (k != i)
            {
                lift_row(lifted, in, k, base, i, centered);
                term = lifted;
            }
            RNS_KERNEL(rns_row_word(base, i), mod_eltwise_fma, rns_row(out, i), term, factor, N,
                       base->mods[i]);
        }
    }
    if (lifted)
        mempool_free(lifted, N * sizeof(uint64_t));
}

void polynomial_RNSc_mod_reduce(RNSc_Polynomial out, RNSc_Polynomial in)
{
    for (size_t i = 0; i < out->base->l; i++)
    {
        if (out->rns_mask & (1ULL << i))
        {
            RNS_ROW_COPY(out, in, i, out->base->N);
        }
    }
}

// Digit `level` of residue `idx` plus `offset` mod its prime, broadcast to
// every active row of `out`.
static void decompose_digit(RNSc_Polynomial out, RNSc_Polynomial in, uint64_t idx,
                            uint64_t log_base, uint64_t level, uint64_t offset)
{
    const uint64_t N = out->base->N;
    const ModWord word = rns_row_word(in->base, (size_t)idx);
    void *digit = mempool_aligned_malloc(N * word);
    const uint64_t mask = (1ULL << log_base) - 1;
    const uint64_t shift = log_base * level;
    const uint64_t q = in->base->mods[idx]->q;
    assert(in->rns_mask & (1ULL << idx));
    assert(offset < q);
    if (offset)
        RNS_ROW_BODY(word, rns_row_digit_offset, digit, rns_row(in, idx), shift, mask, offset, q,
                     N);
    else
        RNS_ROW_BODY(word, rns_row_digit, digit, rns_row(in, idx), shift, mask, N);
    /* The digit is below 2^log_base and so below every prime, which is why one
       array serves every row: no reduction, just a store in the row's word. */
    for (size_t i = 0; i < out->base->l; i++)
    {
        if (out->rns_mask & (1ULL << i))
        {
            assert((1ULL << log_base) <= out->base->mods[i]->q);
            convert_words(rns_row(out, i), rns_row_word(out->base, i), digit, word, N);
        }
    }
    mempool_free(digit, N * word);
}

void polynomial_RNSc_decompose_digit(RNSc_Polynomial out, RNSc_Polynomial in, uint64_t idx,
                                     uint64_t log_base, uint64_t level)
{
    decompose_digit(out, in, idx, log_base, level, 0);
}

void polynomial_RNSc_decompose_digit_rounded(RNSc_Polynomial out, RNSc_Polynomial in, uint64_t idx,
                                             uint64_t log_base, uint64_t level, uint64_t dropped)
{
    assert(level >= dropped);
    decompose_digit(out, in, idx, log_base, level, dropped ? 1ULL << (log_base * dropped - 1) : 0);
}

void polynomial_RNSc_decompose_digit_balanced(RNSc_Polynomial out, RNSc_Polynomial in, uint64_t idx,
                                              uint64_t log_base, uint64_t level, uint64_t dropped)
{
    const uint64_t N = out->base->N;
    const uint64_t q = in->base->mods[idx]->q;
    const uint64_t bits = (uint64_t)(64 - __builtin_clzll(q));
    const uint64_t digits = (bits + log_base - 1) / log_base;
    assert(in->rns_mask & (1ULL << idx));
    assert(log_base > 0 && dropped <= level && level < digits);

    // The offset turns the digits below and at `level` into unsigned ones
    // (half a base each), and those under `dropped` into the rounding of what
    // they leave out (half their span). The top digit gets no offset of its
    // own, so it absorbs the carry and the value stays exact. Every offset is
    // below 2^(log_base * (digits - 1)) < q, so nothing overflows.
    const int64_t half = (int64_t)1 << (log_base - 1);
    const uint64_t top = digits - 1;
    int64_t offset = dropped ? (int64_t)1 << (log_base * dropped - 1) : 0;
    for (uint64_t j = dropped; j <= level && j < top; j++)
        offset += half << (log_base * j);
    const int64_t mask = level < top ? (int64_t)((1ULL << log_base) - 1) : -1;

    const ModWord word = rns_row_word(in->base, (size_t)idx);
    void *digit = mempool_aligned_malloc(N * word);
    RNS_ROW_BODY(word, rns_row_digit_balanced, digit, rns_row(in, idx), q, offset, log_base * level,
                 mask, level < top ? half : 0, N);
    // A digit may be negative, so unlike the unsigned one it takes the row's
    // prime added when it is. It is at most 2^(log_base - 1) in absolute
    // value, below every prime that fits an unsigned digit.
    for (size_t i = 0; i < out->base->l; i++)
    {
        if (out->rns_mask & (1ULL << i))
        {
            const uint64_t p = out->base->mods[i]->q;
            assert((1ULL << log_base) <= p);
            store_small_signed(rns_row(out, i), rns_row_word(out->base, i), digit, word, p, N);
        }
    }
    mempool_free(digit, N * word);
}

void polynomial_RNSc_decompose_small(RNSc_Polynomial out, RNSc_Polynomial in, uint64_t log_base,
                                     uint64_t level)
{
    int last_active = rns_mask_get_last_active_index(in->rns_mask);
    assert(last_active >= 0);
    polynomial_RNSc_decompose_digit(out, in, (uint64_t)last_active, log_base, level);
}

void polynomial_RNSc_to_multiprecision(RNSc_Polynomial out, RNSc_Polynomial in, uint64_t log_base,
                                       uint64_t level)
{
    polynomial_RNSc_decompose_small(out, in, log_base, level);
}

void polynomial_RNS_hash_update(void *state, RNS_Polynomial p)
{
    // Rows go in ascending prime value, the one order every process agrees
    // on: a prime's base index is the order this process built its rings in.
    // Each pass takes the smallest prime left, which is the lowest index
    // when the base already ascends.
    uint64_t left = p->rns_mask;
    while (left)
    {
        size_t next = (size_t)__builtin_ctzll(left);
        for (uint64_t rest = left & (left - 1); rest; rest &= rest - 1)
        {
            const size_t i = (size_t)__builtin_ctzll(rest);
            if (p->base->mods[i]->q < p->base->mods[next]->q)
                next = i;
        }
        // one update per row, over the row as it is stored
        hash_stream_update(state, (const uint8_t *)rns_row(p, next),
                           p->base->N * rns_row_word(p->base, next));
        left &= ~(1ULL << next);
    }
}

void polynomial_RNS_get_hash(uint64_t *out, RNS_Polynomial p)
{
    // a hash_stream state is a blake3_hasher (hash_stream_size), so it can
    // live on the stack here
    blake3_hasher hasher;
    hash_stream_init(&hasher);
    polynomial_RNS_hash_update(&hasher, p);
    hash_stream_digest(&hasher, (uint8_t *)out);
}

uint64_t *polynomial_RNS_get_hash_p(RNS_Polynomial p)
{
    uint64_t *out = (uint64_t *)safe_malloc(4 * sizeof(uint64_t));
    polynomial_RNS_get_hash(out, p);
    return out;
}

void polynomial_floor_division_RNSc_wo_free(RNSc_Polynomial out, uint64_t divide_mask)
{
    uint64_t mask = divide_mask & out->rns_mask;
    if (mask == 0)
        return;

    const uint64_t N = out->base->N;
    /* The dropped row is reduced into each surviving one; that reduce is the
       only step that crosses a modulus, so it is the only one that can change
       the word. The subtract and the scale stay in the destination's. */
    void *tmp = safe_aligned_malloc(N * sizeof(uint64_t));

    for (size_t idx = 0; idx < out->base->l; idx++)
    {
        if (mask & (1ULL << idx))
        {
            const uint64_t p = out->base->mods[idx]->q;
            for (size_t i = 0; i < out->base->l; i++)
            {
                if (out->rns_mask & (1ULL << i))
                {
                    if (i == idx)
                        continue;
                    const uint64_t q = out->base->mods[i]->q;
                    const uint64_t inv_p = inverse_mod(p, q);
                    Modulus mod_i = out->base->mods[i];
                    const ModWord word = rns_row_word(out->base, i);
                    void *row = rns_row(out, i);
                    reduce_words(tmp, word, rns_row(out, idx), rns_row_word(out->base, idx), N,
                                 mod_i);
                    RNS_KERNEL(word, mod_eltwise_sub, row, row, tmp, N, mod_i);
                    RNS_KERNEL(word, mod_eltwise_scale, row, row, inv_p, N, mod_i);
                }
            }
            RNS_ROW_ZERO(out, idx, N);
            out->rns_mask &= ~(1ULL << idx);
        }
    }
    free(tmp);
}

// Row i of `out` divided by the prime of row idx, rounding: row idx already
// holds x + floor(p/2) mod p, and the two may differ in word, so the reduce
// goes through `tmp`, a buffer of N words of any size.
static void round_division_row(RNSc_Polynomial out, size_t idx, size_t i, void *tmp)
{
    const uint64_t N = out->base->N;
    const uint64_t p = out->base->mods[idx]->q, half_p = p / 2;
    const uint64_t q = out->base->mods[i]->q;
    const uint64_t inv_p = inverse_mod(p, q);
    const uint64_t half_p_mod_q = half_p % q;
    Modulus mod_i = out->base->mods[i];
    const ModWord word = rns_row_word(out->base, i);
    void *row = rns_row(out, i);
    reduce_words(tmp, word, rns_row(out, idx), rns_row_word(out->base, idx), N, mod_i);
    RNS_KERNEL(word, mod_eltwise_add_scalar, row, row, half_p_mod_q, N, mod_i);
    RNS_KERNEL(word, mod_eltwise_sub, row, row, tmp, N, mod_i);
    RNS_KERNEL(word, mod_eltwise_scale, row, row, inv_p, N, mod_i);
}

// Each prime that leaves divides every row after it in turn, so a row that
// leaves later is first divided by the ones before it.
void polynomial_round_division_RNSc_prepare(RNSc_Polynomial out, uint64_t divide_mask)
{
    const uint64_t mask = divide_mask & out->rns_mask;
    if (mask == 0)
        return;
    const uint64_t N = out->base->N;
    void *tmp = safe_aligned_malloc(N * sizeof(uint64_t));
    for (size_t idx = 0; idx < out->base->l; idx++)
    {
        if (!(mask & (1ULL << idx)))
            continue;
        const uint64_t half_p = out->base->mods[idx]->q / 2;
        RNS_ROW_SCALAROP(mod_eltwise_add_scalar, out, out, half_p, idx, N, out->base->mods[idx]);
        for (size_t i = idx + 1; i < out->base->l; i++)
        {
            if (mask & (1ULL << i))
                round_division_row(out, idx, i, tmp);
        }
    }
    free(tmp);
}

void polynomial_round_division_RNSc_rows(RNSc_Polynomial out, uint64_t divide_mask, uint64_t rows)
{
    const uint64_t mask = divide_mask & out->rns_mask;
    const uint64_t staying = rows & out->rns_mask & ~mask;
    if (mask == 0 || staying == 0)
        return;
    const uint64_t N = out->base->N;
    void *tmp = safe_aligned_malloc(N * sizeof(uint64_t));
    for (size_t i = 0; i < out->base->l; i++)
    {
        if (!(staying & (1ULL << i)))
            continue;
        for (size_t idx = 0; idx < out->base->l; idx++)
        {
            if (mask & (1ULL << idx))
                round_division_row(out, idx, i, tmp);
        }
    }
    free(tmp);
}

void polynomial_round_division_RNSc_finish(RNSc_Polynomial out, uint64_t divide_mask)
{
    const uint64_t mask = divide_mask & out->rns_mask;
    for (size_t idx = 0; idx < out->base->l; idx++)
    {
        if (mask & (1ULL << idx))
            RNS_ROW_ZERO(out, idx, out->base->N);
    }
    out->rns_mask &= ~mask;
}

// The product of the primes in `mask` other than `skip`, modulo `mod`.
static uint64_t product_of_primes_mod(RNS_Base base, uint64_t mask, size_t skip, Modulus mod)
{
    uint64_t f = 1;
    for (size_t m = 0; m < base->l; m++)
        if (m != skip && (mask & (1ULL << m)))
            f = mul_modq(f, modq(base->mods[m]->q, mod), mod);
    return f;
}

void polynomial_mod_down_RNSc_prepare(RNSc_Polynomial out, uint64_t divide_mask)
{
    const uint64_t mask = divide_mask & out->rns_mask;
    for (size_t k = 0; k < out->base->l; k++)
    {
        if (!(mask & (1ULL << k)))
            continue;
        Modulus mod = out->base->mods[k];
        const uint64_t inverse =
            inverse_mod(product_of_primes_mod(out->base, mask, k, mod), mod->q);
        RNS_ROW_SCALAROP(mod_eltwise_scale, out, out, inverse, k, out->base->N, mod);
    }
}

void polynomial_mod_down_RNSc_rows(RNSc_Polynomial out, RNSc_Polynomial in, RNSc_Polynomial addend,
                                   uint64_t divide_mask, uint64_t rows)
{
    RNS_Base base = in->base;
    const uint64_t mask = divide_mask & in->rns_mask, l = base->l, N = base->N;
    const uint64_t staying = rows & in->rns_mask & ~mask;
    if (mask == 0 || staying == 0)
        return;
    // Row i becomes (x_i - [x]_P lifted) P^-1 (+ the addend), and the lift's
    // factor (P/p_k) times P^-1 is p_k^-1: one combination of the row itself,
    // the prepared rows that leave and the addend's row.
    uint64_t factors[l * l];
    for (size_t i = 0; i < l; i++)
    {
        if (!(staying & (1ULL << i)))
            continue;
        Modulus mod = base->mods[i];
        RowTerm terms[MOD_COMBINATION_MAX_TERMS];
        uint64_t m = 0;
        const uint64_t p_inverse = inverse_mod(product_of_primes_mod(base, mask, l, mod), mod->q);
        terms[m++] = (RowTerm){in, i, p_inverse};
        for (size_t k = 0; k < l; k++)
        {
            factors[k * l + i] =
                (mask & (1ULL << k))
                    ? negate_modq(inverse_mod(modq(base->mods[k]->q, mod), mod->q), mod->q)
                    : 0;
            if (factors[k * l + i] && m < MOD_COMBINATION_MAX_TERMS)
                terms[m++] = (RowTerm){in, k, factors[k * l + i]};
        }
        if (addend && m < MOD_COMBINATION_MAX_TERMS)
            terms[m++] = (RowTerm){addend, i, 1};
        if (m == 1 + (uint64_t)__builtin_popcountll(mask) + (addend != NULL) &&
            combine_row(out, i, terms, m, true))
            continue;
        // Term by term, as the combination falls back to.
        RNSc_Polynomial lift = (RNSc_Polynomial)polynomial_new_RNS_polynomial(N, 1ULL << i, base);
        polynomial_RNSc_lifted_combination(lift, in, mask, factors, true);
        RNS_ROW_SCALAROP(mod_eltwise_scale, out, in, p_inverse, i, N, mod);
        RNS_ROW_BINOP(mod_eltwise_add, out, out, lift, i, N, mod);
        if (addend)
            RNS_ROW_BINOP(mod_eltwise_add, out, out, addend, i, N, mod);
        free_RNS_polynomial((RNS_Polynomial)lift);
    }
}

void polynomial_round_division_RNSc_wo_free(RNSc_Polynomial out, uint64_t divide_mask)
{
    polynomial_round_division_RNSc_prepare(out, divide_mask);
    polynomial_round_division_RNSc_rows(out, divide_mask, out->rns_mask);
    polynomial_round_division_RNSc_finish(out, divide_mask);
}

RNS_Polynomial polynomial_RNS_view(struct _RNS_Polynomial *storage, RNS_Polynomial p, uint64_t mask)
{
    *storage = *p;
    storage->rns_mask = p->rns_mask & mask;
    return storage;
}

void polynomial_floor_division_RNSc(RNSc_Polynomial out)
{
    int last_active = rns_mask_get_last_active_index(out->rns_mask);
    if (last_active >= 0)
    {
        polynomial_floor_division_RNSc_wo_free(out, 1ULL << last_active);
    }
}

void polynomial_round_division_RNSc(RNSc_Polynomial out)
{
    int last_active = rns_mask_get_last_active_index(out->rns_mask);
    if (last_active >= 0)
    {
        polynomial_round_division_RNSc_wo_free(out, 1ULL << last_active);
    }
}

void polynomial_RNSc_permute_rows(RNSc_Polynomial out, RNSc_Polynomial in, uint64_t gen,
                                  uint64_t rows)
{
    assert(out != in);
    const uint64_t N = out->base->N, split_degree = out->base->split_degree;
    int split_degree_log = 0;
    while ((1ULL << split_degree_log) < split_degree)
        split_degree_log++;
    const uint64_t poly_size = out->base->N / out->base->split_degree;
    assert(gen < 2 * N);
    assert(gen > 0);
    assert((rows & ~in->rns_mask) == 0);

    for (size_t j = 0; j < out->base->l; j++)
    {
        if (!(rows & (1ULL << j)))
            continue;
        RNS_ROW_BODY(rns_row_word(in->base, j), rns_row_permute, rns_row(out, j), rns_row(in, j),
                     gen, N, split_degree, split_degree_log, poly_size, out->base->mods[j]->q);
    }
}

void polynomial_RNSc_permute(RNSc_Polynomial out, RNSc_Polynomial in, uint64_t gen)
{
    assert(out != in);
    polynomial_RNS_zero((RNS_Polynomial)out);
    out->rns_mask = in->rns_mask;
    polynomial_RNSc_permute_rows(out, in, gen, in->rns_mask);
    for (size_t j = 0; j < out->base->l; j++)
    {
        if (!(out->rns_mask & (1ULL << j)))
            RNS_ROW_ZERO(out, j, out->base->N);
    }
}

// Position p holds P(psi^(2 brv(p) + 1)); P(X) -> P(X^gen) takes position p
// to the position holding that point raised to `gen`.
void polynomial_RNS_automorphism_index(uint32_t *idx, uint64_t N, uint64_t gen)
{
    assert(gen < 2 * N && (gen & 1));
    uint64_t log_n = 0;
    while ((1ULL << log_n) < N)
        log_n++;
    const uint64_t mask_2n = 2 * N - 1;
    for (uint64_t p = 0; p < N; p++)
    {
        const uint64_t point = (2 * arith_bit_reverse(p, log_n) + 1) * gen & mask_2n;
        idx[p] = (uint32_t)arith_bit_reverse(point >> 1, log_n);
    }
}

void polynomial_RNS_permute_rows(RNS_Polynomial out, RNS_Polynomial in, const uint32_t *idx,
                                 uint64_t rows)
{
    assert(out != in);
    assert(out->base == in->base && out->base->split_degree == 1);
    assert((rows & ~in->rns_mask) == 0);
    const uint64_t N = out->base->N;
    for (size_t j = 0; j < out->base->l; j++)
    {
        if (!(rows & (1ULL << j)))
            continue;
        RNS_ROW_BODY(rns_row_word(out->base, j), rns_row_gather, rns_row(out, j), rns_row(in, j),
                     idx, N);
    }
}

void polynomial_RNS_permute(RNS_Polynomial out, RNS_Polynomial in, const uint32_t *idx)
{
    out->rns_mask = in->rns_mask;
    polynomial_RNS_permute_rows(out, in, idx, in->rns_mask);
    for (size_t j = 0; j < out->base->l; j++)
    {
        if (!(out->rns_mask & (1ULL << j)))
            RNS_ROW_ZERO(out, j, out->base->N);
    }
}

// a * w mod q for a below 2^64 and w below q < 2^63, with wp = floor(w 2^64 / q).
static inline uint64_t shoup_mul_mod(uint64_t a, uint64_t w, uint64_t wp, uint64_t q)
{
    const uint64_t hi = (uint64_t)(((unsigned __int128)a * wp) >> 64);
    const uint64_t r = a * w - hi * q;
    return r >= q ? r - q : r;
}

static inline uint64_t shoup_constant(uint64_t w, uint64_t q)
{
    return (uint64_t)(((unsigned __int128)w << 64) / q);
}

// Garner: the mixed-radix digits a_i < q_i, x = a_0 + a_1 q_0 + a_2 q_0 q_1 +
// ..., of the value with residues x_i, as
// a_i = (((x_i - a_0) q_0^-1 - a_1) q_1^-1 - ...) mod q_i.
static void rns_mixed_radix_digits(uint64_t *a, const uint64_t *x, const uint64_t *q,
                                   const uint64_t *one_p, const uint64_t *inv,
                                   const uint64_t *inv_p, uint64_t L)
{
    for (uint64_t i = 0; i < L; i++)
    {
        uint64_t t = x[i];
        for (uint64_t j = 0; j < i; j++)
        {
            const uint64_t aj = shoup_mul_mod(a[j], 1, one_p[i], q[i]);
            t = t >= aj ? t - aj : t + q[i] - aj;
            t = shoup_mul_mod(t, inv[j * L + i], inv_p[j * L + i], q[i]);
        }
        a[i] = t;
    }
}

// out[k] = scale * the centered value at row position k, which is coefficient
// k only when split_degree is 1.
static void centered_doubles_in_row_order(double *out, RNSc_Polynomial in, double scale)
{
    const uint64_t N = in->base->N;
    uint64_t L = 0, idx[64];
    for (size_t j = 0; j < in->base->l; j++)
        if (in->rns_mask & (1ULL << j))
            idx[L++] = j;

    // One prime: the residue is the value.
    if (L == 1)
    {
        const uint64_t q = in->base->mods[idx[0]]->q, half = (q - 1) / 2;
        const ModWord word = rns_row_word(in->base, idx[0]);
        void *row = rns_row(in, idx[0]);
        uint64_t k = 0;
#if VFHE_HAVE_AVX512IFMA
        // AVX-512DQ (on every IFMA CPU) converts 8 int64 to double at a time.
        const __m512i qv = _mm512_set1_epi64((long long)q);
        const __m512i hv = _mm512_set1_epi64((long long)half);
        const __m512d sv = _mm512_set1_pd(scale);
        for (; k + 8 <= N; k += 8)
        {
            const void *at = row_at(row, word, k);
            __m512i x = word == MOD_WORD_16   ? _mm512_cvtepu16_epi64(_mm_loadu_si128(at))
                        : word == MOD_WORD_32 ? _mm512_cvtepu32_epi64(_mm256_loadu_si256(at))
                                              : _mm512_loadu_si512(at);
            x = _mm512_mask_sub_epi64(x, _mm512_cmpgt_epu64_mask(x, hv), x, qv);
            _mm512_storeu_pd(out + k, _mm512_mul_pd(_mm512_cvtepi64_pd(x), sv));
        }
#endif
        RNS_WITH_WORD(word, T, {
            const T *words = row;
            for (; k < N; k++)
            {
                const uint64_t x = words[k];
                out[k] = (double)(x > half ? (int64_t)(x - q) : (int64_t)x) * scale;
            }
        });
        return;
    }

    uint64_t *q = (uint64_t *)safe_malloc(L * sizeof(uint64_t));
    uint64_t *one_p = (uint64_t *)safe_malloc(L * sizeof(uint64_t));
    uint64_t *inv = (uint64_t *)safe_malloc(L * L * sizeof(uint64_t));
    uint64_t *inv_p = (uint64_t *)safe_malloc(L * L * sizeof(uint64_t));
    uint64_t *residues = (uint64_t *)safe_aligned_malloc(L * N * sizeof(uint64_t));
    uint64_t *x = (uint64_t *)safe_malloc(L * sizeof(uint64_t));
    uint64_t *a = (uint64_t *)safe_malloc(L * sizeof(uint64_t));
    uint64_t *half = (uint64_t *)safe_malloc(L * sizeof(uint64_t));
    for (uint64_t i = 0; i < L; i++)
    {
        q[i] = in->base->mods[idx[i]]->q;
        one_p[i] = shoup_constant(1, q[i]);
        for (uint64_t j = 0; j < i; j++)
        {
            inv[j * L + i] = inverse_mod(q[j] % q[i], q[i]);
            inv_p[j * L + i] = shoup_constant(inv[j * L + i], q[i]);
        }
        // Widen each row to 64 bits once, so the loop below has one type.
        convert_words(&residues[i * N], MOD_WORD_64, rns_row(in, idx[i]),
                      rns_row_word(in->base, idx[i]), N);
    }
    // (Q - 1) / 2 is (q_i - 1) / 2 modulo each q_i; values above it are
    // negative.
    for (uint64_t i = 0; i < L; i++)
        x[i] = (q[i] - 1) / 2;
    rns_mixed_radix_digits(half, x, q, one_p, inv, inv_p, L);

    for (uint64_t k = 0; k < N; k++)
    {
        for (uint64_t i = 0; i < L; i++)
            x[i] = residues[i * N + k];
        rns_mixed_radix_digits(a, x, q, one_p, inv, inv_p, L);
        int negative = 0;
        for (uint64_t i = L; i-- > 0;)
        {
            if (a[i] != half[i])
            {
                negative = a[i] > half[i];
                break;
            }
        }
        // A negative value is -((Q - 1 - x) + 1); Q - 1 has digits q_i - 1, so
        // no borrows. Evaluating non-negative digits from the top keeps the
        // error relative to the value, not to Q.
        double v = 0.0;
        for (uint64_t i = L; i-- > 0;)
            v = v * (double)q[i] + (double)(negative ? q[i] - 1 - a[i] : a[i]);
        out[k] = (negative ? -(v + 1.0) : v) * scale;
    }
    free(q);
    free(one_p);
    free(inv);
    free(inv_p);
    free(residues);
    free(x);
    free(a);
    free(half);
}

void polynomial_RNSc_to_centered_doubles(double *out, RNSc_Polynomial in, double scale)
{
    const uint64_t N = in->base->N, split_degree = in->base->split_degree;
    if (split_degree == 1)
    {
        centered_doubles_in_row_order(out, in, scale);
        return;
    }
    // A split row holds coefficient j at (j % split_degree) * poly_size +
    // j / split_degree.
    const uint64_t poly_size = N / split_degree, mod_mask = split_degree - 1;
    double *by_position = (double *)safe_aligned_malloc(N * sizeof(double));
    centered_doubles_in_row_order(by_position, in, scale);
    for (uint64_t j = 0; j < N; j++)
        out[j] = by_position[(j & mod_mask) * poly_size + j / split_degree];
    free(by_position);
}

void polynomial_int_permute_mod_Q(IntPolynomial out, IntPolynomial in, uint64_t gen)
{
    const uint64_t N = in->N;
    uint64_t idx = 0;
    for (size_t i = 0; i < N; i++)
    {
        out->coeffs[idx] = in->coeffs[i];
        idx = (idx + gen) % N;
    }
}

void polynomial_RNSc_mul_by_xai(RNSc_Polynomial out, RNSc_Polynomial in, uint64_t a)
{
    assert(in != out);
    assert(out->base->split_degree == 1);
    const uint64_t N = out->base->N;
    a &= ((N << 1) - 1);
    if (a == 0)
    {
        polynomial_copy_RNSc_polynomial(out, in);
        return;
    }
    out->rns_mask = in->rns_mask;
    for (size_t j = 0; j < out->base->l; j++)
    {
        if (!(out->rns_mask & (1ULL << j)))
            continue;
        Modulus mod = in->base->mods[j];
        RNS_ROW_BODY(rns_row_word(out->base, j), rns_row_mul_by_xai, rns_row(out, j),
                     rns_row(in, j), a, N, mod);
    }
}

void polynomial_RNSc_mul_by_xai_minus1(RNSc_Polynomial out, RNSc_Polynomial in, uint64_t a)
{
    assert(in != out);
    assert(out->base->split_degree == 1);
    const uint64_t N = out->base->N;
    a &= ((N << 1) - 1);
    out->rns_mask = in->rns_mask;
    if (a == 0)
    {
        // x^0 - 1 == 0
        for (size_t j = 0; j < out->base->l; j++)
        {
            RNS_ROW_ZERO(out, j, N);
        }
        return;
    }
    for (size_t j = 0; j < out->base->l; j++)
    {
        if (!(out->rns_mask & (1ULL << j)))
            continue;
        Modulus mod = in->base->mods[j];
        RNS_ROW_BODY(rns_row_word(out->base, j), rns_row_mul_by_xai_minus1, rns_row(out, j),
                     rns_row(in, j), a, N, mod);
    }
}

void polynomial_int_decompose_i(IntPolynomial out, IntPolynomial in, uint64_t Bg_bit, uint64_t l,
                                uint64_t q, uint64_t bit_size, uint64_t i)
{
    const uint64_t N = in->N;
    const uint64_t h_mask = (1UL << Bg_bit) - 1;
    const uint64_t h_bit = bit_size - (i + 1) * Bg_bit;
    uint64_t offset = 1ULL << (bit_size - l * Bg_bit - 1);
    for (size_t c = 0; c < N; c++)
    {
        const uint64_t coeff_off = in->coeffs[c] + offset;
        out->coeffs[c] = (coeff_off >> h_bit) & h_mask;
    }
}

IntPolynomial polynomial_new_int_polynomial(uint64_t N)
{
    IntPolynomial res;
    res = (IntPolynomial)safe_malloc(sizeof(*res));
    res->coeffs = (uint64_t *)safe_aligned_malloc(sizeof(uint64_t) * N);
    res->N = N;
    return res;
}

IntPolynomial *polynomial_new_int_polynomial_array(uint64_t size, uint64_t N)
{
    IntPolynomial *res = (IntPolynomial *)safe_malloc(sizeof(IntPolynomial) * size);
    for (size_t i = 0; i < size; i++)
    {
        res[i] = polynomial_new_int_polynomial(N);
    }
    return res;
}

void free_polynomial(void *p)
{
    free(((IntPolynomial)p)->coeffs);
    free(p);
}

void free_polynomial_array(uint64_t size, IntPolynomial *p)
{
    for (size_t i = 0; i < size; i++)
    {
        free_polynomial(p[i]);
    }
    free(p);
}

void polynomial_RNS_broadcast_slot(RNS_Polynomial out, RNS_Polynomial in, uint64_t slot_idx)
{
    const uint64_t poly_size = out->base->N / out->base->split_degree;
    out->rns_mask = in->rns_mask;
    for (size_t i = 0; i < in->base->l; i++)
    {
        if (out->rns_mask & (1ULL << i))
        {
            RNS_ROW_BODY(rns_row_word(out->base, i), rns_row_broadcast_slot, rns_row(out, i),
                         rns_row(in, i), slot_idx, out->base->split_degree, poly_size);
        }
    }
}

void polynomial_RNS_broadcast_RNS_comp(RNS_Polynomial out, RNS_Polynomial in, uint64_t rns_comp)
{
    out->rns_mask = in->rns_mask;
    for (size_t i = 0; i < in->base->l; i++)
    {
        if (out->rns_mask & (1ULL << i))
        {
            // The two rows have different primes, so this is a reduction.
            reduce_words(rns_row(out, i), rns_row_word(out->base, i), rns_row(in, rns_comp),
                         rns_row_word(in->base, rns_comp), out->base->N, out->base->mods[i]);
        }
    }
}

void polynomial_RNS_rotate_slot(RNS_Polynomial out, RNS_Polynomial in, uint64_t rot)
{
    assert(out != in);
    const uint64_t poly_size = out->base->N / out->base->split_degree;
    out->rns_mask = in->rns_mask;
    for (size_t i = 0; i < in->base->l; i++)
    {
        if (out->rns_mask & (1ULL << i))
        {
            RNS_ROW_BODY(rns_row_word(out->base, i), rns_row_rotate_slot, rns_row(out, i),
                         rns_row(in, i), rot, out->base->split_degree, poly_size);
        }
    }
}

void polynomial_RNS_copy_slot(RNS_Polynomial out, uint64_t dst, RNS_Polynomial in, uint64_t src)
{
    const uint64_t poly_size = out->base->N / out->base->split_degree;
    out->rns_mask = in->rns_mask;
    for (size_t i = 0; i < in->base->l; i++)
    {
        if (out->rns_mask & (1ULL << i))
        {
            RNS_ROW_BODY(rns_row_word(out->base, i), rns_row_copy_slot, rns_row(out, i),
                         rns_row(in, i), dst, src, out->base->split_degree, poly_size);
        }
    }
}

/* The tables of rns_crt_maps_new, in the notation of
   polynomial_RNS_crt_components (arith.h): p is the prime of base row `row`,
   d the split degree, k = N/d, w_s = base->w[row][s], P_s = (p, X^d - w_s)
   and R_q/P_s = F_p[x]/(x^d - w_s).

   The base stores w_s = psi^(x_s), with psi a primitive 2k-th root of unity
   mod p and x_s = brv(s) + 1, brv the reversal of log2(2k) bits; so
   w_0 = psi, and x_s is odd. The isomorphism R_q/P_s -> R_q/P_0 induced by
   X -> X^(x_s) sends x^j to x^(j x_s) = w_0^floor(j x_s / d) x^(j x_s mod d),
   as x^d = w_0 in R_q/P_0. Its inverse is induced by X -> X^(y_s),
   y_s = x_s^-1 mod 2N, and sends x^j to w_s^floor(j y_s / d) x^(j y_s mod d),
   as x^d = w_s in R_q/P_s.

   Let e_s be x_s if `to_slot_zero` and y_s otherwise. The map then sends the
   coefficient of x^j to the coefficient of x^dest_s(j), dest_s(j) = j e_s mod
   d, multiplied by factor[j * k + s] (w_0^floor(j x_s / d), or
   w_s^floor(j y_s / d)); e_s is odd and d a power of two, so dest_s is a
   permutation of [0, d). slot_dest[j * k + s] is dest_s(j). As dest_s
   depends on s only through e_s mod d, it is constant on runs of consecutive
   slots: slots run_start[r] .. run_start[r + 1] - 1 form run r, and
   run_dest[r * d + j] is dest_s(j) on it. `row_factor` is `factor` in the
   words of the row, and `factor` itself when those have 64 bits. */
struct _RNS_CrtMaps
{
    RNS_Base base;
    uint64_t row;
    bool to_slot_zero;
    uint64_t runs;
    uint64_t *run_start;
    uint64_t *run_dest;
    uint8_t *slot_dest;
    uint64_t *factor;
    void *row_factor;
};

/* a^-1 modulo 2^m, `pow2` = 2^m, for odd a: Newton's iteration doubles the
   number of correct low bits from the 3 that a^-1 = a gives modulo 8. */
static uint64_t inverse_odd_mod_pow2(uint64_t a, uint64_t pow2)
{
    uint64_t inv = a;
    for (int i = 0; i < 5; i++)
        inv *= 2 - a * inv;
    return inv & (pow2 - 1);
}

RNS_CrtMaps rns_crt_maps_new(RNS_Base base, uint64_t row, bool to_slot_zero)
{
    const uint64_t d = base->split_degree, k = base->N / d, two_n = 2 * base->N;
    const Modulus mod = base->mods[row];
    const uint64_t log_2k = (uint64_t)__builtin_ctzll(2 * k);
    assert(d <= 256); // slot_dest holds a coefficient index in a byte

    /* psi^m for m < 2k: every factor is one of these. */
    uint64_t *psi_pow = (uint64_t *)safe_malloc(2 * k * sizeof(uint64_t));
    psi_pow[0] = 1;
    for (uint64_t m = 1; m < 2 * k; m++)
        psi_pow[m] = mul_modq(psi_pow[m - 1], base->w[row][0], mod);

    RNS_CrtMaps maps = (RNS_CrtMaps)safe_malloc(sizeof(*maps));
    maps->base = base;
    maps->row = row;
    maps->to_slot_zero = to_slot_zero;
    maps->factor = (uint64_t *)safe_aligned_malloc(d * k * sizeof(uint64_t));
    maps->run_start = (uint64_t *)safe_malloc((k + 1) * sizeof(uint64_t));
    maps->run_dest = (uint64_t *)safe_malloc(k * d * sizeof(uint64_t));
    maps->slot_dest = (uint8_t *)safe_malloc(d * k);
    maps->runs = 0;
    uint64_t previous = UINT64_MAX;
    for (uint64_t s = 0; s < k; s++)
    {
        const uint64_t x = (int_rev((uint32_t)s) >> (32 - log_2k)) + 1;
        const uint64_t e = to_slot_zero ? x : inverse_odd_mod_pow2(x, two_n);
        if (e % d != previous)
        {
            previous = e % d;
            maps->run_start[maps->runs] = s;
            for (uint64_t j = 0; j < d; j++)
                maps->run_dest[maps->runs * d + j] = j * e % d;
            maps->runs++;
        }
        for (uint64_t j = 0; j < d; j++)
        {
            /* w_0 = psi and w_s = psi^(x_s), so both factors are powers of psi. */
            const uint64_t exponent = to_slot_zero ? j * e / d : (j * e / d) * x;
            maps->factor[j * k + s] = psi_pow[exponent & (2 * k - 1)];
            maps->slot_dest[j * k + s] = (uint8_t)(j * e % d);
        }
    }
    maps->run_start[maps->runs] = k;
    maps->row_factor = maps->factor;
    const ModWord word = rns_row_word(base, row);
    if (word != MOD_WORD_64)
    {
        maps->row_factor = safe_aligned_malloc(d * k * word);
        convert_words(maps->row_factor, word, maps->factor, MOD_WORD_64, d * k);
    }
    free(psi_pow);
    return maps;
}

void rns_crt_maps_free(RNS_CrtMaps maps)
{
    free(maps->run_start);
    free(maps->run_dest);
    free(maps->slot_dest);
    if (maps->row_factor != maps->factor)
        free(maps->row_factor);
    free(maps->factor);
    free(maps);
}

/* The two kernels below work on tiles of CRT_TILE_ELEMENTS elements by
   CRT_TILE_SLOTS slots, one coefficient plane at a time. In the vector of
   components, one slot of a tile is CRT_TILE_ELEMENTS consecutive words
   (eight cache lines in one page); in a row, one element of a tile is
   CRT_TILE_SLOTS consecutive words, a whole number of lane groups for the
   element-wise product. A tile is 128 KiB at 64-bit words, sized to stay in
   L2; like FIELD_VEC_MUL_TILE, the sizes are properties of the machine's
   caches rather than of the algorithm. */
#define CRT_TILE_ELEMENTS 64
#define CRT_TILE_SLOTS 256

void polynomial_RNS_crt_components(FieldVector out, RNS_Polynomial *in, uint64_t count,
                                   RNS_CrtMaps maps, bool element_major)
{
    assert(maps->to_slot_zero);
    if (count == 0)
        return;
    const RNS_Base base = maps->base;
    const uint64_t row = maps->row;
    const uint64_t d = base->split_degree, k = base->N / d;
    const uint64_t slots = k < CRT_TILE_SLOTS ? k : CRT_TILE_SLOTS;
    const Modulus mod = base->mods[row];
    assert(out->d == d && out->n == count * k);
    assert(out->mod->q == mod->q && out->w == base->w[row][0]);
    for (uint64_t b = 0; b < count; b++)
        assert(in[b]->base == base && ((in[b]->rns_mask >> row) & 1));
    // The vector's words are the row's, or 64-bit ones for a row of 32-bit words.
    const ModWord word = rns_row_word(base, row);
    assert((word == MOD_WORD_16) == (out->coeffs16 != NULL));
    if (element_major)
    {
        /* Entry b * k + s: the components of one element are contiguous, and
           a run of slots sharing a destination is a contiguous run of that
           element's row plane and of the output plane. Each run is one
           product of the row by its factors, written in place; a row of
           32-bit words is multiplied in them and widened. */
        uint32_t *scratch32 =
            word == MOD_WORD_32 ? (uint32_t *)safe_aligned_malloc(k * sizeof(uint32_t)) : NULL;
        for (uint64_t b = 0; b < count; b++)
        {
            for (uint64_t j = 0; j < d; j++)
            {
                for (uint64_t r = 0; r < maps->runs; r++)
                {
                    const uint64_t lo = maps->run_start[r], len = maps->run_start[r + 1] - lo;
                    const uint64_t at = j * k + lo;
                    const uint64_t dest = maps->run_dest[r * d + j], first = b * k + lo;
                    void *x = row_at(rns_row(in[b], row), word, at);
                    void *factor = row_at(maps->row_factor, word, at);
                    if (word == MOD_WORD_16)
                        mod_eltwise_mul_w16(out->coeffs16[dest] + first, x, factor, len, mod);
                    else if (word == MOD_WORD_32)
                    {
                        mod_eltwise_mul_w32(scratch32, x, factor, len, mod);
                        vec_widen_u64_from_u32(out->coeffs[dest] + first, scratch32, len);
                    }
                    else
                        mod_eltwise_mul(out->coeffs[dest] + first, x, factor, len, mod);
                }
            }
        }
        free(scratch32);
        return;
    }
    /* For the current s0 and j, row t of the tile holds the coefficients of
       x^j in slots s0 .. s0 + slots - 1 of element b0 + t, each times its
       factor, in the row's words. */
    void *tile = safe_aligned_malloc(CRT_TILE_ELEMENTS * slots * word);
    for (uint64_t b0 = 0; b0 < count; b0 += CRT_TILE_ELEMENTS)
    {
        const uint64_t nb = count - b0 < CRT_TILE_ELEMENTS ? count - b0 : CRT_TILE_ELEMENTS;
        for (uint64_t s0 = 0; s0 < k; s0 += slots)
        {
            for (uint64_t j = 0; j < d; j++)
            {
                const uint64_t at = j * k + s0;
                for (uint64_t t = 0; t < nb; t++)
                {
                    RNS_KERNEL(word, mod_eltwise_mul, row_at(tile, word, t * slots),
                               row_at(rns_row(in[b0 + t], row), word, at),
                               row_at(maps->row_factor, word, at), slots, mod);
                }
                /* Tile entry (t, s - s0) is the coefficient of x^dest_s(j) in
                   component s of element b0 + t, which is entry
                   s * count + b0 + t of plane dest_s(j): column s - s0 of the
                   tile becomes nb consecutive entries. */
                for (uint64_t i = 0; i < slots; i++)
                {
                    const uint64_t s = s0 + i;
                    const uint64_t dest = maps->slot_dest[j * k + s], first = s * count + b0;
                    if (word == MOD_WORD_16)
                        for (uint64_t t = 0; t < nb; t++)
                            out->coeffs16[dest][first + t] = ((uint16_t *)tile)[t * slots + i];
                    else if (word == MOD_WORD_32)
                        for (uint64_t t = 0; t < nb; t++)
                            out->coeffs[dest][first + t] = ((uint32_t *)tile)[t * slots + i];
                    else
                        for (uint64_t t = 0; t < nb; t++)
                            out->coeffs[dest][first + t] = ((uint64_t *)tile)[t * slots + i];
                }
            }
        }
    }
    free(tile);
}

void polynomial_RNS_crt_linear_combination(FieldVector out, RNS_Polynomial *const *parts,
                                           uint64_t part_count, uint64_t count,
                                           const FieldVector coefficients, RNS_CrtMaps maps)
{
    assert(maps->to_slot_zero);
    const RNS_Base base = maps->base;
    const uint64_t row = maps->row;
    const uint64_t d = base->split_degree, k = base->N / d, n = base->N;
    const Modulus mod = base->mods[row];
    const uint64_t w = base->w[row][0];
    assert(out->d == d && out->n == count && out->mod->q == mod->q && out->w == w);
    assert(coefficients->d == d && coefficients->n == part_count * k);
    if (count == 0)
        return;
    if (part_count == 0)
    {
        for (uint64_t t = 0; t < d; t++)
            if (out->coeffs16 != NULL)
                memset(out->coeffs16[t], 0, count * sizeof(uint16_t));
            else
                memset(out->coeffs[t], 0, count * sizeof(uint64_t));
        return;
    }
    /* table[(c * d + t) * n + j * k + s] is coefficient t of
       a * x^(dest_s(j)) * factor, a = coefficients[c * k + s]: what the word
       j * k + s of slot s contributes, per unit, to coefficient t of the
       combination. Multiplying a by x^m moves coefficient t - m to t, and
       the ones that pass x^d come back times w. */
    const ModWord word = rns_row_word(base, row);
    void *table = safe_aligned_malloc(part_count * d * n * word);
    for (uint64_t c = 0; c < part_count; c++)
        for (uint64_t j = 0; j < d; j++)
            for (uint64_t s = 0; s < k; s++)
            {
                const uint64_t i = j * k + s, m = maps->slot_dest[i];
                for (uint64_t t = 0; t < d; t++)
                {
                    const uint64_t from = (t + d - m) % d, element = c * k + s;
                    uint64_t a = coefficients->coeffs16 != NULL
                                     ? coefficients->coeffs16[from][element]
                                     : coefficients->coeffs[from][element];
                    if (t < m)
                        a = mul_modq(a, w, mod);
                    const uint64_t value = mul_modq(a, maps->factor[i], mod);
                    RNS_WITH_WORD(word, T, ((T *)table)[(c * d + t) * n + i] = (T)value;);
                }
            }
    void *acc = safe_aligned_malloc(d * n * word);
    for (uint64_t b = 0; b < count; b++)
    {
        memset(acc, 0, d * n * word);
        for (uint64_t c = 0; c < part_count; c++)
        {
            const RNS_Polynomial p = parts[c][b];
            assert(p->base == base && ((p->rns_mask >> row) & 1));
            for (uint64_t t = 0; t < d; t++)
                RNS_KERNEL(word, mod_eltwise_mul_addto, row_at(acc, word, t * n), rns_row(p, row),
                           row_at(table, word, (c * d + t) * n), n, mod);
        }
        // n words of at most 64 bits, n far below 2^64: the sum fits in 128 bits.
        for (uint64_t t = 0; t < d; t++)
        {
            unsigned __int128 sum = 0;
            RNS_WITH_WORD(word, T, {
                const T *products = (T *)acc + t * n;
                for (uint64_t i = 0; i < n; i++)
                    sum += products[i];
            });
            const uint64_t value = modq_wide((uint64_t)(sum >> 64), (uint64_t)sum, mod);
            if (out->coeffs16 != NULL)
                out->coeffs16[t][b] = (uint16_t)value;
            else
                out->coeffs[t][b] = value;
        }
    }
    free(acc);
    free(table);
}

void polynomial_RNS_from_crt_components(RNS_Polynomial *out, FieldVector in, uint64_t count,
                                        RNS_CrtMaps maps)
{
    assert(!maps->to_slot_zero);
    if (count == 0)
        return;
    const RNS_Base base = maps->base;
    const uint64_t row = maps->row;
    const uint64_t d = base->split_degree, k = base->N / d;
    const uint64_t slots = k < CRT_TILE_SLOTS ? k : CRT_TILE_SLOTS;
    const Modulus mod = base->mods[row];
    assert(in->d == d && in->n == count * k);
    assert(in->mod->q == mod->q && in->w == base->w[row][0]);
    for (uint64_t b = 0; b < count; b++)
        assert(out[b]->base == base);
    // The vector's words are the row's, or 64-bit ones for a row of 32-bit words.
    const ModWord word = rns_row_word(base, row);
    assert((word == MOD_WORD_16) == (in->coeffs16 != NULL));
    void *tile = safe_aligned_malloc(CRT_TILE_ELEMENTS * slots * word);
    for (uint64_t b0 = 0; b0 < count; b0 += CRT_TILE_ELEMENTS)
    {
        const uint64_t nb = count - b0 < CRT_TILE_ELEMENTS ? count - b0 : CRT_TILE_ELEMENTS;
        for (uint64_t s0 = 0; s0 < k; s0 += slots)
        {
            for (uint64_t j = 0; j < d; j++)
            {
                /* The coefficients of x^j in components s0 .. s0 + slots - 1
                   of elements b0 .. b0 + nb - 1: entries s * count + b0 ..
                   s * count + b0 + nb - 1 of plane j become column s - s0 of
                   the tile. The values are below p, so the row's words hold
                   them. */
                for (uint64_t i = 0; i < slots; i++)
                {
                    const uint64_t first = (s0 + i) * count + b0;
                    if (word == MOD_WORD_16)
                        for (uint64_t t = 0; t < nb; t++)
                            ((uint16_t *)tile)[t * slots + i] = in->coeffs16[j][first + t];
                    else if (word == MOD_WORD_32)
                        for (uint64_t t = 0; t < nb; t++)
                            ((uint32_t *)tile)[t * slots + i] = (uint32_t)in->coeffs[j][first + t];
                    else
                        for (uint64_t t = 0; t < nb; t++)
                            ((uint64_t *)tile)[t * slots + i] = in->coeffs[j][first + t];
                }
                /* Times the factors, tile entry (t, s - s0) is the
                   coefficient of x^dest_s(j) in slot s of element b0 + t. */
                for (uint64_t t = 0; t < nb; t++)
                {
                    void *x = row_at(tile, word, t * slots);
                    RNS_KERNEL(word, mod_eltwise_mul, x, x,
                               row_at(maps->row_factor, word, j * k + s0), slots, mod);
                }
                for (uint64_t r = 0; r < maps->runs; r++)
                {
                    const uint64_t lo = maps->run_start[r] > s0 ? maps->run_start[r] : s0;
                    const uint64_t hi =
                        maps->run_start[r + 1] < s0 + slots ? maps->run_start[r + 1] : s0 + slots;
                    if (lo >= hi)
                        continue;
                    const uint64_t at = maps->run_dest[r * d + j] * k + lo;
                    for (uint64_t t = 0; t < nb; t++)
                    {
                        memcpy(row_at(rns_row(out[b0 + t], row), word, at),
                               row_at(tile, word, t * slots + lo - s0), (hi - lo) * word);
                    }
                }
            }
        }
    }
    free(tile);
}

// Calls below this size of output rows run on one thread.
#define FROM_DIAGONAL_PARALLEL_BYTES (1u << 20)

typedef struct
{
    RNS_Polynomial *out;
    FieldVector in;
    RNS_CrtMaps maps;
} FromDiagonalJob;

/* Row maps->row of out[b] from element b of `in`. Every component is the
   same beta = sum_j beta_j x^j, so slot s of the row holds the image of beta
   under the inverse map of slot s: the coefficient of x^dest_s(j) is
   factor[j * k + s] * beta_j. On a run of slots dest_s(j) is one index, so
   each (run, j) is one scaled copy of a run of factors. */
static void from_diagonal_element(void *ctx, uint64_t b)
{
    const FromDiagonalJob *job = (const FromDiagonalJob *)ctx;
    const RNS_CrtMaps maps = job->maps;
    const RNS_Base base = maps->base;
    const uint64_t row = maps->row;
    const uint64_t d = base->split_degree, k = base->N / d;
    const Modulus mod = base->mods[row];
    const ModWord word = rns_row_word(base, row);
    for (uint64_t j = 0; j < d; j++)
    {
        const uint64_t beta =
            job->in->coeffs16 != NULL ? job->in->coeffs16[j][b] : job->in->coeffs[j][b];
        for (uint64_t r = 0; r < maps->runs; r++)
        {
            const uint64_t lo = maps->run_start[r], hi = maps->run_start[r + 1];
            const uint64_t at = maps->run_dest[r * d + j] * k + lo;
            RNS_KERNEL(word, mod_eltwise_scale, row_at(rns_row(job->out[b], row), word, at),
                       row_at(maps->row_factor, word, j * k + lo), beta, hi - lo, mod);
        }
    }
}

void polynomial_RNS_from_diagonal(RNS_Polynomial *out, FieldVector in, uint64_t count,
                                  RNS_CrtMaps maps)
{
    assert(!maps->to_slot_zero);
    const RNS_Base base = maps->base;
    assert(in->d == base->split_degree && in->n == count);
    assert(in->mod->q == base->mods[maps->row]->q && in->w == base->w[maps->row][0]);
    for (uint64_t b = 0; b < count; b++)
        assert(out[b]->base == base);
    FromDiagonalJob job = {out, in, maps};
    const bool wide = count * base->N * sizeof(uint64_t) >= FROM_DIAGONAL_PARALLEL_BYTES;
    vfhe_parallel_for(count, wide ? 0 : 1, from_diagonal_element, &job);
}

int polynomial_RNS_inverse_generic(RNS_Polynomial out, RNS_Polynomial in)
{
    const RNS_Base base = in->base;
    const uint64_t d = base->split_degree, k = base->N / d;
    out->rns_mask = in->rns_mask;
    assert(out->base->N == base->N);

    /* Row i holds the residues of `in` modulo the k maximal ideals P_s of R_q
       containing its prime p (the slots; notation of
       polynomial_RNS_crt_components), and is invertible exactly when no slot
       is zero. The CRT components carry the k slots into the one field
       R_q/P_0 = F_p[x]/(x^d - w_0) by ring isomorphisms, so the inverses of
       the components, carried back, are the inverses of the slots. `slots`
       holds the k components of one row. */
    void *block = safe_aligned_malloc(components_bytes(d, k));
    void **planes = (void **)safe_malloc(d * sizeof(void *));

    int status = 0;
    for (uint64_t i = 0; i < base->l; i++)
    {
        if (!((in->rns_mask >> i) & 1))
            continue;
        struct _FieldVector slots = components_vector(base, i, block, planes);
        field_vec_clear_padding(&slots);
        RNS_CrtMaps to_slot_zero = rns_crt_maps_new(base, i, true);
        polynomial_RNS_crt_components(&slots, &in, 1, to_slot_zero, true);
        rns_crt_maps_free(to_slot_zero);
        if (!field_vec_inv(&slots, &slots))
        {
            status = -2;
            break;
        }
        RNS_CrtMaps from_slot_zero = rns_crt_maps_new(base, i, false);
        polynomial_RNS_from_crt_components(&out, &slots, 1, from_slot_zero);
        rns_crt_maps_free(from_slot_zero);
    }

    free(planes);
    free(block);
    return status;
}

int polynomial_RNS_inverse(RNS_Polynomial out, RNS_Polynomial in)
{
    if (in->base->split_degree != 1)
        return polynomial_RNS_inverse_generic(out, in);
    const uint64_t N = in->base->N;
    out->rns_mask = in->rns_mask;
    assert(out->base->N == N);

    uint64_t *prefix = (uint64_t *)safe_aligned_malloc(N * sizeof(uint64_t));

    for (size_t i = 0; i < in->base->l; i++)
    {
        if (in->rns_mask & (1ULL << i))
        {
            Modulus mod = in->base->mods[i];
            int rc;
            const ModWord word = rns_row_word(out->base, i);
            void *o = rns_row(out, i), *x = rns_row(in, i);
            if (word == MOD_WORD_16)
                rc = rns_row_inverse_w16(o, x, prefix, N, mod);
            else if (word == MOD_WORD_32)
                rc = rns_row_inverse_w32(o, x, prefix, N, mod);
            else
                rc = rns_row_inverse_w64(o, x, prefix, N, mod);
            if (rc != 0)
            {
                free(prefix);
                return rc;
            }
        }
    }

    free(prefix);
    return 0;
}

int rns_mask_get_active_index(uint64_t mask, uint64_t i)
{
    uint64_t count = 0;
    for (int idx = 0; idx < 64; idx++)
    {
        if (mask & (1ULL << idx))
        {
            if (count == i)
            {
                return idx;
            }
            count++;
        }
    }
    return -1;
}

int rns_mask_get_last_active_index(uint64_t mask)
{
    for (int idx = 63; idx >= 0; idx--)
    {
        if (mask & (1ULL << idx))
        {
            return idx;
        }
    }
    return -1;
}

void rns_compute_scaling_factors(uint64_t *delta_out, RNS_Base base, uint64_t in_mask,
                                 uint64_t out_mask)
{
    uint64_t diff_mask = out_mask & ~in_mask;
    for (size_t i = 0; i < base->l; i++)
    {
        if (out_mask & (1ULL << i))
        {
            Modulus mod_i = base->mods[i];
            if (in_mask & (1ULL << i))
            {
                uint64_t delta_i = 1;
                for (size_t j = 0; j < base->l; j++)
                {
                    if (diff_mask & (1ULL << j))
                    {
                        uint64_t p_j = base->mods[j]->q;
                        delta_i = mul_modq(delta_i, modq(p_j, mod_i), mod_i);
                    }
                }
                delta_out[i] = delta_i;
            }
            else
            {
                delta_out[i] = 0;
            }
        }
        else
        {
            delta_out[i] = 0;
        }
    }
}

void polynomial_RNSc_scaled_lift(RNSc_Polynomial out, RNSc_Polynomial in, uint64_t *delta)
{
    assert(in->base->N == out->base->N);
    const uint64_t N = out->base->N;

    uint64_t local_delta[64];
    uint64_t *actual_delta = delta;
    if (actual_delta == NULL)
    {
        rns_compute_scaling_factors(local_delta, out->base, in->rns_mask, out->rns_mask);
        actual_delta = local_delta;
    }

    for (size_t i = 0; i < out->base->l; i++)
    {
        if (out->rns_mask & (1ULL << i))
        {
            Modulus mod_i = out->base->mods[i];
            if (in->rns_mask & (1ULL << i))
            {
                RNS_ROW_SCALAROP(mod_eltwise_scale, out, in, actual_delta[i], i, N, mod_i);
            }
            else
            {
                RNS_ROW_ZERO(out, i, N);
            }
        }
    }
}
