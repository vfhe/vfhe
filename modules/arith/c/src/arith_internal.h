// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
#ifndef __ARITH_INTERNAL_H__
#define __ARITH_INTERNAL_H__

#include <arith.h>
#include <blake3.h>

#if VFHE_HAVE_AVX512IFMA
#include <immintrin.h>
#endif

// Engine-typed and declared in no cdef, so they are ours alone.
#if VFHE_HAVE_AVX512IFMA
void ntt_precompute_fwd(uint64_t n, Modulus mod, uint64_t root_of_unity, uint64_t shoup_shift,
                        __m512i ***out_ws, __m512i ***out_w_precon);
void ntt_precompute_inv(uint64_t n, Modulus mod, uint64_t inv_root_of_unity, uint64_t shoup_shift,
                        __m512i ***out_ws, __m512i ***out_w_precon);
void ntt_free_precompute(__m512i **ws, __m512i **w_precon, uint64_t n);
#else
void ntt_precompute_fwd(uint64_t n, Modulus mod, uint64_t root_of_unity, uint64_t shoup_shift,
                        uint64_t ***out_ws, uint64_t ***out_w_precon);
void ntt_precompute_inv(uint64_t n, Modulus mod, uint64_t inv_root_of_unity, uint64_t shoup_shift,
                        uint64_t ***out_ws, uint64_t ***out_w_precon);
void ntt_free_precompute(uint64_t **ws, uint64_t **w_precon, uint64_t n);
#endif

// Size-generic scalar declarations (mod_scalar.c / ntt_scalar.c). Compiled into
// every engine: the vectorized kernels below need n >= 8 (element-wise) or
// n >= 16 (NTT) to do any work at all, so the dispatchers in mod.c / base.c hand
// shorter lengths to these, and the portable engine is built entirely on them.
// out[2i] = even[i], out[2i + 1] = odd[i]. No modulus: the values pass through
// unchanged, so the caller's reduction state is whatever it already was.
void vec_interleave_u64(uint64_t *out, const uint64_t *even, const uint64_t *odd, uint64_t n);
// k-way deinterleave, out[j][m] = in[j + k * m] for j < k and m < n: the
// transpose of `in` read as n rows of k. The k outputs hold n words each and
// alias neither one another nor `in`.
void vec_deinterleave_u64(uint64_t *const *out, const uint64_t *in, uint64_t k, uint64_t n);
void vec_deinterleave_u32(uint32_t *const *out, const uint32_t *in, uint64_t k, uint64_t n);
// k-way interleave, the inverse of the deinterleave: out[j + k * m] =
// in[j][m] for j < k and m < n, a NULL in[j] reading as n zeros.
void vec_interleave_k_u64(uint64_t *out, const uint64_t *const *in, uint64_t k, uint64_t n);
void vec_interleave_k_u32(uint32_t *out, const uint32_t *const *in, uint64_t k, uint64_t n);
// k-way spread, out[k * m] = in[m] for m < n and the other words of out's
// k * n zero. `out` does not alias `in`.
void vec_spread_u64(uint64_t *out, const uint64_t *in, uint64_t k, uint64_t n);
void vec_spread_u32(uint32_t *out, const uint32_t *in, uint64_t k, uint64_t n);
// The same three on 16-bit words.
void vec_deinterleave_u16(uint16_t *const *out, const uint16_t *in, uint64_t k, uint64_t n);
void vec_interleave_k_u16(uint16_t *out, const uint16_t *const *in, uint64_t k, uint64_t n);
void vec_spread_u16(uint16_t *out, const uint16_t *in, uint64_t k, uint64_t n);

// Reindexing one plane of words by the bits of the positions (the map of
// field_vec_reindex): out[i] = in[source(i)], with
//   source(i) = offset + sum_j ((i >> j) & 1) * 2^bits[j]
// over the j < count with bits[j] >= 0. The source bits (those bits[j]) are
// distinct and `offset` sets none of them, so the sum is a bitwise OR.
//
// The plan holds the map in the form the copy reads:
// - table[b][v]: the bits of source(i) that byte b of i contributes when that
//   byte equals v, so source(i) is offset ORed with one entry per byte of i;
// - bytes: how many bytes of i the table covers, (count + 7) / 8;
// - run: 2^r, for the largest r with bits[j] == j for every j < r. Positions
//   i .. i + run - 1, i a multiple of run, read consecutive words.
typedef struct
{
    uint64_t table[8][256];
    uint64_t offset, bytes, run;
} VecReindex;
// Whether (bits, count, offset) is such a map onto a plane of n words: count
// below 64, distinct source bits that `offset` does not set, and every
// source index below n.
bool vec_reindex_valid(const int64_t *bits, uint64_t count, uint64_t offset, uint64_t n);
// Fills `plan` for a valid map; one plan serves every plane and thread.
void vec_reindex_plan(VecReindex *plan, const int64_t *bits, uint64_t count, uint64_t offset);
// Writes positions [begin, end) of `out`. `out` does not alias `in`.
void vec_reindex_u64(uint64_t *out, const uint64_t *in, const VecReindex *plan, uint64_t begin,
                     uint64_t end);
void vec_reindex_u16(uint16_t *out, const uint16_t *in, const VecReindex *plan, uint64_t begin,
                     uint64_t end);

// As int_array_to_RNS, for coefficients given in `count` signed limbs:
// coefficient k is the sum over j of limbs[j][k] 2^(j limb_bits), reduced
// exactly. Each limb is an array of N int64_t values.
void int_limbs_to_RNS(RNS_Polynomial out, int64_t *const *limbs, uint64_t count,
                      uint64_t limb_bits);

void mod_eltwise_mul_gen(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n, Modulus mod);
void mod_eltwise_mul_addto_gen(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n,
                               Modulus mod);
void mod_eltwise_mul_subto_gen(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n,
                               Modulus mod);
/* Linear combinations for an output group: at most MOD_COMBINATION_ROWS outputs, summed over a
   list of terms. For every output r < outputs and every coefficient i in offset .. offset + n - 1,
       out[r][i] = sum_(k < count) entries[r][k] * x[terms[k]][i] (mod q),
   replacing what out[r][i] holds when `first` and added to it otherwise. `entries[r][k]` is the
   matrix entry of output r for the input terms[k], below q; count <= MOD_INNER_PRODUCT_MAX_TERMS.
   Every coefficient of x is below q, no row of `out` is a row of x, and the rows of `out` and x
   are 64-byte aligned with `offset` a multiple of 8. `shoup[r][k]` is
   floor(entries[r][k] 2^64 / q), read only where mod_linear_combination_uses_shoup(mod) holds
   (NULL otherwise). */
#define MOD_COMBINATION_ROWS 3
bool mod_linear_combination_uses_shoup(Modulus mod);
void mod_eltwise_linear_combination_group(uint64_t *const *out, uint64_t *const *x, uint64_t offset,
                                          const uint64_t *const *entries,
                                          const uint64_t *const *shoup, const uint32_t *terms,
                                          uint64_t count, uint64_t outputs, uint64_t n, int first,
                                          Modulus mod);
void mod_eltwise_linear_combination_group_gen(uint64_t *const *out, uint64_t *const *x,
                                              uint64_t offset, const uint64_t *const *entries,
                                              const uint32_t *terms, uint64_t count,
                                              uint64_t outputs, uint64_t n, int first, Modulus mod);
void mod_eltwise_inner_product_addto_gen(uint64_t *out, uint64_t *const *a, uint64_t *const *b,
                                         uint64_t terms, uint64_t n, Modulus mod);
void mod_eltwise_scale_gen(uint64_t *out, uint64_t *in, uint64_t scale, uint64_t n, Modulus mod);
void mod_eltwise_fma_gen(uint64_t *out, uint64_t *in, uint64_t scale, uint64_t n, Modulus mod);
void mod_eltwise_add_scalar_gen(uint64_t *out, uint64_t *in, uint64_t scalar, uint64_t n,
                                Modulus mod);
void mod_eltwise_sub_scalar_gen(uint64_t *out, uint64_t *in, uint64_t scalar, uint64_t n,
                                Modulus mod);
void mod_eltwise_negate_gen(uint64_t *out, uint64_t *in, uint64_t n, Modulus mod);
void mod_eltwise_add_gen(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n, Modulus mod);
void mod_eltwise_sub_gen(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n, Modulus mod);
void mod_eltwise_reduce_gen(uint64_t *out, uint64_t *in, uint64_t n, Modulus mod);
void mod_eltwise_reduce_signed_gen(uint64_t *out, int64_t *in, uint64_t n, Modulus mod);
/* The terms a fused lifted combination takes at most (see
   mod_eltwise_lifted_combination). */
#define MOD_COMBINATION_MAX_TERMS 64
void mod_eltwise_lifted_combination_gen(uint64_t *out, const uint64_t *const *in,
                                        const uint64_t *q_in, const uint64_t *scale, uint64_t m,
                                        bool centered, uint64_t n, Modulus mod);
void mod_eltwise_reduce_centered_gen(uint64_t *out, uint64_t *in, uint64_t q_in, uint64_t n,
                                     Modulus mod);
void mod_reduce_array_mp_gen(uint64_t *out, uint64_t *in_high, uint64_t *in_low, uint64_t n,
                             Modulus mod);

// The low `bits` bits of x reversed, for bits <= 32.
static inline uint64_t arith_bit_reverse(uint64_t x, uint64_t bits)
{
    uint32_t v = (uint32_t)x;
    v = ((v >> 1) & 0x55555555u) | ((v & 0x55555555u) << 1);
    v = ((v >> 2) & 0x33333333u) | ((v & 0x33333333u) << 2);
    v = ((v >> 4) & 0x0F0F0F0Fu) | ((v & 0x0F0F0F0Fu) << 4);
    v = ((v >> 8) & 0x00FF00FFu) | ((v & 0x00FF00FFu) << 8);
    v = (v >> 16) | (v << 16);
    return bits ? (uint64_t)(v >> (32 - bits)) : 0;
}

/* x in [0, q_in) as its centered representative x - [x > q_in / 2] * q_in,
   mod q. Adding neg_q_in = -q_in mod q instead keeps it one unsigned
   reduction, of a value below q_in + q. */
static inline uint64_t reduce_centered_modq(uint64_t x, uint64_t half, uint64_t neg_q_in,
                                            Modulus mod)
{
    return modq(x + (neg_q_in & -(uint64_t)(x > half)), mod);
}

#if VFHE_HAVE_AVX512IFMA
// The same shift on eight lanes, ahead of their reduction.
static inline __m512i centered_shift(__m512i x, __m512i half, __m512i neg_q_in)
{
    return _mm512_mask_add_epi64(x, _mm512_cmpgt_epu64_mask(x, half), x, neg_q_in);
}
#endif

// The NTT length below which the vectorized transforms cannot run: they consume
// two AVX512 lane groups per butterfly stage, and their twiddle tables are
// sized `n / 16`, so nothing is precomputed and no stage executes under it.
#define NTT_MIN_VECTOR_LEN 16
// Likewise for the element-wise kernels: one lane group, `n / 8` iterations.
#define MOD_MIN_VECTOR_LEN 8

/* None of the vectorized kernels has a tail, so a length is required to be a
   whole number of lane groups and not merely at least one: at n = 15 an
   element-wise kernel computes the first 8 and leaves the rest as it found
   them. Every caller passes a power of two -- a row is `N` words and the
   split-degree paths pass `N / split_degree`, both powers of two -- so the
   dispatchers' `< MOD_MIN_VECTOR_LEN` guard is enough in practice. Preserve
   that if you add a caller. */

/* The transforms' depth-first cutover, in elements. A sub-problem at or below
   this runs all its stages to completion while it is cache resident; above it
   the transform splits and recurses.

   The right value is a property of the machine, not of the algorithm, and it
   is sized by the block's data plus the block's slice of the twiddle tables --
   so it moves when that layout does. Swept on two machines with different L2
   against the compact broadcast tables `ntt_precompute_fwd` builds, and both
   chose 2048. The curve is asymmetric: guessing high is expensive and guessing
   low is nearly free, so an unsure value should err low. */
#define NTT_LEAF_ELEMENTS 2048

/* The same cutover for the 32-bit-word transform. Its own sweep chose 4096
   where the 64-bit one chose 2048, which is what halving the footprint should
   do: the leaf is sized by the block's data plus its slice of the tables, and
   both halve. Its curve is also far flatter -- at n = 65536 the spread across
   leaves 128..16384 was about 4%, against 22% for the 64-bit transform -- so
   the choice matters less here as well as landing higher. */
#define NTT_LEAF_ELEMENTS_W32 4096

void ntt_w32_precompute(NTT_Plan plan);
void ntt_w32_free(NTT_Plan plan);

// The scalar FFT (fft_scalar.c): fft_forward / fft_inverse where the vector
// transform does not run, on the same tables and layout.
void fft_forward_scalar(double *x, const struct _FFT_Plan *plan);
void fft_inverse_scalar(double *x, const struct _FFT_Plan *plan);

void ntt_scalar_precompute(uint64_t n, Modulus mod, uint64_t root_of_unity, uint64_t ***out_ws);
void ntt_scalar_free_precompute(uint64_t **ws);
// `ws` is the only thing the plan cannot supply: forward and inverse read
// different tables. Length and modulus come from the plan.
void ntt_CT_NR_gen(uint64_t *a, uint64_t *ws, NTT_Plan plan);
void ntt_GS_RN_gen(uint64_t *a, uint64_t *ws, NTT_Plan plan);

/* The vectorized kernels come in three families, one per Shoup radix, and this
   is the single place a modulus is matched to one. Every caller that needs the
   choice -- the element-wise dispatchers in mod.c, and both the table builder
   and the transform dispatchers in ntt.c -- must take it from here.
   `ntt_precompute_*` bakes the radix into the twiddle constants, so a table
   built for one radix and consumed by a kernel expecting another is silent
   corruption rather than a crash. That is why the choice is centralized and
   why an NTT_Plan carries the radix it was built at.

   The bound on each family is Harvey's lazy-reduction requirement 4q <= B for
   its radix B, which the transforms impose: a butterfly's un-reduced operand
   is whatever the previous stage left, so values live in [0, 4q), and the
   Shoup step is only in range while that operand is below B. Hence

       radix 2^32  ->  q < 2^30
       radix 2^52  ->  q < 2^50
       radix 2^64  ->  q < 2^62

   The element-wise kernels are bounded differently -- their inputs are already
   in [0, q), and what constrains the narrow family there is that a product of
   two of them stay exact in 64 bits, i.e. q < 2^32. One choice serves both
   because the transform's is the tighter, so a modulus admitted here is
   admitted by either. Do not relax it to the element-wise bound.

   MOD_CLASS32_MAX_BITS is the size up to which a modulus takes the radix-2^32
   family. Where IFMA exists its family is the faster one for every prime both
   accept, but it needs q >= 2^14: its Barrett step estimates the quotient of a
   64-bit word from the bits above 2^(bits(q) - 2), with a 52-bit constant that
   a modulus of 12 bits or fewer does not even fit, and below 2^14 the estimate
   can be two short. A build without IFMA uses the radix-2^32 family for all it
   holds. A build may override the bound, and the cross-class test does. */
#ifndef MOD_CLASS32_MAX_BITS
#if VFHE_HAVE_AVX512IFMA
#define MOD_CLASS32_MAX_BITS 14
#else
#define MOD_CLASS32_MAX_BITS 30
#endif
#endif

// The Shoup radix a family reduces at, as its base-2 logarithm. Also the value
// NTT_Plan::shoup_shift carries, and what the dispatchers switch on.
#define MOD_SHIFT_32 32
#define MOD_SHIFT_50 52
#define MOD_SHIFT_64 64

static inline uint64_t mod_shoup_shift(uint64_t q)
{
    if (MOD_CLASS32_MAX_BITS && q < (1ULL << MOD_CLASS32_MAX_BITS))
        return MOD_SHIFT_32;
    return q < (1ULL << 50) ? MOD_SHIFT_50 : MOD_SHIFT_64;
}

/* A plan whose tables are built at `shoup_shift` instead of the radix
   `mod_shoup_shift` would pick for this modulus, so `ntt_forward` and
   `ntt_reverse` reach the matching family. Requires the modulus to be inside
   that radix's bound; the caller is responsible for that.

   A prime below several bounds is legal input to every family that accepts it,
   and an NTT is exact, so all of them owe the same words. That equality is the
   only construction that can see a bound set slightly too loose -- an ordinary
   test exercises a family at the modulus size its own dispatch chose, which is
   where its bound is least likely to be violated. Test-only; the library
   itself always goes through `ntt_new_plan`. */
NTT_Plan ntt_new_plan_at_shift(uint64_t n, Modulus mod, uint64_t shoup_shift);

/* Coefficients held as `uint32_t`, 16 to an AVX-512 vector instead of 8.
   Applies only where the lazy range fits a 32-bit lane: values live in
   [0, 4q), so `q <= 2^30`. That is the same ceiling the radix-2^32 Shoup form
   already carries, which is why the word width costs no modulus range that was
   not already spent.

   The word is a property of the prime (`mod_word`), not a choice a caller
   makes, so two elements over the same prime always agree on it and no
   conversion between words exists.

   Inputs and outputs are canonical, in [0, q); `n` is a multiple of 16. */
// A prime under this many bits, and not under MOD_W16_MAX_BITS, is stored in
// 32-bit words.
#define MOD_W32_MAX_BITS 30
// A prime under this many bits is stored in 16-bit words (mod_w16.h).
#define MOD_W16_MAX_BITS 14

// The word residues modulo a prime are stored in, as its size in bytes.
typedef enum
{
    MOD_WORD_16 = 2,
    MOD_WORD_32 = 4,
    MOD_WORD_64 = 8
} ModWord;

static inline ModWord mod_word(uint64_t q)
{
    return q < (1ULL << MOD_W16_MAX_BITS)   ? MOD_WORD_16
           : q < (1ULL << MOD_W32_MAX_BITS) ? MOD_WORD_32
                                            : MOD_WORD_64;
}

// The word of prime index `i` of this base, which is mod_word of that prime. The
// base records it so that a row is never allocated at one word and read at another.
static inline ModWord rns_row_word(RNS_Base base, size_t i)
{
    return (base->w16_mask >> i) & 1ULL   ? MOD_WORD_16
           : (base->w32_mask >> i) & 1ULL ? MOD_WORD_32
                                          : MOD_WORD_64;
}

/* Reaching a row.
 *
 * The rule for `rns_polynomial.c` and the `_rns` backend files is: **branch on
 * the word once per row, then run typed code**. Never per coefficient, and
 * never by converting a row to another word -- a 16- or 32-bit row exists in
 * order to be fewer bytes and more lanes, and both are lost the moment it is
 * widened. A row is passed on as `rns_row` and its word; the macros below are
 * the branch:
 *
 * - RNS_KERNEL calls an element-wise kernel or a transform, `fn` naming the
 *   64-bit one and `fn##_w32` and `fn##_w16` the others;
 * - RNS_WITH_WORD runs a loop written once over the word type;
 * - bodies identical apart from the word type live in `rns_row_ops.inc`, which
 *   rns_polynomial.c includes once per word.
 */
#define rns_row64(p, i)                                                                            \
    (assert(rns_row_word((p)->base, (i)) == MOD_WORD_64 && (p)->rows64[(i)] != NULL),              \
     (p)->rows64[(i)])
#define rns_row32(p, i)                                                                            \
    (assert(rns_row_word((p)->base, (i)) == MOD_WORD_32 && (p)->rows32[(i)] != NULL),              \
     (p)->rows32[(i)])
#define rns_row16(p, i)                                                                            \
    (assert(rns_row_word((p)->base, (i)) == MOD_WORD_16 && (p)->rows16[(i)] != NULL),              \
     (p)->rows16[(i)])

// Row `i` of `p`, whatever its word: an RNS_Polynomial or an RNSc_Polynomial.
#define rns_row(p, i) rns_row_of((p)->base, (p)->rows16, (p)->rows32, (p)->rows64, (i))
static inline void *rns_row_of(RNS_Base base, uint16_t **rows16, uint32_t **rows32,
                               uint64_t **rows64, size_t i)
{
    const ModWord word = rns_row_word(base, i);
    return word == MOD_WORD_16   ? (void *)rows16[i]
           : word == MOD_WORD_32 ? (void *)rows32[i]
                                 : (void *)rows64[i];
}

// Coefficient `i` of a row of `word`s.
static inline void *row_at(const void *row, ModWord word, uint64_t i)
{
    return (uint8_t *)row + i * word;
}

#define RNS_KERNEL(word, fn, ...)                                                                  \
    do                                                                                             \
    {                                                                                              \
        switch (word)                                                                              \
        {                                                                                          \
        case MOD_WORD_16:                                                                          \
            fn##_w16(__VA_ARGS__);                                                                 \
            break;                                                                                 \
        case MOD_WORD_32:                                                                          \
            fn##_w32(__VA_ARGS__);                                                                 \
            break;                                                                                 \
        default:                                                                                   \
            fn(__VA_ARGS__);                                                                       \
            break;                                                                                 \
        }                                                                                          \
    } while (0)

// Runs the statements given last with `T` the type of the word.
#define RNS_WITH_WORD(word, T, ...)                                                                \
    do                                                                                             \
    {                                                                                              \
        switch (word)                                                                              \
        {                                                                                          \
        case MOD_WORD_16:                                                                          \
        {                                                                                          \
            typedef uint16_t T;                                                                    \
            __VA_ARGS__                                                                            \
        }                                                                                          \
        break;                                                                                     \
        case MOD_WORD_32:                                                                          \
        {                                                                                          \
            typedef uint32_t T;                                                                    \
            __VA_ARGS__                                                                            \
        }                                                                                          \
        break;                                                                                     \
        default:                                                                                   \
        {                                                                                          \
            typedef uint64_t T;                                                                    \
            __VA_ARGS__                                                                            \
        }                                                                                          \
        break;                                                                                     \
        }                                                                                          \
    } while (0)

/* The position of coefficient c in a coefficient row of `base`. For
   split_degree s > 1 the row interleaves: coefficient c at
   (c % s) * (N / s) + c / s, s a power of two. */
static inline uint64_t rns_row_position(RNS_Base base, uint64_t c)
{
    const uint64_t s = base->split_degree, log_s = (uint64_t)__builtin_ctzll(s);
    return (c & (s - 1)) * (base->N >> log_s) + (c >> log_s);
}

/* One row through the element-wise kernels, at the row's own word: one branch
   per row, then a vectorized kernel over 32, 16 or 8 lanes. */
#define RNS_ROW_BINOP(fn, out, a, b, i, n, mod)                                                    \
    RNS_KERNEL(rns_row_word((out)->base, (i)), fn, rns_row(out, i), rns_row(a, i), rns_row(b, i),  \
               (n), (mod))
#define RNS_ROW_UNOP(fn, out, a, i, n, mod)                                                        \
    RNS_KERNEL(rns_row_word((out)->base, (i)), fn, rns_row(out, i), rns_row(a, i), (n), (mod))
#define RNS_ROW_SCALAROP(fn, out, a, sc, i, n, mod)                                                \
    RNS_KERNEL(rns_row_word((out)->base, (i)), fn, rns_row(out, i), rns_row(a, i), (sc), (n), (mod))

// Whole-row zero and copy.
#define RNS_ROW_ZERO(p, i, n) memset(rns_row(p, i), 0, (n) * rns_row_word((p)->base, (i)))
#define RNS_ROW_COPY(out, in, i, n)                                                                \
    memcpy(rns_row(out, i), rns_row(in, i), (n) * rns_row_word((out)->base, (i)))

/* Two rows of one prime have one word -- it is a function of the prime -- so
   equality is a compare of bytes. */
#define RNS_ROW_EQ(a, b, i, n)                                                                     \
    (memcmp(rns_row(a, i), rns_row(b, i), (n) * rns_row_word((a)->base, (i))) == 0)

/* out[j] = sum_t scale[t] * [in[t][j]] mod `mod`, [v] the residue v of
   modulus q_in[t] as stored or, if `centered`, read in (-q_in/2, q_in/2], in
   one pass over the rows; `out` may be one of them. At most
   MOD_COMBINATION_MAX_TERMS terms. Returns false, writing nothing, where this
   engine has no body for the moduli given, and the caller combines the
   terms another way. */
bool mod_eltwise_lifted_combination(uint64_t *out, const uint64_t *const *in, const uint64_t *q_in,
                                    const uint64_t *scale, uint64_t m, bool centered, uint64_t n,
                                    Modulus mod);

// A signed 64-bit array reduced into one row, for the samplers.
#define RNS_ROW_REDUCE_SIGNED(out, src, i, n, mod)                                                 \
    RNS_KERNEL(rns_row_word((out)->base, (i)), mod_eltwise_reduce_signed, rns_row(out, i), (src),  \
               (n), (mod))

// 32-bit-word element-wise kernels. See mod_w32.c for the bounds and for why
// every engine has them.
void mod_eltwise_mul_w32(uint32_t *out, uint32_t *in1, uint32_t *in2, uint64_t n, Modulus mod);
void mod_eltwise_mul_addto_w32(uint32_t *out, uint32_t *in1, uint32_t *in2, uint64_t n,
                               Modulus mod);
void mod_eltwise_mul_subto_w32(uint32_t *out, uint32_t *in1, uint32_t *in2, uint64_t n,
                               Modulus mod);
// out += sum_t a[t] b[t] over any number of terms; `out` is none of them.
void mod_eltwise_inner_product_addto_w32(uint32_t *out, uint32_t *const *a, uint32_t *const *b,
                                         uint64_t terms, uint64_t n, Modulus mod);
void mod_eltwise_scale_w32(uint32_t *out, uint32_t *in, uint64_t scale, uint64_t n, Modulus mod);
void mod_eltwise_fma_w32(uint32_t *out, uint32_t *in, uint64_t scale, uint64_t n, Modulus mod);
// mod_eltwise_linear_combination_group on narrow rows: 32-bit coefficients, q < 2^30.
void mod_eltwise_linear_combination_group_w32(uint32_t *const *out, uint32_t *const *x,
                                              uint64_t offset, const uint64_t *const *entries,
                                              const uint32_t *terms, uint64_t count,
                                              uint64_t outputs, uint64_t n, int first, Modulus mod);
void mod_eltwise_add_w32(uint32_t *out, uint32_t *in1, uint32_t *in2, uint64_t n, Modulus mod);
void mod_eltwise_sub_w32(uint32_t *out, uint32_t *in1, uint32_t *in2, uint64_t n, Modulus mod);
void mod_eltwise_negate_w32(uint32_t *out, uint32_t *in, uint64_t n, Modulus mod);
void mod_eltwise_add_scalar_w32(uint32_t *out, uint32_t *in, uint64_t scalar, uint64_t n,
                                Modulus mod);
void mod_eltwise_sub_scalar_w32(uint32_t *out, uint32_t *in, uint64_t scalar, uint64_t n,
                                Modulus mod);
void mod_eltwise_reduce_w32(uint32_t *out, uint32_t *in, uint64_t n, Modulus mod);
void mod_eltwise_reduce_signed_w32(uint32_t *out, int64_t *in, uint64_t n, Modulus mod);
void mod_eltwise_reduce_centered_w32(uint32_t *out, uint32_t *in, uint64_t q_in, uint64_t n,
                                     Modulus mod);

/* Residues held as `uint16_t`, 32 to an AVX-512BW vector, for a modulus below
   2^14: the lazy range [0, 4q) of a butterfly has to fit the word. That is also
   the range the radix-2^52 kernels cannot reduce a 64-bit word for.

   Inputs and outputs are canonical, in [0, q), and scalars any 64-bit value.
   Every length works and nothing past it is touched; no alignment is needed;
   outputs may alias inputs unless a function says otherwise. */
// Fills mod->w16 from mod->q.
void mod_w16_constants(Modulus mod);

void mod_eltwise_add_w16(uint16_t *out, const uint16_t *a, const uint16_t *b, uint64_t n,
                         Modulus mod);
void mod_eltwise_sub_w16(uint16_t *out, const uint16_t *a, const uint16_t *b, uint64_t n,
                         Modulus mod);
// out = a + s, a - s and s - a.
void mod_eltwise_add_scalar_w16(uint16_t *out, const uint16_t *a, uint64_t s, uint64_t n,
                                Modulus mod);
void mod_eltwise_sub_scalar_w16(uint16_t *out, const uint16_t *a, uint64_t s, uint64_t n,
                                Modulus mod);
void mod_eltwise_scalar_sub_w16(uint16_t *out, uint64_t s, const uint16_t *a, uint64_t n,
                                Modulus mod);
void mod_eltwise_mul_w16(uint16_t *out, const uint16_t *a, const uint16_t *b, uint64_t n,
                         Modulus mod);
void mod_eltwise_scale_w16(uint16_t *out, const uint16_t *a, uint64_t s, uint64_t n, Modulus mod);
void mod_eltwise_negate_w16(uint16_t *out, const uint16_t *a, uint64_t n, Modulus mod);
void mod_eltwise_fma_w16(uint16_t *out, const uint16_t *a, uint64_t s, uint64_t n, Modulus mod);
void mod_eltwise_mul_addto_w16(uint16_t *out, const uint16_t *a, const uint16_t *b, uint64_t n,
                               Modulus mod);
void mod_eltwise_mul_subto_w16(uint16_t *out, const uint16_t *a, const uint16_t *b, uint64_t n,
                               Modulus mod);
// out += sum_t a[t] b[t] over any number of terms; `out` is none of them.
void mod_eltwise_inner_product_addto_w16(uint16_t *out, uint16_t *const *a, uint16_t *const *b,
                                         uint64_t terms, uint64_t n, Modulus mod);
// mod_eltwise_linear_combination_group on 16-bit rows; any `offset` and `n`.
void mod_eltwise_linear_combination_group_w16(uint16_t *const *out, uint16_t *const *x,
                                              uint64_t offset, const uint64_t *const *entries,
                                              const uint32_t *terms, uint64_t count,
                                              uint64_t outputs, uint64_t n, int first, Modulus mod);

// out[i] = in[i] mod q, for any words of the source's size.
void mod_eltwise_reduce_w16(uint16_t *out, const uint16_t *in, uint64_t n, Modulus mod);
void mod_eltwise_reduce_signed_w16(uint16_t *out, const int64_t *in, uint64_t n, Modulus mod);
// The same with in[i] a residue mod q_in read in (-q_in / 2, q_in / 2].
void mod_eltwise_reduce_centered_w16(uint16_t *out, const uint16_t *in, uint64_t q_in, uint64_t n,
                                     Modulus mod);
// out[2i] = even[i], out[2i + 1] = odd[i] for i < n; `out` aliases neither.
void vec_interleave_u16(uint16_t *out, const uint16_t *even, const uint16_t *odd, uint64_t n);
// The inverse: even[i] = in[2i], odd[i] = in[2i + 1] for i < n.
void vec_split_pairs_u16(uint16_t *even, uint16_t *odd, const uint16_t *in, uint64_t n);

// Builds plan->w16 when the plan's prime is below 2^14, and leaves it NULL
// otherwise. False, with a message on stderr, when the tables fail their own check.
bool ntt_w16_precompute(NTT_Plan plan);
void ntt_w16_free(NTT_Plan plan);
typedef struct _NTT_W16_Tables *NTT_W16_Tables;

/* Between words of different sizes. A name gives the word written, then the word
   read: `w16`, `w32` or nothing for the rows of a modulus, as everywhere, and
   `u16`, `u32`, `u64` for words that are not residues of it.

   mod_eltwise_reduce_<out>_from_<in>: out[i] = in[i] mod q, for any words of the
   source's size. mod_eltwise_reduce_centered_<out>_from_<in>: the same with in[i]
   a residue mod q_in read in (-q_in / 2, q_in / 2]. From 16-bit words to a wider
   row only the centered form exists: a row of 16-bit words holds values below
   2^14, and every prime of a wider row is above that. */
void mod_eltwise_reduce_w16_from_u32(uint16_t *out, const uint32_t *in, uint64_t n, Modulus mod);
void mod_eltwise_reduce_w16_from_u64(uint16_t *out, const uint64_t *in, uint64_t n, Modulus mod);
void mod_eltwise_reduce_w32_from_u64(uint32_t *out, uint64_t *in, uint64_t n, Modulus mod);
void mod_eltwise_reduce_from_u32(uint64_t *out, uint32_t *in, uint64_t n, Modulus mod);
void mod_eltwise_reduce_centered_w16_from_u32(uint16_t *out, const uint32_t *in, uint64_t q_in,
                                              uint64_t n, Modulus mod);
void mod_eltwise_reduce_centered_w16_from_u64(uint16_t *out, const uint64_t *in, uint64_t q_in,
                                              uint64_t n, Modulus mod);
void mod_eltwise_reduce_centered_w32_from_u16(uint32_t *out, const uint16_t *in, uint64_t q_in,
                                              uint64_t n, Modulus mod);
void mod_eltwise_reduce_centered_w32_from_u64(uint32_t *out, uint64_t *in, uint64_t q_in,
                                              uint64_t n, Modulus mod);
void mod_eltwise_reduce_centered_from_u16(uint64_t *out, const uint16_t *in, uint64_t q_in,
                                          uint64_t n, Modulus mod);
void mod_eltwise_reduce_centered_from_u32(uint64_t *out, uint32_t *in, uint64_t q_in, uint64_t n,
                                          Modulus mod);
// out[i] = in[i], for words that fit the smaller size.
void vec_narrow_u16_from_u64(uint16_t *out, const uint64_t *in, uint64_t n);
void vec_narrow_u32_from_u64(uint32_t *out, const uint64_t *in, uint64_t n);
void vec_widen_u32_from_u16(uint32_t *out, const uint16_t *in, uint64_t n);
void vec_widen_u64_from_u16(uint64_t *out, const uint16_t *in, uint64_t n);
void vec_widen_u64_from_u32(uint64_t *out, const uint32_t *in, uint64_t n);

/* The exact base conversion's two extra passes (kernels/mod_basecvt.c).
   `accumulate` adds `in[i] * inv_q` to a running double sum, and `sub_indexed`
   subtracts `table[(size_t)index[i]]` from a row. */
void mod_basecvt_accumulate(double *acc, const uint64_t *in, double inv_q, uint64_t n);
void mod_basecvt_accumulate_w32(double *acc, const uint32_t *in, double inv_q, uint64_t n);
void mod_basecvt_accumulate_w16(double *acc, const uint16_t *in, double inv_q, uint64_t n);
void mod_basecvt_sub_indexed_w16(uint16_t *out, const double *index, const uint64_t *table,
                                 uint32_t len, uint64_t n, Modulus mod);
void mod_basecvt_sub_indexed(uint64_t *out, const double *index, const uint64_t *table,
                             uint32_t len, uint64_t n, Modulus mod);
void mod_basecvt_sub_indexed_w32(uint32_t *out, const double *index, const uint64_t *table,
                                 uint32_t len, uint64_t n, Modulus mod);

/* The forward transform fused with what surrounds it. ntt_forward_centered: out = the transform
   of the row whose i-th element is in[i], in [0, q_in), read as its centered residue (in[i] - q_in
   above q_in / 2) modulo the plan's q; the words of mod_eltwise_reduce_centered followed by
   ntt_forward. `out` and `in` are the same row or do not overlap; q_in < 2^62.
   ntt_forward_centered_mul_subto: t = ntt_forward_centered(in, q_in), then out[r] -= key[r] * t for
   r < count. t is a row of the caller's and holds the transform afterwards; it may be `in`, and no
   other rows overlap. */
void ntt_forward_centered(uint64_t *out, uint64_t *in, uint64_t q_in, NTT_Plan plan);
void ntt_forward_centered_w32(uint32_t *out, uint32_t *in, uint64_t q_in, NTT_Plan plan);
void ntt_forward_centered_mul_subto(uint64_t *const *out, uint64_t *const *key, uint64_t count,
                                    uint64_t *t, uint64_t *in, uint64_t q_in, NTT_Plan plan);
void ntt_forward_centered_mul_subto_w32(uint32_t *const *out, uint32_t *const *key, uint64_t count,
                                        uint32_t *t, uint32_t *in, uint64_t q_in, NTT_Plan plan);

// 32-bit declarations
void ntt_forward_32(uint64_t *out, uint64_t *in, NTT_Plan plan);
void ntt_reverse_32(uint64_t *out, uint64_t *in, NTT_Plan plan);
void mod_eltwise_mul_32(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n, Modulus mod);
void mod_eltwise_mul_addto_32(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n, Modulus mod);
void mod_eltwise_mul_subto_32(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n, Modulus mod);
void mod_eltwise_scale_32(uint64_t *out, uint64_t *in, uint64_t scale, uint64_t n, Modulus mod);
void mod_eltwise_fma_32(uint64_t *out, uint64_t *in, uint64_t scale, uint64_t n, Modulus mod);
void mod_eltwise_add_scalar_32(uint64_t *out, uint64_t *in, uint64_t scalar, uint64_t n,
                               Modulus mod);
void mod_eltwise_sub_scalar_32(uint64_t *out, uint64_t *in, uint64_t scalar, uint64_t n,
                               Modulus mod);
void mod_eltwise_negate_32(uint64_t *out, uint64_t *in, uint64_t n, Modulus mod);
void mod_eltwise_add_32(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n, Modulus mod);
void mod_eltwise_sub_32(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n, Modulus mod);
void mod_eltwise_reduce_32(uint64_t *out, uint64_t *in, uint64_t n, Modulus mod);
void mod_eltwise_reduce_signed_32(uint64_t *out, int64_t *in, uint64_t n, Modulus mod);
void mod_eltwise_reduce_centered_32(uint64_t *out, uint64_t *in, uint64_t q_in, uint64_t n,
                                    Modulus mod);
void mod_reduce_array_mp_32(uint64_t *out, uint64_t *in_high, uint64_t *in_low, uint64_t n,
                            Modulus mod);

// 50-bit declarations
void ntt_forward_50(uint64_t *out, uint64_t *in, NTT_Plan plan);
void ntt_reverse_50(uint64_t *out, uint64_t *in, NTT_Plan plan);
void mod_eltwise_mul_50(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n, Modulus mod);
void mod_eltwise_lifted_combination_50(uint64_t *out, const uint64_t *const *in,
                                       const uint64_t *q_in, const uint64_t *scale, uint64_t m,
                                       bool centered, uint64_t n, Modulus mod);

void mod_eltwise_mul_addto_50(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n, Modulus mod);
void mod_eltwise_mul_subto_50(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n, Modulus mod);
// The most terms mod_eltwise_inner_product_addto_50 takes: its low sums stay below 2^64.
#define MOD_INNER_PRODUCT_MAX_TERMS 4096
void mod_eltwise_inner_product_addto_50(uint64_t *out, uint64_t *const *a, uint64_t *const *b,
                                        uint64_t terms, uint64_t n, Modulus mod);
// The same for the 64-bit family, for a modulus whose sums fit: mod_sum64_has_room. Their
// closing step adds up to 2^62 + 8q in a lane.
static inline bool mod_sum64_has_room(uint64_t q) { return q <= 3ULL << 59; }
void mod_eltwise_inner_product_addto_64(uint64_t *out, uint64_t *const *a, uint64_t *const *b,
                                        uint64_t terms, uint64_t n, Modulus mod);
void mod_eltwise_linear_combination_group_50(uint64_t *const *out, uint64_t *const *x,
                                             uint64_t offset, const uint64_t *const *entries,
                                             const uint32_t *terms, uint64_t count,
                                             uint64_t outputs, uint64_t n, int first, Modulus mod);
void mod_eltwise_linear_combination_group_64(uint64_t *const *out, uint64_t *const *x,
                                             uint64_t offset, const uint64_t *const *entries,
                                             const uint64_t *const *shoup, const uint32_t *terms,
                                             uint64_t count, uint64_t outputs, uint64_t n,
                                             int first, Modulus mod);
void mod_eltwise_scale_50(uint64_t *out, uint64_t *in, uint64_t scale, uint64_t n, Modulus mod);
void mod_eltwise_fma_50(uint64_t *out, uint64_t *in, uint64_t scale, uint64_t n, Modulus mod);
void mod_eltwise_add_scalar_50(uint64_t *out, uint64_t *in, uint64_t scalar, uint64_t n,
                               Modulus mod);
void mod_eltwise_sub_scalar_50(uint64_t *out, uint64_t *in, uint64_t scalar, uint64_t n,
                               Modulus mod);
void mod_eltwise_negate_50(uint64_t *out, uint64_t *in, uint64_t n, Modulus mod);
void mod_eltwise_add_50(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n, Modulus mod);
void mod_eltwise_sub_50(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n, Modulus mod);
void mod_eltwise_reduce_50(uint64_t *out, uint64_t *in, uint64_t n, Modulus mod);
void mod_eltwise_reduce_signed_50(uint64_t *out, int64_t *in, uint64_t n, Modulus mod);
void mod_eltwise_reduce_centered_50(uint64_t *out, uint64_t *in, uint64_t q_in, uint64_t n,
                                    Modulus mod);
void mod_reduce_array_mp_50(uint64_t *out, uint64_t *in_high, uint64_t *in_low, uint64_t n,
                            Modulus mod);

// 64-bit declarations
void ntt_forward_64(uint64_t *out, uint64_t *in, NTT_Plan plan);
void ntt_reverse_64(uint64_t *out, uint64_t *in, NTT_Plan plan);
void mod_eltwise_mul_64(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n, Modulus mod);
void mod_eltwise_mul_addto_64(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n, Modulus mod);
void mod_eltwise_mul_subto_64(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n, Modulus mod);
void mod_eltwise_scale_64(uint64_t *out, uint64_t *in, uint64_t scale, uint64_t n, Modulus mod);
void mod_eltwise_fma_64(uint64_t *out, uint64_t *in, uint64_t scale, uint64_t n, Modulus mod);
void mod_eltwise_add_scalar_64(uint64_t *out, uint64_t *in, uint64_t scalar, uint64_t n,
                               Modulus mod);
void mod_eltwise_sub_scalar_64(uint64_t *out, uint64_t *in, uint64_t scalar, uint64_t n,
                               Modulus mod);
void mod_eltwise_negate_64(uint64_t *out, uint64_t *in, uint64_t n, Modulus mod);
void mod_eltwise_add_64(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n, Modulus mod);
void mod_eltwise_sub_64(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n, Modulus mod);
void mod_eltwise_reduce_64(uint64_t *out, uint64_t *in, uint64_t n, Modulus mod);
void mod_eltwise_reduce_signed_64(uint64_t *out, int64_t *in, uint64_t n, Modulus mod);
void mod_eltwise_reduce_centered_64(uint64_t *out, uint64_t *in, uint64_t q_in, uint64_t n,
                                    Modulus mod);

// Exact unsigned __int128 reference for the pseudo-Mersenne field (pmf.c). Like
// the _gen kernels above, these are compiled into every engine, and for a related
// reason: when the AVX-512 pmf kernels land they go behind an ISA guard and these
// stay outside it, so the tuned build can differential-test against them
// in-process. Kept visible rather than static so a C test can call them too.
// Deliberately NOT structured like the planned vector kernel -- they are the
// oracle, and a shared shape would let one shared mistake hide in both.
void pmf_ref_add(uint64_t *out, const uint64_t *a, const uint64_t *b, PMFParams params);
void pmf_ref_sub(uint64_t *out, const uint64_t *a, const uint64_t *b, PMFParams params);
void pmf_ref_neg(uint64_t *out, const uint64_t *a, PMFParams params);
void pmf_ref_mul(uint64_t *out, const uint64_t *a, const uint64_t *b, PMFParams params);
// T is limbs+1 words, each below 2^60, and is clobbered. Requires limbs >= 3.
void pmf_ref_reduce_wide(uint64_t *out, uint64_t *T, PMFParams params);

// The largest fold constant e (exclusive) for which a field with s == 0 takes
// the vector kernels' shorter reduction (PMFParams.aligned). The bounds that
// reduction keeps hold up to here; see pmf_vec_reduce_aligned.
#define PMF_ALIGNED_FOLD_BOUND (1ULL << 44)

// a^exp, with the exponent as `exp_limbs` little-endian 52-bit limbs (the form
// PMFParams holds p in). Square-and-multiply over pmf_ref_mul.
void pmf_ref_pow(uint64_t *out, const uint64_t *a, const uint64_t *exp, uint64_t exp_limbs,
                 PMFParams params);
// a^(p-2), the inverse of a nonzero a (Fermat), over pmf_ref_pow.
void pmf_ref_inverse(uint64_t *out, const uint64_t *a, PMFParams params);

// The scalar transform (pmf_ntt.c): the loops of pmf_vec_ntt_* over the element
// kernels above, on `n` elements laid out PMF_LANES words apart, in place. Same
// basis and order as the vector transform, and the oracle it is tested against.
void pmf_ref_ntt_forward(uint64_t *a, PMFNTTPlan plan);
void pmf_ref_ntt_inverse(uint64_t *a, PMFNTTPlan plan);

// One rejection-sampled element, drawn from `hasher`'s output stream starting at
// *stream_offset, which is advanced past whatever the draw consumed. Internal so
// that a caller sampling many elements -- the vector sampler -- keeps a single
// stream instead of deriving one per element.
void pmf_sample_stream(uint64_t *out, blake3_hasher *hasher, uint64_t *stream_offset,
                       PMFParams params);

// Extension degrees whose coefficient scratch is taken from the stack rather
// than allocated. The degrees anything here is built for are far below it; past
// it the schoolbook product is d^2 multiplications, beside which one allocation
// does not register. It also bounds the stack a scalar field routine uses,
// which is why the fallback exists rather than a VLA.
#define FIELD_MAX_STACK_D 16

// The Frobenius x -> x^(p^k) of F_p[x]/(x^d - w) as the coefficient map it is:
// coefficient j moves to position to[j] multiplied by constants[j], both d
// words the caller supplies. Derived once in field.c so that the element and
// the vector entry point apply the same map.
void frobenius_map(uint64_t *constants, uint64_t *to, uint64_t k, uint64_t d, uint64_t w,
                   Modulus mod);

// The extension product as one pass with the reductions delayed
// (field/field_fused.c), in place of field_vector.c's schoolbook passes.
// `field_fused_applies` is the only thing a caller checks: it answers for the
// engine, the modulus family, the degree and the length together, and is false
// wherever the fused form has no advantage or does not exist.
int field_fused_applies(Modulus mod, uint64_t d, uint64_t n);
void field_fused_mul(uint64_t *const *out, uint64_t *const *a, uint64_t *const *b, uint64_t n,
                     uint64_t d, uint64_t w, Modulus mod);
void field_fused_scale(uint64_t *const *out, uint64_t *const *a, const uint64_t *s, uint64_t n,
                       uint64_t d, uint64_t w, Modulus mod);
// One transform butterfly over a run of `n` elements each side, in place: the
// twiddle product never reaches memory, so a stage needs no scratch. `ct` is
// the forward direction (multiply, then add/sub), `gs` the inverse one
// (add/sub, then multiply). Both take the same `field_fused_applies` gate.
void field_fused_ct(uint64_t *const *lo, uint64_t *const *hi, const uint64_t *root, uint64_t n,
                    uint64_t d, uint64_t w, Modulus mod);
void field_fused_gs(uint64_t *const *lo, uint64_t *const *hi, const uint64_t *root, uint64_t n,
                    uint64_t d, uint64_t w, Modulus mod);
// out = a + b * c, with the product never reaching memory: four streams rather
// than the six a multiply and an add take, and no allocation for an
// intermediate nothing else reads. Same `field_fused_applies` gate.
void field_fused_fma(uint64_t *const *out, uint64_t *const *a, uint64_t *const *b,
                     uint64_t *const *c, uint64_t n, uint64_t d, uint64_t w, Modulus mod);
void field_fused_fma_scalar(uint64_t *const *out, uint64_t *const *a, uint64_t *const *b,
                            const uint64_t *s, uint64_t n, uint64_t d, uint64_t w, Modulus mod);

#endif // __ARITH_INTERNAL_H__
