// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
#include <alloc.h>
#include <arith.h>
#include <assert.h>
#include <inttypes.h>
#include <string.h>

#include "arith_internal.h"
#include "w32_lanes.h"

/* Element-wise modular arithmetic on coefficients held as `uint32_t`, so an
   AVX-512 vector covers 16 of them instead of 8.
 *
 * Applies only where the lazy range fits a 32-bit lane: values live in
 * [0, 4q) and that needs q <= 2^30, which is the same ceiling the radix-2^32
 * Shoup form already carries (see mod_shoup_shift). `MOD_W32_MAX_BITS` is
 * the bound, and `mod_word` says which primes are stored in these words.
 *
 * These kernels need AVX512F, DQ and VL but not IFMA: 32-bit products go
 * through `vpmuludq`, which is exact here because every operand is below
 * 2^32. They sit under the same guard as the rest of `kernels/` only because
 * that is where the dispatchers live.
 *
 * All inputs and outputs are canonical, in [0, q).
 *
 * Two things every entry point here guarantees, because callers are per-row
 * loops that cannot reasonably check either:
 *
 *  - **Every length works.** The vector bodies consume whole lane groups (16
 *    lanes, 8 for the width-changing ones) and stop there, so each entry point
 *    hands the rest of the array to the scalar body. A row is `N` words, but
 *    callers also pass `N / split_degree`, which can be under 16, and
 *    sub-row lengths that are a multiple of 8 but not of 16.
 *  - **Every engine has them.** Narrow storage is derived from the prime, so it
 *    is the same on every engine -- the engine is a build parameter and must
 *    not change how a ring is laid out. Without AVX-512 the scalar bodies are
 *    the whole implementation, exactly as `mod_portable.c` forwards to
 *    `mod_scalar.c` for the 64-bit families. */

#define W32_LANES 16

/* --- scalar bodies: the whole implementation without AVX-512, and the tail
   for a short array with it. Written against `modq` / `mul_modq`, so they
   agree with the 64-bit scalar kernels by construction. --- */

static void w32_mul_scalar(uint32_t *out, const uint32_t *a, const uint32_t *b, uint64_t n,
                           Modulus mod)
{
    for (uint64_t i = 0; i < n; i++)
        out[i] = (uint32_t)mul_modq(a[i], b[i], mod);
}

static void w32_mul_addto_scalar(uint32_t *out, const uint32_t *a, const uint32_t *b, uint64_t n,
                                 Modulus mod)
{
    for (uint64_t i = 0; i < n; i++)
        out[i] = (uint32_t)add_modq(out[i], mul_modq(a[i], b[i], mod), mod->q);
}

static void w32_mul_subto_scalar(uint32_t *out, const uint32_t *a, const uint32_t *b, uint64_t n,
                                 Modulus mod)
{
    for (uint64_t i = 0; i < n; i++)
        out[i] = (uint32_t)sub_modq(out[i], mul_modq(a[i], b[i], mod), mod->q);
}

static void w32_scale_scalar(uint32_t *out, const uint32_t *a, uint64_t s, uint64_t n, Modulus mod)
{
    const uint64_t sr = modq(s, mod);
    for (uint64_t i = 0; i < n; i++)
        out[i] = (uint32_t)mul_modq(a[i], sr, mod);
}

static void w32_fma_scalar(uint32_t *out, const uint32_t *a, uint64_t s, uint64_t n, Modulus mod)
{
    const uint64_t sr = modq(s, mod);
    for (uint64_t i = 0; i < n; i++)
        out[i] = (uint32_t)add_modq(out[i], mul_modq(a[i], sr, mod), mod->q);
}

static void w32_add_scalar_body(uint32_t *out, const uint32_t *a, const uint32_t *b, uint64_t n,
                                Modulus mod)
{
    for (uint64_t i = 0; i < n; i++)
        out[i] = (uint32_t)add_modq(a[i], b[i], mod->q);
}

static void w32_sub_scalar_body(uint32_t *out, const uint32_t *a, const uint32_t *b, uint64_t n,
                                Modulus mod)
{
    for (uint64_t i = 0; i < n; i++)
        out[i] = (uint32_t)sub_modq(a[i], b[i], mod->q);
}

static void w32_negate_scalar(uint32_t *out, const uint32_t *a, uint64_t n, Modulus mod)
{
    for (uint64_t i = 0; i < n; i++)
        out[i] = (uint32_t)negate_modq(a[i], mod->q);
}

static void w32_add_scalarv_scalar(uint32_t *out, const uint32_t *a, uint64_t s, uint64_t n,
                                   Modulus mod)
{
    const uint64_t sr = modq(s, mod);
    for (uint64_t i = 0; i < n; i++)
        out[i] = (uint32_t)add_modq(a[i], sr, mod->q);
}

static void w32_sub_scalarv_scalar(uint32_t *out, const uint32_t *a, uint64_t s, uint64_t n,
                                   Modulus mod)
{
    const uint64_t sr = modq(s, mod);
    for (uint64_t i = 0; i < n; i++)
        out[i] = (uint32_t)sub_modq(a[i], sr, mod->q);
}

/* --- width changes. Only three operations legitimately change a word width,
   and each is here as one vectorized pass rather than a widening copy plus a
   second kernel:

     - narrowing a 64-bit result into a narrow row (a sampler, or a reduction
       whose destination modulus is narrow),
     - widening a narrow row into a 64-bit buffer, which after the 32-bit-word
       transform lands is needed nowhere in the row layer,
     - reducing across a modulus boundary, where the source row and the
       destination row belong to different primes and so may differ in width.

   Everything else -- add, sub, mul, scale, fma, negate, the block products,
   the coefficient shifts -- keeps both operands at one width and never
   converts. --- */

static void w32_narrow_scalar(uint32_t *out, const uint64_t *in, uint64_t n)
{
    for (uint64_t i = 0; i < n; i++)
    {
        assert(in[i] <= UINT32_MAX);
        out[i] = (uint32_t)in[i];
    }
}

static void w32_widen_scalar(uint64_t *out, const uint32_t *in, uint64_t n)
{
    for (uint64_t i = 0; i < n; i++)
        out[i] = in[i];
}

static void w32_reduce_from_wide_scalar(uint32_t *out, const uint64_t *in, uint64_t n, Modulus mod)
{
    for (uint64_t i = 0; i < n; i++)
        out[i] = (uint32_t)modq(in[i], mod);
}

static void w32_reduce_to_wide_scalar(uint64_t *out, const uint32_t *in, uint64_t n, Modulus mod)
{
    for (uint64_t i = 0; i < n; i++)
        out[i] = modq(in[i], mod);
}

static void w32_reduce_scalar(uint32_t *out, const uint32_t *in, uint64_t n, Modulus mod)
{
    for (uint64_t i = 0; i < n; i++)
        out[i] = (uint32_t)modq(in[i], mod);
}

static void w32_reduce_centered_scalar(uint32_t *out, const uint32_t *in, uint64_t q_in, uint64_t n,
                                       Modulus mod)
{
    const uint64_t half = q_in >> 1, neg_q_in = negate_modq(modq(q_in, mod), mod->q);
    for (uint64_t i = 0; i < n; i++)
        out[i] = (uint32_t)reduce_centered_modq(in[i], half, neg_q_in, mod);
}

static void w32_reduce_centered_from_wide_scalar(uint32_t *out, const uint64_t *in, uint64_t q_in,
                                                 uint64_t n, Modulus mod)
{
    const uint64_t half = q_in >> 1, neg_q_in = negate_modq(modq(q_in, mod), mod->q);
    for (uint64_t i = 0; i < n; i++)
        out[i] = (uint32_t)reduce_centered_modq(in[i], half, neg_q_in, mod);
}

static void w32_reduce_centered_to_wide_scalar(uint64_t *out, const uint32_t *in, uint64_t q_in,
                                               uint64_t n, Modulus mod)
{
    const uint64_t half = q_in >> 1, neg_q_in = negate_modq(modq(q_in, mod), mod->q);
    for (uint64_t i = 0; i < n; i++)
        out[i] = reduce_centered_modq(in[i], half, neg_q_in, mod);
}

#if VFHE_HAVE_AVX512IFMA

// The high 64 bits of a 64x64 product, minus the lo*lo partial: at most 1 too
// small, which the two conditional subtracts downstream absorb. Same trade the
// 64-bit families make; duplicated rather than shared because each kernel file
// is compiled on its own and these are the only two users.
static inline __m512i w32_mulhi_approx_64(__m512i x, __m512i y)
{
    const __m512i lo_mask = _mm512_set1_epi64(0x00000000ffffffff);
    const __m512i x_hi = _mm512_shuffle_epi32(x, (_MM_PERM_ENUM)0xB1);
    const __m512i y_hi = _mm512_shuffle_epi32(y, (_MM_PERM_ENUM)0xB1);
    const __m512i z_lo_hi = _mm512_mul_epu32(x, y_hi);
    const __m512i z_hi_lo = _mm512_mul_epu32(x_hi, y);
    const __m512i z_hi_hi = _mm512_mul_epu32(x_hi, y_hi);
    const __m512i mid2 = _mm512_add_epi64(z_hi_lo, _mm512_and_si512(z_lo_hi, lo_mask));
    return _mm512_add_epi64(_mm512_add_epi64(z_hi_hi, _mm512_srli_epi64(z_lo_hi, 32)),
                            _mm512_srli_epi64(mid2, 32));
}

/* One Barrett reduction of eight 64-bit products, each below 2^60.
   `q_hat` stays under 2^32, so its multiply by q is exact in `vpmuludq`. */
static inline __m512i w32_reduce_prod(__m512i prod, __m512i q64, __m512i barr_lo,
                                      unsigned prod_right_shift)
{
    const __m512i c1 = _mm512_srli_epi64(prod, prod_right_shift);
    const __m512i q_hat = w32_mulhi_approx_64(c1, barr_lo);
    __m512i r = _mm512_sub_epi64(prod, _mm512_mul_epu32(q_hat, q64));
    r = _mm512_min_epu64(r, _mm512_sub_epi64(r, q64));
    return _mm512_min_epu64(r, _mm512_sub_epi64(r, q64));
}

/* 16 modular products at once, on the even and the odd 32-bit positions, since `vpmuludq` reads
   the low half of each 64-bit lane.

   With B the bit length of q <= 2^30, a product p < q^2 has c = p >> (B - 2) < 2^32, so one more
   `vpmuludq`, by mu = floor(2^(B + 31) / q) < 2^32, gives the quotient estimate
   h = (c mu) >> 33. Against p / q it is short by less than q^-1 2^(B - 2) <= 1/2 for the bits c
   dropped, 1/2 for mu's rounding and 1 for its own, so p - h q is in [0, 2q). That is below 2^31:
   the low 32 bits of the subtraction are enough, and the one conditional subtraction left runs
   once on the 16 recombined lanes. */
static inline __m512i w32_prodmod(__m512i a, __m512i b, __m512i q64, __m512i q32, __m512i mu,
                                  unsigned prs)
{
    const __m512i pe = _mm512_mul_epu32(a, b);
    const __m512i po = _mm512_mul_epu32(_mm512_srli_epi64(a, 32), _mm512_srli_epi64(b, 32));
    const __m512i he = _mm512_srli_epi64(_mm512_mul_epu32(_mm512_srli_epi64(pe, prs), mu), 33);
    const __m512i ho = _mm512_srli_epi64(_mm512_mul_epu32(_mm512_srli_epi64(po, prs), mu), 33);
    const __m512i re = _mm512_sub_epi64(pe, _mm512_mul_epu32(he, q64));
    const __m512i ro = _mm512_sub_epi64(po, _mm512_mul_epu32(ho, q64));
    const __m512i r = _mm512_or_si512(re, _mm512_slli_epi64(ro, 32));
    return _mm512_min_epu32(r, _mm512_sub_epi32(r, q32));
}

// floor(2^(B + 31) / q), B - 2 = prod_right_shift. It is 2^32 for a power of two alone.
static inline uint64_t w32_product_mu(Modulus mod)
{
    const uint64_t mu = (uint64_t)(((unsigned __int128)1 << (mod->prod_right_shift + 33)) / mod->q);
    return mu > UINT32_MAX ? UINT32_MAX : mu;
}
#define W32_PRODUCT_LOCALS const __m512i mu = _mm512_set1_epi64((long long)w32_product_mu(mod))
#define W32_PRODMOD(a, b) w32_prodmod(a, b, q64, q32, mu, prs)

// Locals every kernel below needs. `q32` is the modulus broadcast over 32-bit
// lanes for the add/sub family; `q64` over 64-bit lanes for the product path.
#define W32_LOCALS                                                                                 \
    __attribute__((unused)) const __m512i q32 = _mm512_set1_epi32((int)mod->q);                    \
    __attribute__((unused)) const __m512i q64 = _mm512_set1_epi64((long long)mod->q);              \
    __attribute__((unused)) const __m512i barr_lo = _mm512_set1_epi64((long long)mod->barr_lo);    \
    __attribute__((unused)) const unsigned prs = (unsigned)mod->prod_right_shift

static inline __m512i w32_add(__m512i a, __m512i b, __m512i q32)
{
    // a, b < q <= 2^30, so the sum cannot leave a 32-bit lane
    const __m512i s = _mm512_add_epi32(a, b);
    return _mm512_min_epu32(s, _mm512_sub_epi32(s, q32));
}

static inline __m512i w32_sub(__m512i a, __m512i b, __m512i q32)
{
    /* The subtraction wraps exactly when b > a. Adding q back then also wraps,
       landing on the right residue, and the wrapped value is the smaller of
       the two -- so one unsigned min selects the correct branch. */
    const __m512i d = _mm512_sub_epi32(a, b);
    return _mm512_min_epu32(d, _mm512_add_epi32(d, q32));
}

static void w32_mul_vec(uint32_t *out, uint32_t *in1, uint32_t *in2, uint64_t n, Modulus mod)
{
    W32_LOCALS;
    W32_PRODUCT_LOCALS;
    for (size_t i = 0; i < n / W32_LANES; i++)
    {
        const __m512i a = _mm512_loadu_si512((const __m512i *)in1 + i);
        const __m512i b = _mm512_loadu_si512((const __m512i *)in2 + i);
        _mm512_storeu_si512((__m512i *)out + i, W32_PRODMOD(a, b));
    }
}

static void w32_mul_addto_vec(uint32_t *out, uint32_t *in1, uint32_t *in2, uint64_t n, Modulus mod)
{
    W32_LOCALS;
    W32_PRODUCT_LOCALS;
    for (size_t i = 0; i < n / W32_LANES; i++)
    {
        const __m512i a = _mm512_loadu_si512((const __m512i *)in1 + i);
        const __m512i b = _mm512_loadu_si512((const __m512i *)in2 + i);
        const __m512i o = _mm512_loadu_si512((const __m512i *)out + i);
        _mm512_storeu_si512((__m512i *)out + i, w32_add(o, W32_PRODMOD(a, b), q32));
    }
}

static void w32_mul_subto_vec(uint32_t *out, uint32_t *in1, uint32_t *in2, uint64_t n, Modulus mod)
{
    W32_LOCALS;
    W32_PRODUCT_LOCALS;
    for (size_t i = 0; i < n / W32_LANES; i++)
    {
        const __m512i a = _mm512_loadu_si512((const __m512i *)in1 + i);
        const __m512i b = _mm512_loadu_si512((const __m512i *)in2 + i);
        const __m512i o = _mm512_loadu_si512((const __m512i *)out + i);
        _mm512_storeu_si512((__m512i *)out + i, w32_sub(o, W32_PRODMOD(a, b), q32));
    }
}

/* `scale` and `fma` multiply by a scalar fixed across the array. A fixed
   operand admits Shoup's form -- precompute s' = floor(s * 2^32 / q) once and
   the reduction is a multiply-high, a multiply and a subtract -- so they do
   not pay the two-varying-operand Barrett above. The multiply-high is the top
   half of `vpmuludq`, which is exactly the quotient at this radix. */
static inline __m512i w32_shoupmod(__m512i a, __m512i s64, __m512i sp64, __m512i q64)
{
    const __m512i ae = _mm512_and_si512(a, _mm512_set1_epi64(0x00000000ffffffff));
    const __m512i ao = _mm512_srli_epi64(a, 32);

    const __m512i qe = _mm512_srli_epi64(_mm512_mul_epu32(sp64, ae), 32);
    __m512i re = _mm512_sub_epi64(_mm512_mul_epu32(s64, ae), _mm512_mul_epu32(qe, q64));
    re = _mm512_min_epu64(re, _mm512_sub_epi64(re, q64));

    const __m512i qo = _mm512_srli_epi64(_mm512_mul_epu32(sp64, ao), 32);
    __m512i ro = _mm512_sub_epi64(_mm512_mul_epu32(s64, ao), _mm512_mul_epu32(qo, q64));
    ro = _mm512_min_epu64(ro, _mm512_sub_epi64(ro, q64));

    return _mm512_or_si512(re, _mm512_slli_epi64(ro, 32));
}

#define W32_SHOUP_LOCALS(scalar)                                                                   \
    const uint64_t s_ = modq((scalar), mod);                                                       \
    const __m512i s64 = _mm512_set1_epi64((long long)s_);                                          \
    const __m512i sp64 = _mm512_set1_epi64((long long)(((unsigned __int128)s_ << 32) / mod->q))

static void w32_scale_vec(uint32_t *out, uint32_t *in, uint64_t scale, uint64_t n, Modulus mod)
{
    W32_LOCALS;
    W32_SHOUP_LOCALS(scale);
    for (size_t i = 0; i < n / W32_LANES; i++)
    {
        const __m512i a = _mm512_loadu_si512((const __m512i *)in + i);
        _mm512_storeu_si512((__m512i *)out + i, w32_shoupmod(a, s64, sp64, q64));
    }
}

static void w32_fma_vec(uint32_t *out, uint32_t *in, uint64_t scale, uint64_t n, Modulus mod)
{
    W32_LOCALS;
    W32_SHOUP_LOCALS(scale);
    for (size_t i = 0; i < n / W32_LANES; i++)
    {
        const __m512i a = _mm512_loadu_si512((const __m512i *)in + i);
        const __m512i o = _mm512_loadu_si512((const __m512i *)out + i);
        _mm512_storeu_si512((__m512i *)out + i, w32_add(o, w32_shoupmod(a, s64, sp64, q64), q32));
    }
}

static void w32_add_vec(uint32_t *out, uint32_t *in1, uint32_t *in2, uint64_t n, Modulus mod)
{
    W32_LOCALS;
    for (size_t i = 0; i < n / W32_LANES; i++)
    {
        const __m512i a = _mm512_loadu_si512((const __m512i *)in1 + i);
        const __m512i b = _mm512_loadu_si512((const __m512i *)in2 + i);
        _mm512_storeu_si512((__m512i *)out + i, w32_add(a, b, q32));
    }
}

static void w32_sub_vec(uint32_t *out, uint32_t *in1, uint32_t *in2, uint64_t n, Modulus mod)
{
    W32_LOCALS;
    for (size_t i = 0; i < n / W32_LANES; i++)
    {
        const __m512i a = _mm512_loadu_si512((const __m512i *)in1 + i);
        const __m512i b = _mm512_loadu_si512((const __m512i *)in2 + i);
        _mm512_storeu_si512((__m512i *)out + i, w32_sub(a, b, q32));
    }
}

static void w32_negate_vec(uint32_t *out, uint32_t *in, uint64_t n, Modulus mod)
{
    W32_LOCALS;
    const __m512i zero = _mm512_setzero_si512();
    for (size_t i = 0; i < n / W32_LANES; i++)
    {
        const __m512i a = _mm512_loadu_si512((const __m512i *)in + i);
        // 0 negates to 0, not to q
        const __mmask16 nz = _mm512_cmpneq_epu32_mask(a, zero);
        _mm512_storeu_si512((__m512i *)out + i, _mm512_maskz_sub_epi32(nz, q32, a));
    }
}

static void w32_add_scalar_vec(uint32_t *out, uint32_t *in, uint64_t scalar, uint64_t n,
                               Modulus mod)
{
    W32_LOCALS;
    const __m512i s = _mm512_set1_epi32((int)modq(scalar, mod));
    for (size_t i = 0; i < n / W32_LANES; i++)
    {
        const __m512i a = _mm512_loadu_si512((const __m512i *)in + i);
        _mm512_storeu_si512((__m512i *)out + i, w32_add(a, s, q32));
    }
}

static void w32_sub_scalar_vec(uint32_t *out, uint32_t *in, uint64_t scalar, uint64_t n,
                               Modulus mod)
{
    W32_LOCALS;
    const __m512i s = _mm512_set1_epi32((int)modq(scalar, mod));
    for (size_t i = 0; i < n / W32_LANES; i++)
    {
        const __m512i a = _mm512_loadu_si512((const __m512i *)in + i);
        _mm512_storeu_si512((__m512i *)out + i, w32_sub(a, s, q32));
    }
}

/* Barrett-reduce eight arbitrary 64-bit words. Same constants the 64-bit
   families use, so it agrees with them by construction. */
static inline __m512i w32_reduce_word8(__m512i v, __m512i q64, __m512i barr_lo, unsigned prs)
{
    const __m512i c1 = _mm512_srli_epi64(v, prs);
    const __m512i q_hat = w32_mulhi_approx_64(c1, barr_lo);
    __m512i r = _mm512_sub_epi64(v, _mm512_mullo_epi64(q_hat, q64));
    r = _mm512_min_epu64(r, _mm512_sub_epi64(r, q64));
    return _mm512_min_epu64(r, _mm512_sub_epi64(r, q64));
}

// Eight 64-bit words to eight 32-bit lanes, and back. One instruction each.
static void w32_narrow_vec(uint32_t *out, const uint64_t *in, uint64_t n)
{
    for (uint64_t i = 0; i < n / 8; i++)
        _mm256_storeu_si256((__m256i *)(out + 8 * i),
                            _mm512_cvtepi64_epi32(_mm512_loadu_si512((const __m512i *)in + i)));
}

static void w32_widen_vec(uint64_t *out, const uint32_t *in, uint64_t n)
{
    for (uint64_t i = 0; i < n / 8; i++)
        _mm512_storeu_si512((__m512i *)out + i, _mm512_cvtepu32_epi64(_mm256_loadu_si256(
                                                    (const __m256i *)(in + 8 * i))));
}

static void w32_reduce_from_wide_vec(uint32_t *out, const uint64_t *in, uint64_t n, Modulus mod)
{
    W32_LOCALS;
    for (uint64_t i = 0; i < n / 8; i++)
    {
        const __m512i r =
            w32_reduce_word8(_mm512_loadu_si512((const __m512i *)in + i), q64, barr_lo, prs);
        _mm256_storeu_si256((__m256i *)(out + 8 * i), _mm512_cvtepi64_epi32(r));
    }
}

static void w32_reduce_to_wide_vec(uint64_t *out, const uint32_t *in, uint64_t n, Modulus mod)
{
    W32_LOCALS;
    for (uint64_t i = 0; i < n / 8; i++)
    {
        const __m512i v = _mm512_cvtepu32_epi64(_mm256_loadu_si256((const __m256i *)(in + 8 * i)));
        _mm512_storeu_si512((__m512i *)out + i, w32_reduce_word8(v, q64, barr_lo, prs));
    }
}

static void w32_reduce_vec(uint32_t *out, const uint32_t *in, uint64_t n, Modulus mod)
{
    W32_LOCALS;
    for (uint64_t i = 0; i < n / 8; i++)
    {
        const __m512i v = _mm512_cvtepu32_epi64(_mm256_loadu_si256((const __m256i *)(in + 8 * i)));
        const __m512i r = w32_reduce_word8(v, q64, barr_lo, prs);
        _mm256_storeu_si256((__m256i *)(out + 8 * i), _mm512_cvtepi64_epi32(r));
    }
}

#define W32_CENTERED_LOCALS(q_in)                                                                  \
    const __m512i half = _mm512_set1_epi64((long long)((q_in) >> 1));                              \
    const __m512i neg_q_in = _mm512_set1_epi64((long long)negate_modq(modq((q_in), mod), mod->q))

static inline __m512i w32_reduce_centered_word8(__m512i v, __m512i half, __m512i neg_q_in,
                                                __m512i q64, __m512i barr_lo, unsigned prs)
{
    return w32_reduce_word8(centered_shift(v, half, neg_q_in), q64, barr_lo, prs);
}

static void w32_reduce_centered_vec(uint32_t *out, const uint32_t *in, uint64_t q_in, uint64_t n,
                                    Modulus mod)
{
    W32_LOCALS;
    W32_CENTERED_LOCALS(q_in);
    for (uint64_t i = 0; i < n / 8; i++)
    {
        const __m512i v = _mm512_cvtepu32_epi64(_mm256_loadu_si256((const __m256i *)(in + 8 * i)));
        const __m512i r = w32_reduce_centered_word8(v, half, neg_q_in, q64, barr_lo, prs);
        _mm256_storeu_si256((__m256i *)(out + 8 * i), _mm512_cvtepi64_epi32(r));
    }
}

static void w32_reduce_centered_from_wide_vec(uint32_t *out, const uint64_t *in, uint64_t q_in,
                                              uint64_t n, Modulus mod)
{
    W32_LOCALS;
    W32_CENTERED_LOCALS(q_in);
    for (uint64_t i = 0; i < n / 8; i++)
    {
        const __m512i v = _mm512_loadu_si512((const __m512i *)in + i);
        const __m512i r = w32_reduce_centered_word8(v, half, neg_q_in, q64, barr_lo, prs);
        _mm256_storeu_si256((__m256i *)(out + 8 * i), _mm512_cvtepi64_epi32(r));
    }
}

static void w32_reduce_centered_to_wide_vec(uint64_t *out, const uint32_t *in, uint64_t q_in,
                                            uint64_t n, Modulus mod)
{
    W32_LOCALS;
    W32_CENTERED_LOCALS(q_in);
    for (uint64_t i = 0; i < n / 8; i++)
    {
        const __m512i v = _mm512_cvtepu32_epi64(_mm256_loadu_si256((const __m256i *)(in + 8 * i)));
        _mm512_storeu_si512((__m512i *)out + i,
                            w32_reduce_centered_word8(v, half, neg_q_in, q64, barr_lo, prs));
    }
}

#endif // VFHE_HAVE_AVX512IFMA

/* --- entry points: the vector body on the longest prefix of whole lane groups, the scalar body
   on what is left (all of it below one lane group, and everything without AVX-512). --- */

#if VFHE_HAVE_AVX512IFMA
#define W32_HEAD(n, lanes) ((n) - (n) % (lanes))
#define W32_VEC(head, call)                                                                        \
    do                                                                                             \
    {                                                                                              \
        if (head)                                                                                  \
            call;                                                                                  \
    } while (0)
#else
#define W32_HEAD(n, lanes) ((void)(lanes), (uint64_t)0)
#define W32_VEC(head, call) ((void)(head))
#endif

static void mul_w32_generic(uint32_t *out, uint32_t *in1, uint32_t *in2, uint64_t n, Modulus mod)
{
    const uint64_t h = W32_HEAD(n, W32_LANES);
    W32_VEC(h, w32_mul_vec(out, in1, in2, h, mod));
    w32_mul_scalar(out + h, in1 + h, in2 + h, n - h, mod);
}

static void mul_addto_w32_generic(uint32_t *out, uint32_t *in1, uint32_t *in2, uint64_t n,
                                  Modulus mod)
{
    const uint64_t h = W32_HEAD(n, W32_LANES);
    W32_VEC(h, w32_mul_addto_vec(out, in1, in2, h, mod));
    w32_mul_addto_scalar(out + h, in1 + h, in2 + h, n - h, mod);
}

static void mul_subto_w32_generic(uint32_t *out, uint32_t *in1, uint32_t *in2, uint64_t n,
                                  Modulus mod)
{
    const uint64_t h = W32_HEAD(n, W32_LANES);
    W32_VEC(h, w32_mul_subto_vec(out, in1, in2, h, mod));
    w32_mul_subto_scalar(out + h, in1 + h, in2 + h, n - h, mod);
}

static void scale_w32_generic(uint32_t *out, uint32_t *in, uint64_t scale, uint64_t n, Modulus mod)
{
    const uint64_t h = W32_HEAD(n, W32_LANES);
    W32_VEC(h, w32_scale_vec(out, in, scale, h, mod));
    w32_scale_scalar(out + h, in + h, scale, n - h, mod);
}

static void fma_w32_generic(uint32_t *out, uint32_t *in, uint64_t scale, uint64_t n, Modulus mod)
{
    const uint64_t h = W32_HEAD(n, W32_LANES);
    W32_VEC(h, w32_fma_vec(out, in, scale, h, mod));
    w32_fma_scalar(out + h, in + h, scale, n - h, mod);
}

void mod_eltwise_add_w32(uint32_t *out, uint32_t *in1, uint32_t *in2, uint64_t n, Modulus mod)
{
    const uint64_t h = W32_HEAD(n, W32_LANES);
    W32_VEC(h, w32_add_vec(out, in1, in2, h, mod));
    w32_add_scalar_body(out + h, in1 + h, in2 + h, n - h, mod);
}

void mod_eltwise_sub_w32(uint32_t *out, uint32_t *in1, uint32_t *in2, uint64_t n, Modulus mod)
{
    const uint64_t h = W32_HEAD(n, W32_LANES);
    W32_VEC(h, w32_sub_vec(out, in1, in2, h, mod));
    w32_sub_scalar_body(out + h, in1 + h, in2 + h, n - h, mod);
}

void mod_eltwise_negate_w32(uint32_t *out, uint32_t *in, uint64_t n, Modulus mod)
{
    const uint64_t h = W32_HEAD(n, W32_LANES);
    W32_VEC(h, w32_negate_vec(out, in, h, mod));
    w32_negate_scalar(out + h, in + h, n - h, mod);
}

void mod_eltwise_add_scalar_w32(uint32_t *out, uint32_t *in, uint64_t scalar, uint64_t n,
                                Modulus mod)
{
    const uint64_t h = W32_HEAD(n, W32_LANES);
    W32_VEC(h, w32_add_scalar_vec(out, in, scalar, h, mod));
    w32_add_scalarv_scalar(out + h, in + h, scalar, n - h, mod);
}

void mod_eltwise_sub_scalar_w32(uint32_t *out, uint32_t *in, uint64_t scalar, uint64_t n,
                                Modulus mod)
{
    const uint64_t h = W32_HEAD(n, W32_LANES);
    W32_VEC(h, w32_sub_scalar_vec(out, in, scalar, h, mod));
    w32_sub_scalarv_scalar(out + h, in + h, scalar, n - h, mod);
}

/* The width-changing entry points. Their vector bodies take 8 lanes at a time rather than 16,
   since one side is 64-bit. */

void vec_narrow_u32_from_u64(uint32_t *out, const uint64_t *in, uint64_t n)
{
    const uint64_t h = W32_HEAD(n, 8);
    W32_VEC(h, w32_narrow_vec(out, in, h));
    w32_narrow_scalar(out + h, in + h, n - h);
}

void vec_widen_u64_from_u32(uint64_t *out, const uint32_t *in, uint64_t n)
{
    const uint64_t h = W32_HEAD(n, 8);
    W32_VEC(h, w32_widen_vec(out, in, h));
    w32_widen_scalar(out + h, in + h, n - h);
}

#if !VFHE_HAVE_AVX512IFMA
static void w32_reduce_signed_scalar(uint32_t *out, const int64_t *in, uint64_t n, Modulus mod)
{
    for (uint64_t i = 0; i < n; i++)
    {
        const int64_t v = in[i];
        const uint64_t a = modq(v < 0 ? -(uint64_t)v : (uint64_t)v, mod);
        out[i] = (uint32_t)(v < 0 ? negate_modq(a, mod->q) : a);
    }
}

void mod_eltwise_reduce_signed_w32(uint32_t *out, int64_t *in, uint64_t n, Modulus mod)
{
    w32_reduce_signed_scalar(out, in, n, mod);
}
#endif

static void reduce_w32_generic(uint32_t *out, uint32_t *in, uint64_t n, Modulus mod)
{
    const uint64_t h = W32_HEAD(n, 8);
    W32_VEC(h, w32_reduce_vec(out, in, h, mod));
    w32_reduce_scalar(out + h, in + h, n - h, mod);
}

static void reduce_w32_from_u64_generic(uint32_t *out, uint64_t *in, uint64_t n, Modulus mod)
{
    const uint64_t h = W32_HEAD(n, 8);
    W32_VEC(h, w32_reduce_from_wide_vec(out, in, h, mod));
    w32_reduce_from_wide_scalar(out + h, in + h, n - h, mod);
}

void mod_eltwise_reduce_from_u32(uint64_t *out, uint32_t *in, uint64_t n, Modulus mod)
{
    const uint64_t h = W32_HEAD(n, 8);
    W32_VEC(h, w32_reduce_to_wide_vec(out, in, h, mod));
    w32_reduce_to_wide_scalar(out + h, in + h, n - h, mod);
}

static void reduce_centered_w32_generic(uint32_t *out, uint32_t *in, uint64_t q_in, uint64_t n,
                                        Modulus mod)
{
    const uint64_t h = W32_HEAD(n, 8);
    W32_VEC(h, w32_reduce_centered_vec(out, in, q_in, h, mod));
    w32_reduce_centered_scalar(out + h, in + h, q_in, n - h, mod);
}

static void reduce_centered_w32_from_u64_generic(uint32_t *out, uint64_t *in, uint64_t q_in,
                                                 uint64_t n, Modulus mod)
{
    const uint64_t h = W32_HEAD(n, 8);
    W32_VEC(h, w32_reduce_centered_from_wide_vec(out, in, q_in, h, mod));
    w32_reduce_centered_from_wide_scalar(out + h, in + h, q_in, n - h, mod);
}

void mod_eltwise_reduce_centered_from_u32(uint64_t *out, uint32_t *in, uint64_t q_in, uint64_t n,
                                          Modulus mod)
{
    const uint64_t h = W32_HEAD(n, 8);
    W32_VEC(h, w32_reduce_centered_to_wide_vec(out, in, q_in, h, mod));
    w32_reduce_centered_to_wide_scalar(out + h, in + h, q_in, n - h, mod);
}

/* mod_eltwise_linear_combination_group on narrow rows, whose coefficients are 32-bit words. */

/* The scalar body: the whole implementation without AVX-512, and the coefficients past the last
   whole vector with it. Products of values below q < 2^30 are below 2^60, so runs of 15 terms
   are summed in 64 bits before each reduction. The coefficients are taken in spans of
   W32_COMBINATION_SPAN, whose sums are kept in two stack arrays. */
#define W32_COMBINATION_SPAN 64

static void w32_linear_combination_group_scalar(uint32_t *const *out, uint32_t *const *x,
                                                uint64_t offset, const uint64_t *const *entries,
                                                const uint32_t *terms, uint64_t count,
                                                uint64_t outputs, uint64_t n, int first,
                                                Modulus mod)
{
    const uint64_t q = mod->q;
    uint64_t sum[W32_COMBINATION_SPAN], acc[W32_COMBINATION_SPAN];
    for (uint64_t r = 0; r < outputs; r++)
    {
        const uint64_t *e = entries[r];
        uint32_t *o = out[r] + offset;
        for (uint64_t i0 = 0; i0 < n; i0 += W32_COMBINATION_SPAN)
        {
            const uint64_t len = n - i0 < W32_COMBINATION_SPAN ? n - i0 : W32_COMBINATION_SPAN;
            for (uint64_t i = 0; i < len; i++)
                acc[i] = first ? 0 : o[i0 + i];
            for (uint64_t k0 = 0; k0 < count; k0 += 15)
            {
                const uint64_t k1 = count - k0 < 15 ? count : k0 + 15;
                for (uint64_t i = 0; i < len; i++)
                    sum[i] = 0;
                for (uint64_t k = k0; k < k1; k++)
                {
                    const uint64_t entry = e[k];
                    const uint32_t *xt = x[terms[k]] + offset + i0;
                    for (uint64_t i = 0; i < len; i++)
                        sum[i] += entry * xt[i];
                }
                for (uint64_t i = 0; i < len; i++)
                    acc[i] = add_modq(acc[i], modq(sum[i], mod), q);
            }
            for (uint64_t i = 0; i < len; i++)
                o[i0 + i] = (uint32_t)acc[i];
        }
    }
}

#if VFHE_HAVE_AVX512IFMA

/* The vector body. A register tile covers the group's outputs by W32_COMBINATION_TILE_VECTORS
   vectors of 16 coefficients. `vpmuludq` multiplies the low 32-bit halves of 64-bit lanes, so the
   even and the odd coefficients of a vector are multiplied separately, and each output vector has
   two vectors of eight 64-bit sums.

   An exact run of terms is summed in 64 bits: each product is at most (q - 1)^2, and a run holds
   as many terms as fit below 2^64 (at least 16, since q < 2^30). After each run, its sums are
   split into their high and low 32-bit halves, which are added to two running sums. With at most
   MOD_INNER_PRODUCT_MAX_TERMS terms there are at most q runs (one when q < 2^16, whose runs hold
   all 4096 terms), so the running sums stay below q 2^32, which w32_reduce_prod takes. They are
   reduced once at the end, as hi * (2^32 mod q) + lo, with three w32_reduce_prod calls.

   While it sums a term, a register tile prefetches the coefficients it will read
   W32_COMBINATION_PREFETCH_TERMS terms later in the list. */
#define W32_COMBINATION_TILE_VECTORS 2
#define W32_COMBINATION_PREFETCH_TERMS 8

// Sums the listed terms into the register tile of `outputs` outputs by `vecs` vectors that starts
// at coefficient `off`, in exact runs of `run` terms, then reduces the sums into the outputs,
// replacing what they hold when `first` and adding to it otherwise.
static inline __attribute__((always_inline)) void
w32_linear_combination_tile(const int outputs, const int vecs, uint32_t *const *out,
                            uint32_t *const *x, uint64_t off, const uint64_t *const *entries,
                            const uint32_t *terms, uint64_t count, uint64_t run, int first,
                            Modulus mod)
{
    W32_LOCALS;
    const __m512i zero = _mm512_setzero_si512();
    const __m512i low_mask = _mm512_set1_epi64(0xffffffffLL);
    const __m512i two32 = _mm512_set1_epi64((long long)((1ULL << 32) % mod->q));
    // [r][2 v] holds the even coefficients of vector v, [r][2 v + 1] the odd ones.
    __m512i sum[MOD_COMBINATION_ROWS][2 * W32_COMBINATION_TILE_VECTORS],
        hi[MOD_COMBINATION_ROWS][2 * W32_COMBINATION_TILE_VECTORS],
        lo[MOD_COMBINATION_ROWS][2 * W32_COMBINATION_TILE_VECTORS];
    for (int r = 0; r < outputs; r++)
        for (int k = 0; k < 2 * vecs; k++)
            hi[r][k] = lo[r][k] = zero;
    for (uint64_t k0 = 0; k0 < count; k0 += run)
    {
        const uint64_t k1 = count - k0 < run ? count : k0 + run;
        for (int r = 0; r < outputs; r++)
            for (int k = 0; k < 2 * vecs; k++)
                sum[r][k] = zero;
        for (uint64_t t = k0; t < k1; t++)
        {
            if (t + W32_COMBINATION_PREFETCH_TERMS < count)
            {
                const char *ahead =
                    (const char *)(x[terms[t + W32_COMBINATION_PREFETCH_TERMS]] + off);
                for (int v = 0; v < vecs; v++)
                    _mm_prefetch(ahead + 64 * v, _MM_HINT_T0);
            }
            __m512i xv[2 * W32_COMBINATION_TILE_VECTORS];
            for (int v = 0; v < vecs; v++)
            {
                xv[2 * v] = _mm512_loadu_si512((const __m512i *)(x[terms[t]] + off) + v);
                xv[2 * v + 1] = _mm512_srli_epi64(xv[2 * v], 32);
            }
            for (int r = 0; r < outputs; r++)
            {
                const __m512i broadcast = _mm512_set1_epi64((long long)entries[r][t]);
                for (int k = 0; k < 2 * vecs; k++)
                    sum[r][k] = _mm512_add_epi64(sum[r][k], _mm512_mul_epu32(xv[k], broadcast));
            }
        }
        for (int r = 0; r < outputs; r++)
            for (int k = 0; k < 2 * vecs; k++)
            {
                hi[r][k] = _mm512_add_epi64(hi[r][k], _mm512_srli_epi64(sum[r][k], 32));
                lo[r][k] = _mm512_add_epi64(lo[r][k], _mm512_and_si512(sum[r][k], low_mask));
            }
    }
    for (int r = 0; r < outputs; r++)
        for (int v = 0; v < vecs; v++)
        {
            __m512i half[2];
            for (int e = 0; e < 2; e++)
            {
                const __m512i h = w32_reduce_prod(hi[r][2 * v + e], q64, barr_lo, prs);
                const __m512i l = w32_reduce_prod(lo[r][2 * v + e], q64, barr_lo, prs);
                const __m512i s = _mm512_add_epi64(
                    w32_reduce_prod(_mm512_mul_epu32(h, two32), q64, barr_lo, prs), l);
                half[e] = _mm512_min_epu64(s, _mm512_sub_epi64(s, q64));
            }
            // both halves are below q < 2^32, so each fills the low half of its 64-bit lane
            __m512i res = _mm512_or_si512(half[0], _mm512_slli_epi64(half[1], 32));
            __m512i *o = (__m512i *)(out[r] + off) + v;
            if (!first)
                res = w32_add(_mm512_loadu_si512(o), res, q32);
            _mm512_storeu_si512(o, res);
        }
}

// Runs w32_linear_combination_tile over the coefficients: register tiles of
// W32_COMBINATION_TILE_VECTORS vectors as far as they fit, then of one vector.
static inline __attribute__((always_inline)) void
w32_linear_combination_tiles(const int outputs, uint32_t *const *out, uint32_t *const *x,
                             uint64_t offset, const uint64_t *const *entries, const uint32_t *terms,
                             uint64_t count, uint64_t n_vec, uint64_t run, int first, Modulus mod)
{
    uint64_t v = 0;
    for (; v + W32_COMBINATION_TILE_VECTORS <= n_vec; v += W32_COMBINATION_TILE_VECTORS)
        w32_linear_combination_tile(outputs, W32_COMBINATION_TILE_VECTORS, out, x,
                                    offset + W32_LANES * v, entries, terms, count, run, first, mod);
    for (; v < n_vec; v++)
        w32_linear_combination_tile(outputs, 1, out, x, offset + W32_LANES * v, entries, terms,
                                    count, run, first, mod);
}

// `n` is a multiple of W32_LANES.
static void w32_linear_combination_group_vec(uint32_t *const *out, uint32_t *const *x,
                                             uint64_t offset, const uint64_t *const *entries,
                                             const uint32_t *terms, uint64_t count,
                                             uint64_t outputs, uint64_t n, int first, Modulus mod)
{
    const uint64_t n_vec = n / W32_LANES;
    const uint64_t largest = (mod->q - 1) * (mod->q - 1);
    uint64_t run = largest == 0 ? MOD_INNER_PRODUCT_MAX_TERMS : UINT64_MAX / largest;
    run = run > MOD_INNER_PRODUCT_MAX_TERMS ? MOD_INNER_PRODUCT_MAX_TERMS : run;
    if (outputs == 3)
        w32_linear_combination_tiles(3, out, x, offset, entries, terms, count, n_vec, run, first,
                                     mod);
    else if (outputs == 2)
        w32_linear_combination_tiles(2, out, x, offset, entries, terms, count, n_vec, run, first,
                                     mod);
    else if (outputs == 1)
        w32_linear_combination_tiles(1, out, x, offset, entries, terms, count, n_vec, run, first,
                                     mod);
}

#endif // VFHE_HAVE_AVX512IFMA

static void linear_combination_group_w32_generic(uint32_t *const *out, uint32_t *const *x,
                                                 uint64_t offset, const uint64_t *const *entries,
                                                 const uint32_t *terms, uint64_t count,
                                                 uint64_t outputs, uint64_t n, int first,
                                                 Modulus mod)
{
    assert(count <= MOD_INNER_PRODUCT_MAX_TERMS);
    const uint64_t h = W32_HEAD(n, W32_LANES);
    W32_VEC(h, w32_linear_combination_group_vec(out, x, offset, entries, terms, count, outputs, h,
                                                first, mod));
    w32_linear_combination_group_scalar(out, x, offset + h, entries, terms, count, outputs, n - h,
                                        first, mod);
}

#if VFHE_HAVE_AVX512IFMA
/* Helpers later versions use as well: outside the switch. */
/* How a sum of `count` products of values below q is kept in 64 bits and brought home. B: the bits
 * of q. */
typedef struct
{
    uint64_t every;    /* terms between two subtractions; count or more: none */
    uint64_t multiple; /* what they subtract where it fits: q floor(2^63 / q) */
    int folds;         /* S <- (S >> 32) (2^32 mod q) + (S mod 2^32), to get below 2^(B+30) */
} Sum32Plan;

static __attribute__((unused)) Sum32Plan sum32_plan(uint64_t q, uint64_t count)
{
    const uint64_t top = (q - 1) * (q - 1), r = (1ULL << 32) % q;
    const int bits = 64 - __builtin_clzll(q);
    Sum32Plan p = {count, 0, 0};
    unsigned __int128 bound = (unsigned __int128)top * count;
    if (bound > UINT64_MAX)
    {
        p.multiple = (1ULL << 63) / q * q;
        p.every = (UINT64_MAX - (1ULL << 63) - q) / top;
        bound = UINT64_MAX;
    }
    for (; bound >= 1ULL << (bits + 30); p.folds++)
        bound = (bound >> 32) * r + (bound < UINT32_MAX ? bound : UINT32_MAX);
    return p;
}

static inline __attribute__((always_inline)) void
combination_tile_32(const int outputs, const int vecs, const int folds, const int subtract,
                    uint32_t *const *out, uint32_t *const *x, uint64_t off,
                    const uint64_t *const *entries, const uint32_t *terms, uint64_t count,
                    const Sum32Plan *p, int first, Modulus mod)
{
    const uint64_t q = mod->q;
    const int bits = 64 - __builtin_clzll(q);
    const __m512i q64 = _mm512_set1_epi64((long long)q), q32 = _mm512_set1_epi32((int)q);
    const __m512i mu = _mm512_set1_epi64((long long)(((unsigned __int128)1 << (bits + 31)) / q));
    const __m512i r32 = _mm512_set1_epi64((long long)((1ULL << 32) % q));
    const __m512i low = _mm512_set1_epi64(0xffffffffLL);
    const __m512i multiple = _mm512_set1_epi64((long long)p->multiple);
    const __m128i shift = _mm_cvtsi32_si128(bits - 2);
    /* [r][2v] the even coefficients of vector v, [r][2v + 1] the odd ones */
    __m512i sum[MOD_COMBINATION_ROWS][4];
    for (int r = 0; r < outputs; r++)
        for (int k = 0; k < 2 * vecs; k++)
            sum[r][k] = _mm512_setzero_si512();
    uint64_t left = p->every;
    for (uint64_t t = 0; t < count; t++, left--)
    {
        if (t + W32_COMBINATION_PREFETCH_TERMS < count)
        {
            const char *ahead = (const char *)(x[terms[t + W32_COMBINATION_PREFETCH_TERMS]] + off);
            for (int v = 0; v < vecs; v++)
                _mm_prefetch(ahead + 64 * v, _MM_HINT_T0);
        }
        if (subtract && left == 0)
        {
            left = p->every;
            for (int r = 0; r < outputs; r++)
                for (int k = 0; k < 2 * vecs; k++)
                    sum[r][k] = _mm512_min_epu64(sum[r][k], _mm512_sub_epi64(sum[r][k], multiple));
        }
        __m512i xv[4];
        for (int v = 0; v < vecs; v++)
        {
            xv[2 * v] = _mm512_loadu_si512(x[terms[t]] + off + 16 * v);
            xv[2 * v + 1] = _mm512_srli_epi64(xv[2 * v], 32);
        }
        for (int r = 0; r < outputs; r++)
        {
            const __m512i e = _mm512_set1_epi64((long long)entries[r][t]);
            for (int k = 0; k < 2 * vecs; k++)
                sum[r][k] = _mm512_add_epi64(sum[r][k], _mm512_mul_epu32(xv[k], e));
        }
    }
    for (int r = 0; r < outputs; r++)
        for (int v = 0; v < vecs; v++)
        {
            __m512i half[2];
            for (int e = 0; e < 2; e++)
            {
                __m512i s = sum[r][2 * v + e];
                for (int f = 0; f < folds; f++)
                    s = _mm512_add_epi64(_mm512_mul_epu32(_mm512_srli_epi64(s, 32), r32),
                                         _mm512_and_si512(s, low));
                const __m512i Q =
                    _mm512_srli_epi64(_mm512_mul_epu32(_mm512_srl_epi64(s, shift), mu), 33);
                half[e] = _mm512_sub_epi64(s, _mm512_mul_epu32(Q, q64)); /* below 2q < 2^32 */
            }
            __m512i z = _mm512_mask_shuffle_epi32(half[0], 0xAAAA, half[1], (_MM_PERM_ENUM)0xA0);
            z = _mm512_min_epu32(z, _mm512_sub_epi32(z, q32));
            uint32_t *o = out[r] + off + 16 * v;
            _mm512_storeu_si512(o, first ? z : w32_add(_mm512_loadu_si512(o), z, q32));
        }
}

/* combination_tile_32 on 8 coefficients, one to a 64-bit lane. */
static inline __attribute__((always_inline)) void
combination_half_tile_32(const int outputs, const int folds, const int subtract,
                         uint32_t *const *out, uint32_t *const *x, uint64_t off,
                         const uint64_t *const *entries, const uint32_t *terms, uint64_t count,
                         const Sum32Plan *p, int first, Modulus mod)
{
    const uint64_t q = mod->q;
    const int bits = 64 - __builtin_clzll(q);
    const __m512i q64 = _mm512_set1_epi64((long long)q);
    const __m512i mu = _mm512_set1_epi64((long long)(((unsigned __int128)1 << (bits + 31)) / q));
    const __m512i r32 = _mm512_set1_epi64((long long)((1ULL << 32) % q));
    const __m512i low = _mm512_set1_epi64(0xffffffffLL);
    const __m512i multiple = _mm512_set1_epi64((long long)p->multiple);
    const __m128i shift = _mm_cvtsi32_si128(bits - 2);
    __m512i sum[MOD_COMBINATION_ROWS];
    for (int r = 0; r < outputs; r++)
        sum[r] = _mm512_setzero_si512();
    uint64_t left = p->every;
    for (uint64_t t = 0; t < count; t++, left--)
    {
        if (t + W32_COMBINATION_PREFETCH_TERMS < count)
            _mm_prefetch((const char *)(x[terms[t + W32_COMBINATION_PREFETCH_TERMS]] + off),
                         _MM_HINT_T0);
        if (subtract && left == 0)
        {
            left = p->every;
            for (int r = 0; r < outputs; r++)
                sum[r] = _mm512_min_epu64(sum[r], _mm512_sub_epi64(sum[r], multiple));
        }
        const __m512i xt =
            _mm512_cvtepu32_epi64(_mm256_loadu_si256((const __m256i *)(x[terms[t]] + off)));
        for (int r = 0; r < outputs; r++)
            sum[r] = _mm512_add_epi64(
                sum[r], _mm512_mul_epu32(xt, _mm512_set1_epi64((long long)entries[r][t])));
    }
    for (int r = 0; r < outputs; r++)
    {
        __m512i s = sum[r];
        for (int f = 0; f < folds; f++)
            s = _mm512_add_epi64(_mm512_mul_epu32(_mm512_srli_epi64(s, 32), r32),
                                 _mm512_and_si512(s, low));
        const __m512i Q = _mm512_srli_epi64(_mm512_mul_epu32(_mm512_srl_epi64(s, shift), mu), 33);
        __m512i z = _mm512_sub_epi64(s, _mm512_mul_epu32(Q, q64)); /* below 2q */
        z = _mm512_min_epu64(z, _mm512_sub_epi64(z, q64));
        __m256i *o = (__m256i *)(out[r] + off);
        if (!first)
        {
            z = _mm512_add_epi64(z, _mm512_cvtepu32_epi64(_mm256_loadu_si256(o)));
            z = _mm512_min_epu64(z, _mm512_sub_epi64(z, q64));
        }
        _mm256_storeu_si256(o, _mm512_cvtepi64_epi32(z));
    }
}

/* `n` is a multiple of 8. */
static void combination_w32_vec(uint32_t *const *out, uint32_t *const *x, uint64_t offset,
                                const uint64_t *const *entries, const uint32_t *terms,
                                uint64_t count, uint64_t outputs, uint64_t n, int first,
                                Modulus mod)
{
    const Sum32Plan p = sum32_plan(mod->q, count);
#define TILES(o, folds_, subtract_)                                                                \
    if (outputs == o && p.folds == folds_ && (p.multiple != 0) == subtract_)                       \
    {                                                                                              \
        uint64_t i = 0;                                                                            \
        for (; i + 32 <= n; i += 32)                                                               \
            combination_tile_32(o, 2, folds_, subtract_, out, x, offset + i, entries, terms,       \
                                count, &p, first, mod);                                            \
        for (; i + 16 <= n; i += 16)                                                               \
            combination_tile_32(o, 1, folds_, subtract_, out, x, offset + i, entries, terms,       \
                                count, &p, first, mod);                                            \
        if (i < n)                                                                                 \
            combination_half_tile_32(o, folds_, subtract_, out, x, offset + i, entries, terms,     \
                                     count, &p, first, mod);                                       \
    }
#define KINDS(o) TILES(o, 0, 0) TILES(o, 1, 0) TILES(o, 2, 0) TILES(o, 1, 1) TILES(o, 2, 1)
    KINDS(3)
    KINDS(2)
    KINDS(1)
#undef KINDS
#undef TILES
}

void mod_eltwise_linear_combination_group_w32(uint32_t *const *out, uint32_t *const *x,
                                              uint64_t offset, const uint64_t *const *entries,
                                              const uint32_t *terms, uint64_t count,
                                              uint64_t outputs, uint64_t n, int first, Modulus mod)
{
    const uint64_t head = mod->q >> 15 ? n - n % (W32_LANES / 2) : 0;
    if (head)
        combination_w32_vec(out, x, offset, entries, terms, count, outputs, head, first, mod);
    if (head < n)
        linear_combination_group_w32_generic(out, x, offset + head, entries, terms, count, outputs,
                                             n - head, first, mod);
}
#endif
#if VFHE_HAVE_AVX512IFMA
/* The odd 32-bit lanes of *p, each in both halves of its pair: a load, no shuffle. In assembly
   because the compiler, having loaded *p already, would shuffle the register. */
static inline __attribute__((always_inline)) __m512i w32_odd(const uint32_t *p)
{
    __m512i r;
    __asm__("vmovshdup %1, %0" : "=v"(r) : "m"(*(const __m512i_u *)p));
    return r;
}
#endif

static void inner32_scalar(uint32_t *out, uint32_t *const *a, uint32_t *const *b, uint64_t terms,
                           uint64_t from, uint64_t n, Modulus mod)
{
    for (uint64_t i = from; i < n; i++)
    {
        uint64_t s = out[i];
        for (uint64_t t = 0; t < terms;
             t++) /* each product is below 2^60, what is kept below 2^30 */
            s = modq(s + (uint64_t)a[t][i] * b[t][i], mod);
        out[i] = (uint32_t)s;
    }
}

#if VFHE_HAVE_AVX512IFMA
/* What closes a 64-bit sum. */
typedef struct
{
    __m512i q64, q32, mu, r32, low, multiple;
    __m128i shift;
} Sum32Mod;

static inline Sum32Mod sum32_mod(uint64_t q, const Sum32Plan *p)
{
    const int bits = 64 - __builtin_clzll(q);
    return (Sum32Mod){_mm512_set1_epi64((long long)q),
                      _mm512_set1_epi32((int)q),
                      _mm512_set1_epi64((long long)(((unsigned __int128)1 << (bits + 31)) / q)),
                      _mm512_set1_epi64((long long)((1ULL << 32) % q)),
                      _mm512_set1_epi64(0xffffffffLL),
                      _mm512_set1_epi64((long long)p->multiple),
                      _mm_cvtsi32_si128(bits - 2)};
}

/* Sums of the even and of the odd coefficients to 16 canonical words. */
static inline __attribute__((always_inline)) __m512i sum32_close(__m512i even, __m512i odd,
                                                                 const int folds, const Sum32Mod *m)
{
    __m512i s[2] = {even, odd};
#pragma GCC unroll 2
    for (int e = 0; e < 2; e++)
    {
        for (int f = 0; f < folds; f++)
            s[e] = _mm512_add_epi64(_mm512_mul_epu32(_mm512_srli_epi64(s[e], 32), m->r32),
                                    _mm512_and_si512(s[e], m->low));
        const __m512i Q =
            _mm512_srli_epi64(_mm512_mul_epu32(_mm512_srl_epi64(s[e], m->shift), m->mu), 33);
        s[e] = _mm512_sub_epi64(s[e], _mm512_mul_epu32(Q, m->q64));
    }
    const __m512i z = _mm512_mask_shuffle_epi32(s[0], 0xAAAA, s[1], (_MM_PERM_ENUM)0xA0);
    return _mm512_min_epu32(z, _mm512_sub_epi32(z, m->q32));
}

static inline __attribute__((always_inline)) void
inner32_tile(const int vecs, const int folds, const int subtract, uint32_t *out, uint32_t *const *a,
             uint32_t *const *b, uint64_t i, uint64_t terms, uint64_t every, const Sum32Mod *m)
{
    __m512i even[4], odd[4];
    for (int v = 0; v < vecs; v++)
        even[v] = odd[v] = _mm512_setzero_si512();
    uint64_t left = every;
    for (uint64_t t = 0; t < terms; t++, left--)
    {
        if (subtract && left == 0)
        {
            left = every;
            for (int v = 0; v < vecs; v++)
            {
                even[v] = _mm512_min_epu64(even[v], _mm512_sub_epi64(even[v], m->multiple));
                odd[v] = _mm512_min_epu64(odd[v], _mm512_sub_epi64(odd[v], m->multiple));
            }
        }
#pragma GCC unroll 4
        for (int v = 0; v < vecs; v++)
        {
            const uint32_t *x = a[t] + i + 16 * v, *y = b[t] + i + 16 * v;
            even[v] = _mm512_add_epi64(
                even[v], _mm512_mul_epu32(_mm512_loadu_si512(x), _mm512_loadu_si512(y)));
            odd[v] = _mm512_add_epi64(odd[v], _mm512_mul_epu32(w32_odd(x), w32_odd(y)));
        }
    }
    for (int v = 0; v < vecs; v++)
        _mm512_storeu_si512(out + i + 16 * v,
                            w32_add(_mm512_loadu_si512(out + i + 16 * v),
                                    sum32_close(even[v], odd[v], folds, m), m->q32));
}
#endif

void mod_eltwise_inner_product_addto_w32(uint32_t *out, uint32_t *const *a, uint32_t *const *b,
                                         uint64_t terms, uint64_t n, Modulus mod)
{
    uint64_t done = 0;
#if VFHE_HAVE_AVX512IFMA
    if (!(mod->q >> 15)) /* the bounds below are for primes of 16 bits and more: a product a term */
    {
        for (uint64_t t = 0; t < terms; t++)
            mul_addto_w32_generic(out, a[t], b[t], n, mod);
        return;
    }
    if (terms > 0)
    {
        const Sum32Plan p = sum32_plan(mod->q, terms);
        const Sum32Mod m = sum32_mod(mod->q, &p);
        const uint64_t head = n - n % W32_LANES;
#define KIND(folds_, subtract_)                                                                    \
    if (p.folds == folds_ && (p.multiple != 0) == subtract_)                                       \
    {                                                                                              \
        for (; done + 64 <= head; done += 64)                                                      \
            inner32_tile(4, folds_, subtract_, out, a, b, done, terms, p.every, &m);               \
        for (; done < head; done += 16)                                                            \
            inner32_tile(1, folds_, subtract_, out, a, b, done, terms, p.every, &m);               \
    }
        KIND(0, 0)
        KIND(1, 0)
        KIND(2, 0)
        KIND(1, 1)
        KIND(2, 1)
#undef KIND
    }
#endif
    inner32_scalar(out, a, b, terms, done, n, mod);
}

#if VFHE_HAVE_AVX512IFMA
typedef struct
{
    __m512i q32, q64, mu;
    __m128i shift;
} Product32;
E32 Product32 e32_product_mod(Modulus mod)
{
    return (Product32){_mm512_set1_epi32((int)mod->q), _mm512_set1_epi64((long long)mod->q),
                       _mm512_set1_epi64((long long)w32_product_mu(mod)),
                       _mm_cvtsi64_si128((long long)mod->prod_right_shift)};
}
/* The product of two varying rows, its odd lanes from duplicating loads and one shuffle to join. */
E32 __m512i e32_product(const uint32_t *a, const uint32_t *b, const Product32 *m)
{
    __m512i p[2] = {_mm512_mul_epu32(_mm512_loadu_si512(a), _mm512_loadu_si512(b)),
                    _mm512_mul_epu32(w32_odd(a), w32_odd(b))};
#pragma GCC unroll 2
    for (int e = 0; e < 2; e++)
    {
        const __m512i Q =
            _mm512_srli_epi64(_mm512_mul_epu32(_mm512_srl_epi64(p[e], m->shift), m->mu), 33);
        p[e] = _mm512_sub_epi64(p[e], _mm512_mul_epu32(Q, m->q64));
    }
    return e32_csub(_mm512_mask_shuffle_epi32(p[0], 0xAAAA, p[1], (_MM_PERM_ENUM)0xA0), m->q32);
}

#define HEAD16                                                                                     \
    const uint64_t head = n - n % 16;                                                              \
    uint64_t i = 0
#define LOAD(p) _mm512_loadu_si512((p) + i)
#define STORE(v) _mm512_storeu_si512(out + i, v)

void mod_eltwise_mul_w32(uint32_t *out, uint32_t *in1, uint32_t *in2, uint64_t n, Modulus mod)
{
    HEAD16;
    const Product32 m = e32_product_mod(mod);
    for (; i < head; i += 16)
        STORE(e32_product(in1 + i, in2 + i, &m));
    mul_w32_generic(out + i, in1 + i, in2 + i, n - i, mod);
}
void mod_eltwise_mul_addto_w32(uint32_t *out, uint32_t *in1, uint32_t *in2, uint64_t n, Modulus mod)
{
    HEAD16;
    const Product32 m = e32_product_mod(mod);
    for (; i < head; i += 16)
        STORE(w32_add(LOAD(out), e32_product(in1 + i, in2 + i, &m), m.q32));
    mul_addto_w32_generic(out + i, in1 + i, in2 + i, n - i, mod);
}
void mod_eltwise_mul_subto_w32(uint32_t *out, uint32_t *in1, uint32_t *in2, uint64_t n, Modulus mod)
{
    HEAD16;
    const Product32 m = e32_product_mod(mod);
    for (; i < head; i += 16)
        STORE(w32_sub(LOAD(out), e32_product(in1 + i, in2 + i, &m), m.q32));
    mul_subto_w32_generic(out + i, in1 + i, in2 + i, n - i, mod);
}

#define SHOUP_LOCALS                                                                               \
    const uint64_t s_ = modq(scale, mod);                                                          \
    const __m512i s = _mm512_set1_epi32((int)s_),                                                  \
                  sp = _mm512_set1_epi32((int)((s_ << 32) / mod->q));                              \
    const __m512i q = _mm512_set1_epi32((int)mod->q)
void mod_eltwise_scale_w32(uint32_t *out, uint32_t *in, uint64_t scale, uint64_t n, Modulus mod)
{
    HEAD16;
    SHOUP_LOCALS;
    for (; i < head; i += 16)
        STORE(e32_csub(e32_shoup(LOAD(in), w32_odd(in + i), s, sp, q), q));
    scale_w32_generic(out + i, in + i, scale, n - i, mod);
}
void mod_eltwise_fma_w32(uint32_t *out, uint32_t *in, uint64_t scale, uint64_t n, Modulus mod)
{
    HEAD16;
    SHOUP_LOCALS;
    const __m512i q2 = _mm512_add_epi32(q, q);
    for (; i < head; i += 16)
        STORE(e32_csub(
            e32_csub(_mm512_add_epi32(LOAD(out), e32_shoup(LOAD(in), w32_odd(in + i), s, sp, q)),
                     q2),
            q));
    fma_w32_generic(out + i, in + i, scale, n - i, mod);
}

void mod_eltwise_reduce_w32(uint32_t *out, uint32_t *in, uint64_t n, Modulus mod)
{
    HEAD16;
    const __m512i q = _mm512_set1_epi32((int)mod->q),
                  mu = _mm512_set1_epi32((int)((1ULL << 32) / mod->q));
    for (; i < head; i += 16)
        STORE(e32_csub(e32_barrett(LOAD(in), w32_odd(in + i), mu, q), q));
    reduce_w32_generic(out + i, in + i, n - i, mod);
}

/* in[i] in [0, q_in) as its centered residue: x + (x > q_in / 2 ? -q_in mod q : 0) fits the lane.
 */
void mod_eltwise_reduce_centered_w32(uint32_t *out, uint32_t *in, uint64_t q_in, uint64_t n,
                                     Modulus mod)
{
    HEAD16;
    if (q_in + mod->q <= 1ULL << 32)
    {
        const __m512i q = _mm512_set1_epi32((int)mod->q),
                      mu = _mm512_set1_epi32((int)((1ULL << 32) / mod->q));
        const __m512i half = _mm512_set1_epi32((int)(q_in >> 1));
        const __m512i neg = _mm512_set1_epi32((int)negate_modq(modq(q_in, mod), mod->q));
        for (; i < head; i += 16)
        {
            __m512i x = LOAD(in);
            x = _mm512_mask_add_epi32(x, _mm512_cmpgt_epu32_mask(x, half), x, neg);
            STORE(e32_csub(e32_barrett(x, _mm512_srli_epi64(x, 32), mu, q), q));
        }
    }
    reduce_centered_w32_generic(out + i, in + i, q_in, n - i, mod);
}

/* The same from 64-bit words, on the 52-bit multiplier. */
void mod_eltwise_reduce_centered_w32_from_u64(uint32_t *out, uint64_t *in, uint64_t q_in,
                                              uint64_t n, Modulus mod)
{
    HEAD16;
    if (q_in + mod->q <= 1ULL << 52)
    {
        const __m512i zero = _mm512_setzero_si512(), mq = _mm512_set1_epi64(-(long long)mod->q);
        const __m512i mu = _mm512_set1_epi64((long long)((1ULL << 52) / mod->q)),
                      q = _mm512_set1_epi32((int)mod->q);
        const __m512i half = _mm512_set1_epi64((long long)(q_in >> 1));
        const __m512i neg = _mm512_set1_epi64((long long)negate_modq(modq(q_in, mod), mod->q));
        const __m512i low =
            _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
        for (; i < head; i += 16)
        {
            __m512i r[2];
#pragma GCC unroll 2
            for (int e = 0; e < 2; e++)
            {
                const __m512i x = centered_shift(_mm512_loadu_si512(in + i + 8 * e), half, neg);
                r[e] = _mm512_madd52lo_epu64(x, _mm512_madd52hi_epu64(zero, x, mu), mq);
            }
            /* below 2q in the low 52 bits, so in the low 32 */
            STORE(e32_csub(_mm512_permutex2var_epi32(r[0], low, r[1]), q));
        }
    }
    reduce_centered_w32_from_u64_generic(out + i, in + i, q_in, n - i, mod);
}
#undef HEAD16
#undef LOAD
#undef STORE
#undef SHOUP_LOCALS
#endif

#define REDUCE_SIGNED_ANY 1 /* INT64_MIN included */
#if VFHE_HAVE_AVX512IFMA
/* 16 words x + offset (mod 2^64) to residues, `back` added. With x = top 2^44 + low, low + top
 * (2^44 mod q) is below 2^52, where one 52-bit quotient reduces it below 2q. */
static uint64_t reduce_words_32(uint32_t *out, const uint64_t *in, uint64_t n, const int is_signed,
                                Modulus mod)
{
    const uint64_t q = mod->q, head = n - n % 16;
    const __m512i r44 = _mm512_set1_epi64((long long)((1ULL << 44) % q)),
                  low44 = _mm512_set1_epi64((1LL << 44) - 1);
    const __m512i mu = _mm512_set1_epi64((long long)((1ULL << 52) / q)),
                  mq = _mm512_set1_epi64(-(long long)q);
    const __m512i sign = _mm512_set1_epi64((long long)(1ULL << 63));
    const __m512i back = _mm512_set1_epi64((long long)((q - (1ULL << 63) % q) % q)),
                  q32 = _mm512_set1_epi32((int)q);
    const __m512i even =
        _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    for (uint64_t i = 0; i < head; i += 16)
    {
        __m512i r[2];
#pragma GCC unroll 2
        for (int e = 0; e < 2; e++)
        {
            __m512i x = _mm512_loadu_si512(in + i + 8 * e);
            if (is_signed)
                x = _mm512_add_epi64(x, sign);
            __m512i y = _mm512_and_si512(x, low44);
            if (is_signed)
                y = _mm512_add_epi64(y, back);
            y = _mm512_madd52lo_epu64(y, _mm512_srli_epi64(x, 44), r44);
            r[e] =
                _mm512_madd52lo_epu64(y, _mm512_madd52hi_epu64(_mm512_setzero_si512(), y, mu), mq);
        }
        const __m512i z = _mm512_permutex2var_epi32(r[0], even, r[1]);
        _mm512_storeu_si512(out + i, _mm512_min_epu32(z, _mm512_sub_epi32(z, q32)));
    }
    return head;
}
void mod_eltwise_reduce_signed_w32(uint32_t *out, int64_t *in, uint64_t n, Modulus mod)
{
    /* The words after the last whole vector; -(uint64_t) is right for INT64_MIN too. */
    for (uint64_t i = reduce_words_32(out, (const uint64_t *)in, n, 1, mod); i < n; i++)
    {
        const uint64_t r = modq(in[i] < 0 ? 0 - (uint64_t)in[i] : (uint64_t)in[i], mod);
        out[i] = (uint32_t)(in[i] < 0 ? negate_modq(r, mod->q) : r);
    }
}
void mod_eltwise_reduce_w32_from_u64(uint32_t *out, uint64_t *in, uint64_t n, Modulus mod)
{
    const uint64_t i = reduce_words_32(out, in, n, 0, mod);
    reduce_w32_from_u64_generic(out + i, in + i, n - i, mod);
}
#endif

#if !VFHE_HAVE_AVX512IFMA
// An engine without AVX-512 IFMA has the generic kernels alone.
void mod_eltwise_mul_w32(uint32_t *out, uint32_t *in1, uint32_t *in2, uint64_t n, Modulus mod)
{
    mul_w32_generic(out, in1, in2, n, mod);
}

void mod_eltwise_mul_addto_w32(uint32_t *out, uint32_t *in1, uint32_t *in2, uint64_t n, Modulus mod)
{
    mul_addto_w32_generic(out, in1, in2, n, mod);
}

void mod_eltwise_mul_subto_w32(uint32_t *out, uint32_t *in1, uint32_t *in2, uint64_t n, Modulus mod)
{
    mul_subto_w32_generic(out, in1, in2, n, mod);
}

void mod_eltwise_scale_w32(uint32_t *out, uint32_t *in, uint64_t scale, uint64_t n, Modulus mod)
{
    scale_w32_generic(out, in, scale, n, mod);
}

void mod_eltwise_fma_w32(uint32_t *out, uint32_t *in, uint64_t scale, uint64_t n, Modulus mod)
{
    fma_w32_generic(out, in, scale, n, mod);
}

void mod_eltwise_reduce_w32(uint32_t *out, uint32_t *in, uint64_t n, Modulus mod)
{
    reduce_w32_generic(out, in, n, mod);
}

void mod_eltwise_reduce_w32_from_u64(uint32_t *out, uint64_t *in, uint64_t n, Modulus mod)
{
    reduce_w32_from_u64_generic(out, in, n, mod);
}

void mod_eltwise_reduce_centered_w32(uint32_t *out, uint32_t *in, uint64_t q_in, uint64_t n,
                                     Modulus mod)
{
    reduce_centered_w32_generic(out, in, q_in, n, mod);
}

void mod_eltwise_reduce_centered_w32_from_u64(uint32_t *out, uint64_t *in, uint64_t q_in,
                                              uint64_t n, Modulus mod)
{
    reduce_centered_w32_from_u64_generic(out, in, q_in, n, mod);
}

void mod_eltwise_linear_combination_group_w32(uint32_t *const *out, uint32_t *const *x,
                                              uint64_t offset, const uint64_t *const *entries,
                                              const uint32_t *terms, uint64_t count,
                                              uint64_t outputs, uint64_t n, int first, Modulus mod)
{
    linear_combination_group_w32_generic(out, x, offset, entries, terms, count, outputs, n, first,
                                         mod);
}
#endif // !VFHE_HAVE_AVX512IFMA
