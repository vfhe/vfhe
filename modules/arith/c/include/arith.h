// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
#ifndef __NTT_H__
#define __NTT_H__

#include <x86_64.h>

#include <stdbool.h>
#include <stdint.h>
#include <assert.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

// The width the multiprecision kernels work in: one 64-bit word on the portable
// engine, one 512-bit vector where the engine has IFMA.
//
// Opaque to anyone but this library. The API only ever passes POINTERS to it, so
// both spellings have the same ABI -- which means a consumer compiling against
// this header needs none of our engine flags to agree with us about layout. The
// build defines VFHE_BUILDING_LIBRARY for our own sources, which read the vector
// and therefore need the concrete type.
#ifdef VFHE_BUILDING_LIBRARY
#if VFHE_HAVE_AVX512IFMA
#include <immintrin.h>
typedef __m512i mp_vector_t;
#else
typedef uint64_t mp_vector_t;
#endif
#else
typedef struct _mp_vector mp_vector_t;
#endif

#ifdef __cplusplus
extern "C"
{
#endif

    /* A modulus q together with everything needed to reduce modulo it: the
       Barrett constants (k, m, m52), the IFMA split of m the 50-bit kernels
       multiply with, the wide Barrett pair (`barr_lo` = floor(2^(bits(q)+62) / q)
       and `prod_right_shift` = bits(q) - 2) that the radix-2^32 and radix-2^64
       kernels reduce a product with, and the 2^52 / 2^104 residues the
       multiprecision path folds with. This is all the modular-arithmetic
       kernels need -- `modq`, `mul_modq` and every `mod_eltwise_*` take one of
       these and nothing else.

       The constants depend on the engine's `modq` (mod.c vs mod_portable.c),
       so `mod_new` is defined next to it in each and is the single place they
       are derived. */
    typedef struct _Modulus
    {
        uint64_t q;
        uint64_t k;
        uint64_t m;
        uint64_t m52;
        uint64_t ifma_barr_lo;
        uint64_t ifma_prod_right_shift;
        uint64_t barr_lo;
        uint64_t prod_right_shift;
        uint64_t mp_w1;
        uint64_t mp_w2;
        /* The constants of the kernels on 16-bit words, derived for q < 2^14
           and zero above: floor(2^32 / q), q^-1 mod 2^32 (q odd),
           2^(16 - bits(q)), and the Barrett multipliers of one product and of
           a sum of two (kernels/mod_w16.h). `twice` says that one operand of a
           single product is scaled by 4 and not by 2. */
        struct
        {
            uint32_t inv, q_inverse;
            uint16_t shift, m1, m2;
            bool twice;
        } w16;
    } *Modulus;

    /* Returns NULL, explaining on stderr, for `q < 2` and for `q >= 2^62`.
       2^62 is the widest modulus any kernel family can hold: values are lazy
       in [0, 4q) between butterfly stages, so the reduction radix must satisfy
       4q <= B, and the widest radix available is 2^64. The bound is the same
       on every engine, so a modulus is either usable everywhere or refused
       everywhere. */
    Modulus mod_new(uint64_t q);
    void mod_free(Modulus mod);

    /* A negacyclic NTT of one length over one modulus: the twiddle tables
       (whose layout is engine-specific -- hence `void **`) and the roots they
       were built from.

       `mod` is **borrowed**: whoever created the modulus owns it, and
       `ntt_free_plan` leaves it alone. That lets several plans over the same
       prime at different lengths share one set of Barrett constants.

       `shoup_shift` is the base-2 logarithm of the Shoup radix the twiddle
       constants were precomputed at: 32, 52 or 64 on an engine with
       vectorized transforms, and 0 for the scalar tables, which carry no
       Shoup constants. It selects which kernel family may consume the tables,
       so `ntt_forward` and `ntt_reverse` read it rather than re-deriving a
       family from the modulus. */
    typedef struct _NTT_Plan
    {
        Modulus mod;
        uint64_t n;
        uint64_t root_of_unity;
        uint64_t inv_root_of_unity;
        uint64_t shoup_shift;
        void **ws_fwd;
        void **w_precon_fwd;
        void **ws_inv;
        void **w_precon_inv;
        /* The same tables for the 32-bit-word transform, and NULL unless this
           plan supports it (`ntt_w32_applies`). A plan over a narrow prime
           carries both sets, because the transform's word width belongs to the
           buffer and not to the modulus: a caller may hold 64-bit words over a
           narrow prime and transform them over this same plan. */
        void **ws_fwd32;
        void **w_precon_fwd32;
        void **ws_inv32;
        void **w_precon_inv32;
        /* 1/n and (1/n) * w, with their Shoup constants, for the inverse's
           folded final butterfly. */
        uint32_t inv_n32, inv_n32p, inv_nw32, inv_nw32p;
        /* The tables of the transform on 16-bit words: present for every prime
           below 2^14, at every length, and NULL otherwise. */
        struct _NTT_W16_Tables *w16;
    } *NTT_Plan;

    /* The incomplete NTT of R_q = Z_q[X]/(X^N+1) split into `split_degree`
       blocks, over `l` RNS primes. Owns both arrays: `mods[i]` is the modulus
       every kernel over prime i uses, and `plans[i]` is its length-N/split_degree
       transform, borrowing `mods[i]`. Grows in place (rns_base_extend_with_primes)
       -- see Ring.rns_rows on the Python side before sizing anything by `l`. */
    typedef struct _RNS_Base
    {
        NTT_Plan *plans;
        Modulus *mods;
        uint64_t split_degree;
        uint64_t **w;
        uint64_t N, l;
        /* Bit i set iff prime i's coefficients are stored 32 bits wide, and
           16 bits wide: no bit is set in both. */
        uint64_t w32_mask;
        uint64_t w16_mask;
        /* `w[i]` at the row's width, NULL for a prime of another: the block
           product multiplies a row by these, so they match the row. */
        uint32_t **w32;
        uint16_t **w16;
    } *RNS_Base;

    // Builds the base for `l` primes over transforms of length N / split_degree,
    // with its moduli, plans, and root-of-unity rows. There is no error return:
    // when a prime has no modulus or no NTT plan (see mod_new and
    // ntt_new_plan), or when l exceeds the 64 primes a mask selects, it prints
    // the reason to stderr and exits the process.
    RNS_Base new_rns_base(uint64_t *primes, uint64_t split_degree, uint64_t N, uint64_t l);
    uint64_t **rns_base_get_rou_matrix(RNS_Base base);
    // Appends `count` primes to `base`, with the same contract and the same
    // exits as new_rns_base for the grown base.
    void rns_base_extend_with_primes(RNS_Base base, uint64_t *new_primes, uint64_t count);
    // (Z_q[i](Q/q[i]))**-1 for i in [0,l): RNS, so it needs inverse_mod.
    void compute_RNS_Qhat_array(uint64_t *out, uint64_t *p, uint64_t l);

    // Releases a base and everything it owns: its moduli, its plans, and the
    // root-of-unity rows. Any NTT_Plan built elsewhere against one of these
    // moduli (rs_new_plans borrows them) must already be gone, and so must any
    // RNS_Polynomial allocated on this base.
    void rns_base_free(RNS_Base base);

    static inline uint64_t rns_mask_to_l(uint64_t mask)
    {
        uint64_t count = 0;
        while (mask)
        {
            count += (mask & 1);
            mask >>= 1;
        }
        return count;
    }

    // The position of the i-th set bit of `mask`, counting from i = 0 at the lowest, and that of
    // the highest set bit; -1 when there is none. For mask = 0b10100100, the set bits i = 0, 1, 2
    // are at positions 2, 5, 7.
    int rns_mask_get_active_index(uint64_t mask, uint64_t i);
    int rns_mask_get_last_active_index(uint64_t mask);

    /* An element of R_q in the mul (NTT) domain, one row per RNS prime.
     *
     * A row is held at the width its prime asks for: `rows16[i]` for a prime
     * below 2^14, `rows32[i]` for a narrow one, below 2^30, and `rows64[i]`
     * for the others. Exactly one of the three is non-NULL for each prime the
     * mask selects. `base->w16_mask` and `base->w32_mask` say which, and
     * they are derived from the prime, so the width is fixed for the life of
     * the prime index rather than chosen per object.
     *
     * The arrays are typed rather than one `void **` on purpose: reading a
     * 32-bit row as 64-bit is silent, data-dependent corruption, so the choice
     * is left where the compiler can check it. Reach for a row through
     * `rns_row64` / `rns_row32` / `rns_row16` (arith_internal.h), which assert
     * the width, or through `rns_row` together with its word.
     */
    typedef struct _RNS_Polynomial
    {
        uint64_t **rows64;
        uint32_t **rows32;
        uint16_t **rows16;
        RNS_Base base;
        uint64_t rns_mask;
        uint64_t allocated_l;
    } *RNS_Polynomial;

    /* The same, in the canonical (coefficient) domain. */
    typedef struct _RNSc_Polynomial
    {
        uint64_t **rows64;
        uint32_t **rows32;
        uint16_t **rows16;
        RNS_Base base;
        uint64_t rns_mask;
        uint64_t allocated_l;
    } *RNSc_Polynomial;

    typedef struct _ZqVector
    {
        uint64_t **elements;
        uint64_t n, l;
        Modulus *mods;
    } *ZqVector;

    typedef struct _IntPolynomial
    {
        uint64_t *coeffs;
        uint64_t N;
    } *IntPolynomial;

    /* The negacyclic transform of the plan's length n and modulus q, and its
       inverse. With psi = plan->root_of_unity, a primitive 2n-th root of unity,
       ntt_forward takes the coefficients of a polynomial P of degree < n, in
       natural order, to its values: out[i] = P(psi^(2 brv(i) + 1)), where brv
       reverses the log2(n) bits of i. ntt_reverse takes those values back to
       the coefficients, 1/n included. Both read and write n words below q.
       `out` may be `in`, and both must be 64-byte aligned. */
    void ntt_forward(uint64_t *out, uint64_t *in, NTT_Plan plan);
    void ntt_reverse(uint64_t *out, uint64_t *in, NTT_Plan plan);

    /* The same transforms on 32-bit words, 16 to a vector. Require
       `ntt_w32_applies(plan->n, plan->mod->q)`: a narrow prime and a length of
       at least 32. Output order and values are identical to the 64-bit
       transform's, coefficient for coefficient. `out` may be `in`, and both
       must be 64-byte aligned. */
    bool ntt_w32_applies(uint64_t n, uint64_t q);
    void ntt_forward_w32(uint32_t *out, uint32_t *in, NTT_Plan plan);
    void ntt_reverse_w32(uint32_t *out, uint32_t *in, NTT_Plan plan);

    /* The same transforms on 16-bit words, for a prime below 2^14, of any
       length the plan has. Output order and values are identical to the 64-bit
       transform's. `out` may be `in`; neither needs an alignment. */
    void ntt_forward_w16(uint16_t *out, const uint16_t *in, NTT_Plan plan);
    void ntt_reverse_w16(uint16_t *out, const uint16_t *in, NTT_Plan plan);

    // a + b, a - b and -a mod q, for a and b below q, and a * b mod q, for any words a and b. The
    // result is below q.
    uint64_t add_modq(uint64_t a, uint64_t b, uint64_t q);
    uint64_t sub_modq(uint64_t a, uint64_t b, uint64_t q);
    uint64_t negate_modq(uint64_t a, uint64_t q);
    uint64_t mul_modq(uint64_t a, uint64_t b, Modulus mod);
    // One 64-bit word reduced mod q, and the 128-bit value hi * 2^64 + lo
    // reduced mod q. Both are Barrett reductions -- no division.
    uint64_t modq(uint64_t x, Modulus mod);
    uint64_t modq_wide(uint64_t hi, uint64_t lo, Modulus mod);

    /* Element-wise operations modulo q on arrays of n words. `mul` writes
       in1[i] * in2[i] to out[i], `mul_addto` adds it and `mul_subto` subtracts
       it. Every word read is below q unless a comment says otherwise, and so is
       every word written. `out` may be an input, and n may be any length. From
       n = 8 on, every array must be 64-byte aligned: some kernels load and
       store whole aligned vectors, and crash otherwise. */
    void mod_eltwise_mul(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n, Modulus mod);
    void mod_eltwise_mul_addto(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n,
                               Modulus mod);
    void mod_eltwise_mul_subto(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n,
                               Modulus mod);
    // out[i] += sum_(t < terms) a[t][i] * b[t][i] (mod q) for i < n: element-wise inner
    // products, with one reduction per element where the kernel family allows. Every value is
    // below q; `out` aliases no input.
    void mod_eltwise_inner_product_addto(uint64_t *out, uint64_t *const *a, uint64_t *const *b,
                                         uint64_t terms, uint64_t n, Modulus mod);
    void mod_eltwise_scale(uint64_t *out, uint64_t *in, uint64_t scale, uint64_t n, Modulus mod);
    void mod_eltwise_fma(uint64_t *out, uint64_t *in, uint64_t scale, uint64_t n, Modulus mod);
    void mod_eltwise_add_scalar(uint64_t *out, uint64_t *in, uint64_t scalar, uint64_t n,
                                Modulus mod);
    void mod_eltwise_sub_scalar(uint64_t *out, uint64_t *in, uint64_t scalar, uint64_t n,
                                Modulus mod);
    void mod_eltwise_negate(uint64_t *out, uint64_t *in, uint64_t n, Modulus mod);
    void mod_eltwise_add(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n, Modulus mod);
    void mod_eltwise_sub(uint64_t *out, uint64_t *in1, uint64_t *in2, uint64_t n, Modulus mod);
    // out[i] = in[i] mod q, for any words, and for any signed words.
    void mod_eltwise_reduce(uint64_t *out, uint64_t *in, uint64_t n, Modulus mod);
    void mod_eltwise_reduce_signed(uint64_t *out, int64_t *in, uint64_t n, Modulus mod);
    // `in` holds residues mod q_in, in [0, q_in); each is read as its centered
    // representative, in (-q_in/2, q_in/2], and reduced mod q.
    void mod_eltwise_reduce_centered(uint64_t *out, uint64_t *in, uint64_t q_in, uint64_t n,
                                     Modulus mod);
    void mod_reduce_array_mp(uint64_t *out, uint64_t *in_high, uint64_t *in_low, uint64_t n,
                             Modulus mod);

    // Returns NULL, explaining on stderr, when n is not a power of two (0
    // included), or when 2n does not divide q - 1, i.e. when the modulus has
    // no primitive 2n-th root of unity.
    NTT_Plan ntt_new_plan(uint64_t n, Modulus mod);
    void ntt_free_plan(NTT_Plan plan);

    // base^exp modulo `mod`, for mod >= 2.
    uint64_t power_mod(uint64_t base, uint64_t exp, uint64_t mod);
    // The inverse of a modulo m, or 0 when m divides a. Otherwise a and m must have no common
    // factor: this is not checked, and the result is then meaningless.
    uint64_t inverse_mod(uint64_t a, uint64_t m);
    // inverse_mod for 0 < a < p.
    uint64_t inverse_mod_eea(uint64_t a, uint64_t p);
    // Whether n is prime: Miller-Rabin to the nine prime bases up to 23. Exact for n below
    // 3825123056546413051, which is the least composite number that passes.
    bool is_prime(uint64_t n);
    // A primitive n-th root of unity modulo the prime q: g^((q - 1) / n) for the least g >= 2 that
    // gives one. n must be a power of two, at least 2, that divides q - 1; for other n this may not
    // return.
    uint64_t generate_Nth_root_of_unity(uint64_t q, uint64_t n);
    // The least prime p above x with p = 1 mod 2n. With `primitive`, also p != 1 mod 4n: then 2n is
    // the largest power of two that divides p - 1, when n is one. Primality is is_prime's answer.
    uint64_t next_special_prime(uint64_t x, uint64_t n, bool primitive);

    // The extension field F_p[x]/(x^d - w), for a prime p. An element is d words: its coefficients
    // of 1, x, ..., x^(d-1), each below p.

// The most values field_ext_lagrange_interpolate and pmf_lagrange_interpolate
// accept.
#define ARITH_LAGRANGE_MAX_VALUES 32

    // c = a + b, c = a - b, c = -a and c = a * b. `q` is p, and `mod` the modulus for it. `c` may
    // be an input.
    void field_ext_add(uint64_t *c, const uint64_t *a, const uint64_t *b, uint64_t d, uint64_t q);
    void field_ext_sub(uint64_t *c, const uint64_t *a, const uint64_t *b, uint64_t d, uint64_t q);
    void field_ext_neg(uint64_t *c, const uint64_t *a, uint64_t d, uint64_t q);
    void field_ext_mul(uint64_t *c, const uint64_t *a, const uint64_t *b, uint64_t d, uint64_t w,
                       Modulus mod);
    // base^exp by square-and-multiply, with the exponent as `exp_words`
    // little-endian 64-bit words -- the form pmf_ref_pow takes, and the reason
    // this is not a `uint64_t`: an exponent worth raising a field element to is
    // routinely wider than one, and every fixed width is a width some caller
    // exceeds in silence. `exp_words` may be 0, which is the exponent 0.
    // `res` may be `base`.
    void field_ext_pow(uint64_t *res, const uint64_t *base, const uint64_t *exp, uint64_t exp_words,
                       uint64_t d, uint64_t w, Modulus mod);
    int field_ext_inv(uint64_t *ainv, const uint64_t *a, uint64_t d, uint64_t w, Modulus mod);
    // Evaluates at x the polynomial that takes the value values[t] at the
    // integer t, for t = 0, ..., count - 1 (the Lagrange interpolant on those
    // nodes, of degree below count), and writes it to out. values[t], x and
    // out are elements of d coefficients each.
    // Returns 1, or 0 without writing out when count is 0 or above
    // ARITH_LAGRANGE_MAX_VALUES, when d is above 16, or when the nodes are not
    // distinct modulo q (count > q). out may alias any input.
    int field_ext_lagrange_interpolate(uint64_t *out, const uint64_t *const *values, uint64_t count,
                                       const uint64_t *x, uint64_t d, uint64_t w, Modulus mod);
    // The Frobenius x -> x^(p^k), computed as the F_p-linear coefficient map it
    // is -- one permutation of the d positions with one constant each -- and not
    // by exponentiation. `k` is taken modulo d, the order of the Galois group;
    // k = 0 (and d = 1) is the identity. `res` may be `a`.
    void field_ext_frobenius(uint64_t *res, const uint64_t *a, uint64_t k, uint64_t d, uint64_t w,
                             Modulus mod);
    void field_sample_random_element(uint64_t *a, const uint8_t *seed, uint64_t seed_len,
                                     uint64_t d, uint64_t mod);
    // BLAKE3 over `count` coefficients modulo the prime q, 32 bytes, in the words a
    // FieldVector over F_q holds them in: 16-bit ones below 2^14, 64-bit ones above.
    void field_hash_words(uint8_t *out, const uint64_t *a, uint64_t count, uint64_t q);
    int field_ext_is_equal(const uint64_t *a, const uint64_t *b, uint64_t d);
    void field_base_conversion(uint64_t *out, const uint64_t *in, uint64_t source_component,
                               uint64_t target_component, uint64_t d, uint64_t poly_size,
                               const uint64_t *w_i, Modulus mod);

    // vectors of field elements
    //
    // n elements of F_p[x]/(x^d - w) held as d coefficient planes: element i is
    // (coeffs[0][i], ..., coeffs[d-1][i]). Splitting the coefficients apart is
    // what lets every arithmetic kernel below be a handful of mod_eltwise_*
    // calls over contiguous length-n runs, one per plane, rather than n calls
    // over a d-word element.
    //
    // The words. A plane holds `uint16_t` words when q < 2^14 and `uint64_t`
    // words otherwise. The width is a function of the prime, the same on every
    // engine, so two vectors over one prime always agree on it. The planes are
    // `coeffs16` at the first width and `coeffs` at the second, and the other
    // pointer is NULL. Whatever the width, a function that exchanges elements
    // with its caller (get, set, the scalars) does so in 64-bit words.
    //
    // The layout contract, which the caller allocating a FieldVector must meet:
    //
    // - Each plane is field_vec_padded_length(n, mod) words and is 64-byte
    //   aligned, because the tuned 64-bit kernels process whole SIMD vectors
    //   with no tail loop and load a plane as an __m512i.
    // - Words n..allocated_n-1 are padding. The 64-bit kernels read and write
    //   them, so they must hold values below q -- allocate zeroed and they stay
    //   reduced -- but they carry no meaning: everything that reads a value
    //   (sum, equality, hashing, element access) stops at n. The 16-bit kernels
    //   never touch them.
    // - Every coefficient of a live element is in [0, q).
    //
    // Arithmetic outputs may alias their inputs. The movement operations
    // (copy, split_even_odd, get/set) may not.
    typedef struct _FieldVector
    {
        uint64_t **coeffs;   // d planes of allocated_n words, or NULL
        uint16_t **coeffs16; // the same for a prime below 2^14, or NULL
        uint64_t n;          // elements the caller gave meaning to
        uint64_t allocated_n;
        uint64_t d;
        uint64_t w;  // the extension is F_p[x]/(x^d - w)
        Modulus mod; // borrowed; must outlive the vector
    } *FieldVector;

    // Bytes of a word in the planes of a vector over `mod`: 2 below 2^14, and 8.
    uint64_t field_vec_word_bytes(Modulus mod);
    // Words a plane must hold for a vector of n elements over `mod`: n rounded up
    // to a whole 64-byte vector of its words. The single source of that number.
    uint64_t field_vec_padded_length(uint64_t n, Modulus mod);

    // a + b, a - b and -a, element by element. The vectors have one length and one field.
    void field_vec_add(FieldVector out, const FieldVector a, const FieldVector b);
    void field_vec_sub(FieldVector out, const FieldVector a, const FieldVector b);
    void field_vec_neg(FieldVector out, const FieldVector a);
    // Broadcast against one element `s`, which is d coefficients.
    void field_vec_add_scalar(FieldVector out, const FieldVector a, const uint64_t *s);
    void field_vec_sub_scalar(FieldVector out, const FieldVector a, const uint64_t *s);
    void field_vec_scalar_sub(FieldVector out, const uint64_t *s, const FieldVector a);
    // Elementwise (Hadamard) product, and the product with one element.
    void field_vec_mul(FieldVector out, const FieldVector a, const FieldVector b);
    void field_vec_scale(FieldVector out, const FieldVector a, const uint64_t *s);
    // out = a + b * c, the product formed and consumed in one pass rather than
    // written out and read back: four streams through memory instead of six,
    // and no intermediate vector. `c` is a vector or one broadcast element.
    // Outputs may alias inputs, as everywhere here.
    void field_vec_fma(FieldVector out, const FieldVector a, const FieldVector b,
                       const FieldVector c);
    void field_vec_fma_scalar(FieldVector out, const FieldVector a, const FieldVector b,
                              const uint64_t *s);

    // out[2i] = a[i] + b[i] * c_even[i], out[2i + 1] = a[i] + b[i] * c_odd[i],
    // with `out` of length 2n. Each multiplier is a vector or a single element:
    // pass the vector and leave the scalar NULL, or the other way round. The
    // halves are produced a window at a time and interleaved while they are
    // still cached, so the result is written once rather than three times.
    void field_vec_fma_interleave(FieldVector out, const FieldVector a, const FieldVector b,
                                  const FieldVector c_even, const uint64_t *s_even,
                                  const FieldVector c_odd, const uint64_t *s_odd);

    // A *table* below is a vector with one entry per position that is either
    // d planes (an element of the extension per position) or a single plane
    // (d == 1: a prime-field scalar per position, over the same modulus). The
    // product with a one-plane table is d eltwise passes, no cross terms and no
    // reduction by w, where the full product is 2d^2 + d - 1.
    void field_vec_mul_plane(FieldVector out, const FieldVector a, const FieldVector t);
    // out = a + b * t, for a one-plane table. Outputs may alias inputs.
    void field_vec_fma_plane(FieldVector out, const FieldVector a, const FieldVector b,
                             const FieldVector t);

    // out[2i] = a[i] + b[i] * t[i mod period] and out[2i + 1] = a[i] - b[i] *
    // t[i mod period], with `out` of length 2n: the product formed once per
    // pair and the pair interleaved while still cached. `t` is a table (d
    // planes or one) of `period` positions, read cyclically when `period <
    // a->n`; then it must be a power of two and a whole number of eltwise
    // vectors. Windowed like field_vec_fma_interleave, so `out` is written once.
    void field_vec_lift_twisted(FieldVector out, const FieldVector a, const FieldVector b,
                                const FieldVector t, uint64_t period);

    /* The fold that undoes field_vec_lift_twisted. `word` (2n elements) is
       read as n adjacent pairs (u_i, v_i) = (word[2i], word[2i + 1]), and
       `out` (n elements) receives

           out[i] = (u_i + v_i) / 2 + (u_i - v_i) * untwist[i] * r.

       If the pairs were made by field_vec_lift_twisted from a, b and a table
       t, then u_i + v_i = 2 a[i] and u_i - v_i = 2 b[i] t[i]; so with
       untwist[i] = 1 / (2 t[i]) the result is a[i] + r * b[i], the two
       vectors the lift combined, recombined with the element r.

       `untwist` is a table of n entries (see above: d planes, or one plane
       of prime-field scalars) and `r` is one element, d coefficients. The
       modulus must be odd, so that 2 is invertible. The pairs are processed
       a window at a time in a scratch buffer that stays in cache, so `word`
       is read once and `out` written once. */
    void field_vec_fold_twisted(FieldVector out, const FieldVector word, const FieldVector untwist,
                                const uint64_t *r);
    /* field_vec_fold_twisted applied to several vectors at once, all with
       the same table and each with its own element. With count the length of
       `r`, `word` holds count vectors end to end, 2m elements each; `out`
       receives their folds end to end, m elements each; and for block
       b < count and position i < m, with
       (u, v) = (word[2bm + 2i], word[2bm + 2i + 1]),

           out[bm + i] = (u + v) / 2 + (u - v) * untwist[i] * r[b].

       `untwist` is a table of m entries, as for field_vec_fold_twisted, and
       `r` holds one element per block. Any m is allowed. It is one windowed
       pass over `word`, as field_vec_fold_twisted is. The modulus must be
       odd. */
    void field_vec_fold_twisted_blocks(FieldVector out, const FieldVector word,
                                       const FieldVector untwist, const FieldVector r);
    // Sum of the first n elements, into d coefficients.
    void field_vec_sum(uint64_t *out, const FieldVector a);
    // Elementwise inverse by Montgomery's trick: one inversion and three
    // multiplications per element. Returns 0 without writing `out` if any of the
    // first n elements is zero, 1 otherwise.
    int field_vec_inv(FieldVector out, const FieldVector a);
    // Transpose between the planes and one d-word element.
    void field_vec_get_element(uint64_t *out, const FieldVector a, uint64_t index);
    void field_vec_set_element(FieldVector out, uint64_t index, const uint64_t *value);
    // Bulk transpose of `count` consecutive elements laid out d coefficients at
    // a time, so building a vector costs one call rather than `count`.
    void field_vec_set_range(FieldVector out, uint64_t start, const uint64_t *values,
                             uint64_t count);
    void field_vec_get_range(uint64_t *out, const FieldVector a, uint64_t start, uint64_t count);
    // out[start + i] = ((v_i >> shift) mod 2^width) mod p, an element of the
    // prime subfield, for i < count, with v_i = low[i] + 2^64 high[i] (high
    // may be NULL, for zero). Needs start + count <= out->n, shift < 128
    // (< 64 without high) and 1 <= width <= 64.
    void field_vec_set_uint64(FieldVector out, uint64_t start, const uint64_t *low,
                              const uint64_t *high, uint64_t count, uint32_t shift, uint32_t width);
    // Coefficient j of out[start + i] (the coefficient of x^j) becomes
    // values[i] mod p, for i < count; the other coefficients are left alone.
    // Needs j < out->d and start + count <= out->n.
    void field_vec_set_coefficient(FieldVector out, uint64_t j, uint64_t start,
                                   const uint64_t *values, uint64_t count);
    // out[i] = a[i] for i < a->n when every element is in the prime subfield;
    // false, with `out` partly written, when one is not.
    bool field_vec_get_uint64(uint64_t *out, const FieldVector a);
    void field_vec_copy(FieldVector out, const FieldVector a);
    // Deinterleave: even gets elements 0, 2, 4, ... and odd gets 1, 3, 5, ....
    // `a->n` must be even and each output must hold a->n / 2 elements.
    void field_vec_split_even_odd(FieldVector even, FieldVector odd, const FieldVector a);
    // Interleave, the inverse of split_even_odd: out gets even[0], odd[0],
    // even[1], odd[1], .... Both inputs hold out->n / 2 elements.
    void field_vec_interleave(FieldVector out, const FieldVector even, const FieldVector odd);
    // The `count` vectors one after another; out->n is the sum of their lengths.
    void field_vec_concat(FieldVector out, const FieldVector *parts, uint64_t count);
    // Zero words n..allocated_n-1 of every plane, establishing the padding
    // half of the layout contract above for a buffer that was not allocated
    // zeroed. A caller that allocates without clearing -- because a kernel is
    // about to write all n meaningful words -- still owes the padding, since
    // the arithmetic reads and writes it and it must hold reduced values.
    // Under one SIMD vector's worth of words per plane, so it costs nothing
    // measured against the allocation it follows.
    void field_vec_clear_padding(FieldVector a);

    // out[i] = a[indices[i]] for i < count. Returns false, having written
    // nothing, if any index is at or above a->n -- the bound is checked here
    // because a caller outside C cannot test it per index for anything like
    // the cost of the gather itself.
    bool field_vec_gather(FieldVector out, const FieldVector a, const uint64_t *indices,
                          uint64_t count);
    // Reads `a` through a map of index bits: for i < 2^count,
    //   out[i] = a[offset + sum_j ((i >> j) & 1) * 2^bits[j]],
    // the sum over the j with bits[j] >= 0 (a negative bits[j] ignores bit j
    // of i). For example, bits = {-1, 0} and offset = 2 give
    // out = {a[2], a[2], a[3], a[3]}. As multilinear tables, variable j of
    // out is variable bits[j] of a; where bits[j] is negative, it is a
    // variable out does not depend on. The variables of a that no bits[j]
    // names are fixed to their bits in `offset`.
    // Returns false, having written nothing, unless count is at most 63, the
    // source bits (the bits[j] >= 0) are distinct, `offset` sets none of
    // them and every index read is below a->n. `out` is over the same field
    // as `a`, holds 2^count elements and does not alias `a`.
    bool field_vec_reindex(FieldVector out, const FieldVector a, const int64_t *bits,
                           uint64_t count, uint64_t offset);
    // out[i] = a[2i] + r * (a[2i+1] - a[2i]) for i < a->n / 2, in one pass: the
    // interpolation between adjacent pairs that binds one variable of a
    // multilinear table. `r` is one element. `a->n` must be even, out must hold
    // a->n / 2 elements with canonical padding, and may not alias a.
    void field_vec_fold(FieldVector out, const FieldVector a, const uint64_t *r);
    // The same interpolation over pairs `block` elements apart rather than
    // adjacent: `a` is read as alternating runs of `block` elements, the even
    // runs supplying the lo operands and the odd runs the hi ones, so
    // `block == 1` is field_vec_fold and `block == a->n / 2` is the two halves.
    // Same preconditions as field_vec_fold; `block` must divide a->n / 2.
    void field_vec_fold_blocks(FieldVector out, const FieldVector a, uint64_t block,
                               const uint64_t *r);
    // That split on its own: `lo` gets runs 0, 2, 4, ... and `hi` runs 1, 3,
    // 5, .... `block == 1` is field_vec_split_even_odd. Each output holds
    // a->n / 2 elements and may not alias `a`.
    void field_vec_split_blocks(FieldVector lo, FieldVector hi, const FieldVector a,
                                uint64_t block);
// The largest shape and degree field_vec_fold_product_sums and the three
// functions after it take.
#define FIELD_FOLD_MAX_TABLES 8
#define FIELD_FOLD_MAX_NODES 4
#define FIELD_FOLD_MAX_SUMS 4
#define FIELD_FOLD_MAX_PRODUCTS 8 // over all the sums
#define FIELD_FOLD_MAX_FACTORS 8  // in one product
#define FIELD_FOLD_MAX_DEGREE 16
    // Weighted sums of signed products of folded tables. With (u_ji, v_ji) =
    // (tables[j][2i], tables[j][2i + 1]) the adjacent pairs of tables[j], for
    // i < m = tables[0]->n / 2, and f_ji(t) = u_ji + t (v_ji - u_ji), sum s is
    // the polynomial
    //     S_s(t) = sum_i w_i sum_(p in s) (-1)^neg_p prod_(j in p) f_ji(t)
    // and sums[s * nodes + t] receives S_s(t), d words, for t < nodes. w_i is
    // weights[i], or 1 when weights is NULL.
    //
    // `shape` lists the sums as words: their count, then for each sum the
    // count of its products, and for each product neg_p (0 or 1), the count of
    // its factors and their indices into tables. For example {1, 2, 0, 2, 0,
    // 1, 1, 1, 2} is the one sum f_0 f_1 - f_2. An index may appear in several
    // products and more than once in one.
    //
    // The `count` tables have one even length and one field, of degree at
    // most FIELD_FOLD_MAX_DEGREE; weights has m elements over the same field;
    // the shape stays within the FIELD_FOLD_MAX_* bounds above. Each table is
    // read once, words past its n included in no sum, and nothing table-sized
    // is allocated. Runs on up to the library's thread limit (parallel.h) when
    // the tables are long enough, and the sums do not depend on the number of
    // threads.
    void field_vec_fold_product_sums(uint64_t *const *sums, const FieldVector *tables,
                                     uint64_t count, const uint64_t *shape, uint64_t nodes,
                                     const FieldVector weights);
    // outs[j] = fold(tables[j], r), as field_vec_fold, and sums =
    // field_vec_fold_product_sums(outs, ...), in one pass over the tables. The
    // tables' length must be a multiple of 4; each output holds half of it,
    // is written whole, its padding with zeros, and may not alias an input;
    // weights has a quarter of it. `r` is one element, d words. Threads as
    // field_vec_fold_product_sums.
    void field_vec_fold_and_product_sums(FieldVector *outs, uint64_t *const *sums,
                                         const FieldVector *tables, uint64_t count,
                                         const uint64_t *r, const uint64_t *shape, uint64_t nodes,
                                         const FieldVector weights);
    // With (u_i, v_i) and (x_i, y_i) the adjacent pairs of a and b, for i <
    // a->n / 2, the quadratic q(t) = sum_i (u_i + t (v_i - u_i)) (x_i + t (y_i -
    // x_i)) -- the inner product of the two vectors folded at t -- at t = 0, 1
    // and 2, into the elements q0, q1 and q2 (d words each): the one product
    // f_a f_b of field_vec_fold_product_sums at three nodes. `a->n` must be
    // even, b->n == a->n, and a and b may be the same vector.
    void field_vec_fold_inner_products(uint64_t *q0, uint64_t *q1, uint64_t *q2,
                                       const FieldVector a, const FieldVector b);
    // a_out = fold(a, r) and b_out = fold(b, r), as field_vec_fold, and q0, q1,
    // q2 = field_vec_fold_inner_products(a_out, b_out), in one pass over a and
    // b. `a->n` must be a multiple of 4, b->n == a->n, and the outputs hold
    // a->n / 2 elements, are written whole and may not alias an input.
    void field_vec_fold_and_inner_products(FieldVector a_out, FieldVector b_out, uint64_t *q0,
                                           uint64_t *q1, uint64_t *q2, const FieldVector a,
                                           const FieldVector b, const uint64_t *r);
    // Elementwise Frobenius, the map field_ext_frobenius describes: d whole-plane
    // scalings, whatever the length. `out` may be `a`.
    void field_vec_frobenius(FieldVector out, const FieldVector a, uint64_t k);
    int field_vec_is_equal(const FieldVector a, const FieldVector b);
    // Uniform elements from a seed. One draw stream covers the whole vector, so
    // no two coefficients repeat by construction; element i takes draws
    // i*d .. i*d + d - 1 of it. `start` fills from that position of the same
    // stream instead of from its beginning, so a window of a long vector can be
    // materialized on its own.
    void field_vec_sample_random(FieldVector out, const uint8_t *seed, uint64_t seed_len,
                                 uint64_t start);
    // out[k] is the element `indices[k]` of the same sequence field_vec_sample_random
    // fills, so this is that fill read at scattered positions rather than a
    // second stream. `out` holds `count` elements. Consecutive indices are
    // drawn as one run, so a sorted window costs what the fill's own window
    // does.
    void field_vec_sample_random_at(FieldVector out, const uint8_t *seed, uint64_t seed_len,
                                    const uint64_t *indices, uint64_t count);
    // The single element at `index` of the sequence field_vec_sample_random
    // fills, as d coefficients, without computing the ones before it.
    void field_vec_sample_random_element(uint64_t *out, const uint8_t *seed, uint64_t seed_len,
                                         uint64_t index, uint64_t d, uint64_t mod);
    // BLAKE3 over the elements in index order, 32 bytes: each element's d
    // coefficients one after another, in the words the vector holds.
    void field_vec_hash(uint8_t *out, const FieldVector a);
    // One digest per window of `group` consecutive elements, a window starting
    // every `stride` indices: window k covers elements k * stride ..
    // k * stride + group - 1. field_vec_hash_count is the number of whole
    // windows that fit, and `out` takes 32 bytes for each.
    uint64_t field_vec_hash_count(const FieldVector a, uint64_t group, uint64_t stride);
    void field_vec_hash_elements(uint8_t *out, const FieldVector a, uint64_t group,
                                 uint64_t stride);
    // One digest per column, for the first group * stride elements read as a
    // matrix of `group` rows of `stride` elements, stored row after row. Column
    // k is the elements at k, k + stride, k + 2 * stride, ..., one from every
    // row. field_vec_hash_column_count is the number of columns: `stride` when
    // group * stride <= n, and 0 otherwise. `out` takes 32 bytes for each.
    uint64_t field_vec_hash_column_count(const FieldVector a, uint64_t group, uint64_t stride);
    void field_vec_hash_columns(uint8_t *out, const FieldVector a, uint64_t group, uint64_t stride);

    // transform over F_(p^d), with the root in the extension
    //
    // The negacyclic Cooley-Tukey transform of `ntt_forward`'s conventions --
    // natural in, bit-reversed out, position p holding P(psi^(2 brv(p) + 1)) --
    // but with psi an element of F_(p^d) rather than of the prime subfield. That
    // is the difference that matters: running the F_p transform once per
    // coefficient plane evaluates at points of F_p, which a code whose domain
    // must avoid the subfield cannot use.
    //
    // d is at most FIELD_NTT_MAX_DEGREE; field_ext_root_of_unity and
    // field_ntt_new_plan refuse a larger one.
#define FIELD_NTT_MAX_DEGREE 16
    typedef struct _FieldNTTPlan
    {
        uint64_t n;
        uint64_t logn;
        uint64_t d;
        uint64_t w;
        Modulus mod;                             // borrowed; must outlive the plan
        uint64_t root[FIELD_NTT_MAX_DEGREE];     // psi, one element
        uint64_t inv_root[FIELD_NTT_MAX_DEGREE]; // psi^-1
        uint64_t inv_n[FIELD_NTT_MAX_DEGREE];    // n^-1, applied by the inverse
        uint64_t **ws_fwd;                       // d planes of n words: coefficient
        uint64_t **ws_inv;                       // k of psi^i (psi^-i) at ws[k][brv(i)]
        // The twiddles for a prime below 2^14, whose vectors hold 16-bit words;
        // such a plan has these tables in place of the two above.
        uint16_t *table16_fwd;
        uint16_t *table16_inv;
    } *FieldNTTPlan;

    // The degree of the smallest field holding a primitive 2n-th root of unity:
    // the least k with p^k = 1 mod 2n. **Which subfield the root lands in is not
    // a choice** -- every primitive 2n-th root generates that same F_(p^k) -- so
    // a caller whose evaluation domain must avoid F_p needs this to be above 1,
    // and one that must avoid every proper subfield needs it to equal d. Neither
    // is checked below, because both are properties the caller wants and not
    // conditions the transform needs; the prime is what decides them. Returns 0
    // if n is 0 or no such k exists.
    uint64_t field_ext_root_subfield_degree(uint64_t n, Modulus mod);

    // A primitive 2n-th root of unity in F_(p^d), into `out` (d words). Returns
    // 0, explaining on stderr, when 2n does not divide p^d - 1 and no such root
    // exists, or when d is above FIELD_NTT_MAX_DEGREE. Deterministic: one field and one n always
    // give the same root, so a plan is reproducible across runs and engines. See the degree above
    // for which subfield it will lie in, which this does not get to choose.
    int field_ext_root_of_unity(uint64_t *out, uint64_t n, uint64_t d, uint64_t w, Modulus mod);

    // `root_of_unity` must satisfy psi^n == -1, which for a power-of-two n is
    // exactly "psi has order 2n"; NULL is returned, explaining on stderr, if it
    // does not or if n is not a power of two. Costs 2n extension multiplications
    // and 2 * n * d words of tables.
    FieldNTTPlan field_ntt_new_plan(uint64_t n, const uint64_t *root_of_unity, uint64_t d,
                                    uint64_t w, Modulus mod);
    void field_ntt_free_plan(FieldNTTPlan plan);

    // In place over `blocks` transforms at once, on a vector of n * blocks
    // elements over the plan's field. **The layout is block-fastest**: element i of block b sits at
    // i * blocks + b. That is what makes a stage's butterfly a contiguous run of
    // t * blocks elements at every t, including the last stages, where a single
    // transform's runs are 1, 2 and 4 elements and dominate its cost.
    // `blocks == 1` is the ordinary single transform, and is the slow case this
    // layout exists to avoid.
    void field_ntt_forward(FieldVector a, uint64_t blocks, FieldNTTPlan plan);
    void field_ntt_inverse(FieldVector a, uint64_t blocks, FieldNTTPlan plan);

    // The same transform for a psi that lies in F_p, which is when it is
    // F_p-linear and splits into d independent transforms of the coefficient
    // planes -- arith's own, which do it about 3x faster. Available exactly when
    // 2n divides p - 1, i.e. when `field_ext_root_subfield_degree` is 1, and the
    // root is the plan's own (`plan->root_of_unity`, lifted to a scalar).
    //
    // **The layout differs**, and deliberately: here block b is `n` consecutive
    // elements at `b * n`, because that is what lets one transform run inside
    // the cache, which is where the 3x comes from. The batched layout above buys
    // the extension butterfly long runs, a problem this path does not have.
    void field_ntt_forward_base(FieldVector a, uint64_t blocks, NTT_Plan plan);
    void field_ntt_inverse_base(FieldVector a, uint64_t blocks, NTT_Plan plan);

    // Between the two ways a batch of `blocks` transforms can be laid out:
    // `to_interleaved` moves element i of block b from b*n + i to i*blocks + b,
    // `to_blocks` moves it back, and n is in->n / blocks. field_ntt_forward and
    // field_ntt_inverse take the interleaved layout, field_ntt_forward_base and
    // field_ntt_inverse_base the one by blocks. `out` may not alias `in`.
    void field_ntt_to_interleaved(FieldVector out, const FieldVector in, uint64_t blocks);
    void field_ntt_to_blocks(FieldVector out, const FieldVector in, uint64_t blocks);
    // A batch of `blocks` transforms of n = out->n / blocks elements each, of
    // which only the first k = in->n / blocks are given in `in`, every element
    // from k on being zero, written to `out` in full. Each side is laid out by
    // blocks (element i of block b at b * len + i, len its own k or n) when its
    // flag is set, interleaved (at i * blocks + b) otherwise. k <= n, and `out`
    // may not alias `in`.
    void field_ntt_zero_padded(FieldVector out, const FieldVector in, uint64_t blocks,
                               bool in_by_blocks, bool out_by_blocks);

    // The points the transform above evaluates at, as a table: after
    // `field_ntt_forward` of a length-2^bits block, position i of it holds
    // P(out[i]). Equivalently out[i] = psi^(2 * r(i) + 1), where r reverses
    // the low `bits` bits of i -- the permutation Cooley-Tukey leaves in its
    // output, which is why the table is in that order and not in i's.
    //
    // `out` must hold at least 2^bits elements. `psi` is a single word, so
    // this serves a root lying in F_p: plane 0 is written and the others are
    // cleared. Under the reversal the entries are consecutive odd powers of
    // psi, which is what lets one pass of multiplications produce them all.
    void field_ntt_points(FieldVector out, uint64_t psi, uint64_t bits);

    // The root a plan chose, so a caller that must agree with it does not have
    // to re-derive the choice. `ntt_new_plan` picks its own; there is no way to
    // hand it one.
    uint64_t ntt_plan_root(NTT_Plan plan);

    // pseudo-Mersenne prime field
    //
    // F_p for p = 2^n - c with small c (the Crandall/pseudo-Mersenne family). An
    // element is PMF_LANES uint64_t words -- one AVX-512 zmm register -- holding
    // L = ceil(n / 52) limbs of 52 bits in lanes 0..L-1, little-endian. Lanes
    // L..PMF_LANES-1 are ALWAYS zero, and buffers are 64-byte aligned, so the
    // tuned engine can load an element as one __m512i.
    //
    // Every public input and output is CANONICAL: value in [0, p), every limb
    // below 2^52, padding lanes zero. Lazy reduction is deliberately not offered:
    // IFMA truncates both multiplicands to 52 bits, so carrying a value back
    // below 2^52 after a multiply is a hardware requirement, not a policy choice.
    //
    // Reduction folds on 2^(52L) == e (mod p), where e = c << (52L - n). That e
    // must fit a single limb is what bounds c, and hence which n are usable --
    // see pmf_new_params.
    //
    // Self-contained: this field carries its own parameter block and does not go
    // through Modulus / the NTT plan machinery.
    //
    // Nothing here is constant-time: exponents and seeds are public values.
#define PMF_LIMB_BITS 52
#define PMF_LIMB_MASK ((1ULL << PMF_LIMB_BITS) - 1)
#define PMF_MIN_LIMBS 2
#define PMF_MAX_LIMBS 6 // L in 2..6; raise only alongside the kernels
#define PMF_LANES 8     // one zmm: L limbs plus zero padding

    // Immutable after construction, and so shareable across threads: no operation
    // writes to it, and none allocates.
    typedef struct _PMFParams
    {
        uint64_t n;        // p = 2^n - c
        uint64_t c;        // odd, 0 < c < 2^(n - 52 * (L - 1))
        uint64_t limbs;    // L = ceil(n / 52)
        uint64_t shift;    // s = 52 * L - n, in [0, 51]
        uint64_t fold;     // e = c << s; 2^(52L) == e (mod p)
        uint64_t top_bits; // 52 - s: live bits of limb L-1
        uint64_t top_mask; // (1 << top_bits) - 1
        uint64_t nbytes;   // (n + 7) / 8: length of the canonical encoding
        uint64_t aligned;  // 1 when s == 0 and e < 2^44: the vector kernels then
                           // take a shorter reduction (pmf_vec_group.h)

        uint64_t p[PMF_MAX_LIMBS]; // the modulus, as limbs
    } *PMFParams;

    // Returns NULL, explaining on stderr, unless L is 2 to 6, c is odd and
    // nonzero, and e = c << s fits a 52-bit limb. Does NOT require p to be prime:
    // the arithmetic is correct for any modulus 2^n - c, and primality is the
    // caller's business.
    PMFParams pmf_new_params(uint64_t n, uint64_t c);
    void pmf_free_params(PMFParams params);
    uint64_t pmf_limbs(PMFParams params);
    uint64_t pmf_byte_length(PMFParams params);

    // out may alias any input, including out == a == b.
    void pmf_add(uint64_t *out, const uint64_t *a, const uint64_t *b, PMFParams params);
    void pmf_sub(uint64_t *out, const uint64_t *a, const uint64_t *b, PMFParams params);
    void pmf_neg(uint64_t *out, const uint64_t *a, PMFParams params);
    void pmf_mul(uint64_t *out, const uint64_t *a, const uint64_t *b, PMFParams params);
    // The product (a0 + a1 x)(b0 + b1 x) modulo x^2 - w, for w below 2^52:
    //     out0 = a0 b0 + w a1 b1,    out1 = a0 b1 + a1 b0.
    void pmf_ext_mul(uint64_t *out0, uint64_t *out1, const uint64_t *a0, const uint64_t *a1,
                     const uint64_t *b0, const uint64_t *b1, uint64_t w, PMFParams params);
    // For prime p, sets out to the inverse of a, a^(p-2) (Fermat's little
    // theorem). Returns 0, writing nothing, when a is zero, and 1 otherwise.
    // out may alias a.
    int pmf_inverse(uint64_t *out, const uint64_t *a, PMFParams params);
    // Evaluates at x the polynomial that takes the value values[t] at the
    // integer t, for t = 0, ..., count - 1 (the Lagrange interpolant on those
    // nodes, of degree below count), and writes it to out. inverse_factorial
    // must be the inverse of (count - 1)! in the field.
    // Returns 1, or 0 without writing out when count is 0 or above
    // ARITH_LAGRANGE_MAX_VALUES. out may alias any input.
    int pmf_lagrange_interpolate(uint64_t *out, const uint64_t *const *values, uint64_t count,
                                 const uint64_t *x, const uint64_t *inverse_factorial,
                                 PMFParams params);
    int pmf_is_equal(const uint64_t *a, const uint64_t *b, PMFParams params);
    // in: L limbs each below 2^52, not necessarily below p. out: canonical.
    void pmf_canonicalize(uint64_t *out, const uint64_t *in, PMFParams params);

    // The canonical encoding: the value in fixed-width big-endian, exactly
    // pmf_byte_length(params) bytes. It is the form the field is compared and
    // hashed in, because it depends on neither the limb representation nor the
    // padding lanes. pmf_from_bytes accepts only an encoding below p -- a value
    // at or above it would have two encodings -- and returns 0 otherwise,
    // leaving out untouched.
    void pmf_to_bytes(uint8_t *out, const uint64_t *a, PMFParams params);
    int pmf_from_bytes(uint64_t *out, const uint8_t *in, PMFParams params);
    // BLAKE3 over the canonical encoding, 32 bytes.
    void pmf_hash(uint8_t *out, const uint64_t *a, PMFParams params);
    // Uniform in [0, p) from a seed, by rejection. Not constant-time: seeds are
    // public values.
    void pmf_sample_random(uint64_t *out, const uint8_t *seed, uint64_t seed_len, PMFParams params);

    // vectors of pseudo-Mersenne elements
    //
    // n elements held as L limb planes: limb j of element i is limbs[j][i]. A
    // single element fills one AVX-512 register with its own limbs, so every
    // carry runs across lanes; a vector turns that inside out, putting one limb
    // of PMF_LANES DIFFERENT elements in a register. Carries then travel between
    // planes at a fixed lane and nothing crosses lanes, which is what makes the
    // arithmetic worth more than a loop over the element kernels.
    //
    // The layout contract, which the caller allocating a PMFVector must meet:
    //
    // - Each plane is pmf_vec_padded_length(n) words and is 64-byte aligned, so
    //   a group of PMF_LANES elements' limbs loads as one aligned __m512i.
    // - Words n..allocated_n-1 are padding. The arithmetic reads and writes
    //   them, so they must hold canonical elements -- allocate zeroed and they
    //   stay canonical -- but they carry no meaning: everything that reads a
    //   value (sum, equality, hashing, sampling, element access) stops at n.
    // - Every live element is canonical, exactly as for a single element.
    //
    // Arithmetic outputs may alias their inputs. The movement operations (copy,
    // split_even_odd, get/set) may not.
    typedef struct _PMFVector
    {
        uint64_t **limbs; // L planes of allocated_n words
        uint64_t n;       // elements the caller gave meaning to
        uint64_t allocated_n;
        PMFParams params; // borrowed; must outlive the vector
    } *PMFVector;

    // Words a plane must hold for a vector of n elements: n rounded up to the
    // group width. The single source of that number.
    uint64_t pmf_vec_padded_length(uint64_t n);

    // a + b, a - b, -a and a * b, element by element. The vectors have one length and one field.
    void pmf_vec_add(PMFVector out, const PMFVector a, const PMFVector b);
    void pmf_vec_sub(PMFVector out, const PMFVector a, const PMFVector b);
    void pmf_vec_neg(PMFVector out, const PMFVector a);
    void pmf_vec_mul(PMFVector out, const PMFVector a, const PMFVector b);
    // Broadcast against one element `s`, which is PMF_LANES words.
    void pmf_vec_add_scalar(PMFVector out, const PMFVector a, const uint64_t *s);
    void pmf_vec_sub_scalar(PMFVector out, const PMFVector a, const uint64_t *s);
    void pmf_vec_scalar_sub(PMFVector out, const uint64_t *s, const PMFVector a);
    void pmf_vec_scale(PMFVector out, const PMFVector a, const uint64_t *s);
    // pmf_ext_mul position by position, each coefficient a vector of its own,
    // all of one length; and the same with one element s0 + s1 x in place of
    // the second vector.
    void pmf_vec_ext_mul(PMFVector out0, PMFVector out1, const PMFVector a0, const PMFVector a1,
                         const PMFVector b0, const PMFVector b1, uint64_t w);
    void pmf_vec_ext_scale(PMFVector out0, PMFVector out1, const PMFVector a0, const PMFVector a1,
                           const uint64_t *s0, const uint64_t *s1, uint64_t w);
    // Sum of the first n elements, into one PMF_LANES-word element.
    void pmf_vec_sum(uint64_t *out, const PMFVector a);
    // Elementwise inverse by Montgomery's trick: one inversion and three
    // multiplications per element. Returns 0 without writing `out` if any of the
    // first n elements is zero, 1 otherwise. `out` holds a->n elements and may
    // be `a`.
    int pmf_vec_inv(PMFVector out, const PMFVector a);
    // Transpose between the planes and one PMF_LANES-word element buffer; the
    // range forms move `count` consecutive elements laid out PMF_LANES words
    // apart, so building a vector costs one call rather than `count`.
    void pmf_vec_get_element(uint64_t *out, const PMFVector a, uint64_t index);
    void pmf_vec_set_element(PMFVector out, uint64_t index, const uint64_t *value);
    void pmf_vec_set_range(PMFVector out, uint64_t start, const uint64_t *values, uint64_t count);
    void pmf_vec_get_range(uint64_t *out, const PMFVector a, uint64_t start, uint64_t count);
    // out[start + i] = (v_i >> shift) mod 2^width for i < count, with
    // v_i = low[i] + 2^64 high[i] (high may be NULL, for zero): the plain
    // lift of 64-bit integers (shift 0, width 64) or one bit field of each,
    // such as a digit. Needs start + count <= out->n, shift < 128 (< 64
    // without high) and 1 <= width <= 64; every result is below 2^64 < p, so
    // it is canonical as written.
    void pmf_vec_set_uint64(PMFVector out, uint64_t start, const uint64_t *low,
                            const uint64_t *high, uint64_t count, uint32_t shift, uint32_t width);
    // out[i] = a[i] for i < a->n when every element is below 2^64; false, with
    // out partly written, when one is not.
    bool pmf_vec_get_uint64(uint64_t *out, const PMFVector a);
    // The base-2^width digits of the 128-bit integers v = low[at] + 2^64
    // high[at] (high may be NULL, for zero), with the values read as a matrix
    // of `rows` rows and `columns` columns stored row by row (at = i * columns
    // + k) and written column by column, one block of rows * columns elements
    // per digit: out[j * rows * columns + k * rows + i] = (v >> (j * width)) mod
    // 2^width for j < digits, which is zero once j * width reaches 128. Needs
    // digits * rows * columns <= out->n and 1 <= width <= 64; every digit is
    // below 2^64 < p, so it is canonical as written.
    void pmf_vec_set_radix_decomposition(PMFVector out, const uint64_t *low, const uint64_t *high,
                                         uint64_t rows, uint64_t columns, uint32_t width,
                                         uint64_t digits);
    void pmf_vec_copy(PMFVector out, const PMFVector a);
    // Deinterleave: even gets elements 0, 2, 4, ... and odd gets 1, 3, 5, ....
    // `a->n` must be even and each output must hold a->n / 2 elements.
    void pmf_vec_split_even_odd(PMFVector even, PMFVector odd, const PMFVector a);
    // Interleave, the inverse of split_even_odd: out gets even[0], odd[0],
    // even[1], odd[1], .... Both inputs hold out->n / 2 elements.
    void pmf_vec_interleave(PMFVector out, const PMFVector even, const PMFVector odd);
    // The `count` vectors one after another; out->n is the sum of their lengths.
    void pmf_vec_concat(PMFVector out, const PMFVector *parts, uint64_t count);
    // Zero the padding of every plane; see field_vec_clear_padding.
    void pmf_vec_clear_padding(PMFVector a);

    // out[i] = a[indices[i]]; false and nothing written if an index is out of
    // range. See field_vec_gather.
    bool pmf_vec_gather(PMFVector out, const PMFVector a, const uint64_t *indices, uint64_t count);
    // field_vec_reindex for pseudo-Mersenne vectors.
    bool pmf_vec_reindex(PMFVector out, const PMFVector a, const int64_t *bits, uint64_t count,
                         uint64_t offset);
    // out[i] = a[2i] + r * (a[2i+1] - a[2i]) for i < a->n / 2, in one pass: the
    // interpolation between adjacent pairs that binds one variable of a
    // multilinear table. `r` is one element. `a->n` must be even, out must hold
    // a->n / 2 elements with canonical padding, and may not alias a.
    void pmf_vec_fold(PMFVector out, const PMFVector a, const uint64_t *r);
    // With (u_i, v_i) and (x_i, y_i) the adjacent pairs of a and b, for i <
    // a->n / 2, the quadratic q(t) = sum_i (u_i + t (v_i - u_i)) (x_i + t (y_i -
    // x_i)) -- the inner product of the two vectors folded at t -- at t = 0, 1
    // and 2, into the elements q0, q1 and q2. `a->n` must be even and b->n ==
    // a->n; a and b may be the same vector.
    void pmf_vec_fold_inner_products(uint64_t *q0, uint64_t *q1, uint64_t *q2, const PMFVector a,
                                     const PMFVector b);
    // a_out = fold(a, r) and b_out = fold(b, r), as pmf_vec_fold, and q0, q1, q2
    // = pmf_vec_fold_inner_products(a_out, b_out), in one pass over a and b.
    // `a->n` must be a multiple of 4, b->n == a->n, and the outputs hold a->n / 2
    // elements with canonical padding and may not alias an input.
    void pmf_vec_fold_and_inner_products(PMFVector a_out, PMFVector b_out, uint64_t *q0,
                                         uint64_t *q1, uint64_t *q2, const PMFVector a,
                                         const PMFVector b, const uint64_t *r);
// The largest shape pmf_vec_fold_product_sums takes.
#define PMF_FOLD_MAX_TABLES 8
#define PMF_FOLD_MAX_NODES 4
#define PMF_FOLD_MAX_SUMS 4
#define PMF_FOLD_MAX_PRODUCTS 8 // over all the sums
#define PMF_FOLD_MAX_FACTORS 8  // in one product
    // Weighted sums of signed products of folded tables. With (u_ji, v_ji) the
    // adjacent pairs of tables[j], for i < m = tables[0]->n / 2, and f_ji(t) =
    // u_ji + t (v_ji - u_ji), sum s is the polynomial
    //     S_s(t) = sum_i w_i sum_(p in s) (-1)^neg_p prod_(j in p) f_ji(t)
    // and sums[s * nodes + t] receives S_s(t) for t < nodes. w_i is weights[i],
    // or 1 when weights is NULL. `shape` lists the sums as words: their count,
    // then for each sum the count of its products, and for each product neg_p
    // (0 or 1), the count of its factors and their indices into tables. The
    // `count` tables have one even length, weights has m elements, and the
    // shape stays within the PMF_FOLD_MAX_* bounds above.
    void pmf_vec_fold_product_sums(uint64_t *const *sums, const PMFVector *tables, uint64_t count,
                                   const uint64_t *shape, uint64_t nodes, const PMFVector weights);
    // outs[j] = fold(tables[j], r), as pmf_vec_fold, and sums =
    // pmf_vec_fold_product_sums(outs, ...), in one pass over the tables. Their
    // length must be a multiple of 4, each output holds half of it with
    // canonical padding and may not alias an input, and weights has a quarter
    // of it.
    void pmf_vec_fold_and_product_sums(PMFVector *outs, uint64_t *const *sums,
                                       const PMFVector *tables, uint64_t count, const uint64_t *r,
                                       const uint64_t *shape, uint64_t nodes,
                                       const PMFVector weights);
    // Two vectors combined through a table, into adjacent pairs:
    //     out[2i] = a[i] + b[i] * t[i mod t->n],  out[2i+1] = a[i] - b[i] * t[i mod t->n]
    // for i < a->n, with one product per pair. b->n == a->n, t->n divides a->n,
    // and out holds 2 * a->n elements and may not alias an input.
    void pmf_vec_lift_twisted(PMFVector out, const PMFVector a, const PMFVector b,
                              const PMFVector t);
    // The fold that undoes pmf_vec_lift_twisted. With (u_i, v_i) = (word[2i],
    // word[2i+1]) for i < out->n = word->n / 2 = untwist->n:
    //     out[i] = (u_i + v_i) / 2 + (u_i - v_i) * untwist[i] * r
    // If the pairs came from pmf_vec_lift_twisted with a table t and untwist[i]
    // = 1 / (2 t[i]), the result is a[i] + r * b[i]. `r` is one element; out
    // may not alias an input.
    void pmf_vec_fold_twisted(PMFVector out, const PMFVector word, const PMFVector untwist,
                              const uint64_t *r);
    int pmf_vec_is_equal(const PMFVector a, const PMFVector b);
    // Uniform elements from a seed. One draw stream covers the whole vector.
    void pmf_vec_sample_random(PMFVector out, const uint8_t *seed, uint64_t seed_len);
    // BLAKE3 over the canonical encodings, in index order, 32 bytes.
    void pmf_vec_hash(uint8_t *out, const PMFVector a);
    // The canonical encodings of the n elements end to end, in index order:
    // element i is bytes i * pmf_byte_length(params) onwards of `out`, as
    // pmf_to_bytes writes it. pmf_vec_from_bytes reads that layout into the n
    // elements of `out` and returns 1, or returns 0 at the first encoding
    // pmf_from_bytes rejects, with the elements of `out` then unspecified.
    void pmf_vec_to_bytes(uint8_t *out, const PMFVector a);
    int pmf_vec_from_bytes(PMFVector out, const uint8_t *in);
    // One digest per window of `group` elements starting every `stride` indices:
    // window k covers elements k * stride .. k * stride + group - 1, and the
    // count is the number of whole windows that fit. `out` takes 32 bytes each.
    uint64_t pmf_vec_hash_count(const PMFVector a, uint64_t group, uint64_t stride);
    void pmf_vec_hash_elements(uint8_t *out, const PMFVector a, uint64_t group, uint64_t stride);
    // Hash the columns of `a` read as a matrix. The first group * stride
    // elements are `group` rows of `stride` elements, stored row after row,
    // and column k is the elements at k, k + stride, k + 2 * stride, and so
    // on, one from every row. Digest k, 32 bytes at out + 32 * k, is BLAKE3
    // over the canonical encodings of column k's elements in that order.
    //
    // For example, with n = 6, group = 2 and stride = 3 there are three
    // columns: elements (0, 3), (1, 4) and (2, 5).
    //
    // pmf_vec_hash_column_count returns the number of columns, which is the
    // number of digests `out` must hold: `stride` when group * stride <= n,
    // and 0 otherwise, or when group or stride is 0. With no column,
    // pmf_vec_hash_columns writes nothing.
    uint64_t pmf_vec_hash_column_count(const PMFVector a, uint64_t group, uint64_t stride);
    void pmf_vec_hash_columns(uint8_t *out, const PMFVector a, uint64_t group, uint64_t stride);

    // the negacyclic NTT over a pseudo-Mersenne field, on PMFVector planes
    //
    // The transform of F_p[X]/(X^n + 1) for n a power of two, in the basis
    // arith's RNS transforms use: with psi the primitive 2n-th root of unity the
    // plan was built from, the forward transform of a vector holding the
    // coefficients of P in natural order leaves position j holding
    // P(psi^(2*brv(j)+1)), brv reversing the log2(n) index bits (Cooley-Tukey,
    // natural in, bit-reversed out). So positions 2i and 2i+1 hold P(x) and
    // P(-x) for x = psi^(2*brv(i)+1). The inverse takes that order back to
    // coefficients (Gentleman-Sande) and includes the 1/n scaling.
    //
    // The plan uses exactly the psi it is given and records it; which psi to
    // use across lengths -- so that psi_{n/2} = psi_n^2 -- is the caller's
    // convention (PseudoMersenneField.root_of_unity derives every root from the
    // least quadratic non-residue, as the RNS plans do).
    //
    // `params` is borrowed, so the plan must not be *used* after it: every
    // transform reads it. Releasing the plan does not, though -- it carries its
    // own `limbs` for that -- so a holder that cannot order the two teardowns
    // (a garbage collector, say) is still safe. Immutable once built, so
    // shareable across threads.
    typedef struct _PMFNTTPlan
    {
        PMFParams params;
        uint64_t n;
        uint64_t logn;
        uint64_t limbs;                        // = params->limbs, so freeing needs nothing borrowed
        uint64_t root_of_unity[PMF_LANES];     // psi, one element
        uint64_t inv_root_of_unity[PMF_LANES]; // psi^-1
        uint64_t inv_n[PMF_LANES];             // n^-1, applied by the inverse
        uint64_t **ws_fwd;                     // L planes of n words: limb k of
        uint64_t **ws_inv;                     // psi^i (psi^-i) at ws[k][brv(i)]
        uint64_t **tail_fwd;                   // the same twiddles of the last
        uint64_t **tail_inv;                   // three stages, in the order the
                                               // tuned engine reads them; NULL
                                               // there below n = 64 and always
                                               // on the portable engine
    } *PMFNTTPlan;

    // `root_of_unity` is one element (PMF_LANES words) that must be a primitive
    // 2n-th root of unity, i.e. satisfy psi^n == -1. Returns NULL, explaining on
    // stderr, if it is not or if n is not a power of two. Costs n scalar
    // multiplications and 2 * n * L words of tables.
    PMFNTTPlan pmf_ntt_new_plan(uint64_t n, const uint64_t *root_of_unity, PMFParams params);
    void pmf_ntt_free_plan(PMFNTTPlan plan);
    // In place on the vector's planes. `a->n` must equal `plan->n` and the
    // vector must be over the plan's `params`. Every element, padding included,
    // is canonical afterwards.
    void pmf_vec_ntt_forward(PMFVector a, PMFNTTPlan plan);
    void pmf_vec_ntt_inverse(PMFVector a, PMFNTTPlan plan);
    // `blocks` transforms in one call: block b is the plan->n consecutive
    // elements at b * plan->n, and `a->n` must be blocks * plan->n.
    void pmf_vec_ntt_forward_blocks(PMFVector a, uint64_t blocks, PMFNTTPlan plan);
    void pmf_vec_ntt_inverse_blocks(PMFVector a, uint64_t blocks, PMFNTTPlan plan);
    // Between the batch layout above and the interleaved one: `to_interleaved`
    // moves element i of block b from b*n + i to i*blocks + b, `to_blocks` moves
    // it back, and n is in->n / blocks. The two vectors have the same length and
    // `out` may not alias `in`.
    void pmf_ntt_to_interleaved(PMFVector out, const PMFVector in, uint64_t blocks);
    void pmf_ntt_to_blocks(PMFVector out, const PMFVector in, uint64_t blocks);
    // The forward transforms of `blocks` messages zero-padded to plan->n: `msg`
    // holds them interleaved, coefficient i of message b at i * blocks + b, each
    // k = msg->n / blocks long (a power of two dividing plan->n), and `out` gets
    // the transforms in the batch layout above, out->n = blocks * plan->n.
    // The words are those that zero-padding, pmf_ntt_to_blocks and
    // pmf_vec_ntt_forward_blocks give; the first log2(plan->n / k) stages,
    // which only copy a zero-padded input, are not run. `out` may not alias
    // `msg`.
    void pmf_vec_ntt_encode_blocks(PMFVector out, const PMFVector msg, uint64_t blocks,
                                   PMFNTTPlan plan);

    /* The negacyclic FFT over R[X]/(X^n + 1), n a power of two in [2, 2^20].
       With m = n/2 and zeta = exp(i pi / n), the forward transform evaluates
       f(X) = sum_j a_j X^j at the m points zeta^(4k+1):

           u_k = f(zeta^(4k+1)),   k < m.

       The other m evaluations are their conjugates, since the coefficients
       are real. Multiplication in the ring is the elementwise complex product
       of the u_k (fft_pointwise_mul).

       A buffer is n doubles. Coefficients are in natural order; evaluations
       are split, real parts in [0, m) and imaginary parts in [m, n), with u_k
       at position brv(k) of each half (log2(m) bits). Both transforms work in
       place, and the inverse includes the 1/m normalisation. Buffers must be
       64-byte aligned (safe_aligned_malloc).

       A plan is read-only once built and may be shared between threads. The
       tables are at most 15 m doubles, built with O(m) trigonometric evaluations. */
    typedef struct _FFT_Plan
    {
        uint64_t n;
        uint64_t m;
        uint64_t leaf; // recursion cutover, in complex elements
        // ws[h + i] = exp(i pi (4 brv(i) + 1) / (4h)) for group i of the h at
        // one level; wsn_im is -ws_im. Index 0 unused.
        double *ws_re, *ws_im, *wsn_im;
        // The last four stages' twiddles, one 8-lane vector per vector of data
        // (m doubles each); NULL where the vector transform does not run.
        double *ct4_re, *ct4_im, *ct2_re, *ct2_im, *ct1_re, *ct1_im;
        double *gs4_re, *gs4_im, *gs2_re, *gs2_im, *gs1_re, *gs1_im;
        double inv_m;
    } *FFT_Plan;

    // Returns NULL, explaining on stderr, for an n out of range.
    FFT_Plan fft_new_plan(uint64_t n);
    void fft_free_plan(FFT_Plan plan);
    void fft_forward(double *x, FFT_Plan plan);
    void fft_inverse(double *x, FFT_Plan plan);
    // out = a * b in the evaluation domain; out may alias a or b.
    void fft_pointwise_mul(double *out, const double *a, const double *b, FFT_Plan plan);

    /* Complex polynomials (the canonical embedding): N complex values, real parts
       followed by imaginary parts, over the FFT of length 2N. In coefficient
       form value k is a_k + i a_(k+N), a the real coefficients of the
       polynomial of degree < 2N; in slot form value j is the evaluation at
       zeta^(5^j), zeta = exp(i pi / 2N).

       complex_slot_positions writes the N positions, in fft_forward's
       output, of the slots: out[j] is where zeta^(5^j) lands. */
    void complex_slot_positions(uint32_t *out, uint64_t N);
    // Coefficient form to slot form and back, in place. `slots` is
    // complex_slot_positions(N) and `plan` the FFT of length 2N.
    void complex_poly_fft(double *x, FFT_Plan plan, const uint32_t *slots);
    void complex_poly_ifft(double *x, FFT_Plan plan, const uint32_t *slots);
    void complex_poly_scale_double(double *v, double scale, uint64_t N);
    /* Rounds each of the N doubles of `in` to the nearest integer (ties to
       even) and writes it, reduced, to `out` in the NTT domain. Exact at any
       magnitude: a value beyond 64 bits is reduced as the integer it is.
       Returns false, writing 0 for it, when a value is NaN or infinite. */
    bool complex_poly_round_to_RNS(RNS_Polynomial out, double *in, uint64_t N);
    // Writes the N values as (real, imaginary) pairs, the layout of a C
    // `double _Complex` array. `out` holds 2N doubles.
    void complex_poly_to_interleaved(double *out, const double *in, uint64_t N);
    // For each k < count: the slot form rows_in[k] taken to coefficient form,
    // multiplied by temp_delta and rounded into outs_rns[k] as
    // complex_poly_round_to_RNS does. Returns false when a value to round is
    // NaN or infinite. rows_in is not modified.
    bool complex_polys_ifft_scale_round_to_RNS_batch(void **rows_in, void **outs_rns,
                                                     uint64_t count, FFT_Plan plan,
                                                     const uint32_t *slots, double temp_delta);
    // For each k < count: the n = lengths[k] complex values at values[k], as
    // (real, imaginary) pairs, rotated so that value shifts[k] mod n comes
    // first and repeated to N values (n a power of two dividing N), taken as
    // slots to coefficient form, multiplied by scale and rounded into outs[k]
    // as complex_poly_round_to_RNS does. Returns false when a value to round
    // is NaN or infinite. Runs on up to n_threads threads (0: the library
    // limit).
    bool complex_values_ifft_scale_round_to_RNS_batch(RNS_Polynomial *outs,
                                                      const double *const *values,
                                                      const uint64_t *lengths,
                                                      const uint64_t *shifts, uint64_t count,
                                                      FFT_Plan plan, const uint32_t *slots,
                                                      double scale, uint64_t n_threads);

    /* Polynomials of R_q, one row per prime.

       Names: `RNS_polynomial` stands for an element in the mul domain and
       `RNSc_polynomial` for one in the coefficient domain. A function for one
       of them does not check the domain.

       Masks: an element has the rows its mask selects. Adding, subtracting and
       multiplying two elements computes the rows both have, and sets the mask
       of `out` to those. Copying, negating, scaling and transforming one
       element computes the rows it has, and gives `out` its mask. `out` needs
       memory for the rows written. */
    IntPolynomial polynomial_new_int_polynomial(uint64_t N);
    IntPolynomial *polynomial_new_int_polynomial_array(uint64_t size, uint64_t N);
    RNS_Polynomial polynomial_new_RNS_polynomial(uint64_t N, uint64_t rns_mask, RNS_Base base);
    // A polynomial with only the rows of `rns_mask` allocated, as scratch for row-by-row work.
    // Its mask must not grow beyond them. Free it with free_RNS_polynomial.
    RNS_Polynomial polynomial_new_RNS_polynomial_rows(uint64_t N, uint64_t rns_mask, RNS_Base base);
    void polynomial_RNS_zero(RNS_Polynomial p);
    RNS_Polynomial *polynomial_new_array_of_RNS_polynomials(uint64_t N, uint64_t rns_mask,
                                                            uint64_t size, RNS_Base base);
    void polynomial_to_RNS(RNS_Polynomial out, IntPolynomial in);
    void polynomial_gen_random_RNSc_polynomial(RNSc_Polynomial out);
    void polynomial_mul_RNS_polynomial(RNS_Polynomial out, RNS_Polynomial in1, RNS_Polynomial in2);
    void polynomial_sub_RNS_polynomial(RNS_Polynomial out, RNS_Polynomial in1, RNS_Polynomial in2);
    void polynomial_sub_RNSc_polynomial(RNSc_Polynomial out, RNSc_Polynomial in1,
                                        RNSc_Polynomial in2);
    void polynomial_RNSc_to_RNS(RNS_Polynomial out, RNSc_Polynomial in);
    void polynomial_RNS_to_RNSc(RNSc_Polynomial out, RNS_Polynomial in);
    void polynomial_RNSc_add_noise(RNSc_Polynomial out, RNSc_Polynomial in, double sigma);
    void polynomial_floor_division_RNSc(RNSc_Polynomial out);
    void polynomial_round_division_RNSc(RNSc_Polynomial out);
    void polynomial_floor_division_RNSc_wo_free(RNSc_Polynomial out, uint64_t divide_mask);
    typedef struct _RNS_BaseConversionParams
    {
        uint64_t in_mask;
        uint64_t out_mask;
        uint32_t w;
        uint32_t v;
        uint32_t *D;
        uint32_t *P;
        uint64_t *Dhat;
        uint64_t **D_mod_p;
        /* Fast (non-exact) conversions provide `[x]_M -> [x + u * M]_{M'}`*/
        int exact;
        double *inv_q;
        uint64_t **uM_mod_p;
    } *RNS_BaseConversionParams;

    /* Parameters for `polynomial_base_conversion_RNSc`, which rewrites a
       polynomial's residues from the primes `in_mask` selects to the ones
       `out_mask` selects; both index `base`.

       Not exact: it writes `x + u * M`, with M the product of the input primes
       and u below their number. The result is right modulo M and only modulo
       M, which is all a caller who reduces back, or whose algebra absorbs
       multiples of M, needs. Where neither holds, use the exact variant below.

       Depends only on the two masks, so cache it; free with
       `free_base_conversion_params`. */
    RNS_BaseConversionParams init_base_conversion_params(RNS_Base base, uint64_t in_mask,
                                                         uint64_t out_mask);
    /* The same conversion with `u * M` removed, so that it writes `x`.

       u is recovered in floating point, which holds only while `x`, as its
       representative in `[0, M)`, stays clear of both ends: it needs about
       `2^-46 * M`, and a quarter of M is ample. A value that may lie anywhere
       in `[0, M)` cannot use this. A signed value much smaller than M
       qualifies by adding M/2 before the conversion and subtracting it
       after, which centers it too. */
    RNS_BaseConversionParams init_base_conversion_params_exact(RNS_Base base, uint64_t in_mask,
                                                               uint64_t out_mask);
    void free_base_conversion_params(RNS_BaseConversionParams params);

    /* The factors by which polynomial_RNSc_scaled_lift moves an element from the
       primes of `in_mask` to those of `out_mask`. Let D be the product of the
       primes in `out_mask` and not in `in_mask`. For a base index i,
       delta_out[i] is D modulo prime i when both masks have it, and 0
       otherwise. `delta_out` holds base->l words. */
    void rns_compute_scaling_factors(uint64_t *delta_out, RNS_Base base, uint64_t in_mask,
                                     uint64_t out_mask);
    /* Multiplies each row of `in` by a factor of its own, into the rows of
       `out`: row i by delta[i], for every prime i of out's mask that `in` has.
       The other rows of out's mask become zero.

       When `delta` is NULL, the factors are those of rns_compute_scaling_factors
       for the two masks. If `out` has every prime of `in`, the result is then
       D * x, for x the value of `in` and D the product of the primes `in` does
       not have.

       Set the mask of `out` before the call. Both are in the coefficient domain,
       over bases that have the same primes at the indices used. */
    void polynomial_RNSc_scaled_lift(RNSc_Polynomial out, RNSc_Polynomial in, uint64_t *delta);
    /* Writes the residues of `in` at the primes of out's mask. A row both have
       is copied. The others are computed from `in` as `params` says: with
       init_base_conversion_params they are those of x + u M, and with
       init_base_conversion_params_exact those of x, where x is the value of
       `in` in [0, M) and M the product of its primes.

       `params` must be for in's mask and out's mask. NULL builds the first kind
       for this call alone. Set the mask of `out` before the call. `out` is not
       `in`. Both are in the coefficient domain. */
    void polynomial_base_conversion_RNSc(RNSc_Polynomial out, RNSc_Polynomial in,
                                         RNS_BaseConversionParams params);
    // The automorphism X -> X^gen of an element in the coefficient domain, for odd gen below 2N:
    // the coefficient of X^j goes to X^(j gen), where X^N = -1. `out` and `in` must be distinct.
    // Every row of `out` is written, with zeros at the primes `in` does not have, so `out` needs
    // memory for every prime of its base.
    void polynomial_RNSc_permute(RNSc_Polynomial out, RNSc_Polynomial in, uint64_t gen);
    // out[k] = scale * coefficient k as a centered integer modulo Q, the
    // product of `in`'s primes; `in` must be canonical. Exact up to double
    // rounding for any value; values beyond the double range become infinite.
    void polynomial_RNSc_to_centered_doubles(double *out, RNSc_Polynomial in, double scale);
    // The same automorphism on an NTT-domain polynomial of a ring with
    // split_degree 1, where it permutes the evaluation points.
    // polynomial_RNS_automorphism_index fills `idx` (N entries) for one `gen`
    // (odd, below 2N); it serves every polynomial of that dimension. `out` and
    // `in` must be distinct and share a base.
    void polynomial_RNS_automorphism_index(uint32_t *idx, uint64_t N, uint64_t gen);
    void polynomial_RNS_permute(RNS_Polynomial out, RNS_Polynomial in, const uint32_t *idx);
    /* The two permutations on the rows in `rows` alone, which must be rows of
       `in`: they write those rows of `out` and touch nothing else, its mask
       included, so different rows may be permuted at the same time. */
    void polynomial_RNSc_permute_rows(RNSc_Polynomial out, RNSc_Polynomial in, uint64_t gen,
                                      uint64_t rows);
    void polynomial_RNS_permute_rows(RNS_Polynomial out, RNS_Polynomial in, const uint32_t *idx,
                                     uint64_t rows);
    void free_RNS_polynomial(void *p);
    void polynomial_RNSc_negate(RNSc_Polynomial out, RNSc_Polynomial in);
    void polynomial_add_RNSc_polynomial(RNSc_Polynomial out, RNSc_Polynomial in1,
                                        RNSc_Polynomial in2);
    void polynomial_add_RNS_polynomial(RNS_Polynomial out, RNS_Polynomial in1, RNS_Polynomial in2);
    void polynomial_int_permute_mod_Q(IntPolynomial out, IntPolynomial in, uint64_t gen);
    void polynomial_copy_RNS_polynomial(RNS_Polynomial out, RNS_Polynomial in);
    void polynomial_RNSc_mul_by_xai(RNSc_Polynomial out, RNSc_Polynomial in, uint64_t a);
    void polynomial_RNSc_mul_by_xai_minus1(RNSc_Polynomial out, RNSc_Polynomial in, uint64_t a);
    void polynomial_int_decompose_i(IntPolynomial out, IntPolynomial in, uint64_t Bg_bit,
                                    uint64_t l, uint64_t q, uint64_t bit_size, uint64_t i);
    void polynomial_mul_addto_RNS_polynomial(RNS_Polynomial out, RNS_Polynomial in1,
                                             RNS_Polynomial in2);
    /* Multiplies a rows x inner matrix of ring elements by an inner x cols one:

           out[r * cols + c] = sum over t < inner of a[r * inner + t] * b[c * inner + t]

       for r < rows and c < cols. `a` and `out` are stored row by row, and `b` column by column:
       the `inner` elements of its column c are consecutive. With cols = 1 this is a matrix times a
       vector.

       - A NULL in `a` stands for zero, and its terms are skipped.
       - Every element is in the mul domain, over one base.
       - Only the primes of out[0]'s mask are computed. Every output must have that mask, which is
         not changed, and every operand must hold a row for each of its primes.
       - No output may be an operand.

       Runs on up to `n_threads` threads (0: the library limit, see
       vfhe_threads_for). */
    void polynomial_matrix_mul_RNS_polynomial(RNS_Polynomial *out, RNS_Polynomial const *a,
                                              RNS_Polynomial const *b, uint64_t rows,
                                              uint64_t inner, uint64_t cols, uint64_t n_threads);
    /* The same product, added to what each output already holds. */
    void polynomial_matrix_mul_addto_RNS_polynomial(RNS_Polynomial *out, RNS_Polynomial const *a,
                                                    RNS_Polynomial const *b, uint64_t rows,
                                                    uint64_t inner, uint64_t cols,
                                                    uint64_t n_threads);

    /* Computes f(X^m) from f, in the mul domain.

       `in` is f, over a ring of dimension n, and `out` receives f(X^m), over a ring of dimension
       N = m n. In the mul domain this repeats each value of f m times. For example, with m = 2 the
       row (v0, v1) of `in` gives the row (v0, v0, v1, v1) of `out`.

       Both rings must split fully (split_degree 1), and out's base must have every prime of in's
       mask. Rows are matched by prime, so the two bases may list their primes in different orders.
       The mask of `out` becomes the primes written. */
    void polynomial_RNS_embed_subring(RNS_Polynomial out, RNS_Polynomial in);

    /* A matrix whose entries are polynomials in X^m, prepared to multiply elements of a ring of
       dimension N (polynomial_subring_matrix_mul_RNS_polynomial).

       In the mul domain such an entry has only N / m values, each repeated on a run of m
       consecutive coefficients (polynomial_RNS_embed_subring). So on one run the whole matrix is a
       matrix of integers modulo the prime, and it is stored as those: one n_rows x n_columns matrix
       per prime and run.

       rns_subring_matrix_new_batch builds it. The fields are read-only. */
    typedef struct _RNS_SubringMatrix
    {
        RNS_Base base; // of the ring of dimension N
        uint64_t mask; // the primes it is prepared for
        uint64_t n_rows, n_columns;
        uint64_t values;       // runs per row of coefficients, N / m
        int64_t row_index[64]; // for base index i: k if i is the k-th prime of `mask`, else -1
        // The value of entry (r, c) on run s, at the k-th prime:
        // entries[((k * values + s) * n_rows + r) * n_columns + c].
        uint64_t *entries;
        // shoup[k]: floor(e * 2^64 / p) for each e of `entries` at the k-th prime p, in the same
        // order; NULL when the kernel for p does not use them.
        uint64_t **shoup;
    } *RNS_SubringMatrix;

    /* Prepares `count` matrices of polynomials in X^m, and writes them to `out`.

       Matrix i has n_rows[i] rows and n_columns[i] columns, and elements[i] lists its entries row
       by row. An entry f(X^m) is given as f: an element of the ring of dimension N / m, in the mul
       domain. NULL stands for zero.

       - `base` is the base of the ring of dimension N, and `mask` selects its primes to prepare
         for. Every entry must hold a row for each of these primes, at any index of its own base.
       - m must be at least 8. It may differ between matrices, but one product takes one m.
       - Every matrix needs at least one entry that is not NULL.
       - Both rings must split fully (split_degree 1).

       The values are copied, so the entries may be freed afterwards. Release each matrix with
       rns_subring_matrix_free. Runs on up to `n_threads` threads (0: the library limit). */
    void rns_subring_matrix_new_batch(RNS_SubringMatrix *out, RNS_Base base, uint64_t mask,
                                      RNS_Polynomial const *const *elements, const uint64_t *n_rows,
                                      const uint64_t *n_columns, uint64_t count,
                                      uint64_t n_threads);
    void rns_subring_matrix_free(RNS_SubringMatrix matrix);

    /* Multiplies a matrix made of prepared blocks by several vectors of ring elements.

       The blocks are laid out in block_rows rows of block_columns each:
       blocks[i * block_columns + j] is the one in position (i, j), and NULL stands for zero. Let M
       be the whole matrix, with n_out rows and n_in columns. For every v < vectors and r < n_out,

           out[v * n_out + r] = sum over j < n_in of M[r][j] * in[v * n_in + j],

       so `in` and `out` hold one vector after another. For example, two 3 x 4 blocks side by side
       (block_rows = 1, block_columns = 2) make n_out = 3 and n_in = 8.

       - Blocks side by side must have the same number of rows, and blocks above each other the
         same number of columns. Every row and every column of blocks needs one that is not NULL.
       - The blocks must be prepared for out's base, with one m, for at least the primes of
         out[0]'s mask.
       - Every element is in the mul domain. Masks are as for
         polynomial_matrix_mul_RNS_polynomial.
       - No output may be an input.

       Runs on up to `n_threads` threads (0: the library limit). */
    void polynomial_subring_matrix_mul_RNS_polynomial(RNS_Polynomial *out, RNS_Polynomial const *in,
                                                      RNS_SubringMatrix const *blocks,
                                                      uint64_t block_rows, uint64_t block_columns,
                                                      uint64_t vectors, uint64_t n_threads);

    // An integer matrix prepared for products with ring elements over one base, at the primes of
    // a mask (rns_integer_matrix_new). Callers read the first five fields and nothing else.
    typedef struct _RNS_IntegerMatrix
    {
        RNS_Base base;
        uint64_t mask;
        uint64_t n_out, n_in;
        int64_t *entries; // the n_out x n_in matrix in row-major order, as it was given

        // For the kernels; see rns_polynomial.c.
        uint64_t groups;
        uint64_t *group_rows;
        uint64_t count;
        uint64_t rows[64];
        int64_t row_index[64];
        uint64_t *group_start;
        uint32_t *group_columns;
        uint64_t *entry_start;
        uint32_t *union_columns;
        uint64_t union_count;
        uint64_t *reduced;
        uint64_t **shoup;
    } *RNS_IntegerMatrix;

    // Prepares the n_out x n_in matrix `matrix`, given in row-major order, for products with
    // elements over `base` at the primes of `mask`. Each entry is reduced modulo each of those
    // primes, so any int64 works. The matrix is copied; `matrix` is not referenced afterwards.
    // Needs n_in < 2^32. Runs in parallel within the library limit. Free the result with
    // rns_integer_matrix_free.
    RNS_IntegerMatrix rns_integer_matrix_new(RNS_Base base, uint64_t mask, const int64_t *matrix,
                                             uint64_t n_out, uint64_t n_in);
    void rns_integer_matrix_free(RNS_IntegerMatrix matrix);

    // Multiplies an integer matrix by a vector of ring elements: for every r < n_out,
    //     out[r] = sum_(j < n_in) M[r][j] * in[j],
    // with M the n_out x n_in matrix `matrix` was prepared from (rns_integer_matrix_new).
    //
    // The inputs may be in either domain, all in the same one, and the outputs are in that
    // domain: multiplying by a scalar commutes with the transform. The elements must be over the
    // base the matrix was prepared for, and only the rows of out[0]'s mask are computed, which
    // must be among the primes the matrix was prepared for. Every output must have that mask,
    // which is kept, and every input must hold those rows. No output may be one of the inputs.
    // Runs on up to `n_threads` threads (0: the library limit).
    void polynomial_integer_linear_combinations_RNS_polynomial(RNS_Polynomial *out,
                                                               RNS_Polynomial const *in,
                                                               RNS_IntegerMatrix matrix,
                                                               uint64_t n_threads);

    // Releases an IntPolynomial.
    void free_polynomial(void *p);
    // Builds an element from its residues. in[i], for each base index i in out's mask, holds the N
    // coefficients modulo prime i, in order and below it; the other in[i] are not read. `out` ends
    // in the mul domain.
    void array_to_RNS(RNS_Polynomial out, uint64_t **in);
    /* BLAKE3 over the active rows in ascending prime value, each as it is stored: 16-bit words for
       a prime below 2^14, 32-bit for a narrow one, 64-bit for a wide one. The width comes from the
       prime and the order from the primes' values, so the digest is a function of the element and
       the ring: it does not depend on the base indices of the primes, and two processes on hosts
       of one byte order give one digest. The caller pins the domain, since the coefficient and mul
       forms of one element are different words. It digests the in-memory bytes, so it is
       host-endian. `out` is four 64-bit words. */
    void polynomial_RNS_get_hash(uint64_t *out, RNS_Polynomial p);

    /* Feeds the bytes polynomial_RNS_get_hash hashes -- the active rows in
       ascending prime value, as stored -- into `state`, a hasher started with crypto.h's
       hash_stream_init, and leaves it open, so that several elements can go
       into one digest. As for polynomial_RNS_get_hash, the caller pins the
       domain. */
    void polynomial_RNS_hash_update(void *state, RNS_Polynomial p);

    /* A uniform polynomial from a public seed, in the mul domain: the row of
       prime q is values [0, N) of prng_expand_below, under the key
       prng_expand_key derives from `seed` and the label (stream, q). Keyed by
       prime value rather than base index, a row is the same in every process
       and in every ring holding its prime. `stream` separates polynomials
       drawn from one seed. */
    void polynomial_RNS_expand_seeded(RNS_Polynomial out, const uint8_t *seed, uint64_t seed_len,
                                      uint64_t stream);
    /* Whether row `index` (a base index) of `p` equals that row of
       polynomial_RNS_expand_seeded's output; `canonical` says `p` is in the
       coefficient domain. Costs one row's expansion (and inverse transform). */
    bool polynomial_RNS_matches_seeded(RNS_Polynomial p, bool canonical, uint64_t index,
                                       const uint8_t *seed, uint64_t seed_len, uint64_t stream);

    /* Rows as bytes. A row is N residues in the native layout (for
       split_degree s > 1 the coefficient row interleaves: coefficient j at
       (j % s) * (N / s) + j / s), encoded as either
         words: little-endian words of 2 bytes if q < 2^14, else 4 if
                q <= 2^32, else 8;
         tight: residue k in bits [k*b, (k+1)*b), b the bit length of q - 1,
                least significant first, in little-endian 64-bit words.
       Rows are written back to back in the order of `rows` (base indices);
       rns_row_bytes is the size of one. */
    uint64_t rns_row_bytes(uint64_t q, uint64_t N, bool tight);
    void polynomial_RNS_write_rows(uint8_t *out, RNS_Polynomial p, const uint64_t *rows,
                                   uint64_t count, bool tight);
    /* The inverse. Returns -1, or with `validate` the position in `rows` of
       the first row holding a residue >= its prime (contents then
       unspecified). Without `validate` such a residue goes undetected, and
       the arithmetic on it is undefined. */
    int64_t polynomial_RNS_read_rows(RNS_Polynomial p, const uint8_t *in, const uint64_t *rows,
                                     uint64_t count, bool tight, bool validate);
    /* Reads `n` polynomials, out[e] from the bytes at in[e], on several threads
       once they are large enough to gain from it. Returns -1, or with
       `validate` e * count + r, the first row r of a polynomial e that holds a
       residue >= its prime. The polynomials share one base and one mask. */
    int64_t polynomial_RNS_read_rows_batch(const RNS_Polynomial *out, const uint8_t *const *in,
                                           uint64_t n, const uint64_t *rows, uint64_t count,
                                           bool tight, bool validate);
    uint64_t *polynomial_RNS_get_hash_p(RNS_Polynomial p);
    /* The integer lift of every coefficient of `count` polynomials, modulo
       2^128. in[0..count) are in the coefficient domain, on one base with one
       mask. Coefficient k of in[e] (natural order) is the integer c in [0, q)
       with those residues, q the product of the primes the mask selects, and
       c mod 2^128 is written as low[e * N + k] + 2^64 high[e * N + k]. */
    void polynomial_RNS_lift_mod_2_128(uint64_t *low, uint64_t *high, RNS_Polynomial *in,
                                       uint64_t count);
    /* The active rows of `p` as words, in natural order: N words per row,
       in the order of `rows`. `rows` must list each active base index of
       `p` exactly once and nothing else; the behaviour is undefined
       otherwise. Word u + s t of a row is the residue at (u, t) of the
       native layout, u * (N / s) + t, for split_degree s. In the
       coefficient domain that is coefficient order; in the mul domain the s residues of each
       slot are adjacent. Either domain, as the rows are; rows of smaller
       words are widened. */
    void polynomial_RNS_get_natural(uint64_t *out, RNS_Polynomial p, const uint64_t *rows);
    /* The inverse: overwrites the active rows of `p` from `in`, laid out as
       polynomial_RNS_get_natural writes them with the same `rows`. Returns
       -1, or the position in `rows` of the first row of `in` holding a word
       >= its prime, in which case `p` is left unchanged. */
    int64_t polynomial_RNS_set_natural(RNS_Polynomial p, const uint64_t *in, const uint64_t *rows);
    /* polynomial_RNS_get_natural over `count` polynomials on one base with
       one mask and one order `rows`: the L active rows of p[e] start at
       out + e * L * N. With `to_canonical`, the polynomials are in the mul
       domain and the rows written are those of their coefficient-domain
       transform; the polynomials are left as they are. Runs on up to the
       library's thread limit (parallel.h) when the rows are large enough. */
    void polynomial_RNS_get_natural_array(uint64_t *out, RNS_Polynomial *p, uint64_t count,
                                          const uint64_t *rows, bool to_canonical);
    /* The inverse: overwrites the active rows of p[0 .. count) from `in`,
       laid out as polynomial_RNS_get_natural_array writes them with the
       same `rows`. With `to_mul`, `in` holds coefficient-domain rows and the
       polynomials get their mul-domain transform. Returns -1, or the
       smallest e * L + r such that row r (base index rows[r]) of polynomial
       e in `in` holds a word >= its prime, in which case the contents of the
       polynomials are unspecified. */
    int64_t polynomial_RNS_set_natural_array(RNS_Polynomial *p, const uint64_t *in, uint64_t count,
                                             const uint64_t *rows, bool to_mul);
    RNS_Polynomial *polynomial_new_RNS_polynomial_array(uint64_t size, uint64_t N,
                                                        uint64_t rns_mask, RNS_Base base);
    void free_RNS_polynomial_array(uint64_t size, RNS_Polynomial *p);
    void polynomial_scale_RNSc_polynomial(RNSc_Polynomial out, RNSc_Polynomial in1, uint64_t scale);
    void polynomial_scale_RNS_polynomial_RNS(RNS_Polynomial out, RNS_Polynomial in1,
                                             uint64_t *scale);
    /* Approximate division by P, the product of the primes in
       `divide_mask`, through the fast base conversion of x mod P
       (centered). `_prepare` scales the rows of `in` that leave, in place;
       `_rows` then writes, on each of `rows` that stays, round(x / P) plus
       an error of at most half the number of primes divided by -- plus
       `addend`'s row if it is not NULL -- to that row of `out`, which may
       be `in` (finish with polynomial_round_division_RNSc_finish) or another
       polynomial over the same base (whose mask is the caller's to set).
       Different rows may be written at the same time. Unlike the round
       division, not an exact rounding. `addend` is canonical. */
    void polynomial_mod_down_RNSc_prepare(RNSc_Polynomial in, uint64_t divide_mask);
    void polynomial_mod_down_RNSc_rows(RNSc_Polynomial out, RNSc_Polynomial in,
                                       RNSc_Polynomial addend, uint64_t divide_mask, uint64_t rows);
    void polynomial_round_division_RNSc_wo_free(RNSc_Polynomial out, uint64_t divide_mask);
    /* polynomial_round_division_RNSc_wo_free in three steps, so the rows that
       stay can be divided independently: `_prepare` brings the rows that
       leave to the values the division reads (each p's half added, and each
       divided by the primes before it); `_rows` then divides the staying rows
       in `rows`, which no other call may be dividing at the same time, and
       reads only the rows that leave; `_finish` zeroes the rows that leave and
       drops them from the mask. Together they give the same result. */
    void polynomial_round_division_RNSc_prepare(RNSc_Polynomial out, uint64_t divide_mask);
    void polynomial_round_division_RNSc_rows(RNSc_Polynomial out, uint64_t divide_mask,
                                             uint64_t rows);
    void polynomial_round_division_RNSc_finish(RNSc_Polynomial out, uint64_t divide_mask);
    /* A view of `p` holding only the rows of `p` that `mask` selects: it
       shares p's rows, so an operation on the view reads and writes those rows
       of `p` and no other. The view lives in `storage`. An operation that
       sets its output's mask sets the view's, never p's; an operation that
       touches rows outside its operands' masks, such as
       polynomial_RNSc_permute, must not be given a view. */
    RNS_Polynomial polynomial_RNS_view(struct _RNS_Polynomial *storage, RNS_Polynomial p,
                                       uint64_t mask);
    /* Whether a and b are the same polynomial: equal rows for every prime
       active in both, and a zero row for every prime active in only one.
       False for polynomials of different degree or split degree. */
    bool polynomial_eq(RNS_Polynomial a, RNS_Polynomial b);
    void polynomial_multo_RNS_polynomial(RNS_Polynomial out, RNS_Polynomial in);
    int polynomial_RNS_inverse(RNS_Polynomial out, RNS_Polynomial in);
    /* Reads row `idx` of `in` as integers in [0, p_idx), p_idx the prime of that
       row, and writes them, reduced, to every active row of `out`. Both are in
       the coefficient domain, over bases with one prime at index `idx`. */
    void polynomial_RNSc_mod_reduce_lifted(RNSc_Polynomial out, RNSc_Polynomial in, uint64_t idx);
    /* The same with the integers taken in (-p_idx/2, p_idx/2]. For uniform
       residues their mean square is p_idx^2/12, against p_idx^2/3 for
       polynomial_RNSc_mod_reduce_lifted. */
    void polynomial_RNSc_mod_reduce_lifted_centered(RNSc_Polynomial out, RNSc_Polynomial in,
                                                    uint64_t idx);
    /* A linear combination of lifted residues, on every active row i of `out`:

           out_i = sum_{k in mask} factors[k * l + i] * [in_k]   (mod p_i),

       l the base's prime count and [in_k] residue k of `in` as stored, in
       [0, p_k), or centered in (-p_k/2, p_k/2] if `centered`. Every residue
       in `mask` must be active in `in`, which must be canonical and distinct
       from `out`; each factor is reduced modulo its row's prime, and a zero
       one costs nothing. With in_k = x_k (M/p_k)^-1 mod p_k and factors
       (M/p_k) mod p_i, M the product of the primes in `mask`, this is the
       fast base conversion of x mod M: x + u M on every row, for m primes in
       `mask` with x centered and |u| <= m/2 when centered, and with x in
       [0, M) and u in [0, m) otherwise. */
    void polynomial_RNSc_lifted_combination(RNSc_Polynomial out, RNSc_Polynomial in, uint64_t mask,
                                            const uint64_t *factors, bool centered);
    /* Digit `level` of residue `idx` of `in`, in base 2^log_base, written to
       every active row of `out`.
       `in` is in the coefficient domain and its row `idx` must be active; the
       digit is read from that row alone, so the result is the base-2^log_base
       digit of the residue, not of the value `in` represents mod Q. The digit
       is below 2^log_base, which must be below every prime of `out`, so the
       same value serves every row and no reduction happens. `out` may be over
       a wider base than `in`. */
    void polynomial_RNSc_decompose_digit(RNSc_Polynomial out, RNSc_Polynomial in, uint64_t idx,
                                         uint64_t log_base, uint64_t level);
    /* The same digit of the residue rounded to the nearest multiple of
       2^(log_base * dropped) first -- of (x + 2^(log_base * dropped - 1)) mod
       p_idx -- so digits `dropped` and up are an approximate decomposition of
       x whose error is at most half of that. `level` >= `dropped`; 0 dropped
       is polynomial_RNSc_decompose_digit. */
    void polynomial_RNSc_decompose_digit_rounded(RNSc_Polynomial out, RNSc_Polynomial in,
                                                 uint64_t idx, uint64_t log_base, uint64_t level,
                                                 uint64_t dropped);
    /* Digit `level` of the balanced base-2^log_base representation of the
       centered residue x in (-p_idx/2, p_idx/2]: every digit below the top
       one in [-2^(log_base-1), 2^(log_base-1)), the top one (number
       ceil(log2(p_idx)/log_base) - 1) taking what they leave, at most
       2^(log_base-1) in absolute value, so the digits sum to x exactly and
       have about a quarter of the unsigned ones' second moment. Digits
       `dropped` and up are those of x rounded to the nearest multiple of
       2^(log_base * dropped), as in polynomial_RNSc_decompose_digit_rounded.
       A negative digit is written as its residue in each row of `out`; the
       other preconditions are polynomial_RNSc_decompose_digit's. */
    void polynomial_RNSc_decompose_digit_balanced(RNSc_Polynomial out, RNSc_Polynomial in,
                                                  uint64_t idx, uint64_t log_base, uint64_t level,
                                                  uint64_t dropped);
    void polynomial_RNSc_mod_reduce(RNSc_Polynomial out, RNSc_Polynomial in);
    void polynomial_RNS_broadcast_slot(RNS_Polynomial out, RNS_Polynomial in, uint64_t slot_idx);
    void polynomial_RNS_rotate_slot(RNS_Polynomial out, RNS_Polynomial in, uint64_t rot);
    void polynomial_RNS_copy_slot(RNS_Polynomial out, uint64_t dst, RNS_Polynomial in,
                                  uint64_t src);
    typedef struct _RNS_CrtMaps *RNS_CrtMaps;
    /* The CRT components of `count` elements of R_q = Z_q[X]/(X^N + 1) at one
       RNS prime: each element's residues modulo the maximal ideals of R_q
       containing that prime, all carried into one residue field.

       Notation. Let p be the prime of base row `row` of `base` (the base and
       row `maps` was built for), d = base->split_degree, k = N/d, and
       w_s = base->w[row][s] for s < k. Modulo p, X^N + 1 is the product of
       the k irreducible factors X^d - w_s. So the maximal ideals of R_q
       containing p are P_s = (p, X^d - w_s), s < k; each residue field
       R_q/P_s is F_p[x]/(x^d - w_s), x the class of X, a field with p^d
       elements; and by the CRT, R_q/pR_q is isomorphic to
       R_q/P_0 x ... x R_q/P_(k-1). In the mul domain, row `row` of an element
       holds its residue modulo each P_s, called slot s: the coefficient of x^j
       is at position j * k + s.

       Components. Every w_s is an odd power w_0^(x_s) of w_0. The
       automorphism X -> X^(x_s) of R_q maps P_s onto P_0, so it induces an
       isomorphism R_q/P_s -> R_q/P_0; component s of an element is its
       residue modulo P_s carried into R_q/P_0 by that isomorphism. Each
       component is thus a surjective ring homomorphism R_q -> R_q/P_0, and
       the k components together induce an isomorphism
       R_q/pR_q -> (R_q/P_0)^k.

       Entry s * count + b of `out` is component s of in[b] -- or, if
       `element_major`, entry b * k + s. `maps` is
       rns_crt_maps_new(base, row, true); `out` is a vector over
       R_q/P_0 = F_p[x]/(x^d - w_0) with n = count * k; every in[b] is over
       `base`, in the mul domain, with `row` active. */
    void polynomial_RNS_crt_components(FieldVector out, RNS_Polynomial *in, uint64_t count,
                                       RNS_CrtMaps maps, bool element_major);
    /* A linear combination of CRT components (notation of
       polynomial_RNS_crt_components): with parts[c][b], c < part_count and
       b < count, entry b of `out` is

           sum over c < part_count and s < k of coefficients[c * k + s] times
           component s of parts[c][b],

       computed without forming the components. Component s is a monomial
       map of slot s -- the coefficient of x^j there, times a constant, goes
       to the coefficient of x^(dest_s(j)) -- so multiplied by a coefficient
       it is linear in the slot's d words. Each coefficient of entry b is
       therefore one inner product of every row-`row` word of parts[c][b]
       with a table built once from `coefficients` and the maps, summed over
       c. This is the precomputation of [ACGS24, ePrint 2023/1949, App. C,
       Eqs. 3-4] for a linear combination of slots: each slot is an inner
       product with the element's words, so the combination is one inner
       product with the coefficients' combination of those vectors, and the
       slots are never computed. `maps` is rns_crt_maps_new(base, row,
       true); `out` and `coefficients` are over R_q/P_0, with n = count and
       part_count * k; every parts[c][b] is over `base`, in the mul domain,
       with `row` active. */
    void polynomial_RNS_crt_linear_combination(FieldVector out, RNS_Polynomial *const *parts,
                                               uint64_t part_count, uint64_t count,
                                               const FieldVector coefficients, RNS_CrtMaps maps);
    /* The inverse of polynomial_RNS_crt_components (whose notation this
       uses): `in` holds the k components of each of `count` elements, laid
       out as polynomial_RNS_crt_components writes them, and row `row` of
       out[b] is set, in the mul domain, to the residues of element b modulo
       P_0, ..., P_(k-1). `maps` is rns_crt_maps_new(base, row, false). The
       other rows and the masks of out[b] are left alone. */
    void polynomial_RNS_from_crt_components(RNS_Polynomial *out, FieldVector in, uint64_t count,
                                            RNS_CrtMaps maps);
    /* The elements whose components are all equal (notation of
       polynomial_RNS_crt_components): row `row` of out[b] is set, in the mul
       domain, to the residues modulo P_0, ..., P_(k-1) of the element whose
       k components are all in[b], for b < count = in->n. It is what
       polynomial_RNS_from_crt_components gives from k copies of each in[b].
       `maps` is rns_crt_maps_new(base, row, false). The other rows and the
       masks of out[b] are left alone. */
    void polynomial_RNS_from_diagonal(RNS_Polynomial *out, FieldVector in, uint64_t count,
                                      RNS_CrtMaps maps);
    /* Tables for the isomorphisms R_q/P_s -> R_q/P_0, s < k, at the prime of
       base row `row` of `base` (P_s and k as in polynomial_RNS_crt_components)
       if `to_slot_zero`, and for their inverses otherwise: what
       polynomial_RNS_crt_components and polynomial_RNS_from_crt_components,
       respectively, apply. They depend only on `base` and `row`, so one build
       serves every call; it takes O(N) modular products. */
    RNS_CrtMaps rns_crt_maps_new(RNS_Base base, uint64_t row, bool to_slot_zero);
    void rns_crt_maps_free(RNS_CrtMaps maps);
    /* A uniform element of the exceptional set of R_q (notation of
       polynomial_RNS_crt_components): the element e whose CRT components at
       every prime are all one element beta = a_0 + a_1 x + ... +
       a_{d-1} x^{d-1} of R_q/P_0, d = split_degree, with each a_j uniform in
       [0, p_min), p_min the smallest prime of `out`'s rows -- the same
       integers at every prime. Two such elements differ by an element whose
       components are all beta - beta', which is nonzero in every residue
       field, so the difference is invertible: the set is exceptional, of
       size p_min^d. The a_j are drawn from `seed` (prng_sample_below,
       context "exceptional") or, when `seed` is NULL, from fresh entropy.
       Each row is written in the mul domain by
       polynomial_RNS_from_crt_components from k copies of beta; maps[i] is
       rns_crt_maps_new(base, i, false) for every row i of `out`'s mask
       (the other entries are not read). */
    void polynomial_RNS_sample_exceptional(RNS_Polynomial out, const uint8_t *seed,
                                           uint64_t seed_len, RNS_CrtMaps const *maps);
    void polynomial_gen_gaussian_RNSc_polynomial(RNSc_Polynomial out, double sigma);
    void int_array_to_RNS(RNS_Polynomial out, uint64_t *in);
    void polynomial_RNSc_add_integer(RNSc_Polynomial out, RNSc_Polynomial in1, uint64_t in2);
    void polynomial_scale_RNS_polynomial(RNS_Polynomial out, RNS_Polynomial in1, uint64_t scale);
    void polynomial_RNS_negate(RNS_Polynomial out, RNS_Polynomial in);
    void polynomial_RNS_add_integer(RNS_Polynomial out, RNS_Polynomial in1, uint64_t in2);
    void polynomial_scale_addto_RNSc_polynomial(RNSc_Polynomial out, RNSc_Polynomial in1,
                                                uint64_t scale);
    void polynomial_scale_addto_RNS_polynomial(RNS_Polynomial out, RNS_Polynomial in1,
                                               uint64_t scale);
    // out = out - scale * in1, in either domain.
    void polynomial_scale_subto_RNS_polynomial(RNS_Polynomial out, RNS_Polynomial in1,
                                               uint64_t scale);
    void polynomial_mul_subto_RNS_polynomial(RNS_Polynomial out, RNS_Polynomial in1,
                                             RNS_Polynomial in2);
    void polynomial_copy_RNSc_polynomial(RNSc_Polynomial out, RNSc_Polynomial in);

    // vector
    ZqVector alloc_ZqVector(uint64_t n, Modulus *mods, uint64_t l);
    void ZqVector_add(ZqVector out, ZqVector in1, ZqVector in2);
    void ZqVector_sub(ZqVector out, ZqVector in1, ZqVector in2);
    void ZqVector_scale(ZqVector out, ZqVector in1, uint64_t scale);

    // Multi-precision polynomials and scalars, in base 2^52.
    //
    // A nonnegative integer is d digits below 2^52, the least significant first: its value is the
    // sum of digit j times 2^(52 j).
    typedef struct _MPPolynomial
    {
        uint64_t **coeffs; // coeffs[j][i] is digit j of coefficient i
        uint64_t N, d;     // coefficients, and digits of each
    } *MPPolynomial;

    typedef struct _MPScalar
    {
        mp_vector_t *digits; // one vector per digit, the digit in each of its lanes
        uint64_t d;
    } *MPScalar;

    // A zero polynomial of N coefficients of d digits, and its release.
    MPPolynomial new_mp_polynomial(uint64_t N, uint64_t d);
    void free_mp_polynomial(MPPolynomial p);
    void mp_polynomial_mul_by_xai(MPPolynomial out, MPPolynomial in, uint64_t a);
    void mp_polynomial_negate(MPPolynomial out, MPPolynomial in);
    void mp_polynomial_add(MPPolynomial out, MPPolynomial a, MPPolynomial b);
    void mp_polynomial_drop_digits(MPPolynomial p, uint64_t num_digits);
    void mp_polynomial_rnd(MPPolynomial poly);
    void mp_polynomial_scale(MPPolynomial out, MPPolynomial in, uint64_t scale);
    void mp_polynomial_sp_scale_mp(MPPolynomial out, MPPolynomial in, mp_vector_t *scale);
    void mp_polynomial_scale_addto(MPPolynomial out, MPPolynomial in, uint64_t scale);
    void mp_polynomial_zero(MPPolynomial poly);
    // Brings every digit of `p` below 2^52 by adding what exceeds it to the next one. What the last
    // digit exceeds it by is dropped, so the value is kept modulo 2^(52 d).
    void mp_polynomial_propagate_carry(MPPolynomial p);
    void mp_polynomial_mul_addto_sparse_MPPolynomial(MPPolynomial out, MPPolynomial a, uint64_t *b,
                                                     uint64_t size);
    uint64_t array32_bit_slice52(uint64_t *array, uint64_t start);
    void setup_mod_switch_delta(uint64_t d, uint64_t p);
    // out = in * m, with m below 2^52 in every lane (load_m512). `out` must have more digits than
    // `in`; the first in->d + 1 are written. `out` is not `in`.
    void mp_scale(MPScalar out, MPScalar in, mp_vector_t *m);
    // out = a - b modulo 2^(52 out->d). `a` must have at least as many digits as `out`; `b` may
    // have fewer. `out` may be `a`, not `b`.
    void mp_sub(MPScalar out, MPScalar a, MPScalar b);
    /* Reduce every coefficient of `out` modulo `q` in place, with the Barrett
       constants m = floor(2^k / q) and k. `out` must hold values below 2^k,
       and both m and the quotient it estimates must fit a base-2^52 digit. */
    void mp_polynomial_mod_reduce(MPPolynomial out, MPScalar q, mp_vector_t *m, uint64_t k);
    /* Reconstruct `in`'s coefficients modulo q = prod(p_i) into `out`.
       `in` must already carry x_i * (q/p_i)^-1 mod p_i in its rows, and PW the
       matching q/p_i, one per prime of `in`'s RNS mask, ordered by base index.
       `out` needs enough digits for sum_i (p_i - 1) * q/p_i and one more than
       `q` has; `q`, `m` and `k` are as in mp_polynomial_mod_reduce. */
    void mp_polynomial_from_RNS(MPPolynomial out, RNS_Polynomial in, MPScalar *PW, MPScalar q,
                                mp_vector_t *m, uint64_t k);
    void mp_polynomial_to_RNSc(RNSc_Polynomial out, MPPolynomial in);
    /* Finish a rescale to the modulus 2^k, one word per coefficient into `out`
       (`in`'s length), in natural coefficient order. `in` must hold
       2^k * c mod q for each coefficient c, with normalized digits, laid out
       as the rows of a ring of splitting degree `split_degree`: coefficient
       u + split_degree * t at position u * (N / split_degree) + t. `half` is
       (q+1)/2 as `in->d` base-2^52 digits and `q_inv_neg` is -q^-1 mod 2^k,
       which exists because q is odd. The result is round(2^k * c / q) taken
       modulo 2^k, where the representative chosen for c does not matter:
       shifting it by q shifts the result by exactly 2^k. k is at most 64. */
    void mp_polynomial_scale_to_2k(uint64_t *out, MPPolynomial in, const uint64_t *half,
                                   uint64_t q_inv_neg, uint64_t k, uint64_t split_degree);
    // Index and modulus helpers (util.c)
    void array_reduce_mod_N(uint64_t *out, uint64_t *in, uint64_t size, uint64_t p);
    void array_mod_switch_from_2k(uint64_t *out, uint64_t *in, uint64_t p, uint64_t q, uint64_t n);
    uint64_t double2int(double x);
    uint32_t int_rev(uint32_t b);
    void bit_rev(uint64_t *out, uint64_t *in, uint64_t n, uint64_t log_n);
    // For `count` values below `bound`: prior[i] = how many of values[0 .. i-1]
    // equal values[i], and totals[x] = how many of all the values equal x, for
    // x < bound. Returns false, with `prior` and `totals` partly written, when a
    // value is `bound` or more. `prior` holds `count` words and `totals`
    // `bound`; neither aliases `values`.
    bool count_occurrences(uint64_t *prior, uint64_t *totals, const uint64_t *values,
                           uint64_t count, uint64_t bound);
    // For `count` values below `bound`: totals[x] = how many of the values equal x,
    // for x < bound. Returns false, with `totals` partly written, when a value is
    // `bound` or more. `totals` holds `bound` words and does not alias `values`.
    bool histogram(uint64_t *totals, const uint64_t *values, uint64_t count, uint64_t bound);
    // low[j] + 2^64 high[j] = sum_t a[t][j] w_t mod 2^128 for j < n, with
    // w_t = w_low[t] + 2^64 w_high[t], for at most 64 terms. The arrays need
    // no alignment, and `low` and `high` alias none of the a[t].
    void vec_combination_mod_2_128(uint64_t *low, uint64_t *high, const uint64_t *const *a,
                                   const uint64_t *w_low, const uint64_t *w_high, uint64_t m,
                                   uint64_t n);

    // The scalar with the d digits in[0 .. d), in newly allocated memory: free its `digits`, then
    // the scalar itself.
    MPScalar mp_load(uint64_t *in, uint64_t d);
    // One vector with `in` in every lane, in newly allocated memory: release it with free.
    mp_vector_t *load_m512(uint64_t in);
    // How many 64-bit words an mp_vector_t holds on this engine: 8 with AVX-512 IFMA, 1 otherwise.
    int get_mp_vector_size(void);
    // `in` is read in whole vectors of 8 words: its length rounded up to one.
    void mp_polynomial_int_sp_scale_mp(MPPolynomial out, uint64_t *in, MPScalar scale);
    void mp_polynomial_int_sp_scale_addto_mp(MPPolynomial out, uint64_t *in, MPScalar scale);

#ifdef __cplusplus
}
#endif

#endif // __NTT_H__
