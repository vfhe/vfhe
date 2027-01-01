// SPDX-FileCopyrightText: 2026 The vfhe authors
/* SPDX-License-Identifier: Apache-2.0 */
/**
 * @file test_arith_generic.c
 * @brief The generic arithmetic interface against the RNS kernels it wraps.
 *
 * Every operation is computed twice, once through arith_* and once by calling
 * the polynomial_* kernel directly, and the two results are compared word for
 * word: the interface must be a routing layer and nothing else. The domain
 * rules are checked separately, since they are the part with no direct
 * equivalent to compare against.
 */
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

#include "arith_internal.h" /* rns_row_word: a row's word is per prime */
#include <string.h>

#include <arith.h>
#include <arith_generic.h>

#include "unity.h"

#define TEST_N 64
#define TEST_L 4
#define TEST_MASK ((1ULL << TEST_L) - 1)

/* 49-bit NTT-friendly primes for N=64 with split_degree 1, as gen_primes
 * produces them: each is 1 mod 2N, so the transform exists. */
/* Deliberately mixed width. The last prime is under MOD_W32_MAX_BITS, so
   its row is stored as 32-bit words while the other three are 64-bit, and
   every test below therefore runs over a ring whose rows are not all the same
   width -- which is the case a whole-ring 32-bit backend could not express. */
static uint64_t PRIMES[TEST_L] = {0x1FFFFFFFFE281ULL, 0x1FFFFFFFFDB81ULL, 0x1FFFFFFFFD581ULL,
                                  0x3FFFFE81ULL};

static RNS_Base base = NULL;
static ArithRing ring = NULL;

void setUp(void)
{
    base = new_rns_base(PRIMES, 1, TEST_N, TEST_L);
    ring = arith_rns_ring_new(TEST_N, TEST_MASK, base);
}

void tearDown(void)
{
    arith_ring_free(ring);
    ring = NULL;
    rns_base_free(base);
    base = NULL;
}

/* One coefficient at a time. The library never does this -- it branches once
 * per row -- but a test comparing against an oracle is not hot, and being able
 * to name a single coefficient is what makes a failure readable. */
static uint64_t coeff(RNS_Polynomial p, uint64_t i, uint64_t j)
{
    uint64_t v = 0;
    RNS_WITH_WORD(rns_row_word(p->base, i), T, v = ((T *)rns_row(p, i))[j];);
    return v;
}

static void set_coeff(RNS_Polynomial p, uint64_t i, uint64_t j, uint64_t v)
{
    RNS_WITH_WORD(rns_row_word(p->base, i), T, ((T *)rns_row(p, i))[j] = (T)v;);
}

/* Deterministic contents, distinct per element, so a routing mistake that
 * swapped operands would show up as a mismatch rather than a coincidence. */
static void fill(RNS_Polynomial p, uint64_t seed)
{
    for (uint64_t i = 0; i < TEST_L; i++)
    {
        for (uint64_t j = 0; j < TEST_N; j++)
        {
            set_coeff(
                p, i, j,
                (seed * 6364136223846793005ULL + j * 1442695040888963407ULL + i * 1013904223ULL) %
                    PRIMES[i]);
        }
    }
}

static void assert_same(RNS_Polynomial expected, RNS_Polynomial actual)
{
    for (uint64_t i = 0; i < TEST_L; i++)
    {
        // compare values: a row's width is a property of its prime, so two
        // elements of one ring agree on it, but the bytes are not comparable
        // across widths
        for (uint64_t j = 0; j < TEST_N; j++)
        {
            TEST_ASSERT_EQUAL_UINT64(coeff(expected, i, j), coeff(actual, i, j));
        }
    }
}

void test_capabilities_and_names(void)
{
    TEST_ASSERT_EQUAL_STRING("rns", arith_implementation(ring));
    TEST_ASSERT_EQUAL_STRING("ntt", arith_backend(ring));
    TEST_ASSERT_TRUE(arith_supports(ring, ARITH_CAP_CORE));
    TEST_ASSERT_TRUE(arith_supports(ring, ARITH_CAP_QUOTIENT_POLY_RING));
    TEST_ASSERT_TRUE(arith_supports(ring, ARITH_CAP_TOWER));
    /* RNS keeps two distinct representations, so the flag must be absent and
     * the mul domain must be the transformed one. */
    TEST_ASSERT_FALSE(arith_supports(ring, ARITH_CAP_DOMAINS_COINCIDE));
    TEST_ASSERT_EQUAL_INT(ARITH_DOMAIN_MUL, arith_mul_domain(ring));
}

void test_new_starts_empty_and_zero_is_canonical(void)
{
    ArithElement e;
    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_new(ring, &e));
    TEST_ASSERT_EQUAL_INT(ARITH_DOMAIN_EMPTY, e.domain);
    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_zero(ring, &e));
    TEST_ASSERT_EQUAL_INT(ARITH_DOMAIN_CANONICAL, e.domain);
    arith_free(ring, &e);
    TEST_ASSERT_NULL(e.handle);
}

void test_new_like_matches_the_model(void)
{
    ArithElement model, copy;
    arith_new(ring, &model);
    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_new_like(ring, &model, &copy));
    RNS_Polynomial m = arith_rns_polynomial(&model), c = arith_rns_polynomial(&copy);
    TEST_ASSERT_EQUAL_UINT64(m->rns_mask, c->rns_mask);
    TEST_ASSERT_EQUAL_PTR(m->base, c->base);
    arith_free(ring, &model);
    arith_free(ring, &copy);
}

void test_add_matches_the_kernel_in_both_domains(void)
{
    ArithElement a, b, out;
    arith_new(ring, &a);
    arith_new(ring, &b);
    arith_new(ring, &out);
    RNS_Polynomial expected = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, base);

    /* canonical domain */
    fill(arith_rns_polynomial(&a), 11);
    fill(arith_rns_polynomial(&b), 22);
    a.domain = b.domain = ARITH_DOMAIN_CANONICAL;
    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_add(ring, &out, &a, &b));
    TEST_ASSERT_EQUAL_INT(ARITH_DOMAIN_CANONICAL, out.domain);
    polynomial_add_RNSc_polynomial((RNSc_Polynomial)expected,
                                   (RNSc_Polynomial)arith_rns_polynomial(&a),
                                   (RNSc_Polynomial)arith_rns_polynomial(&b));
    assert_same(expected, arith_rns_polynomial(&out));

    /* mul domain: the same kernel, since addition commutes with the
     * transform, but the flag must be carried through to the result */
    a.domain = b.domain = ARITH_DOMAIN_MUL;
    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_add(ring, &out, &a, &b));
    TEST_ASSERT_EQUAL_INT(ARITH_DOMAIN_MUL, out.domain);
    polynomial_add_RNS_polynomial(expected, arith_rns_polynomial(&a), arith_rns_polynomial(&b));
    assert_same(expected, arith_rns_polynomial(&out));

    free_RNS_polynomial(expected);
    arith_free(ring, &a);
    arith_free(ring, &b);
    arith_free(ring, &out);
}

void test_mul_matches_the_kernel(void)
{
    ArithElement a, b, out;
    arith_new(ring, &a);
    arith_new(ring, &b);
    arith_new(ring, &out);
    fill(arith_rns_polynomial(&a), 33);
    fill(arith_rns_polynomial(&b), 44);
    a.domain = b.domain = ARITH_DOMAIN_MUL;

    RNS_Polynomial expected = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, base);
    polynomial_mul_RNS_polynomial(expected, arith_rns_polynomial(&a), arith_rns_polynomial(&b));
    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_mul(ring, &out, &a, &b));
    assert_same(expected, arith_rns_polynomial(&out));

    free_RNS_polynomial(expected);
    arith_free(ring, &a);
    arith_free(ring, &b);
    arith_free(ring, &out);
}

void test_scale_matches_the_kernel(void)
{
    ArithElement a, out;
    arith_new(ring, &a);
    arith_new(ring, &out);
    fill(arith_rns_polynomial(&a), 55);
    a.domain = ARITH_DOMAIN_CANONICAL;

    RNS_Polynomial expected = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, base);
    polynomial_scale_RNSc_polynomial((RNSc_Polynomial)expected,
                                     (RNSc_Polynomial)arith_rns_polynomial(&a), 12345);
    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_scale_int(ring, &out, &a, 12345));
    assert_same(expected, arith_rns_polynomial(&out));

    free_RNS_polynomial(expected);
    arith_free(ring, &a);
    arith_free(ring, &out);
}

void test_handle_forms_match_the_element_forms(void)
{
    ArithElement a, b, out;
    arith_new(ring, &a);
    arith_new(ring, &b);
    arith_new(ring, &out);
    fill(arith_rns_polynomial(&a), 66);
    fill(arith_rns_polynomial(&b), 77);
    RNS_Polynomial expected = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, base);
    a.domain = b.domain = ARITH_DOMAIN_MUL;

    TEST_ASSERT_EQUAL_INT(ARITH_OK,
                          arith_copy_handles(ring, out.handle, a.handle, ARITH_DOMAIN_MUL));
    assert_same(arith_rns_polynomial(&a), arith_rns_polynomial(&out));

    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_add(ring, &out, &a, &b));
    polynomial_copy_RNS_polynomial(expected, arith_rns_polynomial(&out));
    TEST_ASSERT_EQUAL_INT(
        ARITH_OK, arith_add_handles(ring, out.handle, a.handle, b.handle, ARITH_DOMAIN_MUL));
    assert_same(expected, arith_rns_polynomial(&out));

    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_sub(ring, &out, &a, &b));
    polynomial_copy_RNS_polynomial(expected, arith_rns_polynomial(&out));
    TEST_ASSERT_EQUAL_INT(
        ARITH_OK, arith_sub_handles(ring, out.handle, a.handle, b.handle, ARITH_DOMAIN_MUL));
    assert_same(expected, arith_rns_polynomial(&out));

    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_mul(ring, &out, &a, &b));
    polynomial_copy_RNS_polynomial(expected, arith_rns_polynomial(&out));
    TEST_ASSERT_EQUAL_INT(
        ARITH_OK, arith_mul_handles(ring, out.handle, a.handle, b.handle, ARITH_DOMAIN_MUL));
    assert_same(expected, arith_rns_polynomial(&out));

    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_scale_int(ring, &out, &a, 12345));
    polynomial_copy_RNS_polynomial(expected, arith_rns_polynomial(&out));
    TEST_ASSERT_EQUAL_INT(
        ARITH_OK, arith_scale_int_handles(ring, out.handle, a.handle, 12345, ARITH_DOMAIN_MUL));
    assert_same(expected, arith_rns_polynomial(&out));

    ArithScalar scalar;
    uint64_t residues[64];
    for (size_t i = 0; i < 64; i++)
        residues[i] = 1000 + 17 * i;
    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_scalar_new(ring, residues, &scalar));
    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_scale_by(ring, &out, &a, scalar));
    polynomial_copy_RNS_polynomial(expected, arith_rns_polynomial(&out));
    TEST_ASSERT_EQUAL_INT(
        ARITH_OK, arith_scale_by_handles(ring, out.handle, a.handle, scalar, ARITH_DOMAIN_MUL));
    assert_same(expected, arith_rns_polynomial(&out));

    /* the domain rules are the element forms' */
    TEST_ASSERT_EQUAL_INT(ARITH_BAD_DOMAIN, arith_scale_by_handles(ring, out.handle, a.handle,
                                                                   scalar, ARITH_DOMAIN_EMPTY));
    arith_scalar_free(ring, &scalar);
    TEST_ASSERT_EQUAL_INT(ARITH_BAD_DOMAIN, arith_mul_handles(ring, out.handle, a.handle, b.handle,
                                                              ARITH_DOMAIN_CANONICAL));
    TEST_ASSERT_EQUAL_INT(ARITH_BAD_DOMAIN, arith_add_handles(ring, out.handle, a.handle, b.handle,
                                                              ARITH_DOMAIN_EMPTY));

    free_RNS_polynomial(expected);
    arith_free(ring, &a);
    arith_free(ring, &b);
    arith_free(ring, &out);
}

void test_domain_roundtrip_restores_the_value(void)
{
    ArithElement e;
    arith_new(ring, &e);
    fill(arith_rns_polynomial(&e), 66);
    e.domain = ARITH_DOMAIN_CANONICAL;

    RNS_Polynomial original = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, base);
    polynomial_copy_RNS_polynomial(original, arith_rns_polynomial(&e));

    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_to_mul(ring, &e));
    TEST_ASSERT_EQUAL_INT(ARITH_DOMAIN_MUL, e.domain);
    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_to_canonical(ring, &e));
    TEST_ASSERT_EQUAL_INT(ARITH_DOMAIN_CANONICAL, e.domain);
    assert_same(original, arith_rns_polynomial(&e));

    free_RNS_polynomial(original);
    arith_free(ring, &e);
}

void test_converting_to_the_domain_already_held_is_a_no_op(void)
{
    ArithElement e;
    arith_new(ring, &e);
    fill(arith_rns_polynomial(&e), 77);
    e.domain = ARITH_DOMAIN_CANONICAL;

    RNS_Polynomial original = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, base);
    polynomial_copy_RNS_polynomial(original, arith_rns_polynomial(&e));
    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_to_canonical(ring, &e));
    assert_same(original, arith_rns_polynomial(&e));

    free_RNS_polynomial(original);
    arith_free(ring, &e);
}

void test_mismatched_domains_are_refused(void)
{
    ArithElement a, b, out;
    arith_new(ring, &a);
    arith_new(ring, &b);
    arith_new(ring, &out);
    a.domain = ARITH_DOMAIN_CANONICAL;
    b.domain = ARITH_DOMAIN_MUL;
    TEST_ASSERT_EQUAL_INT(ARITH_BAD_DOMAIN, arith_add(ring, &out, &a, &b));
    TEST_ASSERT_EQUAL_INT(ARITH_BAD_DOMAIN, arith_sub(ring, &out, &a, &b));
    /* an untouched element has no value to combine */
    a.domain = b.domain = ARITH_DOMAIN_EMPTY;
    TEST_ASSERT_EQUAL_INT(ARITH_BAD_DOMAIN, arith_add(ring, &out, &a, &b));
    arith_free(ring, &a);
    arith_free(ring, &b);
    arith_free(ring, &out);
}

void test_multiplication_refuses_the_canonical_domain(void)
{
    ArithElement a, b, out;
    arith_new(ring, &a);
    arith_new(ring, &b);
    arith_new(ring, &out);
    a.domain = b.domain = ARITH_DOMAIN_CANONICAL;
    TEST_ASSERT_EQUAL_INT(ARITH_BAD_DOMAIN, arith_mul(ring, &out, &a, &b));
    arith_free(ring, &a);
    arith_free(ring, &b);
    arith_free(ring, &out);
}

/* --- the slots the consumer modules need ------------------------------- */

void test_mul_subto_and_scale_addto_match_the_kernels(void)
{
    ArithElement a, b, out;
    arith_new(ring, &a);
    arith_new(ring, &b);
    arith_new(ring, &out);
    fill(arith_rns_polynomial(&a), 91);
    fill(arith_rns_polynomial(&b), 92);
    fill(arith_rns_polynomial(&out), 93);
    a.domain = b.domain = out.domain = ARITH_DOMAIN_MUL;

    RNS_Polynomial expected = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, base);
    polynomial_copy_RNS_polynomial(expected, arith_rns_polynomial(&out));
    polynomial_mul_subto_RNS_polynomial(expected, arith_rns_polynomial(&a),
                                        arith_rns_polynomial(&b));
    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_mul_subto(ring, &out, &a, &b));
    assert_same(expected, arith_rns_polynomial(&out));

    polynomial_scale_addto_RNS_polynomial(expected, arith_rns_polynomial(&a), 7);
    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_scale_addto(ring, &out, &a, 7));
    assert_same(expected, arith_rns_polynomial(&out));

    free_RNS_polynomial(expected);
    arith_free(ring, &a);
    arith_free(ring, &b);
    arith_free(ring, &out);
}

/* out - s * a, against scale_int then sub, for factors below the primes, above
   them and zero, over the base's wide and narrow rows. */
void test_scale_subto_subtracts_the_scaled_operand(void)
{
    const uint64_t factors[] = {7, 0, UINT64_MAX, (1ULL << 63) + 5};
    ArithElement a, out, scaled, expected;
    arith_new(ring, &a);
    arith_new(ring, &out);
    arith_new(ring, &scaled);
    arith_new(ring, &expected);
    fill(arith_rns_polynomial(&a), 95);
    fill(arith_rns_polynomial(&out), 96);
    a.domain = out.domain = ARITH_DOMAIN_MUL;
    for (size_t k = 0; k < sizeof(factors) / sizeof(factors[0]); k++)
    {
        TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_scale_int(ring, &scaled, &a, factors[k]));
        TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_sub(ring, &expected, &out, &scaled));
        TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_scale_subto(ring, &out, &a, factors[k]));
        assert_same(arith_rns_polynomial(&expected), arith_rns_polynomial(&out));
    }
    a.domain = ARITH_DOMAIN_CANONICAL;
    TEST_ASSERT_EQUAL_INT(ARITH_BAD_DOMAIN, arith_scale_subto(ring, &out, &a, 7));
    arith_free(ring, &a);
    arith_free(ring, &out);
    arith_free(ring, &scaled);
    arith_free(ring, &expected);
}

void test_scale_by_a_per_prime_scalar(void)
{
    ArithElement a, out;
    arith_new(ring, &a);
    arith_new(ring, &out);
    fill(arith_rns_polynomial(&a), 94);
    a.domain = ARITH_DOMAIN_MUL;

    uint64_t residues[TEST_L] = {3, 5, 7};
    ArithScalar scalar;
    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_scalar_new(ring, residues, &scalar));

    RNS_Polynomial expected = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, base);
    polynomial_scale_RNS_polynomial_RNS(expected, arith_rns_polynomial(&a), residues);
    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_scale_by(ring, &out, &a, scalar));
    assert_same(expected, arith_rns_polynomial(&out));

    arith_scalar_free(ring, &scalar);
    TEST_ASSERT_NULL(scalar.handle);
    free_RNS_polynomial(expected);
    arith_free(ring, &a);
    arith_free(ring, &out);
}

/* A ring whose primes do not start the base: its scalar is indexed by base
 * row, so it reaches past the ring's prime count. */
void test_scale_by_a_scalar_of_a_ring_that_skips_base_rows(void)
{
    const uint64_t mask = 0xA; /* rows 1 and 3 */
    ArithRing skipping = arith_rns_ring_new(TEST_N, mask, base);
    ArithElement a, out;
    arith_new(skipping, &a);
    arith_new(skipping, &out);
    RNS_Polynomial p = arith_rns_polynomial(&a);
    for (uint64_t i = 1; i < TEST_L; i += 2)
        for (uint64_t j = 0; j < TEST_N; j++)
            set_coeff(p, i, j, (j * 1442695040888963407ULL + i) % PRIMES[i]);
    a.domain = ARITH_DOMAIN_MUL;

    const uint64_t residues[TEST_L] = {0, 5, 0, 11};
    ArithScalar scalar;
    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_scalar_new(skipping, residues, &scalar));
    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_scale_by(skipping, &out, &a, scalar));
    for (uint64_t i = 1; i < TEST_L; i += 2)
        for (uint64_t j = 0; j < TEST_N; j++)
            TEST_ASSERT_EQUAL_UINT64(
                (uint64_t)((unsigned __int128)coeff(p, i, j) * residues[i] % PRIMES[i]),
                coeff(arith_rns_polynomial(&out), i, j));

    arith_scalar_free(skipping, &scalar);
    arith_free(skipping, &a);
    arith_free(skipping, &out);
    arith_ring_free(skipping);
}

void test_permute_and_monomial_match_the_kernels(void)
{
    ArithElement a, out;
    arith_new(ring, &a);
    arith_new(ring, &out);
    fill(arith_rns_polynomial(&a), 95);
    a.domain = ARITH_DOMAIN_CANONICAL;

    RNS_Polynomial expected = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, base);
    polynomial_RNSc_permute((RNSc_Polynomial)expected, (RNSc_Polynomial)arith_rns_polynomial(&a),
                            3);
    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_permute(ring, &out, &a, 3));
    assert_same(expected, arith_rns_polynomial(&out));

    polynomial_RNSc_mul_by_xai((RNSc_Polynomial)expected, (RNSc_Polynomial)arith_rns_polynomial(&a),
                               5);
    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_mul_by_monomial(ring, &out, &a, 5, 0));
    assert_same(expected, arith_rns_polynomial(&out));

    /* the fused form: out = a*X^k - a */
    polynomial_RNSc_mul_by_xai_minus1((RNSc_Polynomial)expected,
                                      (RNSc_Polynomial)arith_rns_polynomial(&a), 5);
    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_mul_by_monomial(ring, &out, &a, 5, 1));
    assert_same(expected, arith_rns_polynomial(&out));

    free_RNS_polynomial(expected);
    arith_free(ring, &a);
    arith_free(ring, &out);
}

void test_quotient_ring_ops_refuse_the_mul_domain(void)
{
    ArithElement a, out;
    arith_new(ring, &a);
    arith_new(ring, &out);
    a.domain = ARITH_DOMAIN_MUL;
    TEST_ASSERT_EQUAL_INT(ARITH_BAD_DOMAIN, arith_permute(ring, &out, &a, 3));
    TEST_ASSERT_EQUAL_INT(ARITH_BAD_DOMAIN, arith_mul_by_monomial(ring, &out, &a, 5, 0));
    TEST_ASSERT_EQUAL_INT(ARITH_BAD_DOMAIN, arith_round_division(ring, &a, ring));
    arith_free(ring, &a);
    arith_free(ring, &out);
}

void test_sampling_lands_in_the_canonical_domain(void)
{
    ArithElement e;
    arith_new(ring, &e);
    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_sample_uniform(ring, &e));
    TEST_ASSERT_EQUAL_INT(ARITH_DOMAIN_CANONICAL, e.domain);
    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_sample_gaussian(ring, &e, 3.2));
    TEST_ASSERT_EQUAL_INT(ARITH_DOMAIN_CANONICAL, e.domain);
    arith_free(ring, &e);
}

void test_from_int_array_reduces_per_prime(void)
{
    ArithElement e;
    arith_new(ring, &e);
    uint64_t values[TEST_N];
    for (uint64_t i = 0; i < TEST_N; i++)
    {
        values[i] = i * 1000 + 1;
    }
    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_from_int_array(ring, &e, values, TEST_N));
    /* RNS fuses the forward transform into the load, and says so */
    TEST_ASSERT_EQUAL_INT(ARITH_DOMAIN_MUL, e.domain);

    /* the residues are visible once it is back in the canonical form */
    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_to_canonical(ring, &e));
    RNS_Polynomial got = arith_rns_polynomial(&e);
    for (uint64_t i = 0; i < TEST_L; i++)
    {
        for (uint64_t j = 0; j < TEST_N; j++)
        {
            TEST_ASSERT_EQUAL_UINT64(values[j] % PRIMES[i], coeff(got, i, j));
        }
    }
    arith_free(ring, &e);
}

/* A short array is a prefix of the coefficients: the rest are zero, whatever
 * the allocator left in the buffer. */
void test_from_int_array_zero_extends_a_short_array(void)
{
    ArithElement e;
    arith_new(ring, &e);
    const uint64_t values[3] = {5, 0, 7};
    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_from_int_array(ring, &e, values, 3));
    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_to_canonical(ring, &e));
    RNS_Polynomial got = arith_rns_polynomial(&e);
    for (uint64_t i = 0; i < TEST_L; i++)
    {
        for (uint64_t j = 0; j < TEST_N; j++)
        {
            TEST_ASSERT_EQUAL_UINT64(j < 3 ? values[j] : 0, coeff(got, i, j));
        }
    }
    arith_free(ring, &e);
}

/* A residue's digits after rounding it to a multiple of 2^(w d), against the
 * definition, on every row width -- including residues near p, where adding
 * half a step wraps -- and the kept digits rebuild the residue within half a
 * step. Dropping none is the plain decomposition. */
void test_decompose_digit_rounded_known_answers(void)
{
    const uint64_t w = 7, d = 2, half = 1ULL << (w * d - 1);
    RNS_Polynomial in = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, base);
    RNS_Polynomial out = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, base);
    RNS_Polynomial plain = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, base);
    fill(in, 151);
    for (uint64_t i = 0; i < TEST_L; i++)
        for (uint64_t j = 0; j < 4; j++)
            set_coeff(in, i, j, PRIMES[i] - 1 - j * (half / 2)); /* x + half >= p */

    for (uint64_t i = 0; i < TEST_L; i++)
    {
        const uint64_t q = PRIMES[i], bits = 64 - (uint64_t)__builtin_clzll(q);
        const uint64_t digits = (bits + w - 1) / w;
        uint64_t rebuilt[TEST_N] = {0};
        for (uint64_t level = d; level < digits; level++)
        {
            polynomial_RNSc_decompose_digit_rounded((RNSc_Polynomial)out, (RNSc_Polynomial)in, i, w,
                                                    level, d);
            for (uint64_t j = 0; j < TEST_N; j++)
            {
                const uint64_t x = coeff(in, i, j);
                const uint64_t v = x + half >= q ? x + half - q : x + half;
                const uint64_t want = (v >> (w * level)) & ((1ULL << w) - 1);
                for (uint64_t k = 0; k < TEST_L; k++) /* broadcast to every row */
                    TEST_ASSERT_EQUAL_UINT64(want, coeff(out, k, j));
                rebuilt[j] += want << (w * level);
            }
        }
        for (uint64_t j = 0; j < TEST_N; j++)
        {
            const uint64_t x = coeff(in, i, j);
            /* rebuilt = (x + half mod p) - its low w d bits: x up to half, mod p */
            const uint64_t diff = (rebuilt[j] % q + q - x) % q;
            TEST_ASSERT_TRUE(diff <= half || q - diff <= half);
        }
        polynomial_RNSc_decompose_digit_rounded((RNSc_Polynomial)out, (RNSc_Polynomial)in, i, w, 3,
                                                0);
        polynomial_RNSc_decompose_digit((RNSc_Polynomial)plain, (RNSc_Polynomial)in, i, w, 3);
        assert_same(plain, out);
    }
    free_RNS_polynomial(in);
    free_RNS_polynomial(out);
    free_RNS_polynomial(plain);
}

/* Balanced digits of the centered residue, on every row width: each row holds
 * the same signed digit, every digit is within its bound, and the digits
 * rebuild the centered residue exactly -- within half a step when the low ones
 * are dropped. The residues include both ends of the centered range, where
 * the top digit takes the largest carry. */
void test_decompose_digit_balanced_known_answers(void)
{
    const uint64_t cases[][2] = {{2, 0}, {7, 0}, {7, 2}, {13, 1}, {29, 0}};
    RNS_Polynomial in = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, base);
    RNS_Polynomial out = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, base);
    fill(in, 152);
    for (uint64_t i = 0; i < TEST_L; i++)
    {
        const uint64_t q = PRIMES[i];
        const uint64_t edges[] = {0, 1, q / 2, q / 2 + 1, q - 1, q - 2};
        for (uint64_t j = 0; j < sizeof(edges) / sizeof(edges[0]); j++)
            set_coeff(in, i, j, edges[j]);
    }

    for (uint64_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++)
    {
        const uint64_t w = cases[c][0], d = cases[c][1];
        const int64_t half = (int64_t)1 << (w - 1);
        for (uint64_t i = 0; i < TEST_L; i++)
        {
            const uint64_t q = PRIMES[i], bits = 64 - (uint64_t)__builtin_clzll(q);
            const uint64_t digits = (bits + w - 1) / w;
            if ((1ULL << w) > PRIMES[TEST_L - 1])
                continue; /* the digit must fit every row */
            int64_t rebuilt[TEST_N] = {0};
            for (uint64_t level = d; level < digits; level++)
            {
                polynomial_RNSc_decompose_digit_balanced((RNSc_Polynomial)out, (RNSc_Polynomial)in,
                                                         i, w, level, d);
                for (uint64_t j = 0; j < TEST_N; j++)
                {
                    const uint64_t first = coeff(out, 0, j);
                    const int64_t digit = first > PRIMES[0] / 2
                                              ? (int64_t)first - (int64_t)PRIMES[0]
                                              : (int64_t)first;
                    for (uint64_t k = 0; k < TEST_L; k++) /* the same digit in every row */
                        TEST_ASSERT_EQUAL_UINT64(digit < 0 ? PRIMES[k] - (uint64_t)(-digit)
                                                           : (uint64_t)digit,
                                                 coeff(out, k, j));
                    if (level + 1 < digits)
                        TEST_ASSERT_TRUE(-half <= digit && digit < half);
                    else
                        TEST_ASSERT_TRUE(-half <= digit && digit <= half);
                    rebuilt[j] += digit * ((int64_t)1 << (w * level));
                }
            }
            for (uint64_t j = 0; j < TEST_N; j++)
            {
                const uint64_t x = coeff(in, i, j);
                const int64_t centered = x > q / 2 ? (int64_t)x - (int64_t)q : (int64_t)x;
                const int64_t err = centered - rebuilt[j];
                if (d == 0)
                    TEST_ASSERT_EQUAL_INT64(centered, rebuilt[j]);
                else
                    TEST_ASSERT_TRUE(-(half << (w * (d - 1))) <= err &&
                                     err < (half << (w * (d - 1))));
            }
        }
    }
    free_RNS_polynomial(in);
    free_RNS_polynomial(out);
}

/* Each row of a combination of lifted residues against the definition, for
 * both readings of a residue and both row widths on either side (the mask
 * pairs a wide prime with the narrow one); a zero factor drops its term. */
void test_lifted_combination_known_answers(void)
{
    const uint64_t masks[] = {0x9, 0x6, 0xF};
    RNS_Polynomial in = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, base);
    RNS_Polynomial out = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, base);
    fill(in, 153);
    uint64_t factors[TEST_L * TEST_L];
    for (uint64_t k = 0; k < TEST_L; k++)
        for (uint64_t i = 0; i < TEST_L; i++)
            factors[k * TEST_L + i] = (k == 2 && i == 0) ? 0 : (977 * k + 31 * i + 5) % PRIMES[i];

    for (uint64_t c = 0; c < sizeof(masks) / sizeof(masks[0]); c++)
    {
        for (int centered = 0; centered <= 1; centered++)
        {
            polynomial_RNSc_lifted_combination((RNSc_Polynomial)out, (RNSc_Polynomial)in, masks[c],
                                               factors, centered);
            for (uint64_t i = 0; i < TEST_L; i++)
            {
                const uint64_t p = PRIMES[i];
                for (uint64_t j = 0; j < TEST_N; j++)
                {
                    unsigned __int128 want = 0;
                    for (uint64_t k = 0; k < TEST_L; k++)
                    {
                        if (!(masks[c] & (1ULL << k)))
                            continue;
                        const uint64_t x = coeff(in, k, j), q = PRIMES[k];
                        uint64_t lifted = x % p;
                        if (centered && x > q / 2) /* x - q, as a residue mod p */
                            lifted = (x % p + p - q % p) % p;
                        want = (want + (unsigned __int128)lifted * factors[k * TEST_L + i]) % p;
                    }
                    TEST_ASSERT_EQUAL_UINT64((uint64_t)want, coeff(out, i, j));
                }
            }
        }
    }
    free_RNS_polynomial(in);
    free_RNS_polynomial(out);
}

/* The fused lifted combination against a 128-bit reference: every term
 * count up to 16, both readings of a residue, inputs at the edges of their
 * range (0, the half that flips the centering, q - 1), a length with a tail
 * past the vector width, and the output aliasing its first input. The
 * engine's dispatcher and the scalar body are checked alike. */
void test_lifted_combination_kernel_known_answers(void)
{
    enum
    {
        LEN = 37,
        TERMS = 16
    };
    static uint64_t rows[TERMS][LEN] __attribute__((aligned(64)));
    static uint64_t out[LEN] __attribute__((aligned(64)));
    uint64_t q_in[TERMS], scale[TERMS];
    const uint64_t *in[TERMS];
    Modulus mod = base->mods[1];
    const uint64_t p = mod->q;
    uint64_t x = 0x9E3779B97F4A7C15ULL;
    for (uint64_t t = 0; t < TERMS; t++)
    {
        q_in[t] = PRIMES[t % 3]; /* the wide primes, the output's among them */
        x = x * 6364136223846793005ULL + 1442695040888963407ULL;
        scale[t] = x % p;
        const uint64_t q = q_in[t], edges[] = {0, q / 2, q / 2 + 1, q - 1};
        for (uint64_t j = 0; j < LEN; j++)
        {
            x = x * 6364136223846793005ULL + 1442695040888963407ULL;
            rows[t][j] = j < 4 ? edges[(j + t) % 4] : x % q;
        }
        in[t] = rows[t];
    }
    for (int body = 0; body < 2; body++)
        for (int centered = 0; centered <= 1; centered++)
            for (uint64_t m = 1; m <= TERMS; m++)
                for (int alias = 0; alias <= 1; alias++)
                {
                    uint64_t want[LEN];
                    for (uint64_t j = 0; j < LEN; j++)
                    {
                        unsigned __int128 acc = 0;
                        for (uint64_t t = 0; t < m; t++)
                        {
                            const uint64_t v = rows[t][j], q = q_in[t];
                            uint64_t lifted = v % p;
                            if (centered && v > q / 2)
                                lifted = (v % p + p - q % p) % p;
                            acc = (acc + (unsigned __int128)lifted * scale[t]) % p;
                        }
                        want[j] = (uint64_t)acc;
                    }
                    uint64_t saved[LEN];
                    memcpy(saved, rows[0], sizeof(saved));
                    uint64_t *dst = alias ? rows[0] : out;
                    if (body)
                        mod_eltwise_lifted_combination_gen(dst, in, q_in, scale, m, centered, LEN,
                                                           mod);
                    else if (!mod_eltwise_lifted_combination(dst, in, q_in, scale, m, centered, LEN,
                                                             mod))
                        continue; /* no fused body here; the caller falls back */
                    for (uint64_t j = 0; j < LEN; j++)
                        TEST_ASSERT_EQUAL_UINT64(want[j], dst[j]);
                    memcpy(rows[0], saved, sizeof(saved));
                }
}

/* The approximate division (mod_down) against the exact round division: on every row that stays the
 * two differ by an integer of at most half the number of primes divided by,
 * the same integer on every row. Over wide rows only (the fused body) and
 * with the narrow row among those that leave (the term-by-term one); in
 * place, and into another polynomial with an addend. */
void test_mod_down_is_round_division_up_to_half_the_primes(void)
{
    const uint64_t divides[] = {0x6, 0xC, 0x8};
    for (uint64_t c = 0; c < sizeof(divides) / sizeof(divides[0]); c++)
    {
        const uint64_t divide = divides[c];
        const int primes = __builtin_popcountll(divide);
        RNS_Polynomial exact = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, base);
        RNS_Polynomial fast = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, base);
        fill(exact, 154 + c);
        fill(fast, 154 + c);
        polynomial_round_division_RNSc_wo_free((RNSc_Polynomial)exact, divide);
        /* Out of place with an addend first, from a prepared copy: it must be
         * the in-place result plus the addend, on every row that stays. */
        RNS_Polynomial in = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, base);
        RNS_Polynomial added = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, base);
        RNS_Polynomial addend = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, base);
        fill(in, 154 + c);
        fill(addend, 254 + c);
        polynomial_mod_down_RNSc_prepare((RNSc_Polynomial)in, divide);
        polynomial_mod_down_RNSc_rows((RNSc_Polynomial)added, (RNSc_Polynomial)in,
                                      (RNSc_Polynomial)addend, divide, TEST_MASK);

        polynomial_mod_down_RNSc_prepare((RNSc_Polynomial)fast, divide);
        polynomial_mod_down_RNSc_rows((RNSc_Polynomial)fast, (RNSc_Polynomial)fast, NULL, divide,
                                      TEST_MASK);
        polynomial_round_division_RNSc_finish((RNSc_Polynomial)fast, divide);
        for (uint64_t i = 0; i < TEST_L; i++)
        {
            if (!(fast->rns_mask & (1ULL << i)))
                continue;
            for (uint64_t j = 0; j < TEST_N; j++)
                TEST_ASSERT_EQUAL_UINT64((coeff(fast, i, j) + coeff(addend, i, j)) % PRIMES[i],
                                         coeff(added, i, j));
        }
        free_RNS_polynomial(in);
        free_RNS_polynomial(added);
        free_RNS_polynomial(addend);
        TEST_ASSERT_EQUAL_UINT64(exact->rns_mask, fast->rns_mask);
        for (uint64_t j = 0; j < TEST_N; j++)
        {
            int64_t first = 0;
            int seen = 0;
            for (uint64_t i = 0; i < TEST_L; i++)
            {
                if (!(fast->rns_mask & (1ULL << i)))
                    continue;
                const uint64_t q = PRIMES[i], d = (coeff(fast, i, j) + q - coeff(exact, i, j)) % q;
                const int64_t diff = d > q / 2 ? (int64_t)d - (int64_t)q : (int64_t)d;
                TEST_ASSERT_TRUE(2 * (diff < 0 ? -diff : diff) <= primes);
                if (seen++ && diff != first)
                    TEST_FAIL_MESSAGE("rows disagree on the error");
                first = diff;
            }
        }
        free_RNS_polynomial(exact);
        free_RNS_polynomial(fast);
    }
}

/* The tower slots take the destination ring, and the implementation derives
 * which primes leave. */
void test_round_division_to_a_smaller_ring(void)
{
    const uint64_t small_mask = 0x3; /* drop the top prime */
    ArithRing small = arith_rns_ring_get(TEST_N, small_mask, base);

    ArithElement e;
    arith_new(ring, &e);
    fill(arith_rns_polynomial(&e), 96);
    e.domain = ARITH_DOMAIN_CANONICAL;

    RNS_Polynomial expected = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, base);
    polynomial_copy_RNS_polynomial(expected, arith_rns_polynomial(&e));
    polynomial_round_division_RNSc_wo_free((RNSc_Polynomial)expected, TEST_MASK & ~small_mask);

    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_round_division(ring, &e, small));
    RNS_Polynomial got = arith_rns_polynomial(&e);
    TEST_ASSERT_EQUAL_UINT64(expected->rns_mask, got->rns_mask);
    for (uint64_t i = 0; i < TEST_L; i++)
    {
        if (expected->rns_mask & (1ULL << i))
        {
            for (uint64_t j = 0; j < TEST_N; j++)
            {
                TEST_ASSERT_EQUAL_UINT64(coeff(expected, i, j), coeff(got, i, j));
            }
        }
    }
    free_RNS_polynomial(expected);
    arith_free(ring, &e);
}

/* A scaled lift from a two-prime sub-ring to the full ring, against the
 * definition and against the kernel: each kept residue times the product Q'
 * of the added primes, computed here prime by prime, and zero rows at the
 * added primes. The sub-rings hold non-adjacent primes, one of them the
 * narrow row; both domains are carried to the result. */
void test_scaled_lift_scales_the_kept_residues_and_zeroes_the_added_primes(void)
{
    const uint64_t from_masks[] = {0x5, 0xA};
    const ArithDomain domains[] = {ARITH_DOMAIN_CANONICAL, ARITH_DOMAIN_MUL};
    for (uint64_t c = 0; c < sizeof(from_masks) / sizeof(from_masks[0]); c++)
    {
        const uint64_t from_mask = from_masks[c], added = TEST_MASK & ~from_mask;
        ArithRing from = arith_rns_ring_new(TEST_N, from_mask, base);
        ArithElement a, out;
        arith_new(from, &a);
        arith_new(ring, &out);
        RNS_Polynomial p = arith_rns_polynomial(&a);
        uint64_t x = 0x9E3779B97F4A7C15ULL + c;
        for (uint64_t i = 0; i < TEST_L; i++)
        {
            if (!(from_mask & (1ULL << i)))
                continue;
            for (uint64_t j = 0; j < TEST_N; j++)
            {
                x = x * 6364136223846793005ULL + 1442695040888963407ULL;
                set_coeff(p, i, j, (x >> 7) % PRIMES[i]);
            }
        }
        RNS_Polynomial expected = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, base);
        polynomial_RNSc_scaled_lift((RNSc_Polynomial)expected, (RNSc_Polynomial)p, NULL);

        for (uint64_t d = 0; d < sizeof(domains) / sizeof(domains[0]); d++)
        {
            a.domain = domains[d];
            TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_scaled_lift(ring, &out, &a, from));
            TEST_ASSERT_EQUAL_INT(domains[d], out.domain);
            RNS_Polynomial got = arith_rns_polynomial(&out);
            TEST_ASSERT_EQUAL_UINT64(TEST_MASK, got->rns_mask);
            assert_same(expected, got);
            for (uint64_t i = 0; i < TEST_L; i++)
            {
                uint64_t scale = 1;
                for (uint64_t k = 0; k < TEST_L; k++)
                    if (added & (1ULL << k))
                        scale = (uint64_t)((unsigned __int128)scale * (PRIMES[k] % PRIMES[i]) %
                                           PRIMES[i]);
                for (uint64_t j = 0; j < TEST_N; j++)
                {
                    const uint64_t want =
                        (from_mask & (1ULL << i))
                            ? (uint64_t)((unsigned __int128)coeff(p, i, j) * scale % PRIMES[i])
                            : 0;
                    TEST_ASSERT_EQUAL_UINT64(want, coeff(got, i, j));
                }
            }
        }
        free_RNS_polynomial(expected);
        arith_free(from, &a);
        arith_free(ring, &out);
        arith_ring_free(from);
    }
}

/* A scaled lift is refused from a ring holding a prime the target lacks, from
 * a ring over another base, and of an element holding no value. */
void test_scaled_lift_refuses_a_missing_prime_another_base_and_an_empty_element(void)
{
    ArithRing to = arith_rns_ring_new(TEST_N, 0x3, base);
    ArithRing from = arith_rns_ring_new(TEST_N, 0x5, base);
    ArithElement a, out;
    arith_new(from, &a);
    arith_new(to, &out);
    fill(arith_rns_polynomial(&a), 97);
    a.domain = ARITH_DOMAIN_CANONICAL;
    TEST_ASSERT_EQUAL_INT(ARITH_BAD_DOMAIN, arith_scaled_lift(to, &out, &a, from));

    RNS_Base other = new_rns_base(PRIMES, 1, TEST_N, TEST_L);
    ArithRing elsewhere = arith_rns_ring_new(TEST_N, 0x1, other);
    ArithElement b, full;
    arith_new(elsewhere, &b);
    arith_new(ring, &full);
    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_zero(elsewhere, &b));
    TEST_ASSERT_EQUAL_INT(ARITH_BAD_DOMAIN, arith_scaled_lift(ring, &full, &b, elsewhere));

    a.domain = ARITH_DOMAIN_EMPTY;
    TEST_ASSERT_EQUAL_INT(ARITH_BAD_DOMAIN, arith_scaled_lift(ring, &full, &a, from));

    arith_free(elsewhere, &b);
    arith_free(ring, &full);
    arith_ring_free(elsewhere);
    rns_base_free(other);
    arith_free(from, &a);
    arith_free(to, &out);
    arith_ring_free(from);
    arith_ring_free(to);
}

void test_the_shared_ring_is_shared(void)
{
    ArithRing again = arith_rns_ring_get(TEST_N, TEST_MASK, base);
    TEST_ASSERT_EQUAL_PTR(again, arith_rns_ring_get(TEST_N, TEST_MASK, base));
    /* a different prime set is a different ring */
    TEST_ASSERT_TRUE(again != arith_rns_ring_get(TEST_N, 0x3, base));
}

/* Looks the shared rings up until told to stop, so that the cache lock is
 * often held when another thread forks. */
static atomic_bool stop_looking_up;

static void *look_up_rings(void *unused)
{
    (void)unused;
    while (!atomic_load(&stop_looking_up))
    {
        arith_rns_ring_get(TEST_N, TEST_MASK, base);
        arith_rns_ring_get(TEST_N, 0x3, base);
    }
    return NULL;
}

/* A child forked while another thread uses the ring cache can use it too. The
 * child arms an alarm, so a lock inherited held ends it with a signal instead
 * of hanging the test. Not run under Intel SDE (`VFHE_SDE_FLAGS` set): its fork
 * of a process with another running thread can abort in the child, and the
 * cache is the same code on every engine, tested natively. */
void test_a_forked_child_uses_the_shared_rings(void)
{
    if (getenv("VFHE_SDE_FLAGS") != NULL)
        TEST_IGNORE_MESSAGE("SDE can abort a child forked beside a running thread");
    ArithRing expected = arith_rns_ring_get(TEST_N, TEST_MASK, base);
    atomic_store(&stop_looking_up, false);
    pthread_t t;
    TEST_ASSERT_EQUAL_INT(0, pthread_create(&t, NULL, look_up_rings, NULL));
    for (int i = 0; i < 200; i++)
    {
        const pid_t pid = fork();
        if (pid == 0)
        {
            alarm(10);
            const int ok = arith_rns_ring_get(TEST_N, TEST_MASK, base) == expected &&
                           arith_rns_ring_get(TEST_N, 0x7, base) != NULL;
            _exit(ok ? 0 : 1);
        }
        int status = 0;
        waitpid(pid, &status, 0);
        TEST_ASSERT_TRUE(WIFEXITED(status));
        TEST_ASSERT_EQUAL_INT(0, WEXITSTATUS(status));
    }
    atomic_store(&stop_looking_up, true);
    pthread_join(t, NULL);
}

/* Dispatch is a switch on the ring's tag with the method table as its
 * default. A ring whose tag the switch does not know -- a backend loaded at
 * runtime -- must behave identically through the table, so run a real
 * computation both ways and compare. */
void test_decompose_digit_is_the_lifted_residue(void)
{
    ArithElement a, d, expected;
    arith_new(ring, &a);
    arith_new(ring, &d);
    arith_new(ring, &expected);
    fill(arith_rns_polynomial(&a), 91);
    a.domain = ARITH_DOMAIN_CANONICAL;
    for (uint64_t j = 0; j < TEST_L; j++)
    {
        for (int centered = 0; centered < 2; centered++)
        {
            TEST_ASSERT_EQUAL_INT(
                ARITH_OK, arith_decompose_digit(ring, &d, &a, 1ULL << j, 0, 0, 0, centered));
            TEST_ASSERT_EQUAL_INT(ARITH_DOMAIN_CANONICAL, d.domain);
            if (centered)
                polynomial_RNSc_mod_reduce_lifted_centered(
                    (RNSc_Polynomial)arith_rns_polynomial(&expected),
                    (RNSc_Polynomial)arith_rns_polynomial(&a), j);
            else
                polynomial_RNSc_mod_reduce_lifted((RNSc_Polynomial)arith_rns_polynomial(&expected),
                                                  (RNSc_Polynomial)arith_rns_polynomial(&a), j);
            assert_same(arith_rns_polynomial(&expected), arith_rns_polynomial(&d));
        }
    }
    a.domain = ARITH_DOMAIN_MUL;
    TEST_ASSERT_EQUAL_INT(ARITH_BAD_DOMAIN, arith_decompose_digit(ring, &d, &a, 1, 0, 0, 0, 0));
    arith_free(ring, &a);
    arith_free(ring, &d);
    arith_free(ring, &expected);
}

void test_decompose_digit_is_the_radix_digit(void)
{
    ArithElement a, d, expected;
    arith_new(ring, &a);
    arith_new(ring, &d);
    arith_new(ring, &expected);
    fill(arith_rns_polynomial(&a), 92);
    a.domain = ARITH_DOMAIN_CANONICAL;
    RNSc_Polynomial x = (RNSc_Polynomial)arith_rns_polynomial(&a);
    RNSc_Polynomial e = (RNSc_Polynomial)arith_rns_polynomial(&expected);
    for (uint64_t level = 1; level < 3; level++)
    {
        for (uint64_t dropped = 0; dropped < 2; dropped++)
        {
            TEST_ASSERT_EQUAL_INT(ARITH_OK,
                                  arith_decompose_digit(ring, &d, &a, 2, 8, level, dropped, 0));
            polynomial_RNSc_decompose_digit_rounded(e, x, 1, 8, level, dropped);
            assert_same(arith_rns_polynomial(&expected), arith_rns_polynomial(&d));
            TEST_ASSERT_EQUAL_INT(ARITH_OK,
                                  arith_decompose_digit(ring, &d, &a, 2, 8, level, dropped, 1));
            polynomial_RNSc_decompose_digit_balanced(e, x, 1, 8, level, dropped);
            assert_same(arith_rns_polynomial(&expected), arith_rns_polynomial(&d));
        }
    }
    /* Base 2 has no balanced digits: the unsigned ones are no larger. */
    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_decompose_digit(ring, &d, &a, 2, 1, 3, 0, 1));
    polynomial_RNSc_decompose_digit_rounded(e, x, 1, 1, 3, 0);
    assert_same(arith_rns_polynomial(&expected), arith_rns_polynomial(&d));
    /* A radix digit is of one prime's residue. */
    TEST_ASSERT_EQUAL_INT(ARITH_BAD_DOMAIN, arith_decompose_digit(ring, &d, &a, 3, 8, 0, 0, 0));
    arith_free(ring, &a);
    arith_free(ring, &d);
    arith_free(ring, &expected);
}

void test_decompose_digit_of_a_group_keeps_its_residues(void)
{
    /* The fast base conversion of x mod Q_J, lifted back to a prime of J, is
     * x's residue there, Q_J being 0 modulo it. */
    ArithElement a, d;
    arith_new(ring, &a);
    arith_new(ring, &d);
    fill(arith_rns_polynomial(&a), 93);
    a.domain = ARITH_DOMAIN_CANONICAL;
    for (int centered = 0; centered < 2; centered++)
    {
        TEST_ASSERT_EQUAL_INT(ARITH_OK,
                              arith_decompose_digit(ring, &d, &a, 0x5, 0, 0, 0, centered));
        for (uint64_t i = 0; i < TEST_L; i++)
        {
            if (!(0x5 & (1ULL << i)))
                continue;
            for (uint64_t j = 0; j < TEST_N; j++)
                TEST_ASSERT_EQUAL_UINT64(coeff(arith_rns_polynomial(&a), i, j),
                                         coeff(arith_rns_polynomial(&d), i, j));
        }
    }
    /* Primes the element does not hold are refused. */
    arith_rns_polynomial(&a)->rns_mask = 0x3;
    TEST_ASSERT_EQUAL_INT(ARITH_BAD_DOMAIN, arith_decompose_digit(ring, &d, &a, 0x4, 0, 0, 0, 0));
    arith_rns_polynomial(&a)->rns_mask = TEST_MASK;
    arith_free(ring, &a);
    arith_free(ring, &d);
}

void test_round_division_approximate_matches_the_row_functions(void)
{
    ArithRing to = arith_rns_ring_new(TEST_N, 0x3, base);
    ArithElement x, expected;
    arith_new(ring, &x);
    arith_new(ring, &expected);
    fill(arith_rns_polynomial(&x), 94);
    fill(arith_rns_polynomial(&expected), 94);
    x.domain = ARITH_DOMAIN_CANONICAL;
    RNSc_Polynomial e = (RNSc_Polynomial)arith_rns_polynomial(&expected);
    polynomial_mod_down_RNSc_prepare(e, 0xC);
    polynomial_mod_down_RNSc_rows(e, e, NULL, 0xC, 0x3);
    polynomial_round_division_RNSc_finish(e, 0xC);
    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_round_division_approximate(ring, &x, to));
    TEST_ASSERT_EQUAL_UINT64(0x3, arith_rns_polynomial(&x)->rns_mask);
    TEST_ASSERT_EQUAL_INT(ARITH_DOMAIN_CANONICAL, x.domain);
    assert_same(arith_rns_polynomial(&expected), arith_rns_polynomial(&x));
    x.domain = ARITH_DOMAIN_MUL;
    TEST_ASSERT_EQUAL_INT(ARITH_BAD_DOMAIN, arith_round_division_approximate(ring, &x, to));
    arith_free(ring, &x);
    arith_free(ring, &expected);
    arith_ring_free(to);
}

void test_generic_only_is_a_switch(void)
{
    TEST_ASSERT_FALSE(arith_generic_only());
    arith_set_generic_only(1);
    TEST_ASSERT_TRUE(arith_generic_only());
    TEST_ASSERT_TRUE(ARITH_GENERIC_ONLY());
    arith_set_generic_only(0);
    TEST_ASSERT_FALSE(arith_generic_only());
}

void test_an_unknown_tag_dispatches_through_the_table(void)
{
    ArithElement a, b, fast, fallback;
    arith_new(ring, &a);
    arith_new(ring, &b);
    arith_new(ring, &fast);
    arith_new(ring, &fallback);
    fill(arith_rns_polynomial(&a), 88);
    fill(arith_rns_polynomial(&b), 89);
    a.domain = b.domain = ARITH_DOMAIN_MUL;

    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_mul(ring, &fast, &a, &b));

    ring->impl = ARITH_IMPL_DYNAMIC; /* pretend it was loaded at runtime */
    TEST_ASSERT_EQUAL_INT(ARITH_OK, arith_mul(ring, &fallback, &a, &b));
    ring->impl = ARITH_IMPL_RNS;

    assert_same(arith_rns_polynomial(&fast), arith_rns_polynomial(&fallback));

    arith_free(ring, &a);
    arith_free(ring, &b);
    arith_free(ring, &fast);
    arith_free(ring, &fallback);
}

/* out += a * b^T against term-by-term products, over `over` and on the rows of `mask` only: the
 * other rows must come back untouched. The a operands hold only their mask's rows, as row-by-row
 * scratch does. */
static void check_matrix_product(RNS_Base over, uint64_t mask)
{
    enum
    {
        ROWS = 3,
        INNER = 5,
        COLS = 2
    };
    RNS_Polynomial a[ROWS * INNER], b[COLS * INNER], out[ROWS * COLS], ref[ROWS * COLS];
    for (uint64_t k = 0; k < ROWS * INNER; k++)
    {
        RNS_Polynomial full = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, over);
        fill(full, 100 + k);
        a[k] = polynomial_new_RNS_polynomial_rows(TEST_N, mask, over);
        for (uint64_t i = 0; i < TEST_L; i++)
        {
            TEST_ASSERT_EQUAL(!(mask & (1ULL << i)), a[k]->rows64[i] == NULL &&
                                                         a[k]->rows32[i] == NULL &&
                                                         a[k]->rows16[i] == NULL);
            if (mask & (1ULL << i))
                for (uint64_t j = 0; j < TEST_N; j++)
                    set_coeff(a[k], i, j, coeff(full, i, j));
        }
        free_RNS_polynomial(full);
    }
    for (uint64_t k = 0; k < COLS * INNER; k++)
    {
        b[k] = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, over);
        fill(b[k], 200 + k);
    }
    for (uint64_t k = 0; k < ROWS * COLS; k++)
    {
        out[k] = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, over);
        ref[k] = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, over);
        fill(out[k], 300 + k);
        fill(ref[k], 300 + k);
        out[k]->rns_mask = ref[k]->rns_mask = mask;
    }
    for (uint64_t r = 0; r < ROWS; r++)
        for (uint64_t c = 0; c < COLS; c++)
            for (uint64_t t = 0; t < INNER; t++)
            {
                polynomial_mul_addto_RNS_polynomial(ref[r * COLS + c], a[r * INNER + t],
                                                    b[c * INNER + t]);
                ref[r * COLS + c]->rns_mask = mask;
            }
    polynomial_matrix_mul_addto_RNS_polynomial(out, a, b, ROWS, INNER, COLS, 0);
    for (uint64_t k = 0; k < ROWS * COLS; k++)
    {
        TEST_ASSERT_EQUAL_UINT64(mask, out[k]->rns_mask);
        out[k]->rns_mask = ref[k]->rns_mask = TEST_MASK;
        assert_same(ref[k], out[k]);
        free_RNS_polynomial(out[k]);
        free_RNS_polynomial(ref[k]);
    }
    for (uint64_t k = 0; k < ROWS * INNER; k++)
        free_RNS_polynomial(a[k]);
    for (uint64_t k = 0; k < COLS * INNER; k++)
        free_RNS_polynomial(b[k]);
}

void test_matrix_product_matches_the_term_by_term_products(void)
{
    check_matrix_product(base, TEST_MASK);
    check_matrix_product(base, 1ULL << (TEST_L - 1)); // the narrow row alone
    check_matrix_product(base, 0x5);
}

void test_matrix_product_over_a_ring_that_is_not_fully_split(void)
{
    RNS_Base split = new_rns_base(PRIMES, 2, TEST_N, TEST_L);
    check_matrix_product(split, TEST_MASK);
    check_matrix_product(split, 0x6);
    rns_base_free(split);
}

/* out = a * b^T with some a absent, against the same product with zeros in their place, for shapes
 * that take one panel, blocks of terms and blocks of columns. Row 1 of a has no term at all. */
static void check_matrix_product_with_absent_terms(RNS_Base over, uint64_t mask, uint64_t rows,
                                                   uint64_t inner, uint64_t cols)
{
    RNS_Polynomial *a = (RNS_Polynomial *)malloc(rows * inner * sizeof(RNS_Polynomial));
    RNS_Polynomial *zeroed = (RNS_Polynomial *)malloc(rows * inner * sizeof(RNS_Polynomial));
    RNS_Polynomial *b = (RNS_Polynomial *)malloc(cols * inner * sizeof(RNS_Polynomial));
    RNS_Polynomial *out = (RNS_Polynomial *)malloc(rows * cols * sizeof(RNS_Polynomial));
    for (uint64_t k = 0; k < rows * inner; k++)
    {
        zeroed[k] = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, over);
        fill(zeroed[k], 100 + k);
        a[k] = k / inner == 1 || k % 3 == 2 ? NULL : zeroed[k];
        if (a[k] == NULL)
            polynomial_RNS_zero(zeroed[k]);
    }
    for (uint64_t k = 0; k < cols * inner; k++)
    {
        b[k] = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, over);
        fill(b[k], 5000 + k);
    }
    for (uint64_t k = 0; k < rows * cols; k++)
    {
        out[k] = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, over);
        fill(out[k], 9000 + k);
        out[k]->rns_mask = mask;
    }
    polynomial_matrix_mul_RNS_polynomial(out, a, b, rows, inner, cols, 0);
    RNS_Polynomial ref = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, over);
    for (uint64_t k = 0; k < rows * cols; k++)
    {
        TEST_ASSERT_EQUAL_UINT64(mask, out[k]->rns_mask);
        fill(ref, 9000 + k); /* the rows outside the mask keep what they held */
        ref->rns_mask = mask;
        polynomial_RNS_zero(ref);
        for (uint64_t t = 0; t < inner; t++)
        {
            struct _RNS_Polynomial view;
            polynomial_mul_addto_RNS_polynomial(
                ref, zeroed[k / cols * inner + t],
                polynomial_RNS_view(&view, b[k % cols * inner + t], mask));
        }
        ref->rns_mask = out[k]->rns_mask = TEST_MASK;
        assert_same(ref, out[k]);
        free_RNS_polynomial(out[k]);
    }
    free_RNS_polynomial(ref);
    for (uint64_t k = 0; k < rows * inner; k++)
        free_RNS_polynomial(zeroed[k]);
    for (uint64_t k = 0; k < cols * inner; k++)
        free_RNS_polynomial(b[k]);
    free(a);
    free(zeroed);
    free(b);
    free(out);
}

void test_matrix_product_with_absent_terms(void)
{
    check_matrix_product_with_absent_terms(base, TEST_MASK, 4, 5, 2);
    check_matrix_product_with_absent_terms(base, 0x5, 2, 1, 1);
    check_matrix_product_with_absent_terms(base, TEST_MASK, 3, 150, 2); // blocks of terms
    check_matrix_product_with_absent_terms(base, TEST_MASK, 2, 20, 19); // and of columns
    check_matrix_product_with_absent_terms(base, TEST_MASK, 3, 0, 2);
    RNS_Base split = new_rns_base(PRIMES, 2, TEST_N, TEST_L);
    check_matrix_product_with_absent_terms(split, TEST_MASK, 3, 5, 2);
    check_matrix_product_with_absent_terms(split, 0x6, 2, 4, 1);
    rns_base_free(split);
}

/* A block matrix over the subring of dimension n, against the ring matrix with the same elements
 * embedded. The small base holds the primes in another order. Block sizes differ from block to
 * block, one block is absent, and so are some elements. */
static void check_subring_matrix_product(const uint64_t *primes, uint64_t n, uint64_t mask,
                                         uint64_t block_rows, uint64_t block_columns,
                                         uint64_t columns)
{
    enum
    {
        VECTORS = 2
    };
    uint64_t reversed[TEST_L], *n_rows, *n_columns, n_out = 0, n_in = 0;
    for (uint64_t i = 0; i < TEST_L; i++)
        reversed[i] = primes[TEST_L - 1 - i];
    RNS_Base big = new_rns_base((uint64_t *)primes, 1, TEST_N, TEST_L);
    RNS_Base small = new_rns_base(reversed, 1, n, TEST_L);
    const uint64_t count = block_rows * block_columns;
    n_rows = (uint64_t *)malloc(2 * count * sizeof(uint64_t));
    n_columns = n_rows + count;
    for (uint64_t i = 0; i < block_rows; i++)
        n_out += 2 + 2 * i;
    for (uint64_t j = 0; j < block_columns; j++)
        n_in += columns + j;

    RNS_Polynomial **elements = (RNS_Polynomial **)malloc(count * sizeof(RNS_Polynomial *));
    RNS_Polynomial *whole = (RNS_Polynomial *)calloc(n_out * n_in, sizeof(RNS_Polynomial));
    RNS_SubringMatrix *blocks = (RNS_SubringMatrix *)malloc(count * sizeof(RNS_SubringMatrix));
    for (uint64_t i = 0, r0 = 0; i < block_rows; r0 += 2 + 2 * i, i++)
        for (uint64_t j = 0, c0 = 0; j < block_columns; c0 += columns + j, j++)
        {
            const uint64_t b = i * block_columns + j, rows = 2 + 2 * i, cols = columns + j;
            n_rows[b] = rows;
            n_columns[b] = cols;
            elements[b] = (RNS_Polynomial *)calloc(rows * cols, sizeof(RNS_Polynomial));
            for (uint64_t e = 0; e < rows * cols; e++)
            {
                if (e % 4 == 3)
                    continue;
                elements[b][e] = polynomial_new_RNS_polynomial(n, TEST_MASK, small);
                for (uint64_t k = 0; k < TEST_L; k++)
                    for (uint64_t c = 0; c < n; c++)
                        set_coeff(elements[b][e], k, c,
                                  e == 0 ? small->mods[k]->q - 1
                                         : (977 * b + 31 * e + 7 * c + 1) * 0x9E3779B97F4AULL %
                                               small->mods[k]->q);
                if (count > 1 && b == count - 1)
                    continue; /* the block given as absent */
                RNS_Polynomial image = polynomial_new_RNS_polynomial(TEST_N, 0, big);
                polynomial_RNS_embed_subring(image, elements[b][e]);
                TEST_ASSERT_EQUAL_UINT64(TEST_MASK, image->rns_mask);
                whole[(r0 + e / cols) * n_in + c0 + e % cols] = image;
            }
        }
    rns_subring_matrix_new_batch(blocks, big, TEST_MASK, (RNS_Polynomial const *const *)elements,
                                 n_rows, n_columns, count, 0);
    RNS_SubringMatrix last = blocks[count - 1];
    if (count > 1)
        blocks[count - 1] = NULL;

    RNS_Polynomial *in = (RNS_Polynomial *)malloc(VECTORS * n_in * sizeof(RNS_Polynomial));
    RNS_Polynomial *out = (RNS_Polynomial *)malloc(VECTORS * n_out * sizeof(RNS_Polynomial));
    RNS_Polynomial *ref = (RNS_Polynomial *)malloc(VECTORS * n_out * sizeof(RNS_Polynomial));
    for (uint64_t i = 0; i < VECTORS * n_in; i++)
    {
        in[i] = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, big);
        for (uint64_t k = 0; k < TEST_L; k++)
            for (uint64_t c = 0; c < TEST_N; c++)
                set_coeff(in[i], k, c,
                          i == 0 ? big->mods[k]->q - 1
                                 : (i * 6364136223846793005ULL + c * 1442695040888963407ULL) %
                                       big->mods[k]->q);
    }
    for (uint64_t i = 0; i < VECTORS * n_out; i++)
    {
        out[i] = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, big);
        ref[i] = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, big);
        polynomial_RNS_zero(ref[i]);
        polynomial_RNS_zero(out[i]);
        for (uint64_t k = 0; k < TEST_L; k++)
            if (mask & (1ULL << k))
                for (uint64_t c = 0; c < TEST_N; c++)
                    set_coeff(out[i], k, c, 3); /* overwritten */
        out[i]->rns_mask = mask;
    }
    polynomial_subring_matrix_mul_RNS_polynomial(out, in, blocks, block_rows, block_columns,
                                                 VECTORS, 0);
    for (uint64_t v = 0; v < VECTORS; v++)
        for (uint64_t r = 0; r < n_out; r++)
        {
            RNS_Polynomial expected = ref[v * n_out + r];
            expected->rns_mask = mask;
            for (uint64_t c = 0; c < n_in; c++)
                if (whole[r * n_in + c] != NULL)
                {
                    polynomial_mul_addto_RNS_polynomial(expected, whole[r * n_in + c],
                                                        in[v * n_in + c]);
                    expected->rns_mask = mask;
                }
            expected->rns_mask = TEST_MASK;
            out[v * n_out + r]->rns_mask = TEST_MASK;
            for (uint64_t k = 0; k < TEST_L; k++)
                for (uint64_t c = 0; c < TEST_N; c++)
                    if (mask & (1ULL << k))
                        TEST_ASSERT_EQUAL_UINT64(coeff(expected, k, c),
                                                 coeff(out[v * n_out + r], k, c));
                    else
                        TEST_ASSERT_EQUAL_UINT64(0, coeff(out[v * n_out + r], k, c));
        }
    for (uint64_t i = 0; i < VECTORS * n_in; i++)
        free_RNS_polynomial(in[i]);
    for (uint64_t i = 0; i < VECTORS * n_out; i++)
    {
        free_RNS_polynomial(out[i]);
        free_RNS_polynomial(ref[i]);
    }
    for (uint64_t i = 0; i < n_out * n_in; i++)
        if (whole[i] != NULL)
            free_RNS_polynomial(whole[i]);
    for (uint64_t b = 0; b < count; b++)
    {
        for (uint64_t e = 0; e < n_rows[b] * n_columns[b]; e++)
            if (elements[b][e] != NULL)
                free_RNS_polynomial(elements[b][e]);
        free(elements[b]);
        rns_subring_matrix_free(b == count - 1 ? last : blocks[b]);
    }
    free(elements);
    free(whole);
    free(blocks);
    free(in);
    free(out);
    free(ref);
    free(n_rows);
    rns_base_free(big);
    rns_base_free(small);
}

void test_subring_matrix_product_matches_the_embedded_elements(void)
{
    check_subring_matrix_product(PRIMES, 8, TEST_MASK, 2, 3, 4);
    check_subring_matrix_product(PRIMES, 8, 0x5, 1, 1, 7);
    check_subring_matrix_product(PRIMES, 2, TEST_MASK, 3, 2, 1);
    check_subring_matrix_product(PRIMES, 4, TEST_MASK, 2, 2, 700); // several panels
}

/* Deterministic contents below each prime of `over`, for bases other than the fixture's. */
static void fill_over(RNS_Polynomial p, RNS_Base over, uint64_t seed)
{
    for (uint64_t i = 0; i < over->l; i++)
        for (uint64_t j = 0; j < TEST_N; j++)
            set_coeff(
                p, i, j,
                (seed * 6364136223846793005ULL + j * 1442695040888963407ULL + i * 1013904223ULL) %
                    over->mods[i]->q);
}

/* Checks out[r] = sum_j m[r][j] in[j] against a 128-bit oracle, through a prepared matrix, over
 * `over` and on the rows of `mask` only; the other rows must come back untouched. Dense matrices
 * hold both ends of int64, zero, -1 and a multiple of a prime (pattern DENSE). SPARSE holds a
 * nonzero entry at one position in seven and zero rows 3 to 5. SHORT rows hold at most two
 * entries: 1, -1, a generic one, or none. DISJOINT rows are nonzero on columns no other row uses,
 * so each is an output group of its own. At N = 64 the kernel splits more than 512 inputs into
 * blocks of terms. */
enum
{
    DENSE,
    SPARSE,
    SHORT,
    DISJOINT
};

static int64_t pattern_entry(int pattern, uint64_t r, uint64_t j, uint64_t n_in, int64_t dense)
{
    const int64_t first[] = {1, -1, 5, -7};
    switch (pattern)
    {
    case SPARSE:
        return (j * 7 + r) % 7 == 2 && (r < 3 || r > 5) ? dense | 1 : 0;
    case SHORT:
        if (r % 5 == 4)
            return 0;
        if (j == r % n_in)
            return first[r % 4];
        return r % 3 == 0 && j == (r + 1) % n_in ? (r % 2 ? -1 : 3) : 0;
    case DISJOINT:
        return j % 8 == r % 8 ? dense | 1 : 0;
    default:
        return dense;
    }
}

static void check_integer_combinations(RNS_Base over, uint64_t mask, uint64_t n_out, uint64_t n_in,
                                       int pattern)
{
    RNS_Polynomial *in = malloc((n_in + 1) * sizeof(RNS_Polynomial));
    RNS_Polynomial *out = malloc(n_out * sizeof(RNS_Polynomial));
    int64_t *m = malloc((n_out * n_in + 1) * sizeof(int64_t));
    for (uint64_t j = 0; j < n_in; j++)
    {
        in[j] = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, over);
        fill_over(in[j], over, 400 + j);
        in[j]->rns_mask = mask;
    }
    for (uint64_t r = 0; r < n_out; r++)
    {
        out[r] = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, over);
        fill_over(out[r], over, 500 + r);
        out[r]->rns_mask = mask;
    }
    for (uint64_t k = 0; k < n_out * n_in; k++)
    {
        const int64_t special[] = {INT64_MIN, INT64_MAX, -1, 0, (int64_t)PRIMES[0], -3};
        const int64_t dense =
            k % 7 < 6 ? special[k % 7] : (int64_t)(k * 0x9E3779B97F4A7C15ULL) >> (k % 40);
        m[k] = pattern_entry(pattern, k / n_in, k % n_in, n_in, dense);
    }
    // Prepared for every prime of the base, computed on the rows of `mask`.
    RNS_IntegerMatrix prepared = rns_integer_matrix_new(over, TEST_MASK, m, n_out, n_in);
    if (pattern == SHORT || pattern == DISJOINT)
        TEST_ASSERT_EQUAL_UINT64(n_out, prepared->groups); // every row a group of its own
    if (pattern == DENSE && n_in > 0)
        TEST_ASSERT_EQUAL_UINT64((n_out + 2) / 3, prepared->groups); // groups of three
    polynomial_integer_linear_combinations_RNS_polynomial(out, in, prepared, 0);
    rns_integer_matrix_free(prepared);
    RNS_Polynomial before = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, over);
    for (uint64_t r = 0; r < n_out; r++)
    {
        TEST_ASSERT_EQUAL_UINT64(mask, out[r]->rns_mask);
        fill_over(before, over, 500 + r);
        for (uint64_t i = 0; i < TEST_L; i++)
            for (uint64_t c = 0; c < TEST_N; c++)
            {
                const uint64_t p = over->mods[i]->q;
                uint64_t expected = mask & (1ULL << i) ? 0 : coeff(before, i, c);
                for (uint64_t j = 0; j < n_in && (mask & (1ULL << i)); j++)
                {
                    const int64_t entry = m[r * n_in + j];
                    const uint64_t reduced =
                        (uint64_t)((entry % (int64_t)p + (int64_t)p) % (int64_t)p);
                    expected =
                        (uint64_t)((expected + (unsigned __int128)reduced * coeff(in[j], i, c)) %
                                   p);
                }
                TEST_ASSERT_EQUAL_UINT64(expected, coeff(out[r], i, c));
            }
        free_RNS_polynomial(out[r]);
    }
    free_RNS_polynomial(before);
    for (uint64_t j = 0; j < n_in; j++)
        free_RNS_polynomial(in[j]);
    free(in);
    free(out);
    free(m);
}

void test_integer_combinations_match_a_wide_oracle(void)
{
    check_integer_combinations(base, TEST_MASK, 7, 5, DENSE);
    check_integer_combinations(base, TEST_MASK, 2, 1100, DENSE);
    check_integer_combinations(base, 1ULL << (TEST_L - 1), 4, 9, DENSE); // the narrow row alone
    check_integer_combinations(base, 0x5, 3, 0, DENSE);
}

void test_integer_combinations_of_a_sparse_matrix(void)
{
    check_integer_combinations(base, TEST_MASK, 8, 40, SPARSE);
    check_integer_combinations(base, TEST_MASK, 7, 1100, SPARSE);
}

void test_integer_combinations_of_short_rows(void)
{
    check_integer_combinations(base, TEST_MASK, 20, 30, SHORT);
    check_integer_combinations(base, 1ULL << (TEST_L - 1), 9, 4, SHORT); // the narrow row alone
    check_integer_combinations(base, TEST_MASK, 12, 1100, SHORT);
}

void test_integer_combinations_of_rows_on_disjoint_columns(void)
{
    check_integer_combinations(base, TEST_MASK, 8, 64, DISJOINT);
    check_integer_combinations(base, TEST_MASK, 6, 1100, DISJOINT);
}

void test_integer_combinations_over_a_ring_that_is_not_fully_split(void)
{
    RNS_Base split = new_rns_base(PRIMES, 2, TEST_N, TEST_L);
    check_integer_combinations(split, TEST_MASK, 5, 6, DENSE);
    check_integer_combinations(split, 0x6, 1, 3, DENSE);
    rns_base_free(split);
}

/* Primes of about 60 bits, which take the Shoup kernel on the avx512ifma engine. */
static void primes_of_60_bits(uint64_t *primes)
{
    uint64_t candidate = 1ULL << 59;
    for (uint64_t i = 0; i < TEST_L; i++)
    {
        primes[i] = next_special_prime(candidate, 2 * TEST_N, true);
        candidate = primes[i] + 1;
    }
}

void test_integer_combinations_over_primes_of_60_bits(void)
{
    uint64_t primes[TEST_L];
    primes_of_60_bits(primes);
    RNS_Base wide = new_rns_base(primes, 1, TEST_N, TEST_L);
    check_integer_combinations(wide, TEST_MASK, 5, 7, DENSE);
    check_integer_combinations(wide, 0x6, 4, 1100, SPARSE);
    rns_base_free(wide);
}

void test_subring_matrix_product_over_primes_of_60_bits(void)
{
    uint64_t primes[TEST_L];
    primes_of_60_bits(primes);
    check_subring_matrix_product(primes, 8, TEST_MASK, 2, 3, 4);
    check_subring_matrix_product(primes, 8, TEST_MASK, 1, 1, 6);
}

/* Limbs in base 2^52, as the multiprecision polynomials hold them, against the
 * same value assembled one coefficient at a time. Three limbs exceed every
 * prime here, and the top bits of a limb are set so that a limb is not below q. */
static void test_multiprecision_limbs_reduce_into_every_row(void)
{
    const uint64_t limbs = 3;
    MPPolynomial in = new_mp_polynomial(TEST_N, limbs);
    uint64_t state = 0x9E3779B97F4A7C15ULL;
    for (uint64_t j = 0; j < limbs; j++)
        for (uint64_t c = 0; c < TEST_N; c++)
        {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            in->coeffs[j][c] = state >> 12;
        }
    RNS_Polynomial out = polynomial_new_RNS_polynomial(TEST_N, TEST_MASK, base);
    mp_polynomial_to_RNSc((RNSc_Polynomial)out, in);
    for (uint64_t i = 0; i < TEST_L; i++)
    {
        Modulus mod = base->mods[i];
        for (uint64_t c = 0; c < TEST_N; c++)
        {
            uint64_t expected = 0;
            for (uint64_t j = limbs; j-- > 0;)
            {
                expected = mul_modq(expected, (1ULL << 52) % mod->q, mod);
                expected = add_modq(expected, in->coeffs[j][c] % mod->q, mod->q);
            }
            TEST_ASSERT_EQUAL_UINT64(expected, coeff(out, i, c));
        }
    }
    free_RNS_polynomial(out);
    free_mp_polynomial(in);
}

int main(void)
{
    UNITY_BEGIN();
    RUN_TEST(test_matrix_product_matches_the_term_by_term_products);
    RUN_TEST(test_integer_combinations_match_a_wide_oracle);
    RUN_TEST(test_integer_combinations_of_a_sparse_matrix);
    RUN_TEST(test_integer_combinations_of_short_rows);
    RUN_TEST(test_integer_combinations_of_rows_on_disjoint_columns);
    RUN_TEST(test_integer_combinations_over_a_ring_that_is_not_fully_split);
    RUN_TEST(test_integer_combinations_over_primes_of_60_bits);
    RUN_TEST(test_matrix_product_over_a_ring_that_is_not_fully_split);
    RUN_TEST(test_matrix_product_with_absent_terms);
    RUN_TEST(test_subring_matrix_product_matches_the_embedded_elements);
    RUN_TEST(test_subring_matrix_product_over_primes_of_60_bits);
    RUN_TEST(test_capabilities_and_names);
    RUN_TEST(test_new_starts_empty_and_zero_is_canonical);
    RUN_TEST(test_new_like_matches_the_model);
    RUN_TEST(test_add_matches_the_kernel_in_both_domains);
    RUN_TEST(test_mul_matches_the_kernel);
    RUN_TEST(test_scale_matches_the_kernel);
    RUN_TEST(test_handle_forms_match_the_element_forms);
    RUN_TEST(test_domain_roundtrip_restores_the_value);
    RUN_TEST(test_converting_to_the_domain_already_held_is_a_no_op);
    RUN_TEST(test_mismatched_domains_are_refused);
    RUN_TEST(test_multiplication_refuses_the_canonical_domain);
    RUN_TEST(test_mul_subto_and_scale_addto_match_the_kernels);
    RUN_TEST(test_scale_subto_subtracts_the_scaled_operand);
    RUN_TEST(test_scale_by_a_per_prime_scalar);
    RUN_TEST(test_scale_by_a_scalar_of_a_ring_that_skips_base_rows);
    RUN_TEST(test_permute_and_monomial_match_the_kernels);
    RUN_TEST(test_quotient_ring_ops_refuse_the_mul_domain);
    RUN_TEST(test_sampling_lands_in_the_canonical_domain);
    RUN_TEST(test_from_int_array_reduces_per_prime);
    RUN_TEST(test_from_int_array_zero_extends_a_short_array);
    RUN_TEST(test_multiprecision_limbs_reduce_into_every_row);
    RUN_TEST(test_decompose_digit_rounded_known_answers);
    RUN_TEST(test_decompose_digit_balanced_known_answers);
    RUN_TEST(test_lifted_combination_known_answers);
    RUN_TEST(test_lifted_combination_kernel_known_answers);
    RUN_TEST(test_mod_down_is_round_division_up_to_half_the_primes);
    RUN_TEST(test_round_division_to_a_smaller_ring);
    RUN_TEST(test_scaled_lift_scales_the_kept_residues_and_zeroes_the_added_primes);
    RUN_TEST(test_scaled_lift_refuses_a_missing_prime_another_base_and_an_empty_element);
    RUN_TEST(test_the_shared_ring_is_shared);
    RUN_TEST(test_a_forked_child_uses_the_shared_rings);
    RUN_TEST(test_decompose_digit_is_the_lifted_residue);
    RUN_TEST(test_decompose_digit_is_the_radix_digit);
    RUN_TEST(test_decompose_digit_of_a_group_keeps_its_residues);
    RUN_TEST(test_round_division_approximate_matches_the_row_functions);
    RUN_TEST(test_generic_only_is_a_switch);
    RUN_TEST(test_an_unknown_tag_dispatches_through_the_table);
    return UNITY_END();
}
