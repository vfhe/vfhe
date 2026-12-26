// SPDX-FileCopyrightText: 2026 The vfhe authors
/* SPDX-License-Identifier: Apache-2.0 */
/**
 * @file test_mod_w16.c
 * @brief The kernels on 16-bit residues against the `%` operator, for every
 *        prime below 2^14 or a sample of them, at lengths on each side of the
 *        32-lane boundary, with the words past the end checked for writes; and
 *        the 16-bit transform against the 64-bit one.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <arith.h>
#include <alloc.h>

#include "arith_internal.h"

#include "unity.h"

void setUp(void) {}
void tearDown(void) {}

#define MAX_N 200
#define GUARD 0xA5A5

/* The extremes of the range, both sides of the powers of two where a
   Barrett shift changes, and common transform primes. */
static const uint64_t PRIMES[] = {2,    3,    5,    7,    17,   127,  257,  1021,  1031,
                                  2053, 3329, 4093, 4099, 7681, 8191, 8209, 12289, 16381};
#define N_PRIMES (sizeof(PRIMES) / sizeof(*PRIMES))
static const uint64_t LENGTHS[] = {0, 1, 31, 32, 33, 63, 64, 65, 127, 128, 200};
#define N_LENGTHS (sizeof(LENGTHS) / sizeof(*LENGTHS))

static uint64_t state = 0x9E3779B97F4A7C15ULL;
static uint64_t next_word(void)
{
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

static uint16_t a[MAX_N + 1], b[MAX_N + 1], out[2 * MAX_N + 2], want[2 * MAX_N + 2];

/* Residues with the extremes in the first lanes. */
static void fill(uint16_t *x, uint64_t q, uint64_t n)
{
    for (uint64_t i = 0; i < n; i++)
        x[i] = (uint16_t)(i == 0 ? q - 1 : i == 1 ? 0 : i == 2 ? q / 2 : next_word() % q);
}

static void begin(uint64_t n)
{
    for (uint64_t i = 0; i < 2 * MAX_N + 2; i++)
        out[i] = want[i] = GUARD;
    (void)n;
}
static void check(const char *what)
{
    TEST_ASSERT_EQUAL_UINT16_ARRAY_MESSAGE(want, out, 2 * MAX_N + 2, what);
}

static void check_elementwise(uint64_t q, uint64_t n)
{
    Modulus mod = mod_new(q);
    const uint64_t scalars[] = {0, 1, q - 1, q, next_word(), UINT64_MAX};
    fill(a, q, n);
    fill(b, q, n);
#define EXPECT(CALL, VALUE)                                                                        \
    do                                                                                             \
    {                                                                                              \
        begin(n);                                                                                  \
        CALL;                                                                                      \
        for (uint64_t i = 0; i < n; i++)                                                           \
            want[i] = (uint16_t)((VALUE) % q);                                                     \
        check(#CALL);                                                                              \
    } while (0)
    EXPECT(mod_eltwise_add_w16(out, a, b, n, mod), (uint64_t)a[i] + b[i]);
    EXPECT(mod_eltwise_sub_w16(out, a, b, n, mod), (uint64_t)a[i] + q - b[i]);
    EXPECT(mod_eltwise_mul_w16(out, a, b, n, mod), (uint64_t)a[i] * b[i]);
    EXPECT(mod_eltwise_mul_w16(out, a, a, n, mod), (uint64_t)a[i] * a[i]);
    EXPECT(mod_eltwise_negate_w16(out, a, n, mod), q - a[i]);
    // The accumulating forms start from b.
#define SEEDED(CALL) (memcpy(out, b, n * sizeof(uint16_t)), CALL)
    EXPECT(SEEDED(mod_eltwise_mul_addto_w16(out, a, b, n, mod)), b[i] + (uint64_t)a[i] * b[i]);
    EXPECT(SEEDED(mod_eltwise_mul_subto_w16(out, a, b, n, mod)),
           b[i] + q * q - (uint64_t)a[i] * b[i]);
    for (unsigned k = 0; k < sizeof(scalars) / sizeof(*scalars); k++)
    {
        const uint64_t s = scalars[k];
        EXPECT(mod_eltwise_scale_w16(out, a, s, n, mod), a[i] * (s % q));
        EXPECT(SEEDED(mod_eltwise_fma_w16(out, a, s, n, mod)), b[i] + a[i] * (s % q));
        EXPECT(mod_eltwise_add_scalar_w16(out, a, s, n, mod), a[i] + s % q);
        EXPECT(mod_eltwise_sub_scalar_w16(out, a, s, n, mod), a[i] + q - s % q);
        EXPECT(mod_eltwise_scalar_sub_w16(out, s, a, n, mod), s % q + q - a[i]);
    }
#undef SEEDED
#undef EXPECT
    mod_free(mod);
}

void test_elementwise_against_the_remainder_operator(void)
{
    for (unsigned p = 0; p < N_PRIMES; p++)
        for (unsigned l = 0; l < N_LENGTHS; l++)
            check_elementwise(PRIMES[p], LENGTHS[l]);
}

/* A Barrett shift and multiplier are chosen for each modulus, so each is tried
   where a quotient estimate is most strained: products next to a multiple of q. */
void test_products_for_every_prime(void)
{
    for (uint64_t q = 2; q < (1ULL << 14); q++)
    {
        if (!is_prime(q))
            continue;
        Modulus mod = mod_new(q);
        for (uint64_t i = 0; i < 128; i++)
        {
            a[i] = (uint16_t)(i < 64 ? q - 1 - i % q : next_word() % q);
            // b with a b = -1 or 0 or small: the inverse's neighbours.
            const uint64_t inverse = a[i] ? inverse_mod(a[i], q) : 0;
            b[i] = (uint16_t)(i % 3 == 0   ? q - 1 - i % q
                              : i % 3 == 1 ? (q - inverse) % q
                                           : inverse);
        }
        begin(128);
        mod_eltwise_mul_w16(out, a, b, 128, mod);
        for (uint64_t i = 0; i < 128; i++)
            want[i] = (uint16_t)((uint32_t)a[i] * b[i] % q);
        check("mul");
        begin(128);
        mod_eltwise_scale_w16(out, a, b[1], 128, mod);
        for (uint64_t i = 0; i < 128; i++)
            want[i] = (uint16_t)((uint32_t)a[i] * b[1] % q);
        check("scale");
        mod_free(mod);
    }
}

/* Any 64-bit word, and in particular the words whose quotient estimate by a
   52-bit constant is two short. */
/* Sums of products over every number of terms around the 16 that fit between two
   reductions, all operands q - 1 in the first lanes. */
void test_sums_of_products(void)
{
    enum
    {
        TERMS = 70
    };
    static uint16_t x[TERMS][MAX_N], y[TERMS][MAX_N], rows_out[3][MAX_N + 1];
    static uint64_t s[3][TERMS];
    const uint64_t counts[] = {1, 2, 3, 15, 16, 17, 18, 32, 33, TERMS};
    for (unsigned p = 1; p < N_PRIMES; p++)
    {
        const uint64_t q = PRIMES[p];
        Modulus mod = mod_new(q);
        uint16_t *px[TERMS], *py[TERMS];
        uint32_t terms[TERMS];
        for (unsigned t = 0; t < TERMS; t++)
        {
            for (uint64_t i = 0; i < MAX_N; i++)
            {
                x[t][i] = (uint16_t)(i < 40 ? q - 1 : next_word() % q);
                y[t][i] = (uint16_t)(i < 40 ? q - 1 : next_word() % q);
            }
            for (unsigned r = 0; r < 3; r++)
                s[r][t] = r == 0 ? q - 1 : next_word() % q;
            px[t] = x[t];
            py[t] = y[t];
            terms[t] = (t * 3) % TERMS; // a permutation: 3 does not divide 70
        }
        for (unsigned c = 0; c < sizeof(counts) / sizeof(*counts); c++)
            for (unsigned l = 1; l < N_LENGTHS; l++)
            {
                const uint64_t count = counts[c], n = LENGTHS[l];
                begin(n);
                fill(out, q, n);
                for (uint64_t i = 0; i < n; i++)
                {
                    uint64_t sum = out[i];
                    for (uint64_t t = 0; t < count; t++)
                        sum += (uint64_t)x[t][i] * y[t][i];
                    want[i] = (uint16_t)(sum % q);
                }
                mod_eltwise_inner_product_addto_w16(out, px, py, count, n, mod);
                check("inner product");
                for (uint64_t outputs = 1; outputs <= 3; outputs++)
                    for (int first = 0; first < 2; first++)
                    {
                        // Coefficients offset .. offset + len - 1 only.
                        const uint64_t offset = n > 5 ? 5 : 0, len = n - offset;
                        uint16_t *o[3] = {rows_out[0], rows_out[1], rows_out[2]};
                        const uint64_t *entries[3] = {s[0], s[1], s[2]};
                        for (unsigned r = 0; r < 3; r++)
                            for (uint64_t i = 0; i <= MAX_N; i++)
                                rows_out[r][i] = (uint16_t)(q - 1);
                        mod_eltwise_linear_combination_group_w16(o, px, offset, entries, terms,
                                                                 count, outputs, len, first, mod);
                        for (uint64_t r = 0; r < 3; r++)
                            for (uint64_t i = 0; i <= MAX_N; i++)
                            {
                                uint64_t sum = q - 1;
                                if (r < outputs && i >= offset && i < n)
                                {
                                    sum = first ? 0 : q - 1;
                                    for (uint64_t t = 0; t < count; t++)
                                        sum += s[r][t] * x[terms[t]][i];
                                    sum %= q;
                                }
                                TEST_ASSERT_EQUAL_UINT16(sum, rows_out[r][i]);
                            }
                    }
            }
        mod_free(mod);
    }
}

/* Words of every size, plain, signed and centered, into 16-bit residues, and
   16-bit residues into wider rows. */
void test_reduction_between_words(void)
{
    static const uint64_t SOURCES[] = {3, 257, 7681, 16381, 1073741789, 1152921504606830593ULL};
    static const uint64_t WIDER[] = {16411, 1073741789, 1152921504606830593ULL};
    uint64_t w64[MAX_N], wide[MAX_N];
    uint32_t w32[MAX_N], mid[MAX_N];
    uint16_t w16[MAX_N];
    for (unsigned p = 0; p < N_PRIMES; p++)
        for (unsigned l = 0; l < N_LENGTHS; l++)
        {
            const uint64_t q = PRIMES[p], n = LENGTHS[l];
            Modulus mod = mod_new(q);
#define EXPECT(CALL, VALUE)                                                                        \
    do                                                                                             \
    {                                                                                              \
        begin(n);                                                                                  \
        CALL;                                                                                      \
        for (uint64_t i = 0; i < n; i++)                                                           \
            want[i] = (uint16_t)(VALUE);                                                           \
        check(#CALL);                                                                              \
    } while (0)
            for (uint64_t i = 0; i < n; i++)
            {
                w64[i] = i % 3 == 0 ? UINT64_MAX - i : i % 3 == 1 ? (1ULL << 63) + i : next_word();
                w32[i] = (uint32_t)w64[i];
                w16[i] = (uint16_t)w64[i];
            }
            EXPECT(mod_eltwise_reduce_w16(out, w16, n, mod), w16[i] % q);
            EXPECT(mod_eltwise_reduce_w16_from_u32(out, w32, n, mod), w32[i] % q);
            EXPECT(mod_eltwise_reduce_signed_w16(out, (const int64_t *)w64, n, mod),
                   (((__int128)(int64_t)w64[i]) % (__int128)q + (__int128)q) % (__int128)q);
            for (unsigned s = 0; s < sizeof(SOURCES) / sizeof(*SOURCES); s++)
            {
                const uint64_t q_in = SOURCES[s];
                for (uint64_t i = 0; i < n; i++)
                {
                    w64[i] = i == 0   ? q_in - 1
                             : i == 1 ? q_in / 2
                             : i == 2 ? q_in / 2 + 1
                                      : next_word() % q_in;
                    w32[i] = (uint32_t)w64[i];
                    w16[i] = (uint16_t)w64[i];
                }
#define CENTERED(q)                                                                                \
    ((((__int128)w64[i] - (w64[i] > q_in / 2 ? (__int128)q_in : 0)) % (__int128)(q) +              \
      (__int128)(q)) %                                                                             \
     (__int128)(q))
                EXPECT(mod_eltwise_reduce_centered_w16_from_u64(out, w64, q_in, n, mod),
                       CENTERED(q));
                if (q_in < (1ULL << 30))
                    EXPECT(mod_eltwise_reduce_centered_w16_from_u32(out, w32, q_in, n, mod),
                           CENTERED(q));
                if (q_in >= (1ULL << 14))
                    continue;
                EXPECT(mod_eltwise_reduce_centered_w16(out, w16, q_in, n, mod), CENTERED(q));
                for (unsigned o = 0; o < sizeof(WIDER) / sizeof(*WIDER); o++)
                {
                    Modulus to = mod_new(WIDER[o]);
                    mod_eltwise_reduce_centered_from_u16(wide, w16, q_in, n, to);
                    if (WIDER[o] < (1ULL << 30))
                        mod_eltwise_reduce_centered_w32_from_u16(mid, w16, q_in, n, to);
                    for (uint64_t i = 0; i < n; i++)
                    {
                        TEST_ASSERT_EQUAL_UINT64((uint64_t)CENTERED(WIDER[o]), wide[i]);
                        if (WIDER[o] < (1ULL << 30))
                            TEST_ASSERT_EQUAL_UINT64(wide[i], mid[i]);
                    }
                    mod_free(to);
                }
#undef CENTERED
            }
#undef EXPECT
            mod_free(mod);
        }
}

void test_reduction_of_64_bit_words(void)
{
    uint64_t words[MAX_N];
    for (unsigned p = 0; p < N_PRIMES; p++)
        for (unsigned l = 0; l < N_LENGTHS; l++)
        {
            const uint64_t q = PRIMES[p], n = LENGTHS[l];
            Modulus mod = mod_new(q);
            for (uint64_t i = 0; i < n; i++)
                words[i] = i % 4 == 0   ? UINT64_MAX - i
                           : i % 4 == 1 ? UINT64_MAX - ((next_word() & 0xFFFFF) << 12)
                           : i % 4 == 2 ? next_word()
                                        : (UINT64_MAX / q) * q - 1 + i % 3;
            begin(n);
            mod_eltwise_reduce_w16_from_u64(out, words, n, mod);
            for (uint64_t i = 0; i < n; i++)
                want[i] = (uint16_t)(words[i] % q);
            check("reduce");
            mod_free(mod);
        }
}

void test_moves(void)
{
    uint64_t wide[MAX_N];
    uint16_t lo[MAX_N], hi[MAX_N], joined[2 * MAX_N];
    for (unsigned l = 0; l < N_LENGTHS; l++)
    {
        const uint64_t n = LENGTHS[l];
        for (uint64_t i = 0; i < n; i++)
        {
            a[i] = (uint16_t)next_word();
            b[i] = (uint16_t)next_word();
        }
        begin(2 * n);
        vec_interleave_u16(out, a, b, n);
        for (uint64_t i = 0; i < n; i++)
        {
            want[2 * i] = a[i];
            want[2 * i + 1] = b[i];
        }
        check("interleave");
        memcpy(joined, out, 2 * n * sizeof(uint16_t));
        vec_split_pairs_u16(lo, hi, joined, n);
        if (n == 0)
            continue;
        TEST_ASSERT_EQUAL_MEMORY(a, lo, n * sizeof(uint16_t));
        TEST_ASSERT_EQUAL_MEMORY(b, hi, n * sizeof(uint16_t));
        vec_widen_u64_from_u16(wide, a, n);
        begin(n);
        vec_narrow_u16_from_u64(out, wide, n);
        memcpy(want, a, n * sizeof(uint16_t));
        check("widen and narrow");
    }
}

/* One prime, one length: both transforms on the same coefficients, in place and
   not, and back. */
static void check_transform(uint64_t q, uint64_t n)
{
    Modulus mod = mod_new(q);
    NTT_Plan plan = ntt_new_plan(n, mod);
    TEST_ASSERT_NOT_NULL(plan);
    uint64_t *x = safe_aligned_malloc(n * sizeof(uint64_t));
    uint16_t *in = malloc(n * sizeof(uint16_t)), *got = malloc(n * sizeof(uint16_t));
    uint16_t *place = malloc(n * sizeof(uint16_t)), *expected = malloc(n * sizeof(uint16_t));
    for (int kind = 0; kind < 3; kind++)
    {
        for (uint64_t i = 0; i < n; i++)
            in[i] = (uint16_t)(kind == 0   ? q - 1
                               : kind == 1 ? (i % 2 ? q - 1 : 0)
                                           : next_word() % q);
        for (uint64_t i = 0; i < n; i++)
            x[i] = place[i] = in[i];
        ntt_forward(x, x, plan);
        for (uint64_t i = 0; i < n; i++)
            expected[i] = (uint16_t)x[i];
        ntt_forward_w16(got, in, plan);
        TEST_ASSERT_EQUAL_UINT16_ARRAY(expected, got, n);
        ntt_forward_w16(place, place, plan);
        TEST_ASSERT_EQUAL_UINT16_ARRAY(expected, place, n);
        ntt_reverse_w16(got, place, plan);
        TEST_ASSERT_EQUAL_UINT16_ARRAY(in, got, n);
        ntt_reverse_w16(place, place, plan);
        TEST_ASSERT_EQUAL_UINT16_ARRAY(in, place, n);
    }
    free(x);
    free(in);
    free(got);
    free(place);
    free(expected);
    ntt_free_plan(plan);
    mod_free(mod);
}

void test_transform_agrees_with_the_64_bit_one(void)
{
    /* Every length each of these supports; 12289 reaches 2048 points. */
    const uint64_t primes[] = {17, 257, 3329, 7681, 12289, 13313, 15361};
    for (unsigned p = 0; p < sizeof(primes) / sizeof(*primes); p++)
        for (uint64_t n = 1; (primes[p] - 1) % (2 * n) == 0; n *= 2)
            check_transform(primes[p], n);
}

int main(void)
{
    UNITY_BEGIN();
    RUN_TEST(test_elementwise_against_the_remainder_operator);
    RUN_TEST(test_products_for_every_prime);
    RUN_TEST(test_sums_of_products);
    RUN_TEST(test_reduction_between_words);
    RUN_TEST(test_reduction_of_64_bit_words);
    RUN_TEST(test_moves);
    RUN_TEST(test_transform_agrees_with_the_64_bit_one);
    return UNITY_END();
}
