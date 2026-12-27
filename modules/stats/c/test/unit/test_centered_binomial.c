// SPDX-FileCopyrightText: 2026 The vfhe authors
/* SPDX-License-Identifier: Apache-2.0 */
/**
 * @file test_centered_binomial.c
 * @brief The centered binomial sampler: the bits it is defined on, the
 * bytes it reads, and the sequence a seed gives.
 */
#include <crypto.h>
#include <stats.h>
#include <stdlib.h>
#include <string.h>

#include "unity.h"

void setUp(void) {}
void tearDown(void) {}

static const uint8_t SEED[] = "a seed for the centered binomial tests";

/* Bit t of a byte string. */
static int bit_at(const uint8_t *bytes, uint64_t t) { return (bytes[t / 8] >> (t % 8)) & 1; }

/* The definition, one bit at a time. */
static int64_t reference_sample(const uint8_t *bytes, uint64_t i, uint64_t eta)
{
    int64_t value = 0;
    for (uint64_t j = 0; j < eta; j++)
        value += bit_at(bytes, 2 * eta * i + j) - bit_at(bytes, 2 * eta * i + eta + j);
    return value;
}

/* Every eta, at counts around the lengths where the last samples are read
 * from a copy. The byte buffer is exactly as long as the sampler may read,
 * so the address sanitizer sees a read past it. */
void test_samples_are_the_definition_on_exactly_the_bytes_counted(void)
{
    const uint64_t counts[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 33, 63, 64, 65, 100, 1000};
    for (uint64_t eta = 1; eta <= 32; eta++)
    {
        for (unsigned c = 0; c < sizeof(counts) / sizeof(counts[0]); c++)
        {
            const uint64_t count = counts[c];
            const uint64_t length = centered_binomial_byte_count(count, eta);
            TEST_ASSERT_EQUAL_UINT64((2 * eta * count + 7) / 8, length);
            uint8_t *bytes = (uint8_t *)malloc(length);
            int64_t *out = (int64_t *)malloc(count * sizeof(int64_t));
            prng_seeded_bytes(bytes, length, eta * 1000 + count, "test bytes", SEED, sizeof SEED);
            centered_binomial_from_bytes(out, count, eta, bytes);
            for (uint64_t i = 0; i < count; i++)
                TEST_ASSERT_EQUAL_INT64(reference_sample(bytes, i, eta), out[i]);
            free(out);
            free(bytes);
        }
    }
}

void test_extreme_bytes_give_the_ends_of_the_support(void)
{
    /* eta = 4: a byte is one sample, low nibble minus high nibble. */
    const uint8_t bytes[] = {0x0F, 0xF0, 0x00, 0xFF, 0x01, 0x80};
    const int64_t expected[] = {4, -4, 0, 0, 1, -1};
    int64_t out[6];
    centered_binomial_from_bytes(out, 6, 4, bytes);
    TEST_ASSERT_EQUAL_INT64_ARRAY(expected, out, 6);
}

/* The exact law of eta = 2: probabilities 1, 4, 6, 4, 1 over 16. Each class
 * within five standard deviations of its expected count. */
void test_seeded_samples_follow_the_law(void)
{
    enum
    {
        DRAWS = 1 << 20
    };
    int64_t *out = (int64_t *)malloc(DRAWS * sizeof(int64_t));
    centered_binomial_from_seed(out, DRAWS, 0, 2, SEED, sizeof SEED);
    uint64_t seen[5] = {0};
    for (uint64_t i = 0; i < DRAWS; i++)
    {
        TEST_ASSERT_TRUE(out[i] >= -2 && out[i] <= 2);
        seen[out[i] + 2]++;
    }
    const double weight[5] = {1, 4, 6, 4, 1};
    for (int k = 0; k < 5; k++)
    {
        const double p = weight[k] / 16.0, mean = DRAWS * p;
        const double deviation = 5.0 * __builtin_sqrt(DRAWS * p * (1.0 - p));
        TEST_ASSERT_TRUE((double)seen[k] > mean - deviation && (double)seen[k] < mean + deviation);
    }
    free(out);
}

/* A window is the same samples as the whole sequence gives there, across
 * the reads the sampler makes (512 samples each). */
void test_a_seeded_window_is_part_of_the_sequence(void)
{
    enum
    {
        TOTAL = 3000
    };
    const uint64_t etas[] = {1, 3, 21, 32};
    int64_t whole[TOTAL], window[TOTAL];
    for (unsigned e = 0; e < sizeof(etas) / sizeof(etas[0]); e++)
    {
        centered_binomial_from_seed(whole, TOTAL, 0, etas[e], SEED, sizeof SEED);
        const uint64_t starts[] = {4, 508, 512, 516, 1024, 2996};
        for (unsigned s = 0; s < sizeof(starts) / sizeof(starts[0]); s++)
        {
            const uint64_t count = TOTAL - starts[s] < 700 ? TOTAL - starts[s] : 700;
            centered_binomial_from_seed(window, count, starts[s], etas[e], SEED, sizeof SEED);
            TEST_ASSERT_EQUAL_INT64_ARRAY(whole + starts[s], window, count);
        }
    }
}

void test_seeds_and_parameters_give_different_sequences(void)
{
    enum
    {
        COUNT = 256
    };
    const uint8_t other[] = "another seed";
    int64_t a[COUNT], b[COUNT], c[COUNT];
    centered_binomial_from_seed(a, COUNT, 0, 8, SEED, sizeof SEED);
    centered_binomial_from_seed(b, COUNT, 0, 8, other, sizeof other);
    centered_binomial_from_seed(c, COUNT, 0, 8, SEED, sizeof SEED);
    TEST_ASSERT_EQUAL_INT64_ARRAY(a, c, COUNT);
    TEST_ASSERT_TRUE(memcmp(a, b, sizeof a) != 0);
}

void test_entropy_samples_are_in_the_support_and_not_constant(void)
{
    enum
    {
        COUNT = 5000
    };
    int64_t out[COUNT];
    for (uint64_t eta = 1; eta <= 32; eta += 31)
    {
        centered_binomial_from_entropy(out, COUNT, eta);
        int64_t sum = 0, squares = 0;
        for (uint64_t i = 0; i < COUNT; i++)
        {
            TEST_ASSERT_TRUE(out[i] >= -(int64_t)eta && out[i] <= (int64_t)eta);
            sum += out[i], squares += out[i] * out[i];
        }
        /* variance eta / 2: the mean within five standard errors, the
         * second moment within 15%. */
        const double variance = (double)eta / 2.0;
        TEST_ASSERT_TRUE((double)(sum * sum) < 25.0 * variance * COUNT);
        TEST_ASSERT_TRUE((double)squares > 0.85 * variance * COUNT);
        TEST_ASSERT_TRUE((double)squares < 1.15 * variance * COUNT);
    }
}

int main(void)
{
    UNITY_BEGIN();
    RUN_TEST(test_samples_are_the_definition_on_exactly_the_bytes_counted);
    RUN_TEST(test_extreme_bytes_give_the_ends_of_the_support);
    RUN_TEST(test_seeded_samples_follow_the_law);
    RUN_TEST(test_a_seeded_window_is_part_of_the_sequence);
    RUN_TEST(test_seeds_and_parameters_give_different_sequences);
    RUN_TEST(test_entropy_samples_are_in_the_support_and_not_constant);
    return UNITY_END();
}
