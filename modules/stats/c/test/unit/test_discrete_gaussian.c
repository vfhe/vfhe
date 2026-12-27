// SPDX-FileCopyrightText: 2026 The vfhe authors
/* SPDX-License-Identifier: Apache-2.0 */
/**
 * @file test_discrete_gaussian.c
 * @brief The table sampler of the discrete Gaussian against its
 * definition, and a distribution drawn through IntegerDistribution.
 */
#include <crypto.h>
#include <stats.h>
#include <stdlib.h>
#include <string.h>

#include "unity.h"

void setUp(void) {}
void tearDown(void) {}

static const uint8_t SEED[] = "a seed for the discrete Gaussian tests";

/* A table of the shape the sampler reads: decreasing pairs (high 63 bits,
 * low 64), some differing in the low word only. Not a Gaussian's: the
 * sampler's definition does not depend on the values. */
#define LENGTH 9
static const uint64_t TABLE[2 * LENGTH] = {
    0x5000000000000000ULL, 0x0000000000000001ULL, 0x5000000000000000ULL, 0x0000000000000000ULL,
    0x2000000000000000ULL, 0xFFFFFFFFFFFFFFFFULL, 0x2000000000000000ULL, 0x8000000000000000ULL,
    0x0100000000000000ULL, 0x0123456789ABCDEFULL, 0x0000000000010000ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0xFFFFFFFFFFFFFFFFULL, 0x0000000000000000ULL, 0x0000000000000002ULL,
    0x0000000000000000ULL, 0x0000000000000001ULL,
};

static uint64_t word_at(const uint8_t *bytes)
{
    uint64_t w = 0;
    for (int i = 7; i >= 0; i--)
        w = (w << 8) | bytes[i];
    return w;
}

/* The definition, one comparison of two words at a time. */
static int64_t reference_sample(const uint8_t *bytes)
{
    const uint64_t first = word_at(bytes), low = word_at(bytes + 8);
    const uint64_t high = first >> 1;
    int64_t magnitude = 0;
    for (int k = 0; k < LENGTH; k++)
        magnitude += high < TABLE[2 * k] || (high == TABLE[2 * k] && low < TABLE[2 * k + 1]);
    return first & 1 ? -magnitude : magnitude;
}

/* Counts on both sides of the eight samples a vector pass takes, on a
 * buffer of exactly the bytes counted. */
void test_samples_are_the_definition_on_exactly_the_bytes_counted(void)
{
    const uint64_t counts[] = {1, 2, 7, 8, 9, 15, 16, 17, 100, 1027};
    for (unsigned c = 0; c < sizeof(counts) / sizeof(counts[0]); c++)
    {
        const uint64_t count = counts[c], length = discrete_gaussian_byte_count(count);
        TEST_ASSERT_EQUAL_UINT64(16 * count, length);
        uint8_t *bytes = (uint8_t *)malloc(length);
        int64_t *out = (int64_t *)malloc(count * sizeof(int64_t));
        prng_seeded_bytes(bytes, length, 1000 * count, "test bytes", SEED, sizeof SEED);
        discrete_gaussian_from_bytes(out, count, TABLE, LENGTH, bytes);
        for (uint64_t i = 0; i < count; i++)
            TEST_ASSERT_EQUAL_INT64(reference_sample(bytes + 16 * i), out[i]);
        free(out);
        free(bytes);
    }
}

/* A uniform value equal to an entry is not below it; the sign bit is the
 * lowest bit of the first word. */
void test_values_at_the_table_entries(void)
{
    uint8_t bytes[16 * 16] = {0};
    /* Samples 0..7: uniform = entry k exactly, positive; 8..15: all ones. */
    for (int k = 0; k < 8; k++)
    {
        const uint64_t first = TABLE[2 * k] << 1, low = TABLE[2 * k + 1];
        memcpy(bytes + 16 * k, &first, 8);
        memcpy(bytes + 16 * k + 8, &low, 8);
    }
    memset(bytes + 16 * 8, 0xFF, 16 * 8);
    int64_t out[16];
    discrete_gaussian_from_bytes(out, 16, TABLE, LENGTH, bytes);
    for (int k = 0; k < 8; k++)
        TEST_ASSERT_EQUAL_INT64(reference_sample(bytes + 16 * k), out[k]);
    TEST_ASSERT_EQUAL_INT64(1, out[1]); /* below entry 0 only */
    TEST_ASSERT_EQUAL_INT64(0, out[0]);
    for (int k = 8; k < 16; k++)
        TEST_ASSERT_EQUAL_INT64(0, out[k]); /* above every entry, sign set: -0 */
}

void test_a_seeded_window_is_part_of_the_sequence(void)
{
    enum
    {
        TOTAL = 1500
    };
    int64_t whole[TOTAL], window[TOTAL];
    discrete_gaussian_from_seed(whole, TOTAL, 0, TABLE, LENGTH, SEED, sizeof SEED);
    const uint64_t starts[] = {1, 255, 256, 257, 1000};
    for (unsigned s = 0; s < sizeof(starts) / sizeof(starts[0]); s++)
    {
        const uint64_t count = TOTAL - starts[s] < 400 ? TOTAL - starts[s] : 400;
        discrete_gaussian_from_seed(window, count, starts[s], TABLE, LENGTH, SEED, sizeof SEED);
        TEST_ASSERT_EQUAL_INT64_ARRAY(whole + starts[s], window, count);
    }
    const uint8_t other[] = "another seed";
    discrete_gaussian_from_seed(window, TOTAL, 0, TABLE, LENGTH, other, sizeof other);
    TEST_ASSERT_TRUE(memcmp(whole, window, sizeof whole) != 0);
}

/* A distribution samples as its kind's sampler does, from a copy that
 * owns its table. */
void test_a_distribution_draws_through_its_sampler(void)
{
    enum
    {
        COUNT = 600
    };
    int64_t direct[COUNT], through[COUNT];
    uint64_t *table = (uint64_t *)malloc(sizeof TABLE);
    memcpy(table, TABLE, sizeof TABLE);
    IntegerDistribution original = {.kind = INTEGER_DISTRIBUTION_DISCRETE_GAUSSIAN,
                                    .sigma = 1.5,
                                    .table = table,
                                    .table_length = LENGTH};
    IntegerDistribution copy;
    integer_distribution_copy(&copy, &original);
    memset(table, 0, sizeof TABLE); /* the copy does not read the original's */
    free(table);
    TEST_ASSERT_TRUE(copy.table != table && copy.table_length == LENGTH && copy.sigma == 1.5);

    discrete_gaussian_from_seed(direct, COUNT, 0, TABLE, LENGTH, SEED, sizeof SEED);
    integer_distribution_sample_from_seed(through, COUNT, &copy, SEED, sizeof SEED);
    TEST_ASSERT_EQUAL_INT64_ARRAY(direct, through, COUNT);
    integer_distribution_sample_from_entropy(through, COUNT, &copy);
    for (int i = 0; i < COUNT; i++)
        TEST_ASSERT_TRUE(through[i] >= -LENGTH && through[i] <= LENGTH);
    integer_distribution_clear(&copy);
    TEST_ASSERT_TRUE(copy.kind == INTEGER_DISTRIBUTION_NONE && copy.table == NULL);

    const IntegerDistribution binomial = {.kind = INTEGER_DISTRIBUTION_CENTERED_BINOMIAL, .eta = 5};
    centered_binomial_from_seed(direct, COUNT, 0, 5, SEED, sizeof SEED);
    integer_distribution_sample_from_seed(through, COUNT, &binomial, SEED, sizeof SEED);
    TEST_ASSERT_EQUAL_INT64_ARRAY(direct, through, COUNT);

    const IntegerDistribution rounded = {.kind = INTEGER_DISTRIBUTION_ROUNDED_GAUSSIAN,
                                         .sigma = 3.2};
    prng_normal_seeded(direct, COUNT, 3.2, SEED, sizeof SEED);
    integer_distribution_sample_from_seed(through, COUNT, &rounded, SEED, sizeof SEED);
    TEST_ASSERT_EQUAL_INT64_ARRAY(direct, through, COUNT);
}

int main(void)
{
    UNITY_BEGIN();
    RUN_TEST(test_samples_are_the_definition_on_exactly_the_bytes_counted);
    RUN_TEST(test_values_at_the_table_entries);
    RUN_TEST(test_a_seeded_window_is_part_of_the_sequence);
    RUN_TEST(test_a_distribution_draws_through_its_sampler);
    return UNITY_END();
}
