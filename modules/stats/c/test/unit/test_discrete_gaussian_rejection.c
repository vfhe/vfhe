// SPDX-FileCopyrightText: 2026 The vfhe authors
/* SPDX-License-Identifier: Apache-2.0 */
/**
 * @file test_discrete_gaussian_rejection.c
 * @brief The rejection sampler of the discrete Gaussian: the sizes it
 * states, the words of its samples, and the sequence a seed gives.
 */
#include <crypto.h>
#include <stats.h>
#include <stdlib.h>
#include <string.h>

#include "unity.h"

void setUp(void) {}
void tearDown(void) {}

static const uint8_t SEED[] = "a seed for the rejection sampler tests";

/* sigma = 2 * 2^scale_bits: 1 / (2 sigma0^2) = 1/8 = 2^153 / 2^156, and
 * nothing above 1/8. */
static DiscreteGaussianRejection twice_a_power_of_two(uint64_t scale_bits)
{
    const DiscreteGaussianRejection parameters = {scale_bits, 0, {0, 0, 1ULL << 49}, {0, 0, 0}};
    return parameters;
}

void test_sizes(void)
{
    TEST_ASSERT_EQUAL_UINT64(1, discrete_gaussian_rejection_sample_words(0));
    TEST_ASSERT_EQUAL_UINT64(1, discrete_gaussian_rejection_sample_words(57));
    TEST_ASSERT_EQUAL_UINT64(2, discrete_gaussian_rejection_sample_words(58));
    TEST_ASSERT_EQUAL_UINT64(2, discrete_gaussian_rejection_sample_words(121));
    TEST_ASSERT_EQUAL_UINT64(3, discrete_gaussian_rejection_sample_words(122));
    /* Six words a candidate, and one more for each 64 bits of u. */
    TEST_ASSERT_EQUAL_UINT64(64 * 6, discrete_gaussian_rejection_block_bytes(0));
    TEST_ASSERT_EQUAL_UINT64(64 * 7, discrete_gaussian_rejection_block_bytes(1));
    TEST_ASSERT_EQUAL_UINT64(64 * 7, discrete_gaussian_rejection_block_bytes(64));
    TEST_ASSERT_EQUAL_UINT64(64 * 8, discrete_gaussian_rejection_block_bytes(65));
    TEST_ASSERT_EQUAL_UINT64(29, discrete_gaussian_rejection_base_length(0));
    TEST_ASSERT_EQUAL_UINT64(41, discrete_gaussian_rejection_base_length(1));
}

/* A block gives at most eight samples and reads exactly its bytes: the
 * block is allocated at that size, so the address sanitizer sees a read
 * past it. Over many blocks, between a half and all of the candidates of
 * sigma0 = 2 are accepted (83% on average). */
void test_a_block_gives_its_accepted_candidates(void)
{
    const uint64_t scales[] = {0, 1, 49, 57, 58, 64, 65, 130, 200};
    for (unsigned s = 0; s < sizeof(scales) / sizeof(scales[0]); s++)
    {
        const DiscreteGaussianRejection parameters = twice_a_power_of_two(scales[s]);
        const uint64_t bytes = discrete_gaussian_rejection_block_bytes(scales[s]);
        const uint64_t words = discrete_gaussian_rejection_sample_words(scales[s]);
        uint8_t *block = (uint8_t *)malloc(bytes);
        uint64_t *out = (uint64_t *)malloc(8 * words * sizeof(uint64_t));
        uint64_t total = 0;
        for (uint64_t b = 0; b < 200; b++)
        {
            prng_seeded_bytes(block, bytes, b * bytes, "test blocks", SEED, sizeof SEED);
            const uint64_t got = discrete_gaussian_rejection_from_block(out, &parameters, block);
            TEST_ASSERT_TRUE(got <= 8);
            total += got;
            for (uint64_t i = 0; i < got; i++)
            {
                /* |sample| < 31 * 2^scale: the bits from scale + 5 up are
                 * the sign, in every word. */
                const uint64_t *sample = out + i * words;
                const uint64_t sign = sample[words - 1] >> 63 ? ~0ULL : 0;
                for (uint64_t bit = scales[s] + 5; bit < 64 * words; bit++)
                    TEST_ASSERT_EQUAL_UINT64(sign & 1, (sample[bit / 64] >> (bit % 64)) & 1);
            }
        }
        TEST_ASSERT_TRUE(total > 800 && total <= 1600);
        free(out);
        free(block);
    }
}

/* The first samples of a longer draw are the shorter draw, across the
 * reads the sampler makes, and a seed gives one sequence. */
void test_a_seed_defines_one_sequence(void)
{
    enum
    {
        TOTAL = 40000
    };
    const DiscreteGaussianRejection parameters = twice_a_power_of_two(49);
    uint64_t *whole = (uint64_t *)malloc(TOTAL * sizeof(uint64_t));
    uint64_t *part = (uint64_t *)malloc(TOTAL * sizeof(uint64_t));
    discrete_gaussian_rejection_from_seed(whole, TOTAL, &parameters, SEED, sizeof SEED);
    const uint64_t counts[] = {1, 7, 8, 9, 1000, 39999};
    for (unsigned c = 0; c < sizeof(counts) / sizeof(counts[0]); c++)
    {
        discrete_gaussian_rejection_from_seed(part, counts[c], &parameters, SEED, sizeof SEED);
        TEST_ASSERT_EQUAL_UINT64_ARRAY(whole, part, counts[c]);
    }
    const uint8_t other[] = "another seed";
    discrete_gaussian_rejection_from_seed(part, 64, &parameters, other, sizeof other);
    TEST_ASSERT_TRUE(memcmp(whole, part, 64 * sizeof(uint64_t)) != 0);
    free(part);
    free(whole);
}

/* Fresh samples of sigma = 2^50 lie within the bound and have the right
 * second moment (within 5% over 20000 samples), and a distribution of this
 * kind draws them through IntegerDistribution. */
void test_entropy_samples_and_the_distribution_kind(void)
{
    enum
    {
        COUNT = 20000
    };
    const DiscreteGaussianRejection parameters = twice_a_power_of_two(49);
    int64_t *out = (int64_t *)malloc(COUNT * sizeof(int64_t));
    discrete_gaussian_rejection_from_entropy((uint64_t *)out, COUNT, &parameters);
    double squares = 0;
    for (uint64_t i = 0; i < COUNT; i++)
    {
        const double scaled = (double)out[i] / 1125899906842624.0; /* over 2^50 */
        TEST_ASSERT_TRUE(scaled > -15.5 && scaled < 15.5);
        squares += scaled * scaled;
    }
    TEST_ASSERT_TRUE(squares / COUNT > 0.95 && squares / COUNT < 1.05);

    const IntegerDistribution distribution = {
        .kind = INTEGER_DISTRIBUTION_DISCRETE_GAUSSIAN_BY_REJECTION,
        .sigma = 1125899906842624.0,
        .rejection = parameters};
    int64_t direct[64], through[64];
    discrete_gaussian_rejection_from_seed((uint64_t *)direct, 64, &parameters, SEED, sizeof SEED);
    integer_distribution_sample_from_seed(through, 64, &distribution, SEED, sizeof SEED);
    TEST_ASSERT_EQUAL_INT64_ARRAY(direct, through, 64);
    integer_distribution_sample_from_entropy(through, 64, &distribution);
    free(out);
}

int main(void)
{
    UNITY_BEGIN();
    RUN_TEST(test_sizes);
    RUN_TEST(test_a_block_gives_its_accepted_candidates);
    RUN_TEST(test_a_seed_defines_one_sequence);
    RUN_TEST(test_entropy_samples_and_the_distribution_kind);
    return UNITY_END();
}
