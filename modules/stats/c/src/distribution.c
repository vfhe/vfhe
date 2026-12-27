// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
#include "stats.h"

#include <assert.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <alloc.h>
#include <crypto.h>

// The context a seed is expanded under for uniform ternary samples
// (prng_sample_below). It identifies this way of turning a seed into
// samples.
static const char TERNARY_SEED_CONTEXT[] = "vfhe 2026-12-26 uniform ternary from a public seed";

void integer_distribution_copy(IntegerDistribution *out, const IntegerDistribution *in)
{
    *out = *in;
    if (in->table != NULL)
    {
        const size_t bytes = 2 * in->table_length * sizeof(uint64_t);
        out->table = (uint64_t *)safe_malloc(bytes);
        memcpy(out->table, in->table, bytes);
    }
}

void integer_distribution_clear(IntegerDistribution *distribution)
{
    free(distribution->table);
    memset(distribution, 0, sizeof(*distribution));
}

void integer_distribution_sample_from_entropy(int64_t *out, uint64_t count,
                                              const IntegerDistribution *distribution)
{
    switch (distribution->kind)
    {
    case INTEGER_DISTRIBUTION_ROUNDED_GAUSSIAN:
        for (uint64_t i = 0; i < count; i++)
            out[i] = (int64_t)round(generate_normal_random(distribution->sigma));
        return;
    case INTEGER_DISTRIBUTION_DISCRETE_GAUSSIAN:
        discrete_gaussian_from_entropy(out, count, distribution->table, distribution->table_length);
        return;
    case INTEGER_DISTRIBUTION_CENTERED_BINOMIAL:
        centered_binomial_from_entropy(out, count, distribution->eta);
        return;
    case INTEGER_DISTRIBUTION_DISCRETE_GAUSSIAN_BY_REJECTION:
        assert(discrete_gaussian_rejection_sample_words(distribution->rejection.scale_bits) == 1);
        discrete_gaussian_rejection_from_entropy((uint64_t *)out, count, &distribution->rejection);
        return;
    case INTEGER_DISTRIBUTION_UNIFORM_TERNARY:
        generate_uniform_below((uint64_t *)out, count, 3);
        for (uint64_t i = 0; i < count; i++)
            out[i] -= 1;
        return;
    default:
        assert(0 && "sampling needs a distribution");
    }
}

void integer_distribution_sample_from_seed(int64_t *out, uint64_t count,
                                           const IntegerDistribution *distribution,
                                           const uint8_t *seed, uint64_t seed_len)
{
    switch (distribution->kind)
    {
    case INTEGER_DISTRIBUTION_ROUNDED_GAUSSIAN:
        prng_normal_seeded(out, count, distribution->sigma, seed, seed_len);
        return;
    case INTEGER_DISTRIBUTION_DISCRETE_GAUSSIAN:
        discrete_gaussian_from_seed(out, count, 0, distribution->table, distribution->table_length,
                                    seed, seed_len);
        return;
    case INTEGER_DISTRIBUTION_CENTERED_BINOMIAL:
        centered_binomial_from_seed(out, count, 0, distribution->eta, seed, seed_len);
        return;
    case INTEGER_DISTRIBUTION_DISCRETE_GAUSSIAN_BY_REJECTION:
        assert(discrete_gaussian_rejection_sample_words(distribution->rejection.scale_bits) == 1);
        discrete_gaussian_rejection_from_seed((uint64_t *)out, count, &distribution->rejection,
                                              seed, seed_len);
        return;
    case INTEGER_DISTRIBUTION_UNIFORM_TERNARY:
        prng_sample_below((uint64_t *)out, count, 3, TERNARY_SEED_CONTEXT, seed, seed_len);
        for (uint64_t i = 0; i < count; i++)
            out[i] -= 1;
        return;
    default:
        assert(0 && "sampling needs a distribution");
    }
}
