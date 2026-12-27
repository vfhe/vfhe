// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
// Python-facing ABI of the samplers (stats/c/include/stats.h).

uint64_t centered_binomial_byte_count(uint64_t count, uint64_t eta);
void centered_binomial_from_bytes(int64_t *out, uint64_t count, uint64_t eta, const uint8_t *bytes);
void centered_binomial_from_entropy(int64_t *out, uint64_t count, uint64_t eta);
void centered_binomial_from_seed(int64_t *out, uint64_t count, uint64_t start, uint64_t eta,
                                 const uint8_t *seed, uint64_t seed_len);
uint64_t discrete_gaussian_byte_count(uint64_t count);
void discrete_gaussian_from_bytes(int64_t *out, uint64_t count, const uint64_t *table,
                                  uint64_t table_length, const uint8_t *bytes);
void discrete_gaussian_from_entropy(int64_t *out, uint64_t count, const uint64_t *table,
                                    uint64_t table_length);
void discrete_gaussian_from_seed(int64_t *out, uint64_t count, uint64_t start,
                                 const uint64_t *table, uint64_t table_length, const uint8_t *seed,
                                 uint64_t seed_len);
typedef struct
{
    uint64_t scale_bits;
    uint64_t base;
    uint64_t inverse_twice_variance[3];
    uint64_t inverse_twice_variance_excess[3];
} DiscreteGaussianRejection;
uint64_t discrete_gaussian_rejection_sample_words(uint64_t scale_bits);
uint64_t discrete_gaussian_rejection_block_bytes(uint64_t scale_bits);
uint64_t discrete_gaussian_rejection_from_block(uint64_t *out,
                                                const DiscreteGaussianRejection *parameters,
                                                const uint8_t *block);
void discrete_gaussian_rejection_from_entropy(uint64_t *out, uint64_t count,
                                              const DiscreteGaussianRejection *parameters);
void discrete_gaussian_rejection_from_seed(uint64_t *out, uint64_t count,
                                           const DiscreteGaussianRejection *parameters,
                                           const uint8_t *seed, uint64_t seed_len);
uint64_t discrete_gaussian_rejection_base_length(uint64_t base);
void discrete_gaussian_rejection_base_entry(uint64_t limbs[3], uint64_t base, uint64_t index);
typedef enum
{
    INTEGER_DISTRIBUTION_NONE = 0,
    INTEGER_DISTRIBUTION_ROUNDED_GAUSSIAN,
    INTEGER_DISTRIBUTION_DISCRETE_GAUSSIAN,
    INTEGER_DISTRIBUTION_CENTERED_BINOMIAL,
    INTEGER_DISTRIBUTION_DISCRETE_GAUSSIAN_BY_REJECTION,
    INTEGER_DISTRIBUTION_UNIFORM_TERNARY,
} IntegerDistributionKind;
typedef struct
{
    IntegerDistributionKind kind;
    double sigma;
    uint64_t eta;
    uint64_t *table;
    uint64_t table_length;
    DiscreteGaussianRejection rejection;
} IntegerDistribution;
void integer_distribution_sample_from_entropy(int64_t *out, uint64_t count,
                                              const IntegerDistribution *distribution);
void integer_distribution_sample_from_seed(int64_t *out, uint64_t count,
                                           const IntegerDistribution *distribution,
                                           const uint8_t *seed, uint64_t seed_len);
