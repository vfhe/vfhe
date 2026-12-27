// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
#ifndef VFHE_STATS_H
#define VFHE_STATS_H
#include <stdint.h>

#ifdef __cplusplus
extern "C"
{
#endif

    // --- Samplers --------------------------------------------------------
    //
    // A sampler turns uniform bytes into integers that follow a distribution.
    // Each sampler here comes as three functions:
    //
    // - `_from_bytes` computes the samples from bytes the caller gives. It
    //   draws nothing itself, and the same bytes give the same samples on
    //   every engine and platform.
    // - `_from_entropy` takes the bytes from the entropy stream
    //   (generate_random_bytes), for fresh samples.
    // - `_from_seed` takes them from the expansion of a seed
    //   (prng_seeded_bytes), for samples that can be computed again.
    //
    // All three run in time that does not depend on the bytes or on the
    // samples, so the samples may be secret. With `_from_seed` the seed is
    // then as secret as the samples.

    // --- Centered binomial (centered_binomial.c) -------------------------
    //
    // A centered binomial sample of parameter `eta` is the number of ones
    // among eta uniform bits, less the number of ones among eta other uniform
    // bits. It lies in [-eta, eta], has mean 0 and variance eta / 2, and
    // takes the value k with probability C(2 eta, eta + k) / 4^eta.
    // `eta` is from 1 to 32 in every function below.

    // Return the number of bytes centered_binomial_from_bytes reads for
    // `count` samples: 2 eta bits per sample, rounded up to whole bytes.
    uint64_t centered_binomial_byte_count(uint64_t count, uint64_t eta);

    // Compute `count` centered binomial samples from `bytes`, into
    // out[0..count).
    //
    // The bytes are read as a string of bits, bit t being bit (t mod 8) of
    // bytes[t / 8], lowest bit first. Sample i takes bits 2 eta i to
    // 2 eta (i + 1) - 1: it is the number of ones among the first eta of
    // them, less the number of ones among the last eta.
    //
    // For example, with eta = 2 the byte 0b01111011 gives two samples. The
    // first reads bits 0 to 3, which are 1, 1, 0, 1: 2 - 1 = 1. The second
    // reads bits 4 to 7, which are 1, 1, 1, 0: 2 - 1 = 1.
    //
    // For eta = 2 and 3 this is SamplePolyCBD of ML-KEM [FIPS 203,
    // Algorithm 8]. It reads centered_binomial_byte_count(count, eta) bytes
    // of `bytes` and none after them.
    void centered_binomial_from_bytes(int64_t *out, uint64_t count, uint64_t eta,
                                      const uint8_t *bytes);

    // Draw `count` fresh centered binomial samples into out[0..count):
    // centered_binomial_from_bytes on bytes of the entropy stream.
    void centered_binomial_from_entropy(int64_t *out, uint64_t count, uint64_t eta);

    // Compute samples start, start + 1, ..., start + count - 1 of the
    // sequence that `seed` defines, into out[0..count).
    //
    // The sequence is what centered_binomial_from_bytes computes from the
    // expansion of `seed` (`seed_len` bytes) by prng_seeded_bytes, under a
    // context of this sampler. Sample i depends only on i, `eta` and the
    // seed, so any part of the sequence can be computed alone, on any
    // thread, and is the same wherever it is computed.
    //
    // `start` must be a multiple of 4, where a sample starts on a whole
    // byte.
    void centered_binomial_from_seed(int64_t *out, uint64_t count, uint64_t start, uint64_t eta,
                                     const uint8_t *seed, uint64_t seed_len);

    // --- Discrete Gaussian by a table (discrete_gaussian.c) --------------
    //
    // The discrete Gaussian of parameter sigma gives the integer k a
    // probability proportional to exp(-k^2 / (2 sigma^2)).
    //
    // This sampler does not take sigma. It takes a table computed for it,
    // which says how likely each absolute value is:
    //
    // - Entry i of the table is T(i) = floor(2^127 Pr[|k| > i]), a number
    //   below 2^127.
    // - `table` holds `table_length` entries of two words each: the high 63
    //   bits of T(i) at table[2 i], and its low 64 bits at table[2 i + 1].
    // - The table stops before the first entry that would be 0.
    //
    // A sample is exactly distributed as the table says, which is the
    // Gaussian up to the rounding of the entries:
    // Pr[|k| = i] = (T(i - 1) - T(i)) / 2^127, with T(-1) = 2^127. Its
    // absolute value is at most table_length. Every entry of the table is
    // read for every sample, whatever the sample is.

    // Return the number of bytes discrete_gaussian_from_bytes reads for
    // `count` samples: 16 per sample.
    uint64_t discrete_gaussian_byte_count(uint64_t count);

    // Compute `count` samples of the table's distribution from `bytes`, into
    // out[0..count).
    //
    // Sample i reads bytes 16 i to 16 i + 15 as two little-endian 64-bit
    // words. The lowest bit of the first word is the sign. The other 63 bits
    // of the first word, followed by the second word, are a uniform number u
    // below 2^127. The absolute value of the sample is the number of table
    // entries greater than u.
    void discrete_gaussian_from_bytes(int64_t *out, uint64_t count, const uint64_t *table,
                                      uint64_t table_length, const uint8_t *bytes);

    // Draw `count` fresh samples of the table's distribution into
    // out[0..count): discrete_gaussian_from_bytes on bytes of the entropy
    // stream.
    void discrete_gaussian_from_entropy(int64_t *out, uint64_t count, const uint64_t *table,
                                        uint64_t table_length);

    // Compute samples start, start + 1, ..., start + count - 1 of the
    // sequence that `seed` defines for the table, into out[0..count).
    //
    // The sequence is what discrete_gaussian_from_bytes computes from the
    // expansion of `seed` (`seed_len` bytes) by prng_seeded_bytes, under a
    // context of this sampler. Sample i depends only on i, the table and
    // the seed.
    void discrete_gaussian_from_seed(int64_t *out, uint64_t count, uint64_t start,
                                     const uint64_t *table, uint64_t table_length,
                                     const uint8_t *seed, uint64_t seed_len);

    // --- A distribution as a value (distribution.c) ----------------------

    // Which distribution an IntegerDistribution is, and so which of its
    // fields are used.
    typedef enum
    {
        // No distribution.
        INTEGER_DISTRIBUTION_NONE = 0,
        // A real Gaussian of standard deviation `sigma`, rounded to the
        // nearest integer. Sampled by generate_normal_random and
        // prng_normal_seeded, which are not constant time and can give
        // different samples on different platforms.
        INTEGER_DISTRIBUTION_ROUNDED_GAUSSIAN,
        // The discrete Gaussian that `table` describes (`table_length`
        // entries, as discrete_gaussian_from_bytes takes it). `sigma` is the
        // parameter the table was computed for.
        INTEGER_DISTRIBUTION_DISCRETE_GAUSSIAN,
        // The centered binomial distribution of parameter `eta`.
        INTEGER_DISTRIBUTION_CENTERED_BINOMIAL,
    } IntegerDistributionKind;

    // A probability distribution on the integers that the library can
    // sample, held as a value that can be stored and passed around. `kind`
    // says which fields are used.
    //
    // The structure owns `table`: make a copy with integer_distribution_copy
    // and release it with integer_distribution_clear.
    typedef struct
    {
        IntegerDistributionKind kind;
        double sigma;
        uint64_t eta;
        uint64_t *table;
        uint64_t table_length;
    } IntegerDistribution;

    // Copy `in` to `out`, with a table of its own. `out` must not own a
    // table before the call: it is overwritten, not released.
    void integer_distribution_copy(IntegerDistribution *out, const IntegerDistribution *in);

    // Free the table of `distribution` and set it to
    // INTEGER_DISTRIBUTION_NONE.
    void integer_distribution_clear(IntegerDistribution *distribution);

    // Draw `count` fresh samples of `distribution` into out[0..count), from
    // the entropy stream. The kind must not be INTEGER_DISTRIBUTION_NONE.
    void integer_distribution_sample_from_entropy(int64_t *out, uint64_t count,
                                                  const IntegerDistribution *distribution);

    // Compute the first `count` samples of the sequence that `seed`
    // (`seed_len` bytes) defines for `distribution`, into out[0..count).
    //
    // The samples depend only on the distribution and the seed. For the
    // rounded Gaussian that holds on one platform only. The seed is as
    // secret as the samples.
    void integer_distribution_sample_from_seed(int64_t *out, uint64_t count,
                                               const IntegerDistribution *distribution,
                                               const uint8_t *seed, uint64_t seed_len);

#ifdef __cplusplus
}
#endif

#endif
