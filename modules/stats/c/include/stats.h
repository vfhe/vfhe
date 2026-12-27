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

    // --- Discrete Gaussian by rejection (discrete_gaussian_rejection.c) ---
    //
    // This sampler draws the discrete Gaussian of parameter
    // sigma = sigma0 2^scale_bits, for any sigma0 above sqrt(2) and at most
    // 2 sqrt(2). Its cost does not grow with sigma. It works as follows
    // [DDLL13, Section 6], with a base distribution read from a table and
    // an acceptance probability scaled for sigma0 as in [HPRR20]:
    //
    // 1. Draw a candidate. Draw u uniform below 2^scale_bits. Draw z0 >= 0
    //    from the base distribution, which gives z0 a probability
    //    proportional to exp(-B z0^2). Draw a bit, and let z be z0 + 1 if
    //    it is set and -z0 otherwise. The candidate is the integer
    //    z 2^scale_bits - u.
    // 2. Accept the candidate with probability
    //    exp(B z0^2 - (z - c)^2 / (2 sigma0^2)), where c = u / 2^scale_bits.
    //    This is at most 1. If the candidate is rejected, start again from
    //    step 1.
    //
    // There are two base distributions: the Gaussian of parameter 2 on the
    // non-negative integers (B = 1/8), for sigma0 up to 2, and the one of
    // parameter 2 sqrt(2) (B = 1/16), for sigma0 above 2.
    //
    // Every integer is the candidate of exactly one (z0, bit, u), and a
    // candidate v comes out of both steps with probability proportional to
    // exp(-v^2 / (2 sigma^2)). So the accepted candidates follow the
    // discrete Gaussian of parameter sigma.
    //
    // The probabilities are computed on 156 bits. The acceptance
    // probability of a candidate has a relative error below 2^-144, which
    // puts the samples within 2^-143 of the discrete Gaussian in statistical
    // distance.
    // With L the length of the base table (29 and 41), a sample is above
    // -(L + 1) 2^scale_bits and at most (L + 1) 2^scale_bits, which is at
    // least 14 sigma on each side.
    //
    // A fraction 0.417 sigma0 of the candidates is accepted with the first
    // base and 0.310 sigma0 with the second: between 59% and 88%. How many
    // candidates are rejected is independent of the accepted sample. Apart
    // from that number, the time does not depend on the values drawn, so the
    // samples may be secret.
    //
    // [DDLL13] Ducas, Durmus, Lepoint, Lyubashevsky. Lattice Signatures and
    // Bimodal Gaussians. CRYPTO 2013.
    // [HPRR20] Howe, Prest, Ricosset, Rossi. Isochronous Gaussian Sampling:
    // From Inception to Implementation. PQCrypto 2020.

// The largest scale_bits the sampler takes.
#define DISCRETE_GAUSSIAN_REJECTION_MAX_SCALE_BITS 1024

    // The parameter sigma = sigma0 2^scale_bits of the sampler, as the
    // numbers it computes with.
    //
    // `base` is 0 for the base distribution of parameter 2 (B = 1/8) and 1
    // for the one of parameter 2 sqrt(2) (B = 1/16). Each array is a number
    // of 156 bits in three limbs of 52 bits, lowest first, rounded down:
    //
    // - `inverse_twice_variance` is 1 / (2 sigma0^2) times 2^156;
    // - `inverse_twice_variance_excess` is (1 / (2 sigma0^2) - B) times
    //   2^156, which is not negative.
    //
    // For example, sigma = 2^50 is sigma0 = 2 and scale_bits = 49, with
    // base 0: the first number is 2^153, limbs {0, 0, 2^49}, and the second
    // is 0.
    typedef struct
    {
        uint64_t scale_bits;
        uint64_t base;
        uint64_t inverse_twice_variance[3];
        uint64_t inverse_twice_variance_excess[3];
    } DiscreteGaussianRejection;

    // Return the number of 64-bit words of one sample: enough for any
    // sample in two's complement, 1 up to scale_bits = 57.
    uint64_t discrete_gaussian_rejection_sample_words(uint64_t scale_bits);

    // Return the number of bytes of one block: the uniform bytes of eight
    // candidates.
    uint64_t discrete_gaussian_rejection_block_bytes(uint64_t scale_bits);

    // Compute the accepted samples among the eight candidates of `block`,
    // into `out`, and return how many there are (0 to 8).
    //
    // Sample i is words i W to i W + W - 1 of `out`, lowest word first, in
    // two's complement, for W = discrete_gaussian_rejection_sample_words.
    // `out` has room for eight samples. The samples are in the order of
    // their candidates.
    //
    // A block is discrete_gaussian_rejection_block_bytes bytes, read as
    // little-endian 64-bit words. Word 8 t + j is word t of candidate j, and
    // a candidate's words are, in order:
    //
    // - three words for z0: their low 52 bits are the limbs, lowest first,
    //   of a uniform number below 2^156, and z0 is the number of entries of
    //   the base table above it. Bit 52 of the first word chooses
    //   z = z0 + 1 (when set) or z = -z0;
    // - ceil(scale_bits / 64) words for u, lowest first, of which the low
    //   scale_bits bits are used;
    // - three words whose low 52 bits are the limbs of the uniform number
    //   below 2^156 that the acceptance probability is compared with.
    uint64_t discrete_gaussian_rejection_from_block(uint64_t *out,
                                                    const DiscreteGaussianRejection *parameters,
                                                    const uint8_t *block);

    // Draw `count` fresh samples into `out`, W words each as
    // discrete_gaussian_rejection_from_block writes them: the accepted
    // samples of blocks of the entropy stream.
    void discrete_gaussian_rejection_from_entropy(uint64_t *out, uint64_t count,
                                                  const DiscreteGaussianRejection *parameters);

    // Compute the first `count` samples of the sequence that `seed`
    // (`seed_len` bytes) defines, into `out`, W words each.
    //
    // Block k of the sequence is bytes k B to (k + 1) B - 1 of the expansion
    // of the seed by prng_seeded_bytes under a context of this sampler, for
    // B = discrete_gaussian_rejection_block_bytes. The sequence is the
    // accepted samples of block 0, then those of block 1, and so on. It
    // depends only on the parameters and the seed.
    void discrete_gaussian_rejection_from_seed(uint64_t *out, uint64_t count,
                                               const DiscreteGaussianRejection *parameters,
                                               const uint8_t *seed, uint64_t seed_len);

    // Return the number of entries of the table of base distribution `base`
    // (0 or 1), and copy entry `index` of it to `limbs`:
    // floor(2^156 Pr[z0 > index]) in three limbs of 52 bits, lowest first.
    uint64_t discrete_gaussian_rejection_base_length(uint64_t base);
    void discrete_gaussian_rejection_base_entry(uint64_t limbs[3], uint64_t base, uint64_t index);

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
        // The discrete Gaussian of parameter `sigma`, drawn by rejection
        // with the parameters in `rejection`. Its samples must fit one
        // word: `rejection.scale_bits` is at most 57.
        INTEGER_DISTRIBUTION_DISCRETE_GAUSSIAN_BY_REJECTION,
        // The uniform distribution on {-1, 0, 1}: a uniform integer below 3
        // (generate_uniform_below, prng_sample_below), less one.
        INTEGER_DISTRIBUTION_UNIFORM_TERNARY,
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
        DiscreteGaussianRejection rejection;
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
