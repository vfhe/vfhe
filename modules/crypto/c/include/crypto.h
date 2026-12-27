// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
#ifndef VFHE_CRYPTO_H
#define VFHE_CRYPTO_H
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C"
{
#endif

    // --- Hashing (hash.c) ------------------------------------------------

    // Whether hash_batch can take inputs of `len` bytes: nonzero and at most
    // 1024, one BLAKE3 chunk. Past a chunk an input is a tree of chunks
    // rather than one compression chain, which the lane-parallel core does
    // not do.
    bool hash_batch_fits(uint64_t len);

    // BLAKE3 over `count` independent inputs of `len` bytes each, laid out end
    // to end in `in`; writes `count` 32-byte digests to `out`. Each digest is
    // exactly what hashing that input on its own gives.
    //
    // Many short independent inputs are what BLAKE3's SIMD lanes are for -- 8
    // at a time under AVX2, 16 under AVX-512 -- and hashing them one at a time
    // leaves the lanes idle and pays a hasher init and finalize each. At
    // 64-byte inputs the batch is ~9x, and reaches the same throughput BLAKE3
    // gets on one long buffer. A length that is not a whole number of 64-byte
    // blocks has its last block compressed one input at a time, so it gains
    // less than that.
    //
    // A `len` that hash_batch_fits rejects is still hashed, one input at a
    // time: callers need not branch, they only lose the speedup. `in` and
    // `out` must not overlap.
    //
    // A large batch is split across up to the library's thread limit
    // (parallel.h); the digests are the same at any number of threads.
    void hash_batch(uint8_t *out, const uint8_t *in, uint64_t count, uint64_t len);

    // hash_batch in BLAKE3's keyed mode: digest i is the keyed hash of input i
    // under the 32-byte `key`. The batching, the limits, the threads and the
    // number of compressions are those of hash_batch, and a NULL `key` gives
    // hash_batch itself.
    void hash_batch_keyed(uint8_t *out, const uint8_t *in, uint64_t count, uint64_t len,
                          const uint8_t *key);

    // Incremental BLAKE3 for callers that cannot embed the hasher type: the
    // caller allocates hash_stream_size() bytes of state. hash_stream_digest
    // writes the 32-byte digest of everything given so far and leaves the
    // state usable.
    uint64_t hash_stream_size(void);
    void hash_stream_init(void *state);
    void hash_stream_update(void *state, const uint8_t *in, uint64_t len);
    void hash_stream_digest(const void *state, uint8_t out[32]);

    // Advances a hash chain over `count` parts of `len` bytes each, laid out
    // end to end in `in`: state = BLAKE3(state | part), one part after
    // another, in place. `in` must not overlap `state`.
    void hash_chain(uint8_t state[32], const uint8_t *in, uint64_t count, uint64_t len);

    // --- Randomness (prng.c) ---------------------------------------------
    //
    // The entropy stream is the library's source of secret random bytes:
    // keys, noise and masks are drawn from it. Nobody who has not seen its
    // bytes can guess them.
    //
    // Every thread reads from a generator of its own. A generator starts
    // from 32 bytes of the hardware (RDRAND where the build has it,
    // getentropy otherwise), expands them, and takes 32 more from the
    // hardware after every 2^30 bytes. It replaces its key after each read,
    // so the bytes it gave cannot be computed from what it holds afterwards.
    // The functions below may be called from any number of threads at once,
    // and a forked child starts a generator of its own instead of repeating
    // its parent.
    //
    // vfhe_prng_seed puts the library in deterministic mode, in which the
    // stream is computed from a seed instead of the hardware; see there.

    // Fill p[0..3] (32 bytes) with a seed: from the hardware, or, in
    // deterministic mode, from the calling thread's generator. There is no
    // error return: when the hardware source fails (RDRAND after ten tries
    // per word), the reason is printed to stderr and the process exits, so
    // p is never left unfilled.
    void generate_rnd_seed(uint64_t *p);

    // Fill `pointer` with `amount` random bytes read from the calling
    // thread's generator directly.
    // The expansion is AES-128 in counter mode on a build with AES-NI and
    // BLAKE3 elsewhere. In deterministic mode it is BLAKE3 on every engine.
    void get_rnd_from_hash(uint64_t amount, uint8_t *pointer);

    // Fill `pointer` with `amount` random bytes from the calling thread's
    // pool. The pool holds 1 KiB read ahead from the thread's generator and
    // is refilled when what remains does not cover the request. A request
    // larger than the pool is read from the generator directly.
    void get_rnd_from_buffer(uint64_t amount, uint8_t *pointer);

    // Fill `pointer` with `amount` random bytes from the entropy stream.
    // This is the function to call by default: it takes a request under 512
    // bytes from the pool and a larger one from the generator.
    void generate_random_bytes(uint64_t amount, uint8_t *pointer);

    // Writes `count` values exactly uniform in [0, bound) to out[0..count),
    // from the entropy stream: each is a fresh 64-bit word masked to the bits
    // of bound - 1, redrawn while it is not below `bound`. The redraws reveal
    // only how many draws were discarded. `bound` must be at least 1.
    void generate_uniform_below(uint64_t *out, uint64_t count, uint64_t bound);

    // Returns one sample from a zero-mean Gaussian with standard deviation
    // `sigma`, by Box-Muller over generate_random_bytes (normal.c). Consumes 16
    // random bytes per call, keeping one of the transform's two outputs and
    // discarding the other. Every sample is finite: each uniform word maps
    // into the open interval (0, 1). The support is otherwise unbounded, so a
    // caller needing a tail bound must clamp or resample.
    double generate_normal_random(double sigma);

    // Writes `count` draws of generate_normal_random(sigma), each rounded to
    // the nearest integer, to out[0..count): the same Box-Muller draw on 16
    // bytes a draw, the bytes being the BLAKE3 XOF of `seed` in derive-key
    // mode. A function of `seed` alone, so a parallel kernel that gives each
    // unit of work a seed of its own draws the same noise on any number of
    // threads. The seed is as secret as the noise it gives, and BLAKE3 runs in
    // time independent of it on every engine. `seed` may be any length.
    void prng_normal_seeded(int64_t *out, uint64_t count, double sigma, const uint8_t *seed,
                            uint64_t seed_len);

    // Writes `count` values uniform in [0, bound) to out[0..count).
    //
    // The values are computed from `context` and `seed` alone, so they are
    // the same on every run and every engine, and deterministic mode (see
    // vfhe_prng_seed) does not change them. Use it where another party must
    // recompute a value from data it has, such as a transcript; use
    // generate_random_bytes for a secret.
    //
    // `context` is a NUL-terminated domain-separation tag: one seed under two
    // different tags gives two independent streams. Pass a fixed string literal
    // per call site, never anything caller-controlled. `seed` may be any length.
    //
    // out[i] depends on i alone and not on `count`, so raising `count` extends
    // the sequence instead of changing it. `bound` must be at least 1 (asserted;
    // 0 would make the rejection loop spin forever). A value is a 64-bit word
    // masked to the bits of bound - 1 (the smallest 2^k - 1 that is at least
    // bound - 1), redrawn while it is not below `bound`. So the number of hash
    // blocks consumed depends on how far `bound` sits below the next power of
    // two: none are rejected for a power of two, never more than about two
    // draws per value on average, but not constant-time in `bound`.
    void prng_sample_below(uint64_t *out, uint64_t count, uint64_t bound, const char *context,
                           const uint8_t *seed, uint64_t seed_len);

    // The same sequence from position `start`: out[i] is value start + i of the
    // sequence prng_sample_below writes, which is that call with start = 0.
    //
    // Each position is located by its index rather than by the draws before it,
    // so any window costs what its own values cost -- a verifier that needs a
    // handful of positions of a long pseudorandom vector pays for those and not
    // for the vector. That is a property of the definition, not an
    // optimization: the two entry points cannot disagree.
    void prng_sample_below_from(uint64_t *out, uint64_t count, uint64_t start, uint64_t bound,
                                const char *context, const uint8_t *seed, uint64_t seed_len);

    // Expand a seed into pseudorandom bytes, and write `amount` of them to
    // `out`, starting at position `offset` of the expansion.
    //
    // The expansion is the BLAKE3 output of `seed` (`seed_len` bytes) in
    // derive-key mode with `context`, which has no end: byte i of it is the
    // same whatever window is asked for. For example, a call with offset 100
    // and amount 50 writes the same bytes as the last 50 of a call with
    // offset 0 and amount 150.
    //
    // - The bytes are the same on every engine and platform.
    // - A window costs the hashing of its own bytes, not of those before it.
    // - The running time does not depend on the seed, so the seed may be a
    //   secret. The bytes are then as secret as the seed.
    //
    // `context` is a string literal fixed for each use, as for
    // prng_sample_below: two uses with different contexts get unrelated
    // expansions of one seed.
    void prng_seeded_bytes(uint8_t *out, uint64_t amount, uint64_t offset, const char *context,
                           const uint8_t *seed, uint64_t seed_len);

    // --- Seed expansion (expand.c) ---------------------------------------

    // The key a seed expands under: the first 16 bytes of BLAKE3 in
    // derive-key mode with `context`, over `seed` followed by each word of
    // `label` as 8 little-endian bytes. `context` is a fixed string literal
    // per use; `label` separates the streams drawn from one seed.
    void prng_expand_key(uint8_t key[16], const char *context, const uint8_t *seed,
                         uint64_t seed_len, const uint64_t *label, uint64_t label_len);

    // Writes values [start, start + count) of the sequence below `bound` that
    // `key` defines to out[0..count). Every engine computes the same sequence,
    // and stored seeds rely on it never changing:
    //
    //   keystream block (j, t) = AES-128_key(LE64(j) || LE64(t))
    //   w = 4 if bound <= 2^32 else 8;  m = the smallest 2^k - 1 >= bound - 1
    //   value i = the first, over attempts t = 0, 1, ..., of
    //             (the w-byte little-endian word at byte i*w of attempt t's
    //              keystream) & m  that is below bound.
    //
    // Values are exactly uniform in [0, bound), and value i depends on i
    // alone, so any window can be computed on its own. A rejected value costs
    // one more block, which is rare when bound is close to a power of two.
    // Uses AES-NI/VAES where the engine has them. Not constant time: the key
    // is public. `bound` must be at least 1.
    void prng_expand_below(uint64_t *out, uint64_t count, uint64_t start, uint64_t bound,
                           const uint8_t key[16]);
    // The same values at 32 bits, for `bound` <= 2^32.
    void prng_expand_below32(uint32_t *out, uint64_t count, uint64_t start, uint64_t bound,
                             const uint8_t key[16]);
    // AES-128 in counter mode: keystream blocks first .. first + count - 1 of
    // `attempt` under `key` (the blocks defined above), 16 bytes each.
    void prng_aes128_ctr(uint8_t *out, uint64_t count, uint64_t first, uint64_t attempt,
                         const uint8_t key[16]);

    // Put the library in deterministic mode: compute the entropy stream,
    // and so everything the library draws from it, from `seed` (`seed_len`
    // bytes of any length). The mode lasts until
    // vfhe_prng_clear_deterministic_seed.
    //
    // In the mode no generator takes anything from the hardware. The
    // n-th generator started since the call (n = 0, 1, ...) reads the bytes
    // that the seed and n define, the same on every engine and platform. A
    // generator starts when its thread first reads after the call, so on
    // one thread a program reads the same bytes on every run. With several
    // threads reading, which of them is n-th is up to the scheduler; the
    // library's own parallel loops read on the calling thread only.
    //
    // Every thread's pool is discarded, and each generator starts again at
    // its thread's next read. Call it while no other thread reads. The seed
    // is as secret as what is drawn from it. prng_sample_below and the other
    // functions that take their own seed are not affected.
    void vfhe_prng_seed(const uint8_t *seed, uint64_t seed_len);

    // vfhe_prng_seed with the eight little-endian bytes of `seed`.
    void vfhe_prng_set_deterministic_seed(uint64_t seed);

    // Leave deterministic mode: forget the seed, discard every thread's
    // pool, and start each generator again from the hardware at its thread's
    // next read.
    void vfhe_prng_clear_deterministic_seed(void);

#ifdef __cplusplus
}
#endif

#endif // VFHE_CRYPTO_H
