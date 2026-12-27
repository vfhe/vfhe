// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
#include "crypto.h"
#include <x86_64.h>

#include "x86_64_crypto.h"

#include "alloc.h"
#if VFHE_HAVE_X86_64
#include <immintrin.h>
#endif
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#if !VFHE_HAVE_RDRAND
#include <sys/random.h>
#endif

#include <blake3.h>

// --- The entropy stream ---------------------------------------------------
//
// Every thread has a generator of its own: a key that it expands into bytes
// and replaces after each read, so that the bytes already given cannot be
// computed again from what the generator holds afterwards. Threads share
// nothing mutable, and a forked child starts a generator of its own.
//
// A generator's first key comes from one of two places:
//
// - the hardware (RDRAND where the build has it, getentropy otherwise), and
//   then again after every HARDWARE_RESEED_BYTES bytes read;
// - the seed of vfhe_prng_seed, in deterministic mode (from that call to
//   vfhe_prng_clear_deterministic_seed). The n-th generator started in the
//   mode (n = 0, 1, ...) takes the key the seed and n define, and nothing
//   from the hardware.
//
// Outside deterministic mode the expansion is AES-128 in counter mode where
// the build has AES-NI, whose time does not depend on the key, and BLAKE3
// elsewhere. In the mode it is BLAKE3 on every engine, so that a seed gives
// the same bytes on all of them.

// Whether the library is in deterministic mode, the key its seed was hashed
// to, and how many generators took a key from it. A change of mode moves the
// epoch, which makes every thread's generator and pool start again at its
// next read.
static atomic_bool library_seeded;
static uint8_t library_key[32];
static _Atomic uint64_t generators_started;
static _Atomic uint64_t prng_epoch;

typedef struct
{
    uint8_t key[32];
    uint64_t epoch;
    uint64_t since_hardware; // bytes read since the hardware last gave a key
    bool started;
} Generator;
static _Thread_local Generator generator;

#define HARDWARE_RESEED_BYTES (1ULL << 30)

// --- Buffered entropy pool -------------------------------------------------
// One pool per thread, filled by the thread's generator, for the reads that
// are too small to be worth a read of the generator each.
static _Thread_local uint8_t rnd_buffer[1024] __attribute__((aligned(64)));
static _Thread_local uint64_t rnd_buffer_idx = sizeof(rnd_buffer);
static _Thread_local uint64_t rnd_buffer_epoch;

// A forked child holds a copy of the forking thread's pool and generator,
// the only ones it inherits; serving them would repeat the bytes the parent
// serves next.
static void prng_start_again_in_child(void)
{
    memset(rnd_buffer, 0, sizeof(rnd_buffer));
    rnd_buffer_idx = sizeof(rnd_buffer);
    memset(&generator, 0, sizeof(generator));
}

// Registered as the library loads, before anything can draw.
__attribute__((constructor)) static void prng_watch_forks(void)
{
    if (pthread_atfork(NULL, NULL, prng_start_again_in_child) != 0)
    {
        perror("vfhe: pthread_atfork"); /* GCOVR_EXCL_LINE */
        abort();                        /* GCOVR_EXCL_LINE */
    }
}

#if VFHE_HAVE_RDRAND
// A step fails when the generator is momentarily drained; Intel's guidance is
// ten tries before treating it as a fault.
static bool rdrand64(uint64_t *out)
{
    for (int tries = 0; tries < 10; tries++)
        if (_rdrand64_step((unsigned long long *)out))
            return true;
    return false;
}

// 32 bytes from Intel's RDRAND. If RDRAND keeps failing, the process exits
// rather than return a seed that was never filled.
static void hardware_seed(uint64_t *p)
{
    for (int i = 0; i < 4; i++)
        if (!rdrand64(&p[i]))
        {
            fprintf(stderr, "vfhe: RDRAND failed\n"); /* GCOVR_EXCL_LINE */
            exit(EXIT_FAILURE);                       /* GCOVR_EXCL_LINE */
        }
}
#else
// 32 bytes from the kernel's entropy pool through getentropy, which fills
// them in one call or fails. If it fails, the process exits, as above.
static void hardware_seed(uint64_t *p)
{
    if (getentropy(p, 32) != 0)
    {
        perror("vfhe: getentropy"); /* GCOVR_EXCL_LINE */
        exit(EXIT_FAILURE);         /* GCOVR_EXCL_LINE */
    }
}
#endif

// The contexts of the two keys derived from the seed of deterministic mode.
static const char LIBRARY_KEY_CONTEXT[] = "vfhe 2026-12-27 key of a seeded entropy stream";
static const char GENERATOR_KEY_CONTEXT[] = "vfhe 2026-12-27 key of one generator of it";

// Give the calling thread's generator its first key.
static void generator_start(bool seeded, uint64_t epoch)
{
    if (seeded)
    {
        const uint64_t number = atomic_fetch_add(&generators_started, 1);
        uint8_t tag[sizeof(number)];
        for (unsigned i = 0; i < sizeof(tag); i++)
            tag[i] = (uint8_t)(number >> (8 * i));
        blake3_hasher hasher;
        blake3_hasher_init_derive_key(&hasher, GENERATOR_KEY_CONTEXT);
        blake3_hasher_update(&hasher, library_key, sizeof(library_key));
        blake3_hasher_update(&hasher, tag, sizeof(tag));
        blake3_hasher_finalize(&hasher, generator.key, sizeof(generator.key));
    }
    else
    {
        hardware_seed((uint64_t *)generator.key);
    }
    generator.epoch = epoch;
    generator.since_hardware = 0;
    generator.started = true;
}

// Write `amount` bytes of the calling thread's generator to `pointer`, and
// replace its key.
static void generator_read(uint64_t amount, uint8_t *pointer)
{
    const bool seeded = atomic_load(&library_seeded);
    const uint64_t epoch = atomic_load(&prng_epoch);
    if (!generator.started || generator.epoch != epoch)
        generator_start(seeded, epoch);
    if (!seeded && generator.since_hardware >= HARDWARE_RESEED_BYTES)
    {
        uint64_t fresh[4];
        hardware_seed(fresh);
        for (unsigned i = 0; i < sizeof(generator.key); i++)
            generator.key[i] ^= ((const uint8_t *)fresh)[i];
        generator.since_hardware = 0;
    }
    generator.since_hardware += amount;

#if VFHE_HAVE_AESNI
    if (!seeded)
    {
        // AES-128-CTR under the key's first half (expand.c): block 0 is the
        // next key, the bytes are the blocks from 1 on.
        uint8_t next[16];
        prng_aes128_ctr(next, 1, 0, 0, generator.key);
        const uint64_t blocks = amount / 16;
        prng_aes128_ctr(pointer, blocks, 1, 0, generator.key);
        if (amount % 16)
        {
            uint8_t tail[16];
            prng_aes128_ctr(tail, 1, 1 + blocks, 0, generator.key);
            memcpy(&pointer[16 * blocks], tail, amount % 16);
        }
        memcpy(generator.key, next, sizeof(next));
        return;
    }
#endif
    // The output of BLAKE3 keyed with the key: its first 32 bytes are the
    // next key, the bytes are the ones from the second block on.
    blake3_hasher hasher;
    blake3_hasher_init_keyed(&hasher, generator.key);
    blake3_hasher_finalize_seek(&hasher, 64, pointer, amount);
    blake3_hasher_finalize_seek(&hasher, 0, generator.key, sizeof(generator.key));
}

void generate_rnd_seed(uint64_t *p)
{
    if (atomic_load(&library_seeded))
        generator_read(32, (uint8_t *)p);
    else
        hardware_seed(p);
}

void get_rnd_from_hash(uint64_t amount, uint8_t *pointer) { generator_read(amount, pointer); }

void get_rnd_from_buffer(uint64_t amount, uint8_t *pointer)
{
    // A request the pool could never satisfy is served directly, so the copy
    // below always stays inside it.
    if (amount > sizeof(rnd_buffer))
    {
        generator_read(amount, pointer);
        return;
    }
    const uint64_t epoch = atomic_load(&prng_epoch);
    if (rnd_buffer_epoch != epoch)
    {
        rnd_buffer_epoch = epoch;
        rnd_buffer_idx = sizeof(rnd_buffer);
    }
    if (amount > (sizeof(rnd_buffer) - rnd_buffer_idx))
    {
        rnd_buffer_idx = 0;
        generator_read(sizeof(rnd_buffer), rnd_buffer);
    }
    memcpy(pointer, rnd_buffer + rnd_buffer_idx, (size_t)amount);
    rnd_buffer_idx += amount;
}

void generate_random_bytes(uint64_t amount, uint8_t *pointer)
{
    if (amount < 512)
        get_rnd_from_buffer(amount, pointer);
    else
        generator_read(amount, pointer);
}

void generate_uniform_below(uint64_t *out, uint64_t count, uint64_t bound)
{
    assert(bound >= 1);
    uint64_t mask = bound - 1;
    for (unsigned s = 1; s < 64; s <<= 1)
        mask |= mask >> s;
    generate_random_bytes(count * sizeof(uint64_t), (uint8_t *)out);
    for (uint64_t i = 0; i < count; i++)
    {
        uint64_t v = out[i] & mask;
        while (v >= bound)
        {
            generate_random_bytes(sizeof(v), (uint8_t *)&v);
            v &= mask;
        }
        out[i] = v;
    }
}

void vfhe_prng_seed(const uint8_t *seed, uint64_t seed_len)
{
    blake3_hasher hasher;
    blake3_hasher_init_derive_key(&hasher, LIBRARY_KEY_CONTEXT);
    blake3_hasher_update(&hasher, seed, seed_len);
    blake3_hasher_finalize(&hasher, library_key, sizeof(library_key));
    atomic_store(&generators_started, 0);
    atomic_store(&library_seeded, true);
    atomic_fetch_add(&prng_epoch, 1);
}

void vfhe_prng_set_deterministic_seed(uint64_t seed)
{
    uint8_t bytes[sizeof(seed)];
    for (unsigned i = 0; i < sizeof(bytes); i++)
        bytes[i] = (uint8_t)(seed >> (8 * i));
    vfhe_prng_seed(bytes, sizeof(bytes));
}

void vfhe_prng_clear_deterministic_seed(void)
{
    atomic_store(&library_seeded, false);
    memset(library_key, 0, sizeof(library_key));
    atomic_fetch_add(&prng_epoch, 1);
}

// --- Seeded sampling (deterministic, independent of the stream above) ----
// A different generator from everything above: the caller passes the seed,
// so the values are computed from `context` and `seed` alone, and
// deterministic mode does not change them. Used where another party must
// recompute a value from data it has, such as a transcript.
//
// `context` is a domain-separation tag: two callers with the same seed and
// different tags get independent streams. Pass a fixed string literal per use
// site, never anything caller-controlled.

// Initialized hashers kept for the first few attempt streams (see below). A
// draw reaches attempt k only when the k masked words before it all landed
// above `bound`, which is under a half each time, so past a handful the stream
// is derived on the spot rather than held: one init on a path taken by a
// sixteenth of the draws at worst. Each hasher is ~2 KB of stack.
#define PRNG_ATTEMPT_STREAMS 4

// The output stream one attempt draws from: the key-derivation hash of
// `context` over the seed, separated by the attempt number so that the streams
// are independent of each other.
static void prng_attempt_stream(blake3_hasher *hasher, const char *context, const uint8_t *seed,
                                uint64_t seed_len, uint64_t attempt)
{
    uint8_t tag[sizeof(uint64_t)];
    for (unsigned i = 0; i < sizeof(tag); i++)
        tag[i] = (uint8_t)(attempt >> (8 * i));
    blake3_hasher_init_derive_key(hasher, context);
    blake3_hasher_update(hasher, seed, seed_len);
    blake3_hasher_update(hasher, tag, sizeof(tag));
}

// Values one bulk draw resolves. 4096 words is 32 KiB of stream per attempt,
// which stays in cache and bounds the scratch however long `count` is.
#define PRNG_BULK_VALUES 4096

// Below this share of a run still unresolved, drawing each remaining position
// on its own beats another pass over the whole run. The two are far apart --
// a bulk draw costs a few ns a value where a single-value seek costs over a
// hundred -- so the crossover sits near a thirtieth; a sixteenth stays on the
// safe side of it without measuring the prime.
#define PRNG_SPARSE_SHARE 16

// Runs up to this length work entirely on the stack, which is what keeps
// drawing a single element by its index free of an allocation.
#define PRNG_STACK_VALUES 64

void prng_sample_below_from(uint64_t *out, uint64_t count, uint64_t start, uint64_t bound,
                            const char *context, const uint8_t *seed, uint64_t seed_len)
{
    assert(bound > 0); // otherwise the rejection loop below never terminates
    if (count == 0)
        return;

    // The bits of bound - 1: the smallest 2^k - 1 that is at least bound - 1,
    // so every value below `bound` is reachable and rejection discards under
    // half the draws, none when `bound` is a power of two.
    uint64_t mask = bound - 1;
    mask |= mask >> 1;
    mask |= mask >> 2;
    mask |= mask >> 4;
    mask |= mask >> 8;
    mask |= mask >> 16;
    mask |= mask >> 32;

    // Rejection sampling laid out so that a value's position in the sequence,
    // not the draws before it, is what locates its bytes: index i reads word i
    // of attempt stream 0, and falls through to word i of stream 1, 2, ... for
    // as long as the masked word lands at or above `bound`. Letting one stream
    // run on instead -- the obvious loop -- would make i's offset depend on how
    // many rejections preceded it, and then the only way to reach index i would
    // be to draw every value before it.
    //
    // Those offsets are fixed, so a whole run of them can be drawn at once, and
    // that is the difference between this costing a BLAKE3 compression per
    // value and costing a fraction of one. Asking a stream for eight bytes
    // gives you a compression whose other fifty-six are discarded, and it takes
    // the scalar path; asking for a run of whole blocks goes through the
    // lane-parallel XOF instead. The same bytes either way -- the sequence this
    // defines does not change -- at about a thirtieth of the time.
    //
    // So each attempt draws the whole outstanding run in one seek, resolves
    // what it can, and carries the rest to the next attempt. Once few enough
    // positions are left that another full pass would be wasted on values
    // already settled, the stragglers go back to a seek apiece.
    blake3_hasher cached[PRNG_ATTEMPT_STREAMS];
    int ready[PRNG_ATTEMPT_STREAMS] = {0};

    const uint64_t chunk = count < PRNG_BULK_VALUES ? count : PRNG_BULK_VALUES;
    uint8_t stack_stream[PRNG_STACK_VALUES * sizeof(uint64_t)];
    uint64_t stack_pending[PRNG_STACK_VALUES];
    uint8_t *stream = stack_stream;
    uint64_t *pending = stack_pending;
    if (chunk > PRNG_STACK_VALUES)
    {
        stream = (uint8_t *)safe_malloc(chunk * sizeof(uint64_t));
        pending = (uint64_t *)safe_malloc(chunk * sizeof(uint64_t));
    }

    for (uint64_t base = 0; base < count; base += chunk)
    {
        const uint64_t run = (count - base) < chunk ? (count - base) : chunk;
        // Offsets within this run that no attempt has settled yet.
        uint64_t left = run;
        for (uint64_t k = 0; k < run; k++)
            pending[k] = k;

        for (uint64_t attempt = 0; left > 0; attempt++)
        {
            blake3_hasher derived;
            const blake3_hasher *hasher;
            if (attempt < PRNG_ATTEMPT_STREAMS)
            {
                if (!ready[attempt])
                {
                    prng_attempt_stream(&cached[attempt], context, seed, seed_len, attempt);
                    ready[attempt] = 1;
                }
                hasher = &cached[attempt];
            }
            else
            {
                prng_attempt_stream(&derived, context, seed, seed_len, attempt);
                hasher = &derived;
            }

            const bool bulk = left * PRNG_SPARSE_SHARE >= run;
            if (bulk)
                blake3_hasher_finalize_seek(hasher, (start + base) * sizeof(uint64_t), stream,
                                            run * sizeof(uint64_t));

            uint64_t kept = 0;
            for (uint64_t k = 0; k < left; k++)
            {
                const uint64_t at = pending[k];
                uint8_t buf[sizeof(uint64_t)];
                const uint8_t *bytes;
                if (bulk)
                {
                    bytes = stream + at * sizeof(uint64_t);
                }
                else
                {
                    blake3_hasher_finalize_seek(hasher, (start + base + at) * sizeof(uint64_t), buf,
                                                sizeof(buf));
                    bytes = buf;
                }
                uint64_t word;
                memcpy(&word, bytes, sizeof(word)); // the buffer is not aligned for a cast
                const uint64_t sampled = word & mask;
                if (sampled < bound)
                    out[base + at] = sampled;
                else
                    pending[kept++] = at;
            }
            left = kept;
        }
    }

    if (chunk > PRNG_STACK_VALUES)
    {
        free(stream);
        free(pending);
    }
}

void prng_sample_below(uint64_t *out, uint64_t count, uint64_t bound, const char *context,
                       const uint8_t *seed, uint64_t seed_len)
{
    prng_sample_below_from(out, count, 0, bound, context, seed, seed_len);
}

void prng_seeded_bytes(uint8_t *out, uint64_t amount, uint64_t offset, const char *context,
                       const uint8_t *seed, uint64_t seed_len)
{
    blake3_hasher hasher;
    blake3_hasher_init_derive_key(&hasher, context);
    blake3_hasher_update(&hasher, seed, seed_len);
    blake3_hasher_finalize_seek(&hasher, offset, out, amount);
}
