// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
#include "stats.h"

#include <stdlib.h>
#include <string.h>

#include <alloc.h>
#include <crypto.h>
#include <x86_64.h>

#if VFHE_HAVE_AVX512F && defined(__AVX512DQ__)
#include <immintrin.h>
#define DISCRETE_GAUSSIAN_AVX512 1
#else
#define DISCRETE_GAUSSIAN_AVX512 0
#endif

static inline uint64_t load_word(const uint8_t *bytes)
{
    uint64_t word;
    memcpy(&word, bytes, sizeof(word));
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    word = __builtin_bswap64(word);
#endif
    return word;
}

uint64_t discrete_gaussian_byte_count(uint64_t count) { return 16 * count; }

void discrete_gaussian_from_bytes(int64_t *out, uint64_t count, const uint64_t *table,
                                  uint64_t table_length, const uint8_t *bytes)
{
    uint64_t i = 0;
#if DISCRETE_GAUSSIAN_AVX512
    // Eight samples a pass: their first words are the even words of the 16
    // read, their second the odd ones.
    const __m512i even = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
    const __m512i odd = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
    const __m512i one = _mm512_set1_epi64(1), zero = _mm512_setzero_si512();
    for (; i + 8 <= count; i += 8)
    {
        const __m512i a = _mm512_loadu_si512(bytes + 16 * i);
        const __m512i b = _mm512_loadu_si512(bytes + 16 * i + 64);
        const __m512i first = _mm512_permutex2var_epi64(a, even, b);
        const __m512i low = _mm512_permutex2var_epi64(a, odd, b);
        const __m512i sign = _mm512_and_si512(first, one), high = _mm512_srli_epi64(first, 1);
        __m512i magnitude = zero;
        for (uint64_t k = 0; k < table_length; k++)
        {
            const __m512i th = _mm512_set1_epi64((long long)table[2 * k]);
            const __m512i tl = _mm512_set1_epi64((long long)table[2 * k + 1]);
            const __mmask8 below =
                _mm512_cmplt_epu64_mask(high, th) |
                (_mm512_cmpeq_epu64_mask(high, th) & _mm512_cmplt_epu64_mask(low, tl));
            magnitude = _mm512_sub_epi64(magnitude, _mm512_movm_epi64(below));
        }
        // sign 1 negates: (m ^ -1) + 1.
        const __m512i flip = _mm512_sub_epi64(zero, sign);
        _mm512_storeu_si512(out + i, _mm512_add_epi64(_mm512_xor_si512(magnitude, flip), sign));
    }
#endif
    for (; i < count; i++)
    {
        const uint64_t first = load_word(bytes + 16 * i);
        const uint64_t sign = first & 1;
        const unsigned __int128 uniform =
            ((unsigned __int128)(first >> 1) << 64) | load_word(bytes + 16 * i + 8);
        uint64_t magnitude = 0;
        for (uint64_t k = 0; k < table_length; k++)
            magnitude += uniform < (((unsigned __int128)table[2 * k] << 64) | table[2 * k + 1]);
        out[i] = (int64_t)((magnitude ^ (0 - sign)) + sign);
    }
}

// How many samples are computed from one read of a byte stream: 4 KiB of
// bytes, held on the stack.
#define SAMPLES_PER_READ 256

// How many samples are computed from one read of the entropy stream: 64 KiB
// of bytes. A read of the entropy stream starts from a fresh seed, which
// costs far more than the bytes of a short read.
#define SAMPLES_PER_ENTROPY_READ 4096

void discrete_gaussian_from_entropy(int64_t *out, uint64_t count, const uint64_t *table,
                                    uint64_t table_length)
{
    const uint64_t most = count < SAMPLES_PER_ENTROPY_READ ? count : SAMPLES_PER_ENTROPY_READ;
    if (count == 0)
        return;
    uint8_t *bytes = (uint8_t *)safe_malloc(16 * most);
    for (uint64_t done = 0; done < count; done += SAMPLES_PER_ENTROPY_READ)
    {
        const uint64_t n = count - done < most ? count - done : most;
        generate_random_bytes(16 * n, bytes);
        discrete_gaussian_from_bytes(out + done, n, table, table_length, bytes);
    }
    free(bytes);
}

// The context a seed is expanded under for this sampler (prng_seeded_bytes).
// It identifies this way of turning a seed into samples.
static const char SEED_CONTEXT[] = "vfhe 2026-12-26 discrete Gaussian by a table from a seed";

void discrete_gaussian_from_seed(int64_t *out, uint64_t count, uint64_t start,
                                 const uint64_t *table, uint64_t table_length, const uint8_t *seed,
                                 uint64_t seed_len)
{
    uint8_t bytes[16 * SAMPLES_PER_READ];
    for (uint64_t done = 0; done < count; done += SAMPLES_PER_READ)
    {
        const uint64_t n = count - done < SAMPLES_PER_READ ? count - done : SAMPLES_PER_READ;
        prng_seeded_bytes(bytes, 16 * n, 16 * (start + done), SEED_CONTEXT, seed, seed_len);
        discrete_gaussian_from_bytes(out + done, n, table, table_length, bytes);
    }
}
