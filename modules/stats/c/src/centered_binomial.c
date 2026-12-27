// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
#include "stats.h"

#include <assert.h>
#include <stdlib.h>
#include <string.h>

#include <alloc.h>
#include <crypto.h>
#include <x86_64.h>

#if VFHE_HAVE_AVX512F && defined(__AVX512DQ__) && defined(__AVX512BW__)
#include <immintrin.h>
#define CENTERED_BINOMIAL_AVX512 1
#else
#define CENTERED_BINOMIAL_AVX512 0
#endif

#define MAX_ETA 32

// A sample is 2 eta consecutive bits of the stream: the number of ones among
// the first eta, less the number among the last eta. Counting the zeros of the
// last eta in place of its ones turns the difference into one count:
//
//     ones(first) - ones(last) = ones(first) + zeros(last) - eta.
//
// So every body below builds one word per sample, with the first eta bits in
// its low half and the last eta bits, inverted, in its high half, and counts
// the ones of that word once. eta is at most 32, so a half holds it.
//
// The bits are read from 64-bit words of the stream, taken at a byte and
// shifted right. A read takes eight bytes wherever it starts, so the samples
// near the end of the stream are read from a zero-padded copy of its last
// bytes.

// The 64 bits of the stream from bit 8 * byte on, lowest first.
static inline uint64_t load_bits(const uint8_t *bytes, uint64_t byte)
{
    uint64_t word;
    memcpy(&word, bytes + byte, sizeof(word));
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    word = __builtin_bswap64(word);
#endif
    return word;
}

// `count` samples, the first starting at bit `bit` of `bytes`. The first eta
// bits of a sample come from the word at the byte they start in, and the last
// eta bits from the word at the byte they start in.
static void samples_scalar(int64_t *out, uint64_t count, uint64_t eta, const uint8_t *bytes,
                           uint64_t bit)
{
    const uint64_t mask = (1ULL << eta) - 1;
    for (uint64_t i = 0; i < count; i++, bit += 2 * eta)
    {
        const uint64_t first = load_bits(bytes, bit >> 3) >> (bit & 7);
        const uint64_t last = load_bits(bytes, (bit + eta) >> 3) >> ((bit + eta) & 7);
        const uint64_t word = (first & mask) | ((~last & mask) << 32);
        out[i] = (int64_t)__builtin_popcountll(word) - (int64_t)eta;
    }
}

#if CENTERED_BINOMIAL_AVX512
// The number of ones in each 64-bit lane: a table gives it for every 4 bits,
// and the sum of absolute differences with zero adds a lane's eight bytes.
static inline __m512i popcount_epi64(__m512i x)
{
    const __m512i nibble = _mm512_set1_epi8(0x0f);
    const __m512i ones_in_nibble =
        _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4));
    const __m512i low = _mm512_shuffle_epi8(ones_in_nibble, _mm512_and_si512(x, nibble));
    const __m512i high =
        _mm512_shuffle_epi8(ones_in_nibble, _mm512_and_si512(_mm512_srli_epi64(x, 4), nibble));
    return _mm512_sad_epu8(_mm512_add_epi8(low, high), _mm512_setzero_si512());
}

// Bytes one block of samples_avx512 reads from its start.
#define AVX512_BLOCK_BYTES 64

// `blocks` blocks of 8 samples from the start of `bytes`. A block is 2 eta
// whole bytes, at most 64, and is loaded as one vector of 64 bytes. Each lane
// then takes, for either half of its sample, the four 16-bit words from the
// word the half starts in: eta bits and a shift below 16 fit in 64. Where the
// halves start is the same in every block, so the words to take and the
// shifts are computed once.
static void samples_avx512(int64_t *out, uint64_t blocks, uint64_t eta, const uint8_t *bytes)
{
    const __m512i lane = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
    const __m512i first_bit = _mm512_mullo_epi64(lane, _mm512_set1_epi64((long long)(2 * eta)));
    const __m512i last_bit = _mm512_add_epi64(first_bit, _mm512_set1_epi64((long long)eta));
    // Word w of the block is bits [16 w, 16 w + 16). A lane's four 16-bit
    // elements take words w, w + 1, w + 2, w + 3.
    const __m512i within_lane = _mm512_set1_epi64(0x0003000200010000LL);
    const __m512i replicate = _mm512_set1_epi64(0x0001000100010001LL);
    const __m512i first_words = _mm512_add_epi16(
        _mm512_mullo_epi64(_mm512_srli_epi64(first_bit, 4), replicate), within_lane);
    const __m512i last_words = _mm512_add_epi16(
        _mm512_mullo_epi64(_mm512_srli_epi64(last_bit, 4), replicate), within_lane);
    const __m512i fifteen = _mm512_set1_epi64(15);
    const __m512i first_shift = _mm512_and_si512(first_bit, fifteen);
    const __m512i last_shift = _mm512_and_si512(last_bit, fifteen);
    const __m512i mask = _mm512_set1_epi64((long long)((1ULL << eta) - 1));
    const __m512i eta_per_lane = _mm512_set1_epi64((long long)eta);

    for (uint64_t k = 0; k < blocks; k++, bytes += 2 * eta, out += 8)
    {
        const __m512i block = _mm512_loadu_si512(bytes);
        const __m512i first =
            _mm512_srlv_epi64(_mm512_permutexvar_epi16(first_words, block), first_shift);
        const __m512i last =
            _mm512_srlv_epi64(_mm512_permutexvar_epi16(last_words, block), last_shift);
        const __m512i word = _mm512_or_si512(
            _mm512_and_si512(first, mask), _mm512_slli_epi64(_mm512_andnot_si512(last, mask), 32));
        _mm512_storeu_si512(out, _mm512_sub_epi64(popcount_epi64(word), eta_per_lane));
    }
}
#endif

uint64_t centered_binomial_byte_count(uint64_t count, uint64_t eta)
{
    return (2 * eta * count + 7) / 8;
}

void centered_binomial_from_bytes(int64_t *out, uint64_t count, uint64_t eta, const uint8_t *bytes)
{
    assert(eta >= 1 && eta <= MAX_ETA);
    const uint64_t total = centered_binomial_byte_count(count, eta);
    uint64_t done = 0;
#if CENTERED_BINOMIAL_AVX512
    // Whole blocks of 8 samples whose 64-byte load ends within the stream.
    if (total >= AVX512_BLOCK_BYTES)
    {
        uint64_t blocks = (total - AVX512_BLOCK_BYTES) / (2 * eta) + 1;
        blocks = blocks < count / 8 ? blocks : count / 8;
        samples_avx512(out, blocks, eta, bytes);
        done = 8 * blocks;
    }
#endif
    // `direct` samples can be read from `bytes` itself: those whose reads end
    // within the stream. The last read of sample i starts at the byte of bit
    // 2 eta i + eta and takes eight bytes, so it must start at bit
    // 8 (total - 8) + 7 at the latest.
    uint64_t direct = 0;
    if (total >= 8 && 8 * (total - 8) + 7 >= eta)
    {
        direct = (8 * (total - 8) + 7 - eta) / (2 * eta) + 1;
        direct = direct < count ? direct : count;
    }
    if (direct > done)
    {
        samples_scalar(out + done, direct - done, eta, bytes, 2 * eta * done);
        done = direct;
    }
    if (done == count)
        return;
    // The other samples, from a copy of the stream's last bytes with eight
    // zero bytes after them. The copy starts at the byte the first of these
    // samples starts in, and is at most 8 + (eta + 7) / 8 + 1 bytes long.
    uint8_t tail[32] = {0};
    const uint64_t tail_start = (2 * eta * done) >> 3;
    assert(total - tail_start <= sizeof(tail) - 8);
    memcpy(tail, bytes + tail_start, total - tail_start);
    samples_scalar(out + done, count - done, eta, tail, 2 * eta * done - 8 * tail_start);
}

// How many samples are computed from one read of a byte stream. Four samples
// take eta whole bytes, so a multiple of 4 keeps every read on a byte
// boundary. A read is at most 4 KiB, held on the stack.
#define SAMPLES_PER_READ 512

// How many samples are computed from one read of the entropy stream: at most
// 64 KiB of bytes. A read of the entropy stream starts from a fresh seed,
// which costs far more than the bytes of a short read.
#define SAMPLES_PER_ENTROPY_READ 8192

void centered_binomial_from_entropy(int64_t *out, uint64_t count, uint64_t eta)
{
    assert(eta >= 1 && eta <= MAX_ETA);
    const uint64_t most = count < SAMPLES_PER_ENTROPY_READ ? count : SAMPLES_PER_ENTROPY_READ;
    if (count == 0)
        return;
    uint8_t *bytes = (uint8_t *)safe_malloc(centered_binomial_byte_count(most, eta));
    for (uint64_t done = 0; done < count; done += SAMPLES_PER_ENTROPY_READ)
    {
        const uint64_t n = count - done < most ? count - done : most;
        generate_random_bytes(centered_binomial_byte_count(n, eta), bytes);
        centered_binomial_from_bytes(out + done, n, eta, bytes);
    }
    free(bytes);
}

// The context a seed is expanded under for this sampler (prng_seeded_bytes).
// It identifies this way of turning a seed into samples.
static const char SEED_CONTEXT[] = "vfhe 2026-12-26 centered binomial from a seed";

void centered_binomial_from_seed(int64_t *out, uint64_t count, uint64_t start, uint64_t eta,
                                 const uint8_t *seed, uint64_t seed_len)
{
    assert(eta >= 1 && eta <= MAX_ETA);
    assert(start % 4 == 0);
    uint8_t bytes[MAX_ETA * SAMPLES_PER_READ / 4];
    for (uint64_t done = 0; done < count; done += SAMPLES_PER_READ)
    {
        const uint64_t n = count - done < SAMPLES_PER_READ ? count - done : SAMPLES_PER_READ;
        // Sample start + done begins at bit 2 eta (start + done): a whole byte.
        prng_seeded_bytes(bytes, centered_binomial_byte_count(n, eta), eta * ((start + done) / 4),
                          SEED_CONTEXT, seed, seed_len);
        centered_binomial_from_bytes(out + done, n, eta, bytes);
    }
}
